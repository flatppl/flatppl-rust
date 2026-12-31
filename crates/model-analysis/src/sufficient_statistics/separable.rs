//! Separate sums of row products into data summaries and scalar coefficients.
//! Keep signed polynomial expansions on the ordinary path. In particular,
//! expanding a squared residual as raw moments loses precision near the mode.

use super::{Expr, Module, NodeId, Reducer, call, map, op, operation, resolve};
use flatppl_core::{Dim, Node, Scalar, ScalarType, Type, ValueSet};

#[derive(Clone, Default)]
struct Term {
    columns: Vec<NodeId>,
    scalars: Vec<NodeId>,
}

// A shared subexpression may occur on both sides of a product. Bound the
// number of visits as well as the size of the distributed polynomial.
fn terms(r: &Reducer, m: &Module, id: NodeId, n: u32, budget: &mut usize) -> Option<Vec<Term>> {
    *budget = budget.checked_sub(1)?;
    let id = resolve(m, id, &r.boundary);
    match m.type_of(id)? {
        Type::Scalar(ScalarType::Real) => {
            return Some(vec![Term {
                scalars: vec![id],
                ..Term::default()
            }]);
        }
        Type::Array { elem, shape }
            if **elem == Type::Scalar(ScalarType::Real) && shape.as_ref() == [Dim::Static(n)] => {}
        _ => return None,
    }
    if r.data_only(m, id) {
        return Some(vec![Term {
            columns: vec![id],
            ..Term::default()
        }]);
    }
    let (operator @ ("add" | "mul"), &[a, b]) = operation(m, id)? else {
        return None;
    };
    let mut left = terms(r, m, a, n, budget)?;
    let right = terms(r, m, b, n, budget)?;
    if operator == "add" {
        left.extend(right);
        return (left.len() <= 8).then_some(left);
    }
    if left.len() * right.len() > 8 {
        return None;
    }
    let mut product = Vec::new();
    for x in left {
        for y in &right {
            let mut term = x.clone();
            term.columns.extend(&y.columns);
            term.scalars.extend(&y.scalars);
            product.push(term);
        }
    }
    Some(product)
}

fn range(r: &Reducer, m: &Module, id: NodeId) -> Option<(f64, f64)> {
    // A promoted literal can be replaced by the caller. Trust declared
    // bounds or actual literal cells, never the default value of an input.
    let literal = |id| match m.node(resolve(m, id, &r.boundary)) {
        Node::Lit(Scalar::Real(x)) if x.is_finite() => Some(*x),
        _ => None,
    };
    if let Some(x) = literal(id) {
        return Some((x, x));
    }
    if let Some(xs) = call(m, id, "vector") {
        return xs
            .args
            .iter()
            .try_fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &cell| {
                let x = literal(cell)?;
                Some((lo.min(x), hi.max(x)))
            });
    }
    let source = match m.node(id) {
        Node::Ref(x) if r.boundary.contains(&x.name) => m.binding(m.binding_by_name(x.name)?).rhs,
        _ => id,
    };
    if !["external", "elementof", "load_data"]
        .iter()
        .any(|name| call(m, source, name).is_some())
    {
        return None;
    }
    let mut set = m.valueset_of(id);
    while let Some(ValueSet::CartPow(cell, _)) = set {
        set = Some(cell);
    }
    match set? {
        ValueSet::UnitInterval => Some((0.0, 1.0)),
        ValueSet::Interval(lo, hi) if lo.is_finite() && hi.is_finite() => Some((*lo, *hi)),
        _ => None,
    }
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    let [values] = *call(m, id, "sum")?.args else {
        return None;
    };
    let Type::Array { shape, .. } = m.type_of(values)? else {
        return None;
    };
    let &[Dim::Static(n)] = shape.as_ref() else {
        return None;
    };
    if n < 8 || r.data_only(m, values) {
        return None;
    }
    let mut terms = terms(r, m, values, n, &mut 32)?;
    if 4 * terms.len() > n as usize || terms.iter().all(|t| t.scalars.is_empty()) {
        return None;
    }
    // A single, strictly positive column can multiply any scalar, including
    // infinity. Otherwise require finite, nonnegative coefficients and rows.
    let mut upper = 0.0;
    for term in &terms {
        if term.columns.is_empty() {
            return None;
        }
        let mut bound = n as f64;
        let mut lower = 1.0;
        for &col in &term.columns {
            let (lo, hi) = range(r, m, col)?;
            if lo < 0.0 {
                return None;
            }
            lower *= lo.min(1.0);
            bound *= hi.max(1.0);
        }
        // A product formed during preparation must survive without any
        // intervening scalar that could have brought it back into range.
        let positive = lower >= f64::from(f32::MIN_POSITIVE);
        if term.columns.len() > 1 && !positive {
            return None;
        }
        if !(positive && terms.len() == 1 && term.columns.len() == 1 && term.scalars.len() == 1) {
            for &scalar in &term.scalars {
                let (lo, hi) = range(r, m, scalar)?;
                if lo < 0.0 {
                    return None;
                }
                bound *= hi.max(1.0);
            }
        }
        upper += bound;
    }
    if upper > f64::from(f32::MAX) / 2.0 {
        return None;
    }
    terms
        .iter_mut()
        .map(|term| {
            // Canonicalise just the data product, so x*y and y*x share its sum.
            term.columns.sort_by_key(|&col| r.data_key(m, col));
            let product = term
                .columns
                .iter()
                .copied()
                .map(Expr::Node)
                .reduce(|a, b| map("mul", [a, b]))
                .unwrap();
            let sum = r.summary_for(m, &term.columns, "product_sum", op("sum", [product]));
            term.scalars
                .iter()
                .fold(sum, |s, &x| op("mul", [s, Expr::Node(x)]))
        })
        .reduce(|a, b| op("add", [a, b]))
}
