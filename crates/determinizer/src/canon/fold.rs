//! Pass 1: constant folding, trivial-alias ref resolution, and dead-binding
//! elimination — the canonicalization foundation.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use std::collections::{HashMap, HashSet};

use flatppl_core::{CallHead, Idx, Module, Node, NodeId, Ref, RefNs, Scalar};

use crate::driver::{map_tree, rebuild_with_children, referenced_binding_names};

/// Fold builtin arithmetic on literal operands. Two-phase: `map_tree`'s closure
/// only gets `&Module` (no `alloc`), so phase 1 walks each binding's RHS
/// bottom-up allocating the literal replacement for every foldable node;
/// phase 2 applies those replacements via a `map_tree` identity-by-id closure.
/// One sweep folds a whole literal subtree, sharing results across the DAG.
/// The driver's fixpoint re-runs this after alias resolution or other rewrites
/// may have exposed further literal operands.
pub(crate) fn const_fold(m: &mut Module) -> bool {
    let mut replacements: HashMap<NodeId, NodeId> = HashMap::new();
    let roots = m.bindings().map(|(_, b)| (b.rhs, false)).collect();
    fold_roots(m, roots, &mut replacements, None);
    if replacements.is_empty() {
        return false;
    }
    let mut changed = false;
    let pairs: Vec<(flatppl_core::BindingId, NodeId)> =
        m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    for (bid, root) in pairs {
        if super::is_reserved_abi_binding(m, bid) {
            continue;
        }
        let new = map_tree(m, root, &mut |_m, id| replacements.get(&id).copied());
        if new != root {
            m.set_binding_rhs(bid, new);
            changed = true;
        }
    }
    changed
}

/// Read a constant expression without rewriting the surrounding bindings.
pub(crate) fn folded_scalar(m: &mut Module, root: NodeId) -> Option<Scalar> {
    fold_roots(
        m,
        vec![(root, false)],
        &mut HashMap::new(),
        Some(&mut HashMap::new()),
    )
    .remove(&root)?
}

pub(crate) enum FoldedWeight {
    Zero,
    Log(NodeId),
}

// A logarithm is used only to recover a lost magnitude. In particular,
// rounded logarithms are never compared for equality to prove cancellation.
#[derive(Clone, Copy)]
struct Magnitude {
    log: f64,
    negative: bool,
    restore: bool,
}

impl Magnitude {
    fn new(log: f64, negative: bool, restore: bool) -> Option<Self> {
        log.is_finite().then_some(Self {
            log,
            negative,
            restore: restore || log < f64::MIN_POSITIVE.ln() || log > f64::MAX.ln(),
        })
    }

    fn scalar(x: f64) -> Option<Self> {
        x.is_finite().then_some(Self {
            log: x.abs().ln(),
            negative: x < 0.,
            restore: false,
        })
    }

    fn product(self, rhs: Self) -> Option<Self> {
        if self.log > f64::MAX.ln() || rhs.log > f64::MAX.ln() {
            return None;
        }
        if self.log == f64::NEG_INFINITY || rhs.log == f64::NEG_INFINITY {
            return Self::scalar(0.);
        }
        Self::new(
            self.log + rhs.log,
            self.negative != rhs.negative,
            self.restore || rhs.restore,
        )
    }

    fn sum(self, rhs: Self) -> Option<Self> {
        if self.log == f64::NEG_INFINITY {
            return Some(rhs);
        }
        if rhs.log == f64::NEG_INFINITY {
            return Some(self);
        }
        let (large, small) = if self.log >= rhs.log {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let delta = small.log - large.log;
        let correction = if self.negative == rhs.negative {
            delta.exp().ln_1p()
        } else {
            // Equal rounded magnitudes are inconclusive. An exact
            // cancellation must have been established by the scalar pass.
            (-delta.exp_m1()).ln()
        };
        Self::new(
            large.log + correction,
            large.negative,
            self.restore || rhs.restore,
        )
    }
}

fn weight_magnitude(
    m: &Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    weights: &HashMap<NodeId, Magnitude>,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<Magnitude> {
    use BuiltinId as B;
    let number = |x: &NodeId| match scalars.get(x)?.as_ref()? {
        Scalar::Real(v) if v.is_finite() => Some(*v),
        Scalar::Int(v) => Some(*v as f64),
        _ => None,
    };
    if let Some(rhs) = self_ref_target(m, id, promoted) {
        return weights.get(&rhs).copied();
    }
    // A positive product may overflow before taking its logarithm.
    // Its log can still score the weight itself, but an overflowing
    // operand must never turn 0 * inf or inf - inf into a proven zero.
    let get = |x: &NodeId| weights.get(x).copied().filter(|v| v.log <= f64::MAX.ln());
    let Node::Call(call) = m.node(id) else {
        return Magnitude::scalar(number(&id)?);
    };
    let op = call.head.builtin()?;
    if let Some(value) = number(&id) {
        let mut result = Magnitude::scalar(value)?;
        result.restore = matches!(op, B::Sum | B::Mean)
            || call.args.iter().any(|x| get(x).is_some_and(|v| v.restore));
        return Some(result);
    }
    match (op, call.args.as_ref()) {
        (B::Exp | B::Softplus | B::Invlogit, [x]) => {
            let x = number(x)?;
            let softplus = |t: f64| t.max(0.) + (-t.abs()).exp().ln_1p();
            let log = match op {
                B::Exp => x,
                B::Invlogit => -softplus(-x),
                _ if x.exp() == 0. => x,
                _ => softplus(x).ln(),
            };
            Magnitude::new(log, false, false)
        }
        (B::Neg | B::Abs | B::Abs2 | B::Sqrt, [x]) => {
            let a = get(x)?;
            match op {
                B::Neg => Some(Magnitude {
                    negative: !a.negative,
                    ..a
                }),
                B::Abs => Some(Magnitude {
                    negative: false,
                    ..a
                }),
                B::Abs2 => Magnitude::new(2. * a.log, false, a.restore),
                _ if !a.negative => Magnitude::new(0.5 * a.log, false, a.restore),
                _ => None,
            }
        }
        (B::Mul, [x, y]) => get(x)?.product(get(y)?),
        (B::Divide, [x, y]) => {
            let (a, b) = (get(x)?, get(y)?);
            Magnitude::new(
                a.log - b.log,
                a.negative != b.negative,
                a.restore || b.restore,
            )
        }
        (B::Pow, [x, y]) => {
            let (a, p) = (get(x)?, number(y)?);
            if a.negative && p.fract() != 0. {
                return None;
            }
            Magnitude::new(a.log * p, a.negative && p % 2. != 0., a.restore)
        }
        (B::Add, [x, y]) => get(x)?.sum(get(y)?),
        (B::Sub, [x, y]) => {
            if number(x) == Some(1.)
                && let Some(tanh) =
                    graph::expect_call(m, constant_target(m, *y, promoted)?, B::Tanh)
                && let [t] = tanh.args.as_ref()
            {
                // 1 - tanh(t) = 2 / (1 + exp(2t)).
                let t = 2. * number(t)?;
                return Magnitude::new(
                    std::f64::consts::LN_2 - t.max(0.) - (-t.abs()).exp().ln_1p(),
                    false,
                    true,
                );
            }
            let mut rhs = get(y)?;
            rhs.negative = !rhs.negative;
            get(x)?.sum(rhs)
        }
        (B::Min | B::Max, [x, y]) => {
            let (a, b) = (get(x)?, get(y)?);
            let less = match (a.negative, b.negative) {
                (true, true) => a.log > b.log,
                (false, false) => a.log < b.log,
                _ => a.negative,
            };
            Some(if less == (op == B::Min) { a } else { b })
        }
        (B::Ifelse, [cond, x, y]) => {
            let Scalar::Bool(take) = scalars.get(cond)?.as_ref()? else {
                return None;
            };
            get(if *take { x } else { y })
        }
        (B::Sum | B::Mean | B::Prod, [xs]) => {
            let vector = constant_target(m, *xs, promoted)?;
            let args = &graph::expect_call(m, vector, B::Vector)?.args;
            if op == B::Prod {
                return args
                    .iter()
                    .try_fold(Magnitude::scalar(1.)?, |a, b| a.product(get(b)?));
            }
            // A nonrepresentable total may still have a definite sign.
            // Keep its rounded magnitude out of further scalar folds.
            let sum = if let Some(values) = args.iter().map(number).collect::<Option<Vec<_>>>() {
                let mut sum = Magnitude::scalar(*sum_parts(&values)?.last()?)?;
                sum.restore = true;
                sum
            } else {
                args.iter()
                    .try_fold(Magnitude::scalar(0.)?, |a, b| a.sum(get(b)?))?
            };
            if op == B::Mean {
                Magnitude::new(
                    sum.log - (args.len() as f64).ln(),
                    sum.negative,
                    sum.restore,
                )
            } else {
                Some(sum)
            }
        }
        _ => None,
    }
}

fn fixed_weight(m: &mut Module, root: NodeId) -> Option<Magnitude> {
    let root = constant_target(m, root, &super::promoted_input_names(m))?;
    let root = super::inline_expression(m, root);
    let mut weights = HashMap::new();
    fold_roots(
        m,
        vec![(root, false)],
        &mut HashMap::new(),
        Some(&mut weights),
    );
    weights.remove(&root)
}

pub(crate) fn positive_tiny(m: &mut Module, root: NodeId) -> bool {
    fixed_weight(m, root).is_some_and(|x| !x.negative && x.log.is_finite() && x.log.exp() == 0.)
}

pub(crate) fn folded_weight(m: &mut Module, root: NodeId) -> Option<FoldedWeight> {
    let value = fixed_weight(m, root)?;
    if value.log == f64::NEG_INFINITY {
        return Some(FoldedWeight::Zero);
    }
    // A sampler may lower to single precision even when the source
    // scalar fits in a double. Keep its ratio in log space in that case.
    let portable =
        (f64::from(f32::MIN_POSITIVE).ln()..=f64::from(f32::MAX).ln()).contains(&value.log);
    ((value.restore || !portable) && !value.negative)
        .then(|| FoldedWeight::Log(alloc_real_result(m, value.log)))
}

fn fold_roots(
    m: &mut Module,
    mut pending: Vec<(NodeId, bool)>,
    replacements: &mut HashMap<NodeId, NodeId>,
    mut weights: Option<&mut HashMap<NodeId, Magnitude>>,
) -> HashMap<NodeId, Option<Scalar>> {
    // This phase only allocates new nodes, so cached values stay valid until
    // replacements are applied below. Rewrites get a fresh cache next sweep.
    let read_constants = weights.is_some();
    let mut scalars = HashMap::new();
    // A weight proof can establish finiteness without rounding a value.
    // Track a magnitude bound and whether strict positivity is proved.
    let mut finite = HashMap::new();
    let promoted = super::promoted_input_names(m);
    pending.reverse();
    // Nodes pushed as `ready = true` and not yet finished. A node reached again
    // while still in this set is on a reference cycle.
    let mut open: HashSet<NodeId> = HashSet::new();
    while let Some((id, ready)) = pending.pop() {
        if scalars.contains_key(&id) {
            continue;
        }
        if ready {
            open.remove(&id);
            let value = match self_ref_target(m, id, &promoted) {
                // A reference carries its binding's folded value, so a chain of
                // literal bindings folds in one sweep rather than one link per
                // fixpoint round. The reference itself stays for alias
                // resolution.
                Some(rhs) => scalars.get(&rhs).cloned().flatten(),
                // A proof may read infinity. Do not rewrite it as a numeric literal.
                None if read_constants
                    && matches!(
                        m.const_ref(id),
                        Some(flatppl_core::ConstRef::Builtin(BuiltinId::Inf))
                    ) =>
                {
                    Some(Scalar::Real(f64::INFINITY))
                }
                None => fold_scalar(m, id, &scalars, replacements),
            };
            let value = if read_constants && value.is_none() {
                match self_ref_target(m, id, &promoted) {
                    Some(rhs) if finite.contains_key(&rhs) => {
                        finite.insert(id, finite[&rhs]);
                        None
                    }
                    _ => scalar_limit(m, id, &scalars, &mut finite, &promoted),
                }
            } else {
                value
            };
            scalars.insert(id, value);
            if let Some(weights) = weights.as_deref_mut()
                && let Some(w) = weight_magnitude(m, id, &scalars, weights, &promoted)
            {
                if w.restore && w.log.exp() == 0. {
                    finite.insert(id, (0., false));
                }
                weights.insert(id, w);
            }
        } else if open.contains(&id) {
            continue;
        } else {
            open.insert(id);
            pending.push((id, true));
            match self_ref_target(m, id, &promoted) {
                Some(rhs) => pending.push((rhs, false)),
                None => pending.extend(
                    m.node(id)
                        .children()
                        .into_iter()
                        .rev()
                        .map(|id| (id, false)),
                ),
            }
        }
    }
    scalars
}

// Keep roundoff as nonoverlapping partials until cancellation is complete.
// A single remaining component is exactly representable. Several components
// cannot be collapsed to a scalar for use in subsequent equality proofs.
fn sum_parts(values: &[f64]) -> Option<Vec<f64>> {
    let mut parts = Vec::<f64>::new();
    for &value in values {
        let mut x = value;
        let mut n = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let sum = x + y;
            if !sum.is_finite() {
                return None;
            }
            let residual = y - (sum - x);
            if residual != 0. {
                parts[n] = residual;
                n += 1;
            }
            x = sum;
        }
        parts.truncate(n);
        if x != 0. {
            parts.push(x);
        }
    }
    Some(parts)
}

fn exact_sum(values: &[f64]) -> Option<f64> {
    match sum_parts(values)?.as_slice() {
        [] => Some(0.),
        [x] => Some(*x),
        _ => None,
    }
}

fn exact_reduction(op: BuiltinId, values: &[f64]) -> Option<f64> {
    use BuiltinId as B;
    match op {
        B::Maximum => values.iter().copied().reduce(f64::max),
        B::Minimum => values.iter().copied().reduce(f64::min),
        B::Sum => exact_sum(values),
        B::Mean if !values.is_empty() => {
            let total = exact_sum(values)?;
            let n = values.len() as f64;
            let mean = total / n;
            (mean.mul_add(n, -total) == 0.).then_some(mean)
        }
        B::Prod if values.contains(&0.) => Some(0.),
        B::Prod => values.iter().try_fold(1_f64, |p, &x| {
            let product = p * x;
            (product != 0. && p.mul_add(x, -product) == 0.).then_some(product)
        }),
        B::Var | B::Std if values.len() > 1 && values.iter().all(|&x| x == values[0]) => Some(0.),
        B::L1norm | B::L2norm if values.iter().all(|&x| x == 0.) => Some(0.),
        _ => None,
    }
}

// Only exact limits enter arithmetic. In particular, do not propagate a
// rounded exponential into a subtraction that could appear to cancel.
fn scalar_limit(
    m: &Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    finite: &mut HashMap<NodeId, (f64, bool)>,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<Scalar> {
    use BuiltinId as B;
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let number = |x: &NodeId| match scalars.get(x)?.as_ref()? {
        Scalar::Real(v) => Some(*v),
        Scalar::Int(v) => Some(*v as f64),
        _ => None,
    };
    let resolve = |v| constant_target(m, v, promoted);
    let vector = |v| graph::expect_call(m, resolve(v)?, B::Vector).map(|call| call.args.as_ref());
    let magnitude = |x: &NodeId| {
        number(x)
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .or_else(|| finite.get(x).map(|p| p.0))
    };
    match (c.head.builtin(), c.args.as_ref()) {
        (
            Some(
                B::Sin
                | B::Sinh
                | B::Tan
                | B::Tanh
                | B::Asin
                | B::Asinh
                | B::Atan
                | B::Atanh
                | B::Log1p
                | B::Expm1,
            ),
            [x],
        ) if number(x)? == 0. => Some(Scalar::Real(number(x)?)),
        (Some(B::Cos | B::Cosh), [x]) if number(x)? == 0. => Some(Scalar::Real(1.)),
        (Some(B::Abs), [x]) => Some(Scalar::Real(number(x)?.abs())),
        (Some(B::Abs2), [x]) => {
            let x = number(x)?;
            let square = x * x;
            (square != 0. || x == 0.).then_some(Scalar::Real(square))
        }
        (Some(B::Round), [x]) => Some(Scalar::Real(number(x)?.round_ties_even())),
        (Some(B::Floor), [x]) => Some(Scalar::Real(number(x)?.floor())),
        (Some(B::Ceil), [x]) => Some(Scalar::Real(number(x)?.ceil())),
        (Some(op @ (B::Min | B::Max)), [x, y]) => {
            let (a, b) = (number(x)?, number(y)?);
            if a.is_nan() || b.is_nan() {
                return None;
            }
            Some(Scalar::Real(if op == B::Min { a.min(b) } else { a.max(b) }))
        }
        (
            Some(
                op @ (B::Sum
                | B::Mean
                | B::Prod
                | B::Maximum
                | B::Minimum
                | B::Std
                | B::Var
                | B::L1norm
                | B::L2norm),
            ),
            [xs],
        ) => {
            let items = vector(*xs)?;
            if op == B::Prod
                && items.iter().any(|x| number(x) == Some(0.))
                && items.iter().all(|x| magnitude(x).is_some())
            {
                return Some(Scalar::Real(0.));
            }
            if matches!(op, B::Sum | B::Mean)
                && let [x, y] = items
                && magnitude(x).is_some()
                && magnitude(y).is_some()
                && [(*x, *y), (*y, *x)].into_iter().any(|(a, b)| {
                    resolve(b)
                        .and_then(|b| graph::expect_call(m, b, B::Neg))
                        .is_some_and(|c| matches!(c.args.as_ref(), [t] if m.structural_eq(a, *t)))
                })
            {
                return Some(Scalar::Real(0.));
            }
            let values = items
                .iter()
                .map(|x| number(x).filter(|v| v.is_finite()))
                .collect::<Option<Vec<_>>>()?;
            exact_reduction(op, &values).map(Scalar::Real)
        }
        (Some(op @ (B::Get | B::Get0)), [xs, i]) => {
            let Scalar::Int(index) = scalars.get(i)?.as_ref()? else {
                return None;
            };
            let offset = usize::try_from(*index)
                .ok()?
                .checked_sub(usize::from(op == B::Get))?;
            if let Some(prefix) = graph::expect_call(m, resolve(*xs)?, B::Cumsum) {
                let items = vector(*prefix.args.first()?)?.get(..=offset)?;
                let values = items.iter().map(number).collect::<Option<Vec<_>>>()?;
                return exact_sum(&values).map(Scalar::Real);
            }
            scalars.get(vector(*xs)?.get(offset)?)?.clone()
        }
        (Some(B::Log), [x]) if finite.get(x).is_some_and(|p| p.1) => {
            // A positive finite input lies between the smallest
            // subnormal and the largest finite real.
            finite.insert(id, (-f64::from_bits(1).ln(), false));
            None
        }
        (Some(B::Log), [x]) => match number(x)? {
            0. => Some(Scalar::Real(f64::NEG_INFINITY)),
            1. => Some(Scalar::Real(0.)),
            v => {
                if v.is_finite() && v > 0. {
                    finite.insert(id, (v.ln().abs(), v > 1.));
                }
                None
            }
        },
        (Some(B::Softplus), [x]) => {
            let v = number(x)?;
            if v.is_finite() {
                finite.insert(id, (v.max(0.) + 1., v >= 0. || v.exp() > 0.));
            }
            None
        }
        (Some(B::Sub), [x, y])
            if magnitude(x).is_some()
                && magnitude(y).is_some()
                && m.structural_eq(resolve(*x)?, resolve(*y)?) =>
        {
            Some(Scalar::Real(0.))
        }
        (Some(B::Neg), [x]) => {
            let bound = magnitude(x)?;
            finite.insert(id, (bound, false));
            None
        }
        (Some(B::Mul), [x, y]) => {
            let bound = magnitude(x)? * magnitude(y)?;
            if number(x) == Some(0.) || number(y) == Some(0.) {
                return Some(Scalar::Real(0.));
            }
            if bound.is_finite() {
                finite.insert(id, (bound, false));
            }
            None
        }
        (Some(B::Add | B::Sub), [x, y]) => {
            let bound = magnitude(x)? + magnitude(y)?;
            if bound.is_finite() {
                finite.insert(id, (bound, false));
            }
            None
        }
        (Some(BuiltinId::Exp), [x]) => {
            let v = number(x)?;
            if v == f64::NEG_INFINITY || v == 0. {
                return Some(Scalar::Real(v.exp()));
            }
            let result = v.exp();
            if result.is_finite() {
                finite.insert(id, (result, result > 0.));
            }
            None
        }
        _ => None,
    }
}

fn constant_target(
    m: &Module,
    mut id: NodeId,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<NodeId> {
    for _ in 0..=m.node_count() {
        match self_ref_target(m, id, promoted) {
            Some(rhs) => id = rhs,
            None => return Some(id),
        }
    }
    None
}

/// The right-hand side a `(%ref self x)` node reads its value from, unless `x`
/// is missing or promoted to a function argument by the `inputs` ABI (whose
/// value is not the binding's own, see [`resolve_alias_refs`]).
fn self_ref_target(
    m: &Module,
    id: NodeId,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<NodeId> {
    let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(id)
    else {
        return None;
    };
    if promoted.contains(name) {
        return None;
    }
    Some(m.binding(m.binding_by_name(*name)?).rhs)
}

/// Fold one node after its children. `None` is cached too: shared nonconstant
/// subgraphs must not be walked again through each incoming edge.
fn fold_scalar(
    m: &mut Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    out: &mut HashMap<NodeId, NodeId>,
) -> Option<Scalar> {
    let children: Vec<NodeId> = m.node(id).children();
    let child_scalars: Vec<Option<Scalar>> = children.iter().map(|c| scalars[c].clone()).collect();

    let Node::Call(c) = m.node(id) else {
        if let Node::Lit(s) = m.node(id) {
            return Some(s.clone());
        }
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    let op = m.resolve(sym).to_string();
    let nargs = c.args.len();
    if op == "checked" && nargs == 2 && child_scalars[1] == Some(Scalar::Bool(true)) {
        out.insert(id, c.args[0]);
        return child_scalars[0].clone();
    }
    // Binary arithmetic on two literal operands. IEEE-754-EXACT cases only, so
    // the folded literal is bit-identical to what the JS engine computes (the
    // det-js numeric equivalence gate):
    // * Int × Int for add/sub/mul → Int (exact integer arithmetic; `checked_*`
    //   leaves an overflowing fold un-done rather than falling back to an
    //   inexact `f64`).
    // * mixed Int/Real or Real × Real for add/sub/mul/divide → Real (all four are
    //   IEEE-754 correctly rounded; `divide` is real division, so an Int operand
    //   promotes to `f64` and the result is Real).
    // * `pow` ONLY with a small WHOLE exponent → `powi` (repeated multiplication,
    //   exact). A non-integer exponent stays UNFOLDED: general real
    //   exponentiation is transcendental, not rounding-mandated, and libm/JS can
    //   disagree in the last bit — folding it would break the bit-identical gate.
    if nargs == 2 && c.named.is_empty() {
        let (l, r) = (&child_scalars[0], &child_scalars[1]);
        // Int × Int add/sub/mul → exact Int; divide/pow on ints fall through to
        // the f64 path (divide is real division; pow uses `powi`).
        if let (Some(Scalar::Int(a)), Some(Scalar::Int(b))) = (l, r) {
            let folded = match op.as_str() {
                "add" => Some(a.checked_add(*b)),
                "sub" => Some(a.checked_sub(*b)),
                "mul" => Some(a.checked_mul(*b)),
                // Int^Int with a small NON-NEGATIVE exponent stays Int
                // (`checked_pow`; overflow leaves it unfolded), matching the
                // `Integer ⊔ Integer = Integer` promotion rule (`infer::promote2`)
                // that add/sub/mul also honor. A NEGATIVE exponent is real
                // (`2 ^ -1 = 0.5`) → fall through to the f64 path below.
                "pow" if *b >= 0 && *b <= 64 => {
                    Some(u32::try_from(*b).ok().and_then(|e| a.checked_pow(e)))
                }
                _ => None,
            };
            if let Some(checked) = folded {
                let v = checked?; // overflow → leave unfolded (no f64 fallback)
                // §11 "Literal values" forbids a signed atom; `i64::MIN` has
                // no positive counterpart (`checked_neg` fails), so leave that
                // one boundary value unfolded rather than lose the magnitude.
                let lit = alloc_int_result(m, v)?;
                out.insert(id, lit);
                return Some(Scalar::Int(v));
            }
        }
        // Promote Int→f64; fold mixed/real (and int divide/pow) to a Real literal.
        let as_f = |s: &Option<Scalar>| match s {
            Some(Scalar::Int(i)) => Some(*i as f64),
            Some(Scalar::Real(x)) => Some(*x),
            _ => None,
        };
        if let (Some(a), Some(b)) = (as_f(l), as_f(r)) {
            let rf = match op.as_str() {
                "add" => a + b,
                "sub" => a - b,
                "mul" => a * b,
                "divide" => a / b,
                "pow" if is_whole_small(b) => a.powi(b as i32),
                _ => return None,
            };
            // Keep a nonzero product or quotient available to log-density
            // lowering even if the corresponding real literal underflows.
            if rf == 0.
                && a != 0.
                && b != 0.
                && a.is_finite()
                && b.is_finite()
                && matches!(op.as_str(), "mul" | "divide" | "pow")
            {
                return None;
            }
            let lit = alloc_real_result(m, rf);
            out.insert(id, lit);
            return Some(Scalar::Real(rf));
        }
    }
    // Unary ops on one literal real. `neg` is exact (sign flip only, no
    // rounding); `sqrt` is IEEE-754-mandated correctly rounded, so it is also
    // bit-identical across conforming implementations. `log`/`exp` are
    // deliberately EXCLUDED for the same reason `pow` is above: they are not
    // rounding-mandated and can diverge in the last bit between Rust's libm and
    // the JS engine's Math.log/Math.exp — folding them here would risk breaking
    // the bit-identical det-js equivalence gate. Leaving `log`/`exp` unevaluated
    // also matches the "flatppl-rust is not a density engine" boundary: the
    // determiniser normalizes the IR, it does not pre-compute transcendental
    // function values that belong to the evaluating engine. `abs` is ALSO
    // deliberately excluded despite being exact: `log(abs(k))` is the
    // established canonical symbolic form for a pushfwd/locscale log-volume
    // term (see `pushfwd_golden.rs`/`density_golden.rs`, five existing goldens
    // pin `(abs <k>)` unevaluated as "logvol = log|k|") — folding it away would
    // erase that documented, human-legible structure for no numeric benefit.
    if nargs == 1
        && c.named.is_empty()
        && let Some(Scalar::Real(a)) = &child_scalars[0]
    {
        let r = match op.as_str() {
            "neg" => -a,
            "sqrt" => a.sqrt(),
            _ => return None,
        };
        // A negative `neg` result means `id` is already the canonical
        // `(neg <positive>)` shape (§11 "Literal values"): replacing it
        // here would just rebuild that same shape under a fresh id every
        // sweep, so leave the node unfolded and only propagate its value.
        // A parent combining it with another operand still sees `r` via
        // the returned `Scalar` and can fold on top of it as usual.
        if op == "neg" && r.is_sign_negative() {
            return Some(Scalar::Real(r));
        }
        let lit = alloc_real_result(m, r);
        out.insert(id, lit);
        return Some(Scalar::Real(r));
    }
    None
}

/// Materialize a real fold result as canonical IR: §11 "Literal values"
/// forbids a signed atom, so a negative value becomes `neg(<positive Lit>)`
/// instead of `Lit(<negative>)`. This includes negative zero, whose sign
/// is observable through division and atan2.
fn alloc_real_result(m: &mut Module, v: f64) -> NodeId {
    if v.is_sign_negative() {
        let pos = m.alloc(Node::Lit(Scalar::Real(-v)));
        graph::call(m, BuiltinId::Neg, &[pos])
    } else {
        m.alloc(Node::Lit(Scalar::Real(v)))
    }
}

/// Materialize an int fold result as canonical IR, mirroring
/// [`alloc_real_result`]. `None` iff `v == i64::MIN`, whose magnitude has no
/// positive `i64` representation (`checked_neg` fails) — the caller leaves
/// that boundary value unfolded rather than lose it.
fn alloc_int_result(m: &mut Module, v: i64) -> Option<NodeId> {
    if v < 0 {
        let mag = v.checked_neg()?;
        let pos = m.alloc(Node::Lit(Scalar::Int(mag)));
        Some(graph::call(m, BuiltinId::Neg, &[pos]))
    } else {
        Some(m.alloc(Node::Lit(Scalar::Int(v))))
    }
}

/// A whole number in the small range where `f64::powi` (repeated multiplication)
/// is exact and cheap — the only `pow` exponents `fold_scalar` folds. Its
/// result is bit-identical to the JS engine's `Math.pow` (flatppl-js
/// `value-ops.ts`), whose V8 integer-exponent fast path coincides with `powi`
/// (verified across the ±64 range). A non-whole or large exponent is left for
/// the evaluating engine (transcendental / avoid a huge unrolled product).
fn is_whole_small(x: f64) -> bool {
    x.fract() == 0.0 && x.abs() <= 64.0
}

/// True iff `rhs` is the canonical `(neg <positive Lit>)` shape a negative
/// fold result takes under §11 "Literal values" (see `alloc_real_result` /
/// `alloc_int_result`). Treated as trivial for alias inlining alongside a
/// bare `Lit`: without this, a binding whose folded value happens to be
/// negative is no longer a `Lit` itself, so its references would stop being
/// inlined and a downstream `const_fold` could never fold back through it —
/// the exact regression this rule prevents.
fn is_canonical_neg_literal(m: &Module, rhs: NodeId) -> bool {
    let Node::Call(c) = m.node(rhs) else {
        return false;
    };
    let CallHead::Builtin(sym) = c.head else {
        return false;
    };
    c.args.len() == 1
        && c.named.is_empty()
        && sym == BuiltinId::Neg
        && matches!(m.node(c.args[0]), Node::Lit(_))
}

/// Binding name -> trivial replacement, for every binding [`resolve_alias_refs`]
/// inlines.
fn trivial_bindings(m: &Module) -> HashMap<flatppl_core::Symbol, NodeId> {
    // A binding the `inputs` ABI promotes to a function argument keeps its
    // references: substituting its value would bake the argument away (§13's
    // phase table replaces the computed value with the argument).
    let promoted = super::promoted_input_names(m);
    m.bindings()
        .filter(|(_, b)| {
            let is_trivial = matches!(m.node(b.rhs), Node::Lit(_) | Node::Const(_) | Node::Ref(_))
                || is_canonical_neg_literal(m, b.rhs);
            is_trivial && !promoted.contains(&b.name)
        })
        .map(|(_, b)| (b.name, b.rhs))
        .collect()
}

/// Whether [`resolve_alias_refs`] would rewrite anything: a binding other than
/// `inputs` reads a trivial binding. Read-only, so a canonical module costs one
/// walk and no copy.
pub(crate) fn has_alias_refs(m: &Module) -> bool {
    let trivial = trivial_bindings(m);
    if trivial.is_empty() {
        return false;
    }
    let mut seen = HashSet::new();
    m.bindings().any(|(bid, b)| {
        if super::is_reserved_abi_binding(m, bid) {
            return false;
        }
        let mut stack = vec![b.rhs];
        while let Some(id) = stack.pop() {
            if let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = m.node(id)
            {
                // A binding's own self-reference is the guarded no-op case.
                if trivial.contains_key(name) && !(id == b.rhs && *name == b.name) {
                    return true;
                }
            } else if seen.insert(id) {
                stack.extend(m.node(id).children());
            }
        }
        false
    })
}

/// Replace `(%ref self x)` where `x` binds a trivial value — another ref leaf,
/// a `Const`, a `Lit`, or the canonical `(neg <Lit>)` shape — with that value.
/// Non-trivial bindings are left (inlining them would duplicate shared
/// subterms; leave that to CSE / the rewriter).
pub(crate) fn resolve_alias_refs(m: &mut Module) -> bool {
    let trivial = trivial_bindings(m);
    if trivial.is_empty() {
        return false;
    }
    let mut changed = false;
    let pairs: Vec<(flatppl_core::BindingId, NodeId, flatppl_core::Symbol)> =
        m.bindings().map(|(bid, b)| (bid, b.rhs, b.name)).collect();
    // Original nodes and the replacement snapshot stay fixed during this sweep.
    // Cache only roots whose own name is absent from the replacement map, so
    // their self-name guard cannot change the result of a shared subtree.
    let mut mapped = vec![None; m.node_count()];
    let mut pending = Vec::new();
    for (bid, root, self_name) in pairs {
        if super::is_reserved_abi_binding(m, bid) {
            continue;
        }
        let mut replace = |m: &Module, id| {
            if let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = m.node(id)
            {
                // Do not rewrite a binding's own self-reference into itself
                // (a trivial binding whose RHS is literally `%ref self <name>`
                // referring to itself would otherwise loop forever across
                // sweeps; that shape shouldn't occur, but the guard is free).
                if *name != self_name {
                    return trivial.get(name).copied();
                }
            }
            None
        };
        let new = if trivial.contains_key(&self_name) {
            map_tree(m, root, &mut replace)
        } else {
            pending.push((root, false));
            while let Some((id, ready)) = pending.pop() {
                if mapped[id.index()].is_some() {
                    continue;
                }
                if ready {
                    let children = m.node(id).children();
                    let replacements: Vec<_> = children
                        .iter()
                        .map(|child| mapped[child.index()].expect("children precede parents"))
                        .collect();
                    mapped[id.index()] = Some(if replacements == children {
                        id
                    } else {
                        rebuild_with_children(m, id, &replacements)
                    });
                } else if let Some(replacement) = replace(m, id) {
                    // Return the snapshot's raw replacement, not its mapped
                    // result: alias chains advance only on the next sweep.
                    mapped[id.index()] = Some(replacement);
                } else {
                    pending.push((id, true));
                    pending.extend(
                        m.node(id)
                            .children()
                            .into_iter()
                            .rev()
                            .map(|id| (id, false)),
                    );
                }
            }
            mapped[root.index()].expect("binding root visited")
        };
        if new != root {
            m.set_binding_rhs(bid, new);
            changed = true;
        }
    }
    changed
}

/// Zero any unreferenced, engine-generated (`synthetic`) binding to a
/// fixpoint — a generalization of `driver::sweep_dead_measure_bindings`
/// (which only sweeps measure/likelihood-typed dead bindings during the
/// greedy legalizer loop) to ANY value-typed dead SYNTHETIC binding orphaned
/// by `const_fold`/`resolve_alias_refs`.
///
/// **Deliberately requires `synthetic`, not just `!public`.** `Binding::public`
/// is purely a name-shape convention ("does not start with `_`") — it says
/// nothing about whether a binding is a meaningful, externally-queryable
/// value. A scoring harness's `__score__` binding (the flatppl-testsuite/CLI
/// convention: append `__score__ = logdensityof(...)` and query it by name)
/// is `!public` under that convention yet is exactly the value an external
/// caller wants read back. An earlier cut of this sweep used `!public` alone
/// as the eligibility guard and silently zeroed `__score__` to `0.0` — caught
/// by the numeric det-js equivalence gate (canon vs. no-canon
/// scores diverged), not by any existing golden, because no prior test named
/// a binding with a leading underscore. `synthetic` (set only by the parser,
/// for a lifted anon / `%mlhs` split, and by determinizer-internal scaffolding
/// — never by a user-chosen or harness-chosen name) is the correct predicate:
/// no external caller can be depending on a name it never chose. Never
/// touches a `%public` binding either, for the same reason `sweep_dead_measure_bindings`
/// doesn't: a public name is part of the model's declared interface even if
/// nothing internal refers to it. Mirrors the existing sweep's convention of
/// zeroing the RHS to `Lit(Real(0.0))` rather than removing the binding:
/// `Module` has no binding-removal API, and downstream code / golden tests
/// already expect a swept binding to survive as `(%bind name 0.0)`.
pub(crate) fn sweep_dead_bindings(m: &mut Module) -> bool {
    let mut changed = false;
    loop {
        // `is_zeroed_sentinel` excludes a binding already swept: without it, a
        // zeroed synthetic/unreferenced binding is STILL synthetic and STILL
        // unreferenced (zeroing its RHS doesn't change either), so it would
        // match the filter again next iteration and get re-zeroed forever —
        // an infinite loop (unlike `driver::sweep_dead_measure_bindings`, whose
        // eligibility is keyed on the RHS being a combinator op or
        // Measure/Likelihood/Kernel-*typed*; a zeroed `Lit` fails that check on
        // its own, so that sweep's loop naturally drops it and terminates).
        let mut dead: Vec<flatppl_core::BindingId> = m
            .bindings()
            .filter(|(_, b)| !b.public && b.synthetic && !is_zeroed_sentinel(m, b.rhs))
            .map(|(bid, _)| bid)
            .collect();
        if dead.is_empty() {
            break;
        }
        let referenced = referenced_binding_names(m, false);
        dead.retain(|bid| !referenced.contains(&m.binding(*bid).name));
        if dead.is_empty() {
            break;
        }
        for bid in dead {
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            m.set_binding_rhs(bid, zero);
        }
        changed = true;
    }
    changed
}

/// True iff `rhs` is already the sweep's own zero-literal sentinel
/// (`Lit(Real(0.0))`) — i.e. this binding was already swept (or happens to be
/// a source-level `= 0.0`, which is output-identical either way).
fn is_zeroed_sentinel(m: &Module, rhs: NodeId) -> bool {
    matches!(m.node(rhs), Node::Lit(Scalar::Real(z)) if *z == 0.0)
}
