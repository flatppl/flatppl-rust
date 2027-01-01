//! Rate projection and data-centered scoring for Poisson factors.

use super::{Expr, Factor, Reducer, call, map, materialize, num, op, per_cell, relative_log};
use flatppl_core::{Dim, Module, Node, NodeId, Phase, ScalarType, Type};

/// Return a flat rate vector for one additive observed log-likelihood term
/// in a lowered browser target. Its only live input is the parameter vector.
pub fn browser_poisson_rates(m: &mut Module, term: NodeId) -> Option<NodeId> {
    let (law, name, rate, observed, cells) = if let Some(sum) = call(m, term, "sum") {
        let [cells] = *sum.args else { return None };
        let factor = per_cell(m, term, &Default::default())?;
        let [(name, rate)] = *factor.parameters else {
            return None;
        };
        (factor.constructor, name, rate, factor.observed, cells)
    } else {
        let [kernel, params, observed] = *call(m, term, "builtin_logdensityof")?.args else {
            return None;
        };
        let Node::Const(law) = m.node(kernel) else {
            return None;
        };
        let [field] = &*call(m, params, "record")?.named else {
            return None;
        };
        (*law, field.name, field.value, observed, term)
    };
    if m.resolve(law) != "Poisson"
        || m.resolve(name) != "rate"
        || m.phase_of(observed) != Some(Phase::Fixed)
    {
        return None;
    }
    let rates = match m.type_of(cells)? {
        Type::Scalar(_) => op("vector", [Expr::Node(rate)]),
        Type::Array { shape, .. } => {
            // An iid law uses singleton rate axes broadcast over the observations.
            let values = if let Type::Array { shape: axes, .. } = m.type_of(rate)?
                && axes == shape
                && !shape.contains(&Dim::Dynamic)
            {
                Expr::Node(rate)
            } else {
                map(
                    "add",
                    [
                        Expr::Node(rate),
                        op("zeros", [op("sizeof", [Expr::Node(observed)])]),
                    ],
                )
            };
            flatten(values, shape)?
        }
        _ => return None,
    };
    Some(materialize(m, rates))
}

// Map over rows so the last axis varies fastest without unrolling cells.
pub(super) fn flatten(value: Expr, shape: &[Dim]) -> Option<Expr> {
    let [first, rest @ ..] = shape else {
        return None;
    };
    if rest.is_empty() {
        return Some(value);
    }
    let Dim::Static(n) = first else { return None };
    let rows = op("indicesof", [op("zeros", [Expr::Integer((*n).into())])]);
    let selectors = [Expr::Held(0), Expr::Local]
        .into_iter()
        .chain(std::iter::repeat_n(Expr::Constant("all"), rest.len()));
    let row = flatten(op("get", selectors), rest)?;
    Some(op(
        "joinblocks",
        [super::multivariate::held_cells(row, rows, [value])],
    ))
}

fn row_scores(m: &mut Module, f: &Factor, rates: Expr) -> Expr {
    use flatppl_core::{BuiltinId, Call, CallHead, NamedArg, NamedKind};
    let value = materialize(m, rates);
    let record = materialize(m, Expr::Constant("record"));
    let parameters = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Broadcast),
        args: vec![record].into(),
        named: vec![NamedArg {
            kind: NamedKind::Kwarg,
            name: f.parameters[0].0,
            value,
        }]
        .into(),
        inputs: None,
    }));
    let kernel = m.alloc(Node::Const(f.constructor));
    map(
        "builtin_logdensityof",
        [
            Expr::Node(kernel),
            Expr::Node(parameters),
            Expr::Node(f.observed),
        ],
    )
}

// For T = sum(t) and C = sum(y), the difference between the row scores
// and Poisson(T * rate) at C is independent of the rate. Evaluate it at
// the joint mode, where the primitives retain their large-count accuracy.
pub(super) fn exposure(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    use super::multivariate::shared;
    use super::regression::setup;
    use super::{operation, resolve};

    let f = &per_cell(m, id, &r.boundary)?;
    let count = observations(r, m, f)?;
    let [(name, parameter)] = *f.parameters else {
        return None;
    };
    let operation = |id| operation(m, resolve(m, id, &r.boundary));
    let (a, b, log_rate) = match operation(parameter)? {
        ("mul", &[a, b]) => (a, b, false),
        ("exp", &[offset]) => {
            let ("add", &[a, b]) = operation(offset)? else {
                return None;
            };
            (a, b, true)
        }
        _ => return None,
    };
    let (x, mut t) = if m.type_of(a) == Some(&Type::Scalar(ScalarType::Real)) {
        (a, b)
    } else if m.type_of(b) == Some(&Type::Scalar(ScalarType::Real)) {
        (b, a)
    } else {
        return None;
    };
    if log_rate {
        let ("log", &[data]) = operation(t)? else {
            return None;
        };
        t = data;
    }
    let Type::Array { shape, elem } = m.type_of(t)? else {
        return None;
    };
    if r.data_only(m, x) || !r.data_only(m, t) || **shape != [Dim::Static(count)] {
        return None;
    }
    let exposure = match **elem {
        Type::Scalar(ScalarType::Real) => Expr::Node(t),
        Type::Scalar(ScalarType::Integer) => map("real", [Expr::Node(t)]),
        _ => return None,
    };
    let (lo, hi) = super::separable::range(r, m, resolve(m, t, &r.boundary))
        .or_else(|| crate::fixed_values::proven_finite_bounds(m, t, &r.boundary))?;
    if lo < 0.0
        || hi * f64::from(count) > f64::from(f32::MAX) / 2.0
        || (log_rate && lo < f64::from(f32::MIN_POSITIVE))
    {
        return None;
    }
    let y = Expr::Node(f.observed);
    // Negative observations retain their -inf penalty, but have no adjoint.
    let supported = map("ge", [y.clone(), Expr::Integer(0)]);
    let t_valid = setup(
        m,
        map("ifelse", [supported.clone(), exposure.clone(), num(0.0)]),
    );
    let positive = map("ifelse", [supported.clone(), y.clone(), Expr::Integer(0)]);
    let c = r.summary(
        m,
        f.observed,
        "poisson_total_count",
        op("sum", [map("real", [positive])]),
    );
    let keys = [t, f.observed];
    let total = r.summary_for(
        m,
        &keys,
        "poisson_total_exposure",
        op("sum", [t_valid.clone()]),
    );
    let denominator = op(
        "ifelse",
        [op("iszero", [total.clone()]), num(1.0), total.clone()],
    );
    let fitted = setup(
        m,
        map(
            "mul",
            [
                map("divide", [t_valid.clone(), denominator.clone()]),
                c.clone(),
            ],
        ),
    );
    let rows = if lo < f64::from(f32::MIN_POSITIVE) * hi * f64::from(count) {
        // A tiny positive t/T may round to zero even when t*rate does not.
        // For those counts use the score at t plus y*log(C/T) + t.
        let tiny = setup(
            m,
            map(
                "land",
                [
                    map("iszero", [fitted.clone()]),
                    map("gt", [y.clone(), Expr::Integer(0)]),
                ],
            ),
        );
        let means = map("ifelse", [tiny.clone(), t_valid.clone(), fitted]);
        let log_ratio = op(
            "sub",
            [
                op("log", [op("max", [c.clone(), num(1.0)])]),
                op("log", [denominator]),
            ],
        );
        let delta = map("add", [map("mul", [y.clone(), log_ratio]), t_valid]);
        map(
            "add",
            [
                row_scores(m, f, means),
                map("ifelse", [tiny, delta, num(0.0)]),
            ],
        )
    } else {
        row_scores(m, f, fitted)
    };
    let mode = materialize(m, c.clone());
    let pooled = r.anchor(m, f, &[(name, mode)], c.clone());
    let offset = r.summary_for(
        m,
        &keys,
        "poisson_allocation",
        op("sub", [op("sum", [rows]), pooled]),
    );

    let x = Expr::Node(x);
    let anchor = if log_rate {
        let eta = op(
            "ifelse",
            [
                op("iszero", [total.clone()]),
                op("neg", [Expr::Constant("inf")]),
                op("add", [x, op("log", [total])]),
            ],
        );
        let rate = materialize(m, op("exp", [eta]));
        r.anchor(m, f, &[(name, rate)], c)
    } else {
        // A positive count at a zero (or rounded-to-zero) row rate
        // still has zero probability even if the pooled rate is positive.
        let first = r.summary_for(
            m,
            &keys,
            "poisson_smallest_counted_exposure",
            op(
                "minimum",
                [map(
                    "ifelse",
                    [
                        map("gt", [y, Expr::Integer(0)]),
                        exposure.clone(),
                        total.clone(),
                    ],
                )],
            ),
        );
        // All observations may be outside the support. In that case the
        // offset is already -inf and an infinite rate must not meet T = 0.
        let min = if lo == 0.0 {
            r.summary_for(
                m,
                &keys,
                "minimum_exposure",
                op(
                    "minimum",
                    [map("ifelse", [supported, exposure, Expr::Constant("inf")])],
                ),
            )
        } else {
            total.clone()
        };
        let active = if lo == 0.0 {
            op("isfinite", [min.clone()])
        } else {
            op("gt", [total.clone(), num(0.0)])
        };
        let x = shared(m, op("ifelse", [active, x, num(1.0)]));
        let zero = op("iszero", [op("mul", [first.clone(), x.clone()])]);
        let mean = shared(
            m,
            op("mul", [op("ifelse", [zero, first, total]), x.clone()]),
        );
        let infinite = shared(m, op("ge", [mean.clone(), Expr::Constant("inf")]));
        let rate = materialize(m, op("ifelse", [infinite.clone(), num(1.0), mean.clone()]));
        let ordinary = r.anchor(m, f, &[(name, rate)], c);
        // The infinite-rate limit is -inf. Preserve the undefined product
        // of a zero exposure with an infinite common rate.
        let limit = if lo == 0.0 {
            let z = op(
                "ifelse",
                [op("iszero", [min]), op("mul", [num(0.0), x]), num(0.0)],
            );
            op("sub", [z, mean])
        } else {
            op("neg", [mean])
        };
        op("ifelse", [infinite, limit, ordinary])
    };
    Some(op("add", [anchor, offset]))
}

fn observations(r: &Reducer, m: &Module, f: &Factor) -> Option<u32> {
    if m.resolve(f.constructor) != "Poisson"
        || (!r.preparing && !r.fixed(m, f.observed))
        || !r.data_only(m, f.observed)
    {
        return None;
    }
    let Type::Array { shape, elem } = m.type_of(f.observed)? else {
        return None;
    };
    let [Dim::Static(count)] = shape.as_ref() else {
        return None;
    };
    if !r.enough_rows(*count)
        || *count > 1 << 24
        || !matches!(elem.as_ref(), Type::Scalar(ScalarType::Integer))
    {
        return None;
    }
    Some(*count)
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    let count = observations(r, m, f)?;
    let n = r.observation_count(m, f.observed, count);
    let parameter = f
        .parameters
        .iter()
        .find(|(name, _)| m.resolve(*name) == "rate")?;
    let rate = r.scalar(m, parameter.1)?;
    let parameters = [(parameter.0, rate)];
    let observed = f.observed;
    let x = Expr::Node(observed);
    let flags = map("ge", [x.clone(), Expr::Integer(0)]);
    let valid = r.summary(
        m,
        observed,
        "poisson_count_valid",
        op("lall", [flags.clone()]),
    );
    let safe = Expr::Node(materialize(m, map("ifelse", [flags, x, Expr::Integer(0)])));
    let real = map("real", [safe.clone()]);
    let reference = r.summary(
        m,
        observed,
        "poisson_reference_rate",
        op("max", [op("mean", [real.clone()]), num(1.0)]),
    );
    let distance = map("abs", [map("sub", [real.clone(), reference.clone()])]);
    let nearest = map("le", [distance.clone(), op("minimum", [distance])]);
    let index = op(
        "integer",
        [op(
            "round",
            [op(
                "minimum",
                [map(
                    "real",
                    [map(
                        "ifelse",
                        [
                            nearest.clone(),
                            op("indicesof", [nearest]),
                            Expr::Integer(count as i64),
                        ],
                    )],
                )],
            )],
        )],
    );
    let center = r.summary(
        m,
        observed,
        "poisson_count_center",
        op("get", [safe.clone(), index]),
    );
    let reference_id = materialize(m, reference.clone());
    let reference_parameters = [(parameter.0, reference_id)];
    let held = materialize(m, Expr::Held(0));
    let body = r.anchor(m, f, &[(parameter.0, held)], Expr::Local);
    let scores = super::multivariate::held_cells(body, safe, [reference]);
    let anchor = r.anchor(m, f, &reference_parameters, center.clone());
    let correction = r.summary(
        m,
        observed,
        "poisson_reference_residual",
        op("sum", [map("sub", [scores, anchor])]),
    );
    let residual = r.summary(
        m,
        observed,
        "poisson_count_residual",
        op("sum", [map("sub", [real, op("real", [center.clone()])])]),
    );
    let anchor = r.anchor(m, f, &parameters, center);
    let anchor = Expr::Node(materialize(m, anchor));
    let finite = op("isfinite", [anchor.clone()]);
    let active = op(
        "land",
        [
            finite.clone(),
            op("lnot", [op("iszero", [residual.clone()])]),
        ],
    );
    let safe_rate = op(
        "ifelse",
        [active, Expr::Node(rate), Expr::Node(reference_id)],
    );
    let slope = relative_log(safe_rate, Expr::Node(reference_id));
    let base = op("mul", [n, anchor]);
    let corrected = op(
        "add",
        [
            base.clone(),
            op("add", [correction, op("mul", [residual, slope])]),
        ],
    );
    let score = op("ifelse", [finite, corrected, base]);
    r.count += 1;
    Some(materialize(
        m,
        op("ifelse", [valid, score, op("neg", [Expr::Constant("inf")])]),
    ))
}
