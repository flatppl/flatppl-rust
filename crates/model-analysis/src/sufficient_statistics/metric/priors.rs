//! Prior factors whose support changes the coordinate map.
use super::{Expr, Factor, call, factor, map, materialize, num, op, parameter};
use flatppl_core::{BuiltinId, ConstRef, Module, Node, NodeId, Phase, Scalar, graph};

/// Recognize the support guard emitted for truncate. A conditional truncation
/// can have a parameter-dependent mass, which must not disappear from the score.
pub(super) fn extract(m: &Module, term: NodeId) -> Option<(Factor, Option<NodeId>)> {
    if let Some(f) = factor(m, term) {
        return Some((f, None));
    }
    let [test, yes, no] = *call(m, term, "ifelse")?.args else {
        return None;
    };
    // normalize(truncate(...)) also checks and subtracts log mass.
    let [test, yes, no] = if let Some(check) = call(m, test, "isfinite") {
        let [base, mass] = *call(m, yes, "sub")?.args else {
            return None;
        };
        if m.phase_of(mass) != Some(Phase::Fixed)
            || !m.structural_eq(check.args[0], mass)
            || !matches!(m.node(no), Node::Lit(Scalar::Real(v)) if v.is_nan())
        {
            return None;
        }
        *call(m, base, "ifelse")?.args.first_chunk::<3>()?
    } else {
        [test, yes, no]
    };
    let [point, support] = *call(m, test, "in")?.args else {
        return None;
    };
    let mut f = factor(m, yes)?;
    let [guard, value, _] = *call(m, f.observed, "ifelse")?.args else {
        return None;
    };
    if m.const_ref(call(m, no, "neg")?.args[0]) != Some(ConstRef::Builtin(BuiltinId::Inf))
        || !m.structural_eq(test, guard)
        || !m.structural_eq(value, point)
        || m.phase_of(support) != Some(Phase::Fixed)
        || f.parameters
            .iter()
            .any(|&(_, p)| m.phase_of(p) != Some(Phase::Fixed))
    {
        return None;
    }
    f.observed = point;
    Some((f, Some(graph::resolve_ref(m, support).0)))
}

/// Interpolate between the endpoint probabilities of a fixed truncation.
pub(super) fn truncated(m: &Module, f: &Factor, support: NodeId, inverse: bool) -> Option<Expr> {
    let law = m.resolve(f.constructor);
    let (lo, hi) = match m.node(support) {
        Node::Const(k) if matches!(m.resolve(*k), "posreals" | "nonnegreals") => {
            (num(0.), num(f64::INFINITY))
        }
        Node::Const(k) if m.resolve(*k) == "unitinterval" => (num(0.), num(1.)),
        _ => {
            let [lo, hi] = *call(m, support, "interval")?.args else {
                return None;
            };
            (Expr::Node(lo), Expr::Node(hi))
        }
    };
    let x = Expr::Node(f.observed);
    if law == "Exponential" {
        let rate = Expr::Node(parameter(m, f, "rate")?);
        let lo = op("max", [lo, num(0.)]);
        let cdf = |x| {
            op(
                "neg",
                [op(
                    "expm1",
                    [op("mul", [rate.clone(), op("sub", [lo.clone(), x])])],
                )],
            )
        };
        let mass = cdf(hi);
        return Some(if inverse {
            op("probit", [op("divide", [cdf(x), mass])])
        } else {
            let log_survival = op(
                "log1p",
                [op("neg", [op("mul", [op("invprobit", [x]), mass])])],
            );
            op("sub", [lo, op("divide", [log_survival, rate])])
        });
    }
    let log = match law {
        "Normal" => false,
        "LogNormal" => true,
        _ => return None,
    };
    let mu = Expr::Node(parameter(m, f, "mu")?);
    let sigma = Expr::Node(parameter(m, f, "sigma")?);
    let standard = |v| {
        let v = if log {
            op("log", [op("max", [v, num(0.)])])
        } else {
            v
        };
        op("divide", [op("sub", [v, mu.clone()]), sigma.clone()])
    };
    let lo = standard(lo);
    let hi = standard(hi);
    // Reflect right-tail intervals before taking differences of probabilities.
    let reflect = op("ge", [lo.clone(), num(0.)]);
    let sign = op("ifelse", [reflect.clone(), num(-1.), num(1.)]);
    let a = op(
        "invprobit",
        [op(
            "ifelse",
            [reflect.clone(), op("neg", [hi.clone()]), lo.clone()],
        )],
    );
    let b = op("invprobit", [op("ifelse", [reflect, op("neg", [lo]), hi])]);
    let width = op("sub", [b, a.clone()]);
    if inverse {
        let p = op("invprobit", [op("mul", [sign.clone(), standard(x)])]);
        let u = op("divide", [op("sub", [p, a]), width]);
        return Some(op("mul", [sign, op("probit", [u])]));
    }
    let u = op("invprobit", [op("mul", [sign.clone(), x])]);
    let p = op("add", [a, op("mul", [u, width])]);
    let z = op("mul", [sign, op("probit", [p])]);
    let y = op("add", [mu, op("mul", [sigma, z])]);
    Some(if log { op("exp", [y]) } else { y })
}

/// The fractions of remaining mass in a Dirichlet vector are independent
/// Beta(alpha[i], sum(alpha[i+1:end])) variables. The last mass is determined.
pub(super) fn simplex(m: &mut Module, f: &Factor, size: i64, inverse: bool) -> Option<Expr> {
    let alpha = Expr::Node(parameter(m, f, "alpha")?);
    let tail = op("reverse", [op("cumsum", [op("reverse", [alpha.clone()])])]);
    let tail = Expr::Node(materialize(m, tail));
    let coord = Expr::Node(f.observed);
    let get = |v, i| op("get", [v, Expr::Integer(i)]);
    let law = m.intern("Beta");
    let kernel = Expr::Node(m.alloc(Node::Const(law)));
    let mut splits = Vec::new();
    let mut remaining = num(1.);
    for i in 1..=size {
        let a = materialize(m, get(alpha.clone(), i));
        let b = materialize(m, get(tail.clone(), i + 1));
        let params = [(m.intern("alpha"), a), (m.intern("beta"), b)];
        let params = Expr::Node(graph::build_record(m, &params));
        let x = get(coord.clone(), i);
        let v = if inverse {
            let frac = op("divide", [x.clone(), remaining.clone()]);
            remaining = op("sub", [remaining, x]);
            op("builtin_tonormal", [kernel.clone(), params, frac])
        } else {
            op("builtin_fromnormal", [kernel.clone(), params, x])
        };
        splits.push(v);
    }
    let v = op("vector", splits);
    if inverse {
        return Some(v);
    }
    let v = Expr::Node(materialize(m, v));
    let one = op("vector", [num(1.)]);
    let rest = op(
        "cumprod",
        [op("cat", [one.clone(), map("sub", [num(1.), v.clone()])])],
    );
    Some(map("mul", [op("cat", [v, one]), rest]))
}
