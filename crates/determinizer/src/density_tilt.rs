//! Closed normalizers on ordered and zero-sum sets. Other bases retain the
//! ordinary normalize/logweighted path.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::graph;

#[derive(Clone, Copy)]
pub(crate) enum NormalSet {
    Ordered,
    ZeroSum,
}

#[derive(Clone, Copy)]
enum Check {
    Shift(NodeId),
    Scale(NodeId),
}

pub(crate) struct NormalOnSet {
    pub kind: NormalSet,
    pub n: usize,
    pub mu: NodeId,
    pub sigma: NodeId,
    support: NodeId,
}

pub(crate) enum SetLaw {
    IidNormal(NormalOnSet),
    OrderedIid {
        source: NodeId,
        kernel: NodeId,
        n: usize,
        support: NodeId,
    },
    ZeroSumNormals(NormalOnSet),
}

/// Unit mass is required of the whole law. A mixture's summands and a
/// restriction before normalization need only be absolutely continuous.
fn atomless(
    m: &mut Module,
    node: NodeId,
    check_mass: bool,
    guards: Option<&mut Vec<Check>>,
) -> bool {
    let node = resolve_ref_chain(m, node).0;
    matches!(known_type(m, node), Some(Type::Measure { domain, mass: Mass::Normalized })
        if matches!(*domain, Type::Scalar(ScalarType::Real)))
        && continuous(m, node, check_mass, guards)
}

/// A sum of nonnegative terms is strictly positive if at least one is.
/// Track the strict endpoint separately because a closed bound at zero
/// cannot justify sorting draws.
fn positive(m: &Module, x: NodeId, strict: bool) -> bool {
    if let Some(value) = static_real(m, x) {
        return value.is_finite() && if strict { value > 0. } else { value >= 0. };
    }
    let node = resolve_ref_chain(m, x).0;
    if let Some(set) = m.valueset_of(x).or_else(|| m.valueset_of(node)) {
        match set {
            ValueSet::PosReals | ValueSet::PosIntegers => return true,
            ValueSet::NonNegReals | ValueSet::NonNegIntegers | ValueSet::UnitInterval
                if !strict =>
            {
                return true;
            }
            ValueSet::Interval(lo, _) if !promoted_input(m, x) => {
                return if strict { *lo > 0. } else { *lo >= 0. };
            }
            _ => {}
        }
    }
    if promoted_input(m, x) {
        return false;
    }
    let Node::Call(call) = m.node(node) else {
        return false;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Add), [a, b]) => {
            positive(m, *a, false)
                && positive(m, *b, false)
                && (!strict || positive(m, *a, true) || positive(m, *b, true))
        }
        (Some(BuiltinId::Softplus | BuiltinId::Exp | BuiltinId::Cosh), [a]) => {
            static_real(m, *a).is_none_or(f64::is_finite)
        }
        (Some(BuiltinId::Abs | BuiltinId::Abs2), [a]) => !strict || nonzero(m, *a),
        (Some(BuiltinId::Max), [a, b]) => positive(m, *a, strict) || positive(m, *b, strict),
        (Some(BuiltinId::Min), [a, b]) => positive(m, *a, strict) && positive(m, *b, strict),
        _ => false,
    }
}

/// An affine scale can collapse a continuous law to a point.
fn nonzero(m: &Module, scale: NodeId) -> bool {
    if let Some(x) = static_real(m, scale) {
        return x.is_finite() && x != 0.0;
    }
    let resolved = resolve_ref_chain(m, scale).0;
    if positive(m, scale, true) {
        return true;
    }
    if promoted_input(m, scale) {
        return false;
    }
    if matches!(m.valueset_of(resolved),Some(ValueSet::Interval(_, hi)) if *hi < 0.) {
        return true;
    }
    let Node::Call(call) = m.node(resolved) else {
        return false;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Neg | BuiltinId::Abs), [arg]) => nonzero(m, *arg),
        (Some(BuiltinId::Sqrt), [arg]) => {
            static_real(m, *arg).map_or_else(|| nonzero(m, *arg), |x| x.is_finite() && x > 0.0)
        }
        (Some(BuiltinId::Mul | BuiltinId::Divide), [a, b]) => nonzero(m, *a) && nonzero(m, *b),
        _ => false,
    }
}

/// A normalized type alone does not establish that its divisor exists.
/// Some(false) is a zero mass, admissible as a summand. None leaves the
/// normalization unproved, so a mass query must not erase the constructor.
fn finite_mass_positive(m: &mut Module, node: NodeId) -> Option<bool> {
    let node = resolve_ref_chain(m, node).0;
    if matches!(
        known_type(m, node),
        Some(Type::Measure {
            mass: Mass::Normalized,
            ..
        })
    ) {
        return Some(true);
    }
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    match (call.head.builtin()?, call.args.as_ref()) {
        (BuiltinId::Superpose, parts) => {
            let parts = parts.to_vec();
            let mut positive = false;
            for part in parts {
                positive |= finite_mass_positive(m, part)?;
            }
            Some(positive)
        }
        (op @ (BuiltinId::Weighted | BuiltinId::Logweighted), &[weight, base]) => {
            let w = static_real(m, weight)?;
            let positive = if op == BuiltinId::Logweighted {
                if w == f64::INFINITY {
                    return None;
                }
                w.is_finite()
            } else {
                if w < 0.0 || !w.is_finite() {
                    return None;
                }
                w > 0.0
            };
            Some(finite_mass_positive(m, base)? && positive)
        }
        (BuiltinId::Truncate, &[base, cut]) => {
            let base = resolve_ref_chain(m, base).0;
            // Use the support of the interval integral. An arbitrary inferred
            // value set can be wider than the region of positive density.
            let bounds = if let Some([_, lo, hi]) = integral::stable_interval(m, node) {
                let lo = static_real(m, lo)?;
                let hi = static_real(m, hi)?;
                match measure_domain_and_support(m, base).1 {
                    ValueSet::Reals => (lo, hi),
                    ValueSet::NonNegReals | ValueSet::PosReals => (lo.max(0.0), hi),
                    _ => return None,
                }
            } else {
                let uniform = graph::expect_call(m, base, BuiltinId::Dist(DistId::Uniform))?;
                let set = named_or_positional(m, uniform, "support")?;
                let support = Region::written_box(m, set)?;
                let cut = Region::written_box(m, cut)?;
                let ([(a, b)], [(lo, hi)]) = (support.as_slice(), cut.as_slice()) else {
                    return None;
                };
                (lo.max(*a), hi.min(*b))
            };
            Some(bounds.0 < bounds.1)
        }
        _ => None,
    }
}

fn continuous(
    m: &mut Module,
    node: NodeId,
    check_mass: bool,
    mut guards: Option<&mut Vec<Check>>,
) -> bool {
    let node = resolve_ref_chain(m, node).0;
    if let Some(body) = crate::kernel::resolve_closed_reification(m, node)
        .or_else(|| crate::kernel::reduce_kernel_application(m, node))
    {
        return continuous(m, body, check_mass, guards);
    }
    let Node::Call(call) = m.node(node) else {
        return false;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Superpose), parts) => {
            let parts = parts.to_vec();
            return !parts.is_empty()
                && parts
                    .into_iter()
                    .all(|part| continuous(m, part, check_mass, guards.as_deref_mut()));
        }
        (Some(BuiltinId::Pushfwd), &[map, base]) => {
            if !continuous(m, base, check_mass, guards) {
                return false;
            }
            let map = resolve_ref_chain(m, map).0;
            if let Some(bij) = graph::expect_call(m, map, BuiltinId::Bijection) {
                return bij.args.len() == 3;
            }
            let (domain, support) = measure_domain_and_support(m, resolve_ref_chain(m, base).0);
            return matches!(
                crate::invert::derive_bijection(
                    m,
                    map,
                    &domain,
                    &support,
                    crate::invert::Carrier::Full
                ),
                Ok(Some(_))
            );
        }
        (Some(BuiltinId::Locscale), &[base, shift, scale]) => {
            // Translation preserves atomlessness. An untyped shift in a
            // function gets its type at application, like a constructor mean.
            if !matches!(
                known_type(m, shift),
                None | Some(
                    Type::Any | Type::Var(_) | Type::Scalar(ScalarType::Integer | ScalarType::Real)
                )
            ) {
                return false;
            }
            if let Some(x) = folded_real(m, shift) {
                if !x.is_finite() {
                    return false;
                }
            } else if let Some(checks) = &mut guards {
                checks.push(Check::Shift(shift));
            }
            // Only a score can defer the invertibility check to the point
            // of evaluation. Never sort draws or fold a mass on that basis.
            match folded_real(m, scale) {
                Some(x) if x == 0.0 || !x.is_finite() => return false,
                None => {
                    if let Some(checks) = &mut guards {
                        // Positive sets still admit infinity (§03).
                        checks.push(Check::Scale(scale));
                    } else if !nonzero(m, scale) {
                        return false;
                    }
                }
                _ => {}
            }
            return continuous(m, base, check_mass, guards);
        }
        (Some(BuiltinId::Normalize), [inner]) => {
            let inner = resolve_ref_chain(m, *inner).0;
            match finite_mass_positive(m, inner) {
                Some(false) => return false,
                None if check_mass => return false,
                _ => {}
            }
            return continuous(m, inner, check_mass, guards);
        }
        (Some(BuiltinId::Weighted), [weight, ..])
            if static_real(m, *weight).is_some_and(|w| w < 0.0 || !w.is_finite()) =>
        {
            return false;
        }
        _ => {}
    }
    if let Some(base) = reference_base(call) {
        return continuous(m, base, check_mass, guards);
    }
    // Substituting a kernel argument may have rebuilt the constructor.
    if m.type_of(node).is_none()
        && let Some(ty) = known_type(m, node)
    {
        m.set_type(node, ty);
    }
    if !is_atomless_scalar_leaf(m, node) {
        return false;
    }
    // A mass query can remove the constructor entirely. Do not silently
    // discard a known parameter-domain error along with it.
    let Some((id, args)) = split_kernel_constructor(m, node) else {
        return false;
    };
    if id == CatalogueId::Base(BuiltinId::Dist(DistId::Uniform)) {
        let Some(support) = find_kwarg(m, &args, "support") else {
            return false;
        };
        let support = resolve_ref_chain(m, support).0;
        if m.const_ref(support) == Some(ConstRef::Builtin(BuiltinId::Unitinterval)) {
            return true;
        }
        let Some(interval) = graph::expect_call(m, support, BuiltinId::Interval) else {
            return false;
        };
        let [lo, hi] = *interval.args else {
            return false;
        };
        if m.structural_eq(lo, hi) {
            return false;
        }
        // Computed bounds are subject to Uniform's ordinary domain contract.
        return match (folded_real(m, lo), folded_real(m, hi)) {
            (Some(lo), Some(hi)) => lo.is_finite() && hi.is_finite() && lo < hi,
            (lo, hi) => lo.or(hi).is_none_or(f64::is_finite),
        };
    }
    let Some(names) = flatppl_infer::distribution_param_names_of(id) else {
        return false;
    };
    let sets = flatppl_infer::distribution_param_sets_of(id).unwrap_or_default();
    names.len() == args.len()
        && names.iter().enumerate().all(|(i, name)| {
            find_kwarg(m, &args, name).is_some_and(|arg| {
                folded_real(m, arg).is_none_or(|x| {
                    x.is_finite() && sets.get(i).and_then(|set| set.contains(x)) != Some(false)
                })
            })
        })
}

fn log_factorial(m: &mut Module, n: usize) -> NodeId {
    let arg = m.alloc(Node::Lit(Scalar::Real(n as f64 + 1.0)));
    graph::call(m, BuiltinId::Loggamma, &[arg])
}

/// The n! permutations partition the iid law up to its null tie set.
pub(super) fn ordered_log_factorial(m: &mut Module, node: NodeId) -> Option<NodeId> {
    let node = resolve_ref_chain(m, node).0;
    let [base, set] = *graph::expect_call(m, node, BuiltinId::Truncate)?.args else {
        return None;
    };
    let set = resolve_ref_chain(m, set).0;
    let size = named_or_positional(m, graph::expect_call(m, set, BuiltinId::Ordered)?, "n")?;
    let base = resolve_ref_chain(m, base).0;
    let kernel = *graph::expect_call(m, base, BuiltinId::Iid)?.args.first()?;
    let n = iid_static_size(m, base)?;
    (n > 0
        && flatppl_infer::fixed_int_value(m, size) == Some(n as i64)
        && atomless(m, kernel, true, None))
    .then(|| log_factorial(m, n))
}

pub(crate) fn on_set(m: &mut Module, node: NodeId) -> Result<Option<SetLaw>, RefuseError> {
    recognize_set(m, node, None)
}

fn recognize_set(
    m: &mut Module,
    node: NodeId,
    guards: Option<&mut Vec<Check>>,
) -> Result<Option<SetLaw>, RefuseError> {
    let Some(call) = graph::expect_call(m, node, BuiltinId::Tilt) else {
        return Ok(None);
    };
    let [source, base] = *call.args else {
        return Ok(None);
    };
    let (base, _) = resolve_ref_chain(m, base);
    let Some(lebesgue) = graph::expect_call(m, base, BuiltinId::Lebesgue) else {
        return Ok(None);
    };
    let Some(support) = named_or_positional(m, lebesgue, "support") else {
        return Ok(None);
    };
    let (set, _) = resolve_ref_chain(m, support);
    let kind = match builtin_op(m, set) {
        Some(BuiltinId::Ordered) => NormalSet::Ordered,
        Some(BuiltinId::Zerosum) => NormalSet::ZeroSum,
        _ => return Ok(None),
    };
    let n = iid_static_size(m, base).filter(|&n| n > 0).ok_or_else(|| {
        refuse(
            node,
            m,
            "tilt on ordered/zerosum requires a positive static size",
        )
    })?;
    let (mut source, _) = resolve_ref_chain(m, source);
    if let Some(law) = graph::expect_call(m, source, BuiltinId::Lawof) {
        let Some(&value) = law.args.first() else {
            return Ok(None);
        };
        source = resolve_ref_chain(m, value).0;
        if let Some(measure) = draw_argument(m, source) {
            source = resolve_ref_chain(m, measure).0;
        }
        if measure_reaches_draw(m, source, &[]) {
            return Ok(None);
        }
    }
    if iid_static_size(m, source) != Some(n) {
        return Err(refuse(
            node,
            m,
            "tilt source must have the same static vector size as its base",
        ));
    }
    let inner = graph::expect_call(m, source, BuiltinId::Iid)
        .and_then(|c| c.args.first())
        .copied();
    if let Some(inner) = inner
        && (matches!(kind, NormalSet::ZeroSum) || atomless(m, inner, false, guards))
    {
        if let Some((_, parameters)) = normal_ctor(m, inner)
            && let (Some(mu), Some(sigma)) = (
                find_kwarg(m, &parameters, "mu"),
                find_kwarg(m, &parameters, "sigma"),
            )
        {
            return Ok(Some(SetLaw::IidNormal(NormalOnSet {
                kind,
                n,
                mu,
                sigma,
                support,
            })));
        }
        let (inner, _) = resolve_ref_chain(m, inner);
        if matches!(kind, NormalSet::Ordered) {
            return Ok(Some(SetLaw::OrderedIid {
                source,
                kernel: inner,
                n,
                support,
            }));
        }
    }
    if matches!(kind, NormalSet::ZeroSum)
        && let Some((mu, sigma)) = broadcast_normal(m, source)
    {
        return Ok(Some(SetLaw::ZeroSumNormals(NormalOnSet {
            kind,
            n,
            mu,
            sigma,
            support,
        })));
    }
    let law = inner
        .map(|inner| resolve_ref_chain(m, inner).0)
        .unwrap_or(source);
    let op = builtin_op(m, law);
    let law = op.map_or("source measure", BuiltinId::name);
    let reason = match kind {
        NormalSet::Ordered if op == Some(BuiltinId::Locscale) => {
            "tilt on ordered requires iid of a continuous scalar law; locscale needs a finite shift and a finite nonzero scale on an atomless base".into()
        }
        NormalSet::Ordered => {
            format!(
                "tilt on ordered requires iid of a continuous scalar law; cannot prove this for {law}"
            )
        }
        NormalSet::ZeroSum => format!(
            "tilt on zerosum has no implemented closed-form sum law for {law}; independent Normals are supported"
        ),
    };
    Err(refuse(node, m, &reason))
}

fn broadcast_normal(m: &mut Module, source: NodeId) -> Option<(NodeId, NodeId)> {
    let call = graph::expect_call(m, source, BuiltinId::Broadcast)?.clone();
    let (&head, parameters) = call.args.split_first()?;
    let head = resolve_ref_chain(m, head).0;
    if !is_normal_const(m, head) {
        return None;
    }
    let names = [m.intern("mu"), m.intern("sigma")];
    let parameters = crate::kernel::bind_call_args(m, &names, parameters, &call.named, false)?;
    Some((parameters[0], parameters[1]))
}

pub(super) fn lower_density(
    m: &mut Module,
    node: NodeId,
    point: NodeId,
) -> Result<NodeId, RefuseError> {
    if let Some(law) = exponential_tilt::recognize(m, node) {
        return exponential_tilt::density(m, law, point);
    }
    let mut checks = Vec::new();
    if let Some(law) = recognize_set(m, node, Some(&mut checks))? {
        return match law {
            SetLaw::IidNormal(normal) => Ok(normal_density(m, normal, point)),
            SetLaw::ZeroSumNormals(normal) => Ok(zerosum_density(m, normal, point)),
            SetLaw::OrderedIid {
                source, n, support, ..
            } => {
                let density = lower_measure_density(m, source, point)?;
                let constant = log_factorial(m, n);
                let density = graph::call(m, BuiltinId::Add, &[density, constant]);
                let support = graph::call(m, BuiltinId::In, &[point, support]);
                let mut score = gate_density(m, support, density);
                for check in checks {
                    let valid = match check {
                        Check::Shift(mu) => graph::call(m, BuiltinId::Isfinite, &[mu]),
                        Check::Scale(scale) => {
                            let finite = graph::call(m, BuiltinId::Isfinite, &[scale]);
                            let zero = graph::call(m, BuiltinId::Iszero, &[scale]);
                            let nonzero = graph::call(m, BuiltinId::Lnot, &[zero]);
                            graph::call(m, BuiltinId::Land, &[finite, nonzero])
                        }
                    };
                    score = exponential_tilt::guard(m, score, valid);
                }
                Ok(score)
            }
        };
    }
    let call = graph::expect_call(m, node, BuiltinId::Tilt)
        .ok_or_else(|| refuse(node, m, "expected tilt"))?;
    let [source, base] = *call.args else {
        return Err(refuse(node, m, "tilt expects two positional measures"));
    };
    let (base_node, _) = resolve_ref_chain(m, base);
    let Some(Type::Measure { domain, .. }) = m.type_of(base_node).cloned() else {
        return Err(refuse(
            node,
            m,
            "tilt requires closed measures at the query point",
        ));
    };
    let (label, reference, value) = broadcast::placeholder(m, *domain.clone());
    let density = graph::call(m, BuiltinId::Logdensityof, &[source, value]);
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let weight = m.alloc(Node::Call(Call {
        head,
        args: vec![density].into(),
        named: vec![].into(),
        inputs: Some(Inputs::Spec(vec![(label, reference)].into())),
    }));
    let weighted = graph::call(m, BuiltinId::Logweighted, &[weight, base]);
    m.set_type(
        weighted,
        Type::Measure {
            domain,
            mass: Mass::Unknown,
        },
    );
    let normalized = graph::call(m, BuiltinId::Normalize, &[weighted]);
    lower_normalize(m, normalized, point, &[])
}

fn normal_density(m: &mut Module, normal: NormalOnSet, point: NodeId) -> NodeId {
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let log_tau = m.alloc(Node::Lit(Scalar::Real(std::f64::consts::TAU.ln() / 2.0)));
    let log_sigma = graph::call(m, BuiltinId::Log, &[normal.sigma]);
    let scale_constant = graph::call(m, BuiltinId::Add, &[log_sigma, log_tau]);
    let centered = match normal.kind {
        NormalSet::Ordered => elementwise(m, BuiltinId::Sub, &[point, normal.mu]),
        NormalSet::ZeroSum => point,
    };
    let standard = elementwise(m, BuiltinId::Divide, &[centered, normal.sigma]);
    let square = elementwise(m, BuiltinId::Mul, &[standard, standard]);
    let sum = graph::call(m, BuiltinId::Sum, &[square]);
    let penalty = graph::call(m, BuiltinId::Mul, &[half, sum]);
    let (dimension, constant) = match normal.kind {
        NormalSet::Ordered => (normal.n, log_factorial(m, normal.n)),
        NormalSet::ZeroSum => {
            let constant = m.alloc(Node::Lit(Scalar::Real((normal.n as f64).ln() / 2.0)));
            (normal.n - 1, constant)
        }
    };
    let dimension = m.alloc(Node::Lit(Scalar::Real(dimension as f64)));
    let scaled = graph::call(m, BuiltinId::Mul, &[dimension, scale_constant]);
    let density = graph::call(m, BuiltinId::Sub, &[constant, scaled]);
    let density = graph::call(m, BuiltinId::Sub, &[density, penalty]);
    let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
    gate_density(m, support, density)
}

/// Complete the square about the conditional mean. This avoids cancellation
/// between the source log density and the log density of its sum at zero.
fn zerosum_density(m: &mut Module, normal: NormalOnSet, point: NodeId) -> NodeId {
    if normal.n == 1 {
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
        return gate_density(m, support, zero);
    }
    let (mu, sigma, variance, total) = normal_parameters(m, &normal);
    let center = project_sum(m, mu, variance, total);
    let delta = elementwise(m, BuiltinId::Sub, &[point, center]);
    let standard = elementwise(m, BuiltinId::Divide, &[delta, sigma]);
    let square = elementwise(m, BuiltinId::Mul, &[standard, standard]);
    let sum = graph::call(m, BuiltinId::Sum, &[square]);
    let log_sigma = elementwise(m, BuiltinId::Log, &[sigma]);
    let log_sigma = graph::call(m, BuiltinId::Sum, &[log_sigma]);
    let log_total = graph::call(m, BuiltinId::Log, &[total]);
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let half_log_total = graph::call(m, BuiltinId::Mul, &[half, log_total]);
    let scale = graph::call(m, BuiltinId::Maximum, &[sigma]);
    let log_scale = graph::call(m, BuiltinId::Log, &[scale]);
    let normalizer = graph::call(m, BuiltinId::Add, &[log_scale, half_log_total]);
    let constant = m.alloc(Node::Lit(Scalar::Real(
        (normal.n as f64 - 1.0) * std::f64::consts::TAU.ln() / 2.0,
    )));
    let density = graph::call(m, BuiltinId::Sub, &[normalizer, log_sigma]);
    let density = graph::call(m, BuiltinId::Sub, &[density, constant]);
    let penalty = graph::call(m, BuiltinId::Mul, &[half, sum]);
    let density = graph::call(m, BuiltinId::Sub, &[density, penalty]);
    let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
    gate_density(m, support, density)
}

pub(crate) fn normal_parameters(
    m: &mut Module,
    normal: &NormalOnSet,
) -> (NodeId, NodeId, NodeId, NodeId) {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let n = m.alloc(Node::Lit(Scalar::Int(normal.n as i64)));
    let zeros = graph::call(m, BuiltinId::Fill, &[zero, n]);
    let mu = elementwise(m, BuiltinId::Add, &[normal.mu, zeros]);
    let sigma = elementwise(m, BuiltinId::Add, &[normal.sigma, zeros]);
    // Only variance ratios enter the projection. Scale before squaring so
    // finite standard deviations need not have representable variances.
    let scale = graph::call(m, BuiltinId::Maximum, &[sigma]);
    let relative = elementwise(m, BuiltinId::Divide, &[sigma, scale]);
    let variance = elementwise(m, BuiltinId::Mul, &[relative, relative]);
    let total = graph::call(m, BuiltinId::Sum, &[variance]);
    (mu, sigma, variance, total)
}

pub(crate) fn project_sum(
    m: &mut Module,
    value: NodeId,
    variance: NodeId,
    total: NodeId,
) -> NodeId {
    let sum = graph::call(m, BuiltinId::Sum, &[value]);
    let ratio = graph::call(m, BuiltinId::Divide, &[sum, total]);
    let correction = elementwise(m, BuiltinId::Mul, &[variance, ratio]);
    elementwise(m, BuiltinId::Sub, &[value, correction])
}

pub(crate) fn elementwise(m: &mut Module, op: BuiltinId, args: &[NodeId]) -> NodeId {
    let head = m.intern(op.name());
    let head = m.alloc(Node::Const(head));
    let args: Vec<_> = std::iter::once(head).chain(args.iter().copied()).collect();
    graph::call(m, BuiltinId::Broadcast, &args)
}

/// Apply both kernels by name before normalizing. A closed operand ignores the
/// input; each reification retains its own boundary and captured ancestry.
pub(super) fn lower_application(
    m: &mut Module,
    node: NodeId,
    point: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let Node::Call(application) = m.node(node).clone() else {
        return None;
    };
    let CallHead::User(callee) = application.head else {
        return None;
    };
    let (callee, _) = resolve_ref_chain(m, callee);
    let tilt = graph::expect_call(m, callee, BuiltinId::Tilt)?.clone();
    Some((|| {
        let [source, base] = *tilt.args else {
            return Err(refuse(callee, m, "tilt expects two operands"));
        };
        let Some(Type::Kernel { inputs, .. }) = m.type_of(callee).cloned() else {
            return Err(refuse(callee, m, "tilt has no resolved kernel interface"));
        };
        let keyword_only = [source, base]
            .into_iter()
            .find_map(|operand| {
                crate::kernel::resolve_reified(m, operand).map(|kernel| kernel.auto)
            })
            .unwrap_or(false);
        let values = crate::kernel::bind_call_args(
            m,
            &inputs,
            &application.args,
            &application.named,
            keyword_only,
        )
        .ok_or_else(|| refuse(node, m, if keyword_only {
            "tilt application must bind each input once by name; its automatic interface is keyword-only"
        } else {
            "tilt application must bind each input once"
        }))?;
        let supplied: Vec<_> = inputs.iter().copied().zip(values).collect();
        let source = apply_operand(m, source, &supplied, point)?;
        let base = apply_operand(m, base, &supplied, point)?;
        let closed = graph::call(m, BuiltinId::Tilt, &[source, base]);
        lower_density(m, closed, point)
    })())
}

fn apply_operand(
    m: &mut Module,
    operand: NodeId,
    supplied: &[(Symbol, NodeId)],
    point: NodeId,
) -> Result<NodeId, RefuseError> {
    let (resolved, _) = resolve_ref_chain(m, operand);
    if matches!(m.type_of(resolved), Some(Type::Measure { .. })) {
        return Ok(operand);
    }
    let kernel = crate::kernel::resolve_reified(m, operand).ok_or_else(|| {
        refuse(
            operand,
            m,
            "tilt kernel operand is not a supported reification",
        )
    })?;
    let bound = kernel
        .inputs
        .iter()
        .map(|(name, target)| {
            supplied
                .iter()
                .find(|(input, _)| input == name)
                .map(|(_, value)| (*target, *value))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            refuse(
                operand,
                m,
                "tilt kernels must share their named input interface",
            )
        })?;
    refuse_boundary_named_query_point(m, point, &bound)?;
    let absorbed = crate::kernel::resolve_kernel(m, operand).is_some();
    let body = if absorbed {
        let body = crate::kernel::declared_body(m, kernel.body);
        draw_argument(m, body).unwrap_or(body)
    } else {
        kernel.body
    };
    let result = crate::kernel::substitute_admitted(
        m,
        body,
        &bound,
        crate::kernel::Substitute::All,
        absorbed,
    );
    let names: Vec<_> = bound
        .iter()
        .map(|(reference, value)| (reference.name, *value))
        .collect();
    carry_types(m, body, result, &names);
    if absorbed
        && (!matches!(m.type_of(result), Some(Type::Measure { .. }))
            || measure_reaches_draw(m, result, &[]))
    {
        let law = graph::call(m, BuiltinId::Lawof, &[result]);
        if let Some(ty) = m.type_of(result).cloned() {
            m.set_type(law, ty);
        }
        Ok(law)
    } else {
        Ok(result)
    }
}
