use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{Emitter, Error, Step, callbacks, real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

pub(super) fn contribution(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
) -> Result<NodeId, Error> {
    let [shape, argument] = step.args.as_slice() else {
        unreachable!("gamma shape rules have two operands");
    };
    let a = emitter.primal(*shape);
    let x = emitter.primal(*argument);
    let log_mass = match step.op {
        "log_gammainc" | "log_gammaincc" => Some(emitter.primal(step.node)),
        _ => None,
    };

    let pointwise = step.pointwise(&emitter.module);
    let module = &mut emitter.module;
    if !pointwise {
        return Ok(scalar_contribution(module, step.op, a, x, bar, log_mass));
    }

    let mut entries = Vec::new();
    let shape = callbacks::callback_input(module, "gamma_shape", &mut entries);
    let argument = callbacks::callback_input(module, "gamma_argument", &mut entries);
    let seed = callbacks::callback_input(module, "gamma_seed", &mut entries);
    let output =
        log_mass.map(|_| callbacks::callback_input(module, "gamma_log_mass", &mut entries));
    let body = scalar_contribution(module, step.op, shape, argument, seed, output);
    let function = callbacks::reify(module, body, entries);
    let mut arguments = vec![function, a, x, bar];
    arguments.extend(log_mass);
    Ok(graph::call(module, BuiltinId::Broadcast, &arguments))
}

fn scalar_contribution(
    module: &mut Module,
    op: &str,
    a: NodeId,
    x: NodeId,
    bar: NodeId,
    log_mass: Option<NodeId>,
) -> NodeId {
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let infinity = real(module, f64::INFINITY);
    let nan = real(module, f64::NAN);
    let token = tensor::int(module, module.node_count() as i64);
    let u = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
    let nonnegative_x = graph::call(module, BuiltinId::Ge, &[x, zero]);
    let positive_a = graph::call(module, BuiltinId::Gt, &[a, zero]);
    let finite_a = graph::call(module, BuiltinId::Isfinite, &[a]);
    let valid_shape = graph::call(module, BuiltinId::Land, &[positive_a, finite_a]);
    let valid = graph::call(module, BuiltinId::Land, &[valid_shape, nonnegative_x]);
    // The helper log tails are checked, including when used for an unchecked
    // gammainc. Keep invalid inputs out of the helpers in both AD modes.
    let a = graph::call(module, BuiltinId::Ifelse, &[valid, a, one]);
    let x = graph::call(module, BuiltinId::Ifelse, &[valid, x, one]);
    let psi = special_call(module, SpecialFunctions::Digamma, vec![a], false);
    let small_limit = real(module, 1.0 / 16.0);
    let exp_coefficients = (2..=10)
        .map(|n| real(module, 1.0 / f64::from((1..=n).product::<i32>())))
        .collect::<Vec<_>>();
    let exp_coefficients = graph::call(module, BuiltinId::Vector, &exp_coefficients);
    let log_coefficients = (2..=15)
        .map(|n| {
            let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
            real(module, sign / f64::from(n))
        })
        .collect::<Vec<_>>();
    let log_coefficients = graph::call(module, BuiltinId::Vector, &log_coefficients);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);
    let remainder_series =
        |call: &mut dyn FnMut(BuiltinId, &[NodeId]) -> NodeId, z, coefficients| {
            let square = call(BuiltinId::Mul, &[z, z]);
            let polynomial = call(BuiltinId::Polynomial, &[coefficients, z]);
            call(BuiltinId::Mul, &[square, polynomial])
        };

    // Use the same logarithm that determines the gamma tail. A target that
    // flushes subnormal arguments can evaluate log(x) as -infinity.
    let log_x = call(BuiltinId::Log, &[x]);
    let endpoint = call(BuiltinId::Isinf, &[log_x]);
    let x = call(BuiltinId::Ifelse, &[endpoint, one, x]);
    let log_x = call(BuiltinId::Ifelse, &[endpoint, zero, log_x]);
    let score = call(BuiltinId::Sub, &[log_x, psi]);
    let lower = call(BuiltinId::Le, &[score, zero]);
    let root_a = call(BuiltinId::Sqrt, &[a]);

    // The gamma score is log(t) - digamma(a), with zero total integral.
    // Integrate the negative score below x or the positive score above x.
    // Choosing by the sign at x makes the integrand nonnegative everywhere.
    // Below x, t = x * exp(-u / rate) cancels the power singularity at t = 0.
    let gap = call(BuiltinId::Sub, &[a, x]);
    let rate = call(BuiltinId::Max, &[gap, root_a]);
    let rate = call(BuiltinId::Min, &[rate, a]);
    let v = call(BuiltinId::Divide, &[u, rate]);
    let lower_score = call(BuiltinId::Sub, &[v, score]);
    let lower_score = call(BuiltinId::Log, &[lower_score]);
    let log_rate = call(BuiltinId::Log, &[rate]);
    let v = call(BuiltinId::Neg, &[v]);
    let delta = call(BuiltinId::Expm1, &[v]);
    // Evaluate expm1(v) - v near zero with its Taylor remainder to working
    // precision. Recombine the bounded part and remainder using
    // expm1(b + r) = expm1(b) + expm1(r) + expm1(b) * expm1(r).
    let negative_limit = call(BuiltinId::Neg, &[small_limit]);
    let bounded = call(BuiltinId::Max, &[negative_limit, v]);
    let rest = call(BuiltinId::Sub, &[v, bounded]);
    let exp_bounded = call(BuiltinId::Expm1, &[bounded]);
    let exp_rest = call(BuiltinId::Expm1, &[rest]);
    let cross = call(BuiltinId::Mul, &[exp_bounded, exp_rest]);
    let stable = remainder_series(&mut call, bounded, exp_coefficients);
    let rest = call(BuiltinId::Sub, &[exp_rest, rest]);
    let remainder = call(BuiltinId::Add, &[stable, rest]);
    let remainder = call(BuiltinId::Add, &[remainder, cross]);
    let remainder = call(BuiltinId::Neg, &[remainder]);
    let remainder = call(BuiltinId::Mul, &[a, remainder]);
    let linear = call(BuiltinId::Mul, &[gap, delta]);
    let lower_kernel = call(BuiltinId::Add, &[remainder, linear]);
    let lower_kernel = call(BuiltinId::Sub, &[lower_kernel, log_rate]);

    // Above x, t = x + scale * u tracks the width near the gamma mode
    // and approaches a unit scale in the far upper tail.
    let gap = call(BuiltinId::Neg, &[gap]);
    let gap = call(BuiltinId::Max, &[gap, one]);
    let scale = call(BuiltinId::Divide, &[x, gap]);
    let scale = call(BuiltinId::Min, &[scale, root_a]);
    let scale = call(BuiltinId::Max, &[scale, one]);
    let delta = call(BuiltinId::Mul, &[scale, u]);
    let ratio = call(BuiltinId::Divide, &[delta, x]);
    let log_ratio = call(BuiltinId::Log1p, &[ratio]);
    let upper_score = call(BuiltinId::Add, &[score, log_ratio]);
    let upper_score = call(BuiltinId::Log, &[upper_score]);
    let shape_minus_one = call(BuiltinId::Sub, &[a, one]);
    // For log1p(z) - z, use the corresponding product decomposition
    // z = b + r + b*r, so log1p(z) = log1p(b) + log1p(r).
    let bounded = call(BuiltinId::Min, &[ratio, small_limit]);
    let rest = call(BuiltinId::Sub, &[ratio, bounded]);
    let one_plus = call(BuiltinId::Add, &[one, bounded]);
    let rest = call(BuiltinId::Divide, &[rest, one_plus]);
    let cross = call(BuiltinId::Mul, &[bounded, rest]);
    let stable = remainder_series(&mut call, bounded, log_coefficients);
    let log_rest = call(BuiltinId::Log1p, &[rest]);
    let rest = call(BuiltinId::Sub, &[log_rest, rest]);
    let remainder = call(BuiltinId::Add, &[stable, rest]);
    let remainder = call(BuiltinId::Sub, &[remainder, cross]);
    let remainder = call(BuiltinId::Mul, &[shape_minus_one, remainder]);
    let linear = call(BuiltinId::Sub, &[shape_minus_one, x]);
    let linear = call(BuiltinId::Mul, &[linear, ratio]);
    let log_scale = call(BuiltinId::Log, &[scale]);
    let jacobian = call(BuiltinId::Sub, &[log_scale, log_x]);
    let upper_kernel = call(BuiltinId::Add, &[remainder, linear]);
    let upper_kernel = call(BuiltinId::Add, &[upper_kernel, jacobian]);

    // For a small upper bound x, step in log(t) to resolve mass spread
    // across t close to zero. This includes the Jacobian t * scale.
    let small_x = call(BuiltinId::Lt, &[x, one]);
    let neg_log_x = call(BuiltinId::Neg, &[log_x]);
    let scale = call(BuiltinId::Max, &[neg_log_x, one]);
    let v = call(BuiltinId::Mul, &[scale, u]);
    let small_score = call(BuiltinId::Add, &[score, v]);
    let small_score = call(BuiltinId::Log, &[small_score]);
    let log_t = call(BuiltinId::Add, &[log_x, v]);
    let t = call(BuiltinId::Exp, &[log_t]);
    let delta = call(BuiltinId::Sub, &[t, x]);
    let power = call(BuiltinId::Mul, &[a, v]);
    let log_scale = call(BuiltinId::Log, &[scale]);
    let small_kernel = call(BuiltinId::Sub, &[power, delta]);
    let small_kernel = call(BuiltinId::Add, &[small_kernel, log_scale]);
    let upper_kernel = call(BuiltinId::Ifelse, &[small_x, small_kernel, upper_kernel]);
    let upper_score = call(BuiltinId::Ifelse, &[small_x, small_score, upper_score]);

    // Take the score expectation in the selected tail and multiply by its
    // probability. The ratio cancels the common gamma density prefactor
    // without subtracting large, nearly equal log normalizers.
    let kernel = call(BuiltinId::Ifelse, &[lower, lower_kernel, upper_kernel]);
    let log_score = call(BuiltinId::Ifelse, &[lower, lower_score, upper_score]);
    let weighted = call(BuiltinId::Add, &[kernel, log_score]);
    let weighted = call(BuiltinId::LogIntegral, &[weighted, u, zero, infinity]);
    let kernel_mass = call(BuiltinId::LogIntegral, &[kernel, u, zero, infinity]);
    let log_expectation = call(BuiltinId::Sub, &[weighted, kernel_mass]);

    let log_tail =
        |module: &mut flatppl_core::Module, name| special_call(module, name, vec![a, x], false);
    let difference = match (op, log_mass) {
        ("log_gammainc", Some(log_mass)) => {
            let opposite = log_tail(module, SpecialFunctions::LogGammaincc);
            let difference = graph::call(module, BuiltinId::Sub, &[opposite, log_mass]);
            graph::call(module, BuiltinId::Ifelse, &[lower, zero, difference])
        }
        ("log_gammaincc", Some(log_mass)) => {
            let opposite = log_tail(module, SpecialFunctions::LogGammainc);
            let difference = graph::call(module, BuiltinId::Sub, &[opposite, log_mass]);
            graph::call(module, BuiltinId::Ifelse, &[lower, difference, zero])
        }
        _ => {
            let log_p = log_tail(module, SpecialFunctions::LogGammainc);
            let log_q = log_tail(module, SpecialFunctions::LogGammaincc);
            graph::call(module, BuiltinId::Ifelse, &[lower, log_p, log_q])
        }
    };
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);
    let log_derivative = call(BuiltinId::Add, &[log_expectation, difference]);
    let derivative = call(BuiltinId::Exp, &[log_derivative]);
    let signed = match op {
        "gammainc" | "log_gammainc" => call(BuiltinId::Neg, &[derivative]),
        _ => derivative,
    };
    let weighted = call(BuiltinId::Mul, &[bar, signed]);
    // All four tails are constant in shape at a fixed endpoint.
    let contribution = call(BuiltinId::Ifelse, &[endpoint, zero, weighted]);
    call(BuiltinId::Ifelse, &[valid, contribution, nan])
}
