use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{Emitter, Step, callbacks, real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

pub(super) fn contribution(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    second: bool,
) -> Option<NodeId> {
    let [a, b, x] = *step.args.as_slice() else {
        return None;
    };
    let operands = [a, b, x].map(|arg| emitter.primal(arg));
    let log_mass = step
        .op
        .starts_with("log_")
        .then(|| emitter.primal(step.node));
    let pointwise = step.pointwise(&emitter.module);
    let module = &mut emitter.module;
    if !pointwise {
        return Some(scalar_contribution(
            module, step.op, operands, bar, log_mass, second,
        ));
    }

    let mut entries = Vec::new();
    let local = ["beta_shape_a", "beta_shape_b", "beta_bound"]
        .map(|name| callbacks::callback_input(module, name, &mut entries));
    let seed = callbacks::callback_input(module, "beta_seed", &mut entries);
    let mass = log_mass.map(|_| callbacks::callback_input(module, "beta_log_mass", &mut entries));
    let body = scalar_contribution(module, step.op, local, seed, mass, second);
    let function = callbacks::reify(module, body, entries);
    let mut args = vec![function, operands[0], operands[1], operands[2], bar];
    args.extend(log_mass);
    Some(graph::call(module, BuiltinId::Broadcast, &args))
}

fn scalar_contribution(
    module: &mut Module,
    op: &str,
    [a, b, x]: [NodeId; 3],
    bar: NodeId,
    log_mass: Option<NodeId>,
    second: bool,
) -> NodeId {
    let zero = real(module, 0.0);
    let half = real(module, 0.5);
    let one = real(module, 1.0);
    let inf = real(module, f64::INFINITY);
    let nan = real(module, f64::NAN);
    let token = tensor::int(module, module.node_count() as i64);
    let u = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);

    let sum = call(BuiltinId::Add, &[a, b]);
    let finite = call(BuiltinId::Isfinite, &[sum]);
    let positive_a = call(BuiltinId::Gt, &[a, zero]);
    let positive_b = call(BuiltinId::Gt, &[b, zero]);
    let valid = call(BuiltinId::Land, &[positive_a, positive_b]);
    let valid = call(BuiltinId::Land, &[finite, valid]);
    let in_left = call(BuiltinId::Ge, &[x, zero]);
    let in_right = call(BuiltinId::Le, &[x, one]);
    let in_support = call(BuiltinId::Land, &[in_left, in_right]);
    let valid = call(BuiltinId::Land, &[valid, in_support]);

    let log_x = call(BuiltinId::Log, &[x]);
    let negative_x = call(BuiltinId::Neg, &[x]);
    let log_complement = call(BuiltinId::Log1p, &[negative_x]);
    let left_endpoint = call(BuiltinId::Isinf, &[log_x]);
    let right_endpoint = call(BuiltinId::Isinf, &[log_complement]);
    let endpoint = call(BuiltinId::Lor, &[left_endpoint, right_endpoint]);
    let interior = call(BuiltinId::Lnot, &[endpoint]);
    let safe = call(BuiltinId::Land, &[valid, interior]);
    // Internal tail evaluations are checked even for an unchecked primal.
    let a = call(BuiltinId::Ifelse, &[safe, a, one]);
    let b = call(BuiltinId::Ifelse, &[safe, b, one]);
    let x = call(BuiltinId::Ifelse, &[safe, x, half]);
    let complement = call(BuiltinId::Sub, &[one, x]);
    let [shape, other, bound, remainder] = if second {
        [b, a, complement, x]
    } else {
        [a, b, x, complement]
    };
    let shape_bound_log = if second { log_complement } else { log_x };
    let log_half = real(module, -std::f64::consts::LN_2);
    let psi = special_call(module, SpecialFunctions::Digamma, vec![shape], false);
    let sum = graph::call(module, BuiltinId::Add, &[shape, other]);
    let psi_sum = special_call(module, SpecialFunctions::Digamma, vec![sum], false);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);

    // The beta shape score has mean zero. Pick the side where its sign
    // is fixed throughout, reflecting the upper side onto a lower interval.
    let log_bound = call(BuiltinId::Ifelse, &[safe, shape_bound_log, log_half]);
    let center = call(BuiltinId::Sub, &[psi, psi_sum]);
    let score = call(BuiltinId::Sub, &[log_bound, center]);
    let lower = call(BuiltinId::Le, &[score, zero]);
    let limit = call(BuiltinId::Ifelse, &[lower, bound, remainder]);
    let gap = call(BuiltinId::Ifelse, &[lower, remainder, bound]);
    let alpha = call(BuiltinId::Ifelse, &[lower, shape, other]);
    let beta = call(BuiltinId::Ifelse, &[lower, other, shape]);
    let beta_minus_one = call(BuiltinId::Sub, &[beta, one]);

    // t = limit * exp(-u / rate). The Jacobian removes the endpoint
    // power singularity. Constant factors cancel in the conditional ratio.
    let ratio = call(BuiltinId::Divide, &[limit, gap]);
    let linear = call(BuiltinId::Mul, &[beta_minus_one, ratio]);
    let linear = call(BuiltinId::Sub, &[alpha, linear]);
    let root_alpha = call(BuiltinId::Sqrt, &[alpha]);
    let rate = call(BuiltinId::Max, &[linear, root_alpha]);
    let rate = call(BuiltinId::Min, &[rate, alpha]);
    let v = call(BuiltinId::Divide, &[u, rate]);
    let v = call(BuiltinId::Neg, &[v]);
    let change = call(BuiltinId::Expm1, &[v]);
    let change = call(BuiltinId::Neg, &[change]);
    let delta = call(BuiltinId::Mul, &[limit, change]);
    let relative_change = call(BuiltinId::Divide, &[delta, gap]);
    let finite = call(BuiltinId::Isfinite, &[relative_change]);
    let complement_change = call(BuiltinId::Log1p, &[relative_change]);
    let moved_gap = call(BuiltinId::Add, &[gap, delta]);
    let log_moved_gap = call(BuiltinId::Log, &[moved_gap]);
    let log_gap = call(BuiltinId::Log, &[gap]);
    let alternative = call(BuiltinId::Sub, &[log_moved_gap, log_gap]);
    let complement_change = call(BuiltinId::Ifelse, &[finite, complement_change, alternative]);
    let power = call(BuiltinId::Mul, &[alpha, v]);
    let complement_power = call(BuiltinId::Mul, &[beta_minus_one, complement_change]);
    let kernel = call(BuiltinId::Add, &[power, complement_power]);
    let lower_magnitude = call(BuiltinId::Add, &[score, v]);
    let lower_magnitude = call(BuiltinId::Neg, &[lower_magnitude]);
    let upper_magnitude = call(BuiltinId::Add, &[score, complement_change]);
    let magnitude = call(
        BuiltinId::Ifelse,
        &[lower, lower_magnitude, upper_magnitude],
    );
    let magnitude = call(BuiltinId::Log, &[magnitude]);
    let weighted = call(BuiltinId::Add, &[kernel, magnitude]);
    let weighted = call(BuiltinId::LogIntegral, &[weighted, u, zero, inf]);
    let mass = call(BuiltinId::LogIntegral, &[kernel, u, zero, inf]);
    let log_expectation = call(BuiltinId::Sub, &[weighted, mass]);

    let selected_lower = if second {
        call(BuiltinId::Lnot, &[lower])
    } else {
        lower
    };
    let requested_upper = op.ends_with("cc");
    let tail = |module: &mut Module, upper| {
        special_call(
            module,
            if upper {
                SpecialFunctions::LogBetaincc
            } else {
                SpecialFunctions::LogBetainc
            },
            vec![a, b, x],
            false,
        )
    };
    let log_scale = if let Some(log_mass) = log_mass {
        let opposite = tail(module, !requested_upper);
        let difference = graph::call(module, BuiltinId::Sub, &[opposite, log_mass]);
        if requested_upper {
            graph::call(
                module,
                BuiltinId::Ifelse,
                &[selected_lower, difference, zero],
            )
        } else {
            graph::call(
                module,
                BuiltinId::Ifelse,
                &[selected_lower, zero, difference],
            )
        }
    } else {
        let log_p = tail(module, false);
        let log_q = tail(module, true);
        graph::call(module, BuiltinId::Ifelse, &[selected_lower, log_p, log_q])
    };
    let log_derivative = graph::call(module, BuiltinId::Add, &[log_expectation, log_scale]);
    let slope = graph::call(module, BuiltinId::Exp, &[log_derivative]);
    let slope = if requested_upper == second {
        graph::call(module, BuiltinId::Neg, &[slope])
    } else {
        slope
    };
    let contribution = graph::call(module, BuiltinId::Mul, &[bar, slope]);
    let contribution = graph::call(module, BuiltinId::Ifelse, &[endpoint, zero, contribution]);
    graph::call(module, BuiltinId::Ifelse, &[valid, contribution, nan])
}
