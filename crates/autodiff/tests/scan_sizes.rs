//! The derivative of a scan is a scan: its size does not depend on the number of steps.

use flatppl_autodiff::{determinize_query, gradient, jvp, vjp};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn lower(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}\n{source}"
    );
    determinize_query(&module, &ModuleBundle::new()).unwrap()
}

/// `model(n)` is a query over `n` steps; every product has one size for 64 and 128 steps.
fn assert_constant(name: &str, model: impl Fn(usize) -> String, wrt: &[&str]) {
    for (mode, differentiate) in [
        ("gradient", gradient as fn(&Module, &[&str]) -> _),
        ("jvp", jvp),
        ("vjp", vjp),
    ] {
        let sizes: Vec<_> = [64, 128]
            .iter()
            .map(|&n| {
                let derivative = differentiate(&lower(&model(n)), wrt)
                    .unwrap_or_else(|error| panic!("{name} {mode}: {error}"));
                let text = flatppl_syntax::print(&derivative);
                assert!(
                    !text.contains("_ad_state"),
                    "{name} {mode}: unrolled\n{text}"
                );
                derivative.node_count()
            })
            .collect();
        assert_eq!(sizes[0], sizes[1], "{name} {mode}: sizes {sizes:?}");
    }
}

#[test]
fn scalar_state() {
    assert_constant(
        "scalar",
        |n| {
            format!(
                "a = elementof(reals)\nu = fill(0.5, {n})\nf(s, i, a) = 0.9 * s + a * i\n\
                 ss = scan(f, 0.0, u, a)\ninputs = a\noutputs = sum(ss)\n"
            )
        },
        &["a"],
    );
}

#[test]
fn record_state_with_an_integer_start_and_a_record_parameter() {
    assert_constant(
        "record",
        |n| {
            format!(
                "a = elementof(reals)\nb = elementof(reals)\nxs = fill(1, {n})\n\
                 step(s, x, p) = record(u = s.u * p.a + x, v = s.v + p.b * s.u)\n\
                 st = scan(step, record(u = 0, v = 1), xs, record(a = a, b = b))\n\
                 fu(r) = r.u\ninputs = (a, b)\noutputs = sum(fu.(st)) + st.v[{n}]\n"
            )
        },
        &["a", "b"],
    );
}

#[test]
fn tuple_state() {
    assert_constant(
        "tuple",
        |n| {
            format!(
                "a = elementof(reals)\nxs = fill(0.25, {n})\n\
                 s = scan((acc, x, c) -> (get(acc, 1) + x * get(c, 1), get(acc, 2) .* get(c, 2)), \
                 (0.0, [1.0, 2.0]), xs, (a, 0.5))\ninputs = a\noutputs = sum(get(s, 1)) + sum(get(s, 2)[{n}])\n"
            )
        },
        &["a"],
    );
}

#[test]
fn matrix_state() {
    assert_constant(
        "matrix",
        |n| {
            format!(
                "rate = elementof(reals)\ninitial = record(grid = fill(1.0, [2, 2]))\n\
                 step(state, value, rate) = record(grid = state.grid .* rate .+ value)\n\
                 trajectory = scan(step, initial, fill(0.1, {n}), rate)\ninputs = rate\n\
                 outputs = sum(trajectory[{n}].grid)\n"
            )
        },
        &["rate"],
    );
}

#[test]
fn active_sequence() {
    assert_constant(
        "active sequence",
        |n| {
            format!(
                "a = elementof(reals)\nxs = a .* fill(1.5, {n})\nf(s, x) = s * 0.5 + x * x\n\
                 ss = scan(f, 0.0, xs)\ninputs = a\noutputs = sum(ss)\n"
            )
        },
        &["a"],
    );
}

#[test]
fn reduce_is_a_scan() {
    assert_constant(
        "reduce",
        |n| {
            format!(
                "p = elementof(reals)\ncoefficients = elementof(cartpow(reals, {n}))\n\
                 horner(acc, c, p) = acc * p + c\nvalue = reduce(horner, coefficients, p)\n\
                 inputs = (p, coefficients)\noutputs = value\n"
            )
        },
        &["p", "coefficients"],
    );
}
