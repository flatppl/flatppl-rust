//! The erfcx pullback template, evaluated in f64 from the rule text, against
//! erfcx'(x) = 2x exp(x²) erfc(x) - 2/sqrt(pi) from mpmath at 50 digits.

const RULES: &str = include_str!("../src/pullbacks.egg");
const EPS: f64 = f64::EPSILON;
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const ONE_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI / 2.0;

/// The `(ws_i, -c_i)` pairs of the Gauss-Laguerre sum, outermost term first.
fn laguerre_terms() -> Vec<(f64, f64)> {
    let start = RULES.find("(rewrite (ErfcxLaguerreSum)").unwrap();
    let end = start + RULES[start..].find(":ruleset").unwrap();
    let reals: Vec<f64> = RULES[start..end]
        .split("(Real ")
        .skip(1)
        .map(|rest| rest[..rest.find(')').unwrap()].parse().unwrap())
        .collect();
    assert_eq!(reals.len() % 2, 0);
    reals.chunks(2).map(|pair| (pair[0], pair[1])).collect()
}

fn threshold() -> f64 {
    let start = RULES.find("(rewrite (ErfcxQuadrature)").unwrap();
    let rest = &RULES[start + RULES[start..].find("(Real ").unwrap() + 6..];
    rest[..rest.find(')').unwrap()].parse().unwrap()
}

/// The template at x, with `out` the primal erfcx(x), in the rule's operation order.
fn template(x: f64, out: f64) -> f64 {
    if x >= threshold() {
        let u = (1.0 / x).powi(2);
        let sum = laguerre_terms()
            .iter()
            .rev()
            .fold(0.0, |inner, &(ws, minus_c)| {
                ws * (minus_c * u).exp() + inner
            });
        -ONE_OVER_SQRT_PI * (u * sum)
    } else {
        2.0 * (x * out) - TWO_OVER_SQRT_PI
    }
}

#[test]
fn laguerre_weights_integrate_s_exp_minus_s_to_one() {
    let total: f64 = laguerre_terms().iter().map(|&(ws, _)| ws).sum();
    assert!((total - 1.0).abs() <= 4.0 * EPS, "{total}");
}

#[test]
fn erfcx_pullback_matches_mpmath_within_eight_eps() {
    // (x, erfcx(x), erfcx'(x)), mpmath at 50 digits. The first six take the quadrature,
    // the last two the closed form with an exact primal.
    let cases: [(f64, f64, f64); 8] = [
        (1.5, 0.3215854164543175, -0.16362291773256007),
        (9.13739, 0.061381842178849386, -0.006639505282319455),
        (15.9, 0.03541385549799018, -0.00221856225942489),
        (16.0, 0.03519337782493084, -0.002191076697725772),
        (16.1, 0.034975623269643576, -0.002164097812989418),
        (1e4, 5.641895807268084e-5, -5.641895750849127e-9),
        (1.4, 0.33874354067973467, -0.1798972531922556),
        (-3.0, 16205.988853999586, -97237.06150316462),
    ];
    for (x, erfcx, want) in cases {
        let got = template(x, erfcx);
        let tolerance = 8.0 * EPS * want.abs();
        assert!(
            (got - want).abs() <= tolerance,
            "x = {x}: got {got}, want {want}, tolerance {tolerance}"
        );
    }
}

#[test]
fn erfcx_derivative_selects_the_quadrature_from_the_threshold() {
    use flatppl_autodiff::{determinize_query, gradient};
    use flatppl_infer::ModuleBundle;

    let mut module = flatppl_syntax::parse(
        "sf = standard_module(\"special-functions\", \"0.1\")\n\
         x = elementof(reals)\ninputs = x\noutputs = sf.erfcx(x)\n",
    )
    .unwrap();
    flatppl_infer::infer(&mut module);
    let lowered = determinize_query(&module, &ModuleBundle::new()).unwrap();
    let text = flatppl_syntax::print(&gradient(&lowered, &["x"]).unwrap());
    assert!(text.contains(&format!("x >= {:?}", threshold())), "{text}");
    // One exponential per Gauss-Laguerre node; the old asymptotic series had none.
    assert!(
        text.matches("exp(").count() >= laguerre_terms().len(),
        "{text}"
    );
}
