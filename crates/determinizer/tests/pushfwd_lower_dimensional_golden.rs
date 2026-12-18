//! `pushfwd` of a law on a lower-dimensional support (`stdsimplex(n)`, `zerosum(n)`,
//! `LKJ`, `LKJCholesky`) and of a point mass.
//!
//! * A uniform scale and shift `a .* x .+ b` (scalar `a`) of a `stdsimplex(n)` or
//!   `zerosum(n)` support scales each of the n − 1 free coordinates of §03's
//!   coordinate Lebesgue measure by `a`: volume `(n − 1)·log|a|`.
//! * A scalar map on each cell uses the free coordinate block. An iid
//!   product has one block per factor. A fixed atom contributes no volume.
//! * `pushfwd(f, Dirac(c))` is `Dirac(f(c))`: no volume term, the point gated on
//!   `f(c) = y`.
//!
//! flatppl-rust is not a density engine: the volume term is evaluated here from its
//! literal arithmetic and compared with mpmath 1.4.1; the base Dirichlet term is
//! scored by an engine in the testsuite.
use flatppl_determinizer::is_flatpdl;

mod common;
use common::{call_arg, determinize, pir_binding, pir_head};

/// 2·log 2, mpmath 1.4.1 at 50 digits: 1.3862943611198906188.
const TWO_LOG_2: f64 = 1.386_294_361_119_890_6;

fn lp(src: &str) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let errors: Vec<_> = flatppl_infer::infer(&mut m)
        .into_iter()
        .filter(|d| d.severity == flatppl_infer::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "inference errors in:\n{src}\n{errors:?}");
    let out = determinize(&m).expect("must lower, not refuse");
    let pir = flatppl_flatpir::write(&out);
    assert!(is_flatpdl(&out).is_ok(), "is_flatpdl failed:\n{pir}");
    // The bound value, without its `(%bind lp …)` wrapper.
    call_arg(&pir_binding(&pir, "lp"), "%bind", 1)
}

fn refusal(src: &str) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    determinize(&m).expect_err("must refuse, not lower").reason
}

/// The value of a FlatPIR expression of literals through `mul`, `log`, `abs`, `neg`.
fn eval(expr: &str) -> f64 {
    let e = expr.trim();
    let Some(body) = e.strip_prefix('(') else {
        return match e {
            "inf" => f64::INFINITY,
            _ => e.parse().unwrap_or_else(|_| panic!("not a literal: {e}")),
        };
    };
    let head = pir_head(e);
    if body.starts_with("%meta") {
        return eval(&call_arg(e, "%meta", 1));
    }
    let arg = |n| eval(&call_arg(e, &head, n));
    match head.as_str() {
        "mul" => arg(0) * arg(1),
        "log" => arg(0).ln(),
        "abs" => arg(0).abs(),
        "neg" => -arg(0),
        _ => panic!("no literal evaluation for `{head}` in {e}"),
    }
}

const LOWER_DIMENSIONAL: &str = "unsupported map on a lower-dimensional support";

#[test]
fn a_uniform_scale_of_a_dirichlet_takes_n_minus_one_cells() {
    // Dirichlet([2, 3, 4]) at x = [0.2, 0.3, 0.5] through 2x + 1: logDirichlet(x) −
    // 2·log 2 = 0.63657682907155101 (mpmath); main subtracted 3·log 2.
    for map in ["fn(2.0 .* _ .+ 1.0)", "fn(2.0 * _ + [1.0, 1.0, 1.0])"] {
        let out = lp(&format!(
            "d = pushfwd({map}, Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
             lp = logdensityof(d, [1.4, 1.6, 2.0])"
        ));
        assert_eq!(pir_head(&out), "sub", "`{map}`:\n{out}");
        assert_eq!(
            pir_head(&call_arg(&out, "sub", 0)),
            "builtin_logdensityof",
            "`{map}`:\n{out}"
        );
        let volume = eval(&call_arg(&out, "sub", 1));
        assert!(
            (volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON,
            "`{map}`: {volume}"
        );
    }
}

#[test]
fn a_base_behind_a_binding_keeps_its_deficit() {
    let out = lp(
        "D = Dirichlet(alpha = [2.0, 3.0, 4.0])\nd = pushfwd(fn(2.0 .* _ .+ 1.0), D)\n\
         lp = logdensityof(d, [1.4, 1.6, 2.0])",
    );
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!(
        (volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON,
        "{volume}\n{out}"
    );
}

#[test]
fn a_product_uses_each_factors_free_coordinates() {
    for (base, point, d) in [
        (
            "iid(Dirichlet([2.0,3.0,4.0]),2)",
            "[[0.4,0.6,1.0],[0.4,0.6,1.0]]",
            4,
        ),
        ("iid(LKJ(2,1.0),2)", "[T,T]", 2),
        ("iid(LKJCholesky(2,1.0),2)", "[T,T]", 2),
        ("LKJ(2,1.0)", "T", 1),
        ("LKJCholesky(2,1.0)", "T", 1),
    ] {
        let out = lp(&format!(
            "T = 2.0 .* eye(2)
d=pushfwd(fn(2.0 .* _),{base})
lp=logdensityof(d,{point})"
        ));
        // Scaling each two-dimensional correlation factor gives 1/4 per factor and 1/16 for a pair.
        assert!(
            close(
                eval(&call_arg(&out, "sub", 1)),
                f64::from(d) * std::f64::consts::LN_2
            ),
            "{out}"
        );
    }
    let reason = refusal(
        "d=pushfwd(fn(broadcast(fn(exp.(_)), _)), iid(Dirichlet([2.0,3.0,4.0]),2))
lp=logdensityof(d,[[0.4,0.6,1.0],[0.4,0.6,1.0]])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
}

#[test]
fn a_uniform_scale_of_lebesgue_zerosum_takes_n_minus_one_cells() {
    // Lebesgue(zerosum(3)) through 2x: density 1 on the image's chart, so −2·log 2
    // there (mpmath −1.3862943611198906188); main gave −3·log 2.
    let out = lp("d = pushfwd(fn(2.0 .* _), Lebesgue(zerosum(3)))\n\
         lp = logdensityof(d, [0.2, 0.4, -0.6])");
    assert_eq!(call_arg(&out, "ifelse", 1), "0.0", "in the image:\n{out}");
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!((volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON, "{volume}");
}

#[test]
fn neg_of_a_dirichlet_keeps_a_zero_volume_term() {
    // The uniform scale −1.
    let out = lp("d = pushfwd(neg, Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
         lp = logdensityof(d, [-0.2, -0.3, -0.5])");
    assert!(out.contains("builtin_logdensityof Dirichlet"), "{out}");
}

#[test]
fn unsupported_maps_never_take_the_ambient_determinant() {
    for (pre, map) in [
        (
            "L = rowstack([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]])
",
            "fn([1.0, 0.0, 0.0] + L * _)",
        ),
        ("", "reverse"),
    ] {
        let reason = refusal(&format!(
            "{pre}{D}d=pushfwd({map},D)
lp=logdensityof(d,[1.4,1.6,2.0])"
        ));
        assert!(reason.contains(LOWER_DIMENSIONAL), "{map}: {reason}");
    }
    let reason = refusal(
        "d=locscale(Lebesgue(zerosum(2)),[0.0,0.0],rowstack([[2.0,1.0],[1.0,2.0]]))
lp=logdensityof(d,[0.25,-0.25])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
    // `locscale` over a vector takes a matrix scale.
    let reason = refusal(
        "L = rowstack([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]])\n\
         d = locscale(Dirichlet(alpha = [2.0, 3.0, 4.0]), [1.0, 0.0, 0.0], L)\n\
         lp = logdensityof(d, [1.4, 1.6, 2.0])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
}

#[test]
fn an_explicit_bijection_of_a_dirichlet_keeps_its_stated_volume() {
    // §06: implementations "are not required to verify" an annotation, so its
    // logvol stands as written.
    let out = lp(
        "d = pushfwd(bijection(fn(2.0 .* _), fn(_ ./ 2.0), 3.0 * log(2.0)), \
         Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
         lp = logdensityof(d, [0.4, 0.6, 1.0])",
    );
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!(
        (volume - 1.5 * TWO_LOG_2).abs() <= 8.0 * f64::EPSILON,
        "{volume}"
    );
}

#[test]
fn a_point_mass_takes_no_volume_term_and_gates_on_its_image() {
    // `Dirac(f(c))`: the base is scored at its atom, and `iszero(y − f(c))` decides.
    for src in [
        "d = pushfwd(fn(2.0 * _ + 1.0), Dirac(0.5))\nlp = logdensityof(d, 2.0)",
        "d = locscale(Dirac(0.5), 1.0, 2.0)\nlp = logdensityof(d, 2.0)",
        "d = pushfwd(exp, Dirac(0.5))\nlp = logdensityof(d, 1.6487212707001282)",
        "d = pushfwd(fn(exp.(_)), Dirac([0.5, 1.0]))\n\
         lp = logdensityof(d, [1.6487212707001282, 2.718281828459045])",
    ] {
        let out = lp(src);
        assert_eq!(pir_head(&out), "ifelse", "{src}:\n{out}");
        assert!(
            call_arg(&out, "ifelse", 0).contains("(iszero "),
            "{src}: the forward round trip:\n{out}"
        );
        let arm = call_arg(&out, "ifelse", 1);
        assert_eq!(
            pir_head(&arm),
            "builtin_logdensityof",
            "{src}: no volume term:\n{out}"
        );
        assert!(!out.contains("(log "), "{src}: no log-volume:\n{out}");
    }
}

#[test]
fn a_counting_base_still_takes_no_volume_term() {
    let out = lp("d = pushfwd(fn(2.0 * _ + 1.0), Poisson(rate = 3.0))\nlp = logdensityof(d, 7.0)");
    assert_eq!(
        pir_head(&call_arg(&out, "ifelse", 1)),
        "builtin_logdensityof",
        "{out}"
    );
}

/// 2·log 3, mpmath 1.4.1 at 50 digits: 2.1972245773362193828.
const TWO_LOG_3: f64 = 2.197_224_577_336_219_4;

const D: &str = "D = Dirichlet(alpha = [2.0, 3.0, 4.0])\n";

/// The volume terms of nested `sub`s, outermost first.
fn volumes(mut out: String, depth: usize) -> Vec<f64> {
    let mut v = Vec::new();
    for _ in 0..depth {
        v.push(eval(&call_arg(&out, "sub", 1)));
        out = call_arg(&out, "sub", 0);
    }
    v
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 8.0 * f64::EPSILON * b.abs().max(1.0)
}

#[test]
fn a_map_of_a_mapped_simplex_law_keeps_the_free_dimension() {
    // A bijection keeps the dimension of its support, so the outer map sees the
    // simplex's n − 1 free coordinates too: 2·log 2 + 2·log 3 for 3x of 2x
    // (mpmath 3.5835189384561100016), where a full-dimensional reading takes 3·log 3.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(3.0 .* _), pushfwd(fn(2.0 .* _), D))\n\
         lp = logdensityof(d, [1.2, 1.8, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(close(v[0], TWO_LOG_3) && close(v[1], TWO_LOG_2), "{v:?}");
    assert!(close(v[0] + v[1], 3.583_518_938_456_11), "{v:?}");
    // A scale over a shift: 2·log 2 outside, nothing inside.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(2.0 .* _), pushfwd(fn(_ .+ 1.0), D))\n\
         lp = logdensityof(d, [2.4, 2.6, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(close(v[0], TWO_LOG_2) && v[1] == 0.0, "{v:?}");
    // Three levels deep.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(2.0 .* _), pushfwd(fn(_ .+ 1.0), pushfwd(fn(3.0 .* _), D)))\n\
         lp = logdensityof(d, [3.2, 3.8, 5.0])"
    ));
    let v = volumes(out, 3);
    assert!(
        close(v[0], TWO_LOG_2) && v[1] == 0.0 && close(v[2], TWO_LOG_3),
        "{v:?}"
    );
}

#[test]
fn a_uniform_scale_over_an_explicit_bijection_counts_the_free_cells() {
    // The outer term takes cells − deficit; the inner one keeps its author's value.
    let out = lp(&format!(
        "{D}b = bijection(fn(2.0 .* _), fn(_ ./ 2.0), 3.0 * log(2.0))\n\
         d = pushfwd(fn(3.0 .* _), pushfwd(b, D))\n\
         lp = logdensityof(d, [1.2, 1.8, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(
        close(v[0], TWO_LOG_3) && close(v[1], 1.5 * TWO_LOG_2),
        "{v:?}"
    );
}

#[test]
fn every_composed_uniform_affine_map_lowers() {
    // The one set the Stan emitter reads too: `./` and composed steps included.
    for (map, want) in [
        ("fn(_ ./ 2.0)", -TWO_LOG_2),
        ("fn((_ .+ 1.0) .* 2.0)", TWO_LOG_2),
        ("fn(2.0 .- _)", 0.0),
    ] {
        let out = lp(&format!(
            "{D}d = pushfwd({map}, D)\nlp = logdensityof(d, [0.1, 0.15, 0.25])"
        ));
        let v = eval(&call_arg(&out, "sub", 1));
        assert!(close(v, want), "`{map}`: {v}\n{out}");
    }
}

#[test]
fn a_cellwise_jacobian_omits_the_dependent_entry() {
    let point = "[1.2, 1.8, 3.0]";
    for m in [
        "pushfwd(fn(exp.(_)), pushfwd(fn(2.0 .* _), D))",
        "pushfwd(fn(exp.(_)), pushfwd(neg, D))",
        "pushfwd(fn(exp.(_)), pushfwd(fn(_ .+ 1.0), Lebesgue(zerosum(3))))",
        "pushfwd(fn([2.0,3.0,4.0] .* _),D)",
        "pushfwd(fn(broadcast(exp, _)),D)",
    ] {
        let out = lp(&format!(
            "{D}d={m}
lp=logdensityof(d,{point})"
        ));
        // The inverse uses all three entries. The volume uses entries 1 and 2.
        assert!(
            common::strip_meta(&out).contains("(indicesof (zeros 2))"),
            "{out}"
        );
    }
}

#[test]
fn mapped_atoms_use_the_forward_image() {
    // At the image of the atom the volume is zero even if rounding
    // would move the inverse off its location.
    let continuous =
        "normalize(superpose(weighted(0.5, Dirac(1.0)), weighted(0.5, Normal(0.0, 1.0))))";
    let atomic = "superpose(weighted(0.5, pushfwd(x -> x + 0.0, Bernoulli(0.3))), \
                  weighted(0.5, Dirac(1.2)))";
    for (src, point) in [
        (format!("pushfwd(fn(2.0 * _), {continuous})"), "2.0"),
        (format!("locscale({continuous}, 0.1, 0.3)"), "0.4"),
    ] {
        let out = lp(&format!(
            "d = {src}
lp = logdensityof(d, {point})"
        ));
        assert!(
            out.contains("ifelse") && out.contains("iszero") && out.contains("Dirac"),
            "{out}"
        );
    }
    for (src, point) in [
        (format!("locscale({atomic}, 0.1, 0.3)"), "0.4"),
        (
            "pushfwd(fn(2.0 .* _), joint(Dirac(0.5), Normal(0.0, 1.0)))".to_string(),
            "[1.0, 0.4]",
        ),
    ] {
        let reason = refusal(&format!("d = {src}\nlp = logdensityof(d, {point})"));
        assert!(
            reason.contains("holds a point mass beside other components"),
            "`{src}`: {reason}"
        );
    }
    // A superposition holding the law of a `Dirac` draw.
    let out = lp(
        "x ~ Dirac(1.0)\nd = pushfwd(fn(2.0 * _), normalize(superpose(weighted(0.5, lawof(x)), \
         weighted(0.5, Normal(0.0, 1.0)))))\nlp = logdensityof(d, 2.0)",
    );
    assert!(out.contains("Dirac") && out.contains("ifelse"), "{out}");
    // A point mass not written as `Dirac(c)`: a tilt onto a `Dirac`, an applied
    // kernel whose body is a `Dirac`, the law of a `Dirac` draw. None takes a
    // volume term.
    for (pre, src) in [
        (
            "",
            "pushfwd(fn(2.0 * _), tilt(Normal(0.0, 1.0), Dirac(0.5)))",
        ),
        (
            "c = elementof(reals)\nK = functionof(Dirac(c), c = c)\n",
            "pushfwd(fn(2.0 * _), K(0.3))",
        ),
        ("x ~ Dirac(0.5)\nL = lawof(x)\n", "pushfwd(fn(2.0 * _), L)"),
        (
            "x ~ Dirac(0.5)\nz ~ Normal(x, 1.0)\n",
            "pushfwd(fn(2.0 * _), lawof(x))",
        ),
    ] {
        let reason = refusal(&format!("{pre}d = {src}\nlp = logdensityof(d, 0.6)"));
        assert!(
            reason.contains("point mass that is not written as `Dirac(c)`"),
            "`{src}`: {reason}"
        );
    }
    // A draw whose measure has a stochastic ancestor: its law marginalises the
    // ancestor (`lawof(x)` of `x ~ Dirac(mu)`, `mu ~ Normal` is Normal), so the walk
    // keeps the value set and the marginal refuses as on main.
    let reason = refusal(
        "mu ~ Normal(0.0, 1.0)\nx ~ Dirac(mu)\nd = pushfwd(fn(2.0 * _), lawof(x))\n\
         lp = logdensityof(d, 1.0)",
    );
    assert!(
        reason.contains("no closed form covers this marginal"),
        "{reason}"
    );
    // The joint law of such a draw and its ancestor is a point mass in the draw
    // given the ancestor, beside a continuous part.
    let reason = refusal(
        "y = elementof(cartpow(reals, 2))\nmu ~ Normal(0.0, 1.0)\nx ~ Dirac(mu)\n\
         d = pushfwd(fn(2.0 .* _), lawof([x, mu]))\nlp = logdensityof(d, y)",
    );
    assert!(
        reason.contains("holds a point mass beside other components"),
        "{reason}"
    );
    // The law of a continuous draw keeps main's change of variables.
    let out =
        lp("x ~ Normal(0.0, 1.0)\nd = pushfwd(fn(2.0 * _), lawof(x))\nlp = logdensityof(d, 1.0)");
    assert!(out.contains("builtin_logdensityof Normal"), "{out}");
    assert!(
        out.contains("(abs 2.0)"),
        "the volume term log|2| stays:\n{out}"
    );
    // A Dirichlet behind a kernel keeps its free dimension.
    let out = lp(
        "a = elementof(cartpow(posreals, 3))\nK = functionof(Dirichlet(a), a = a)\n\
         d = pushfwd(fn(2.0 .* _), K([2.0, 3.0, 4.0]))\nlp = logdensityof(d, [0.4, 0.6, 1.0])",
    );
    let v = eval(&call_arg(&out, "sub", 1));
    assert!(close(v, TWO_LOG_2), "{v}\n{out}");
    // The unmapped mixture keeps its density.
    let out = lp(&format!("d = {continuous}\nlp = logdensityof(d, 1.0)"));
    assert!(out.contains("builtin_logdensityof Normal"), "{out}");
    // Over a discrete variate the counting path snaps the preimage, so the map
    // of a count mixture still lowers.
    let count = "superpose(weighted(0.3, Dirac(0)), weighted(0.7, Poisson(2.0)))";
    let out = lp(&format!(
        "d = pushfwd(fn(2 * _), {count})\nlp = logdensityof(d, 4)"
    ));
    assert!(out.contains("builtin_logdensityof Poisson"), "{out}");
}

#[test]
fn a_named_field_keeps_its_reference_dimension() {
    for (line, square) in [
        (
            "Lebesgue(cartprod(a=stdsimplex(2)))",
            "Lebesgue(cartprod(a=cartpow(unitinterval,2)))",
        ),
        (
            "joint(a=Dirichlet([1.0,1.0]))",
            "joint(a=iid(Uniform(unitinterval),2))",
        ),
    ] {
        let src = format!(
            "d = superpose({line}, weighted(4.0, {square}))\n\
             lp = logdensityof(d, record(a=[0.25,0.75]))"
        );
        let reason = refusal(&src);
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "{reason}"
        );
    }
}

#[test]
fn a_superposition_of_different_dimensions_refuses() {
    let mixed = "superpose(weighted(0.5, iid(Normal(0.0, 1.0), 2)), \
                 weighted(0.5, Dirichlet(alpha = [1.0, 1.0])))";
    for m in [
        mixed.to_string(),
        "superpose(Uniform(support=stdsimplex(2)), Uniform(cartpow(unitinterval,2)))".to_string(),
        format!("pushfwd(fn(2.0 .* _ .+ 3.0), {mixed})"),
    ] {
        let reason = refusal(&format!("d = {m}\nlp = logdensityof(d, [0.25, 0.75])"));
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "`{m}`: {reason}"
        );
    }
    // Two simplex laws of one length share a reference measure and still lower.
    let same = "superpose(weighted(0.5, Dirichlet(alpha = [1.0, 2.0])), \
                weighted(0.5, Dirichlet(alpha = [2.0, 1.0])))";
    let out = lp(&format!("d = {same}\nlp = logdensityof(d, [0.25, 0.75])"));
    assert!(out.contains("builtin_logdensityof Dirichlet"), "{out}");
}

const SIMPLEX: &str = "D=Dirichlet([1.0,1.0])\n";
const POINT: &str = "[0.25,0.75]";

#[test]
fn a_projection_keeps_exactly_the_selected_factors() {
    // Each retained Dirichlet has density Γ(2)/Γ(1)² = 1. Each sum has density 2.
    for src in [
        "f=fn(get(_,[1]))\nP=pushfwd(f,iid(D,2))",
        "P=pushfwd(fn(get(_,[1])),normalize(iid(D,2)))",
        "P=pushfwd(fn(get(_,[1])),pushfwd(fn(get(_,[1,2])),iid(D,3)))",
    ] {
        for (m, terms) in [("P", 1), ("superpose(P,iid(D,1))", 2)] {
            let out = lp(&format!("{SIMPLEX}{src}\nlp=logdensityof({m},[{POINT}])"));
            assert_eq!(
                out.matches("builtin_logdensityof Dirichlet").count(),
                terms,
                "{out}"
            );
            assert_eq!(out.contains("logsumexp"), terms == 2, "{out}");
        }
    }
    let out = lp(&format!(
        "{SIMPLEX}P=pushfwd(fn(get(_,[\"b\"])),joint(a=Dirac(0.0),b=D))\nlp=logdensityof(superpose(P,joint(b=D)),record(b={POINT}))"
    ));
    assert!(!out.contains("Dirac") && out.contains("logsumexp"), "{out}");
    assert_eq!(
        out.matches("builtin_logdensityof Dirichlet").count(),
        2,
        "{out}"
    );
}

#[test]
fn overlapping_references_must_agree_at_each_factor() {
    for (a, b, point) in [
        (
            "joint(a=pushfwd(fn(get(_,[1])),iid(D,2)))",
            "joint(a=iid(Lebesgue(cartpow(unitinterval,2)),1))",
            "record(a=[[0.25,0.75]])",
        ),
        (
            "iid(pushfwd(neg,D),1)",
            "iid(Lebesgue(cartpow(interval(-1.0,0.0),2)),1)",
            "[[-0.25,-0.75]]",
        ),
        (
            "iid(pushfwd(neg,D),1)",
            "iid(iid(Uniform(interval(-1.0,0.0)),2),1)",
            "[[-0.25,-0.75]]",
        ),
        (
            "pushfwd(fn(get(_,[\"a\"])),joint(a=D,b=iid(Normal(0.0,1.0),2)))",
            "joint(a=iid(Uniform(unitinterval),2))",
            "record(a=[0.25,0.75])",
        ),
        (
            "LKJ(2,1.0)",
            "Lebesgue(cartpow(interval(-1.0,1.0),[2,2]))",
            "eye(2)",
        ),
        (
            "iid(LKJ(2,1.0),2)",
            "iid(Lebesgue(cartpow(interval(-1.0,1.0),[2,2])),2)",
            "[eye(2),eye(2)]",
        ),
        (
            "Uniform(stdsimplex(2))",
            "Uniform(cartpow(unitinterval,2))",
            POINT,
        ),
        (
            "joint(a=D,b=iid(Uniform(unitinterval),2))",
            "joint(a=iid(Uniform(unitinterval),2),b=D)",
            "record(a=[0.25,0.75],b=[0.25,0.75])",
        ),
    ] {
        let reason = refusal(&format!(
            "{SIMPLEX}lp=logdensityof(superpose({a},{b}),{point})"
        ));
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "{reason}"
        );
    }
    // LKJ(2,1) is uniform on the interval (-1,1). Two copies sum to 1.
    let out = lp("lp=logdensityof(superpose(LKJ(2,1.0),LKJ(2,1.0)),eye(2))");
    assert_eq!(out.matches("builtin_logdensityof LKJ").count(), 2, "{out}");
    assert!(out.contains("logsumexp"));
}

#[test]
fn a_reordering_preserves_mass_but_duplication_and_coupling_do_not_drop() {
    let point = format!("[{POINT},{POINT}]");
    let out = lp(&format!(
        "{SIMPLEX}P=pushfwd(fn(get(_,[2,1])),iid(D,2))\nlp=logdensityof(superpose(P,iid(D,2)),{point})"
    ));
    assert!(
        out.contains("logsumexp") && out.contains("Dirichlet"),
        "{out}"
    );
    let duplicate = refusal(&format!(
        "{SIMPLEX}lp=logdensityof(pushfwd(fn(get(_,[1,1])),iid(D,2)),{point})"
    ));
    assert!(duplicate.contains("selects index 1 twice"), "{duplicate}");
    // E[exp(a[1] b)] = exp(1/32), not 1. Integration is unsupported.
    let coupled = refusal(&format!(
        "{SIMPLEX}M=weighted(r -> exp(r.a[1]*r.b),joint(a=D,b=Normal(0.0,1.0)))\nlp=logdensityof(pushfwd(fn(get(_,[\"a\"])),M),record(a={POINT}))"
    ));
    assert!(
        coupled.contains("structural projection") && coupled.contains("got \x60weighted\x60"),
        "{coupled}"
    );
}

#[test]
fn the_posterior_uses_the_prior_reference() {
    let model = "p ~ Dirichlet([1.0,1.0])\ny ~ Normal(p[1],1.0)\nprior=lawof(record(p=p))\nK=kernelof(record(y=y),p=p)\nL=likelihoodof(K,record(y=0.5))\npost=bayesupdate(L,prior)\n";
    let mismatch = refusal(&format!(
        "{model}u ~ Uniform(cartpow(unitinterval,2))\nF=weighted(4.0,lawof(record(p=u)))\nlp=logdensityof(superpose(post,F),record(p={POINT}))"
    ));
    assert!(
        mismatch.contains("no common reference: the references disagree on the overlap"),
        "{mismatch}"
    );
    // φ(1/4) exp(-1/4) = exp(-9/32)/sqrt(2π). Only p[1] is free.
    let out = common::strip_meta(&lp(&format!(
        "{model}lp=logdensityof(pushfwd(r -> record(p=exp.(r.p)),post),record(p=exp.({POINT})))"
    )));
    assert!(
        out.contains("Normal")
            && out.contains("Dirichlet")
            && out.contains("(indicesof (zeros 1))"),
        "{out}"
    );
    // The Gaussian score is unchanged at 1/4 and 3/4. The uniform term
    // contributes zero at 1/4 and one at 3/4.
    for x in ["0.25", "0.75"] {
        let out = common::strip_meta(&lp(&format!(
            "U=Uniform(unitinterval)\nS=superpose(Dirac(0.25),U)\nmu=elementof(reals)\nL=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)\nP=joint(mu=S)\npost=bayesupdate(L,P)\nlp=logdensityof(superpose(post,joint(mu=U)),record(mu={x}))"
        )));
        assert!(
            out.contains("Normal") && out.contains("Dirac") && out.matches("iszero").count() >= 2,
            "{out}"
        );
    }
}

const MIX: &str = "A=Dirac(0.25)\nU=Uniform(unitinterval)\nS=superpose(A,U)\n";

#[test]
fn mixed_products_gate_only_the_strata_missing_from_a_summand() {
    // At 1/4 the uniform summand gives zero. Away from the atom it adds one.
    for (m, x) in [
        ("superpose(joint(mu=S),joint(mu=U))", "record(mu=0.25)"),
        (
            "superpose(relabel(joint(S),[\"mu\"]),relabel(joint(U),[\"mu\"]))",
            "record(mu=0.75)",
        ),
        ("superpose(iid(S,2),iid(U,2))", "[0.25,0.75]"),
        (
            "superpose(joint(a=S,b=N),joint(a=U,b=N))",
            "record(a=0.25,b=0.0)",
        ),
    ] {
        let out = lp(&format!("{MIX}N=Normal(0.0,1.0)\nlp=logdensityof({m},{x})"));
        assert!(
            out.matches("iszero").count() >= 2 && out.contains("logsumexp"),
            "{out}"
        );
    }
    // A missing coordinate excludes a whole correlated term. The Gaussian
    // remains intact and gives 1/(2π sqrt(1 - 0.6²)) = 5/(8π) at the origin.
    let out = lp(&format!(
        "{MIX}V=rowstack([[1.0,0.6],[0.6,1.0]])\nG=relabel(MvNormal([0.0,0.0],V),[\"a\",\"b\"])\nlp=logdensityof(superpose(joint(a=A,b=U),G),record(a=0.25,b=0.5))"
    ));
    assert!(
        out.contains("MvNormal") && out.contains("iszero") && out.contains("ifelse"),
        "{out}"
    );
    let out = lp(&format!(
        "{MIX}lp=logdensityof(superpose(joint(A,Dirac(0.75)),Uniform(stdsimplex(2))),{POINT})"
    ));
    assert_eq!(out.matches("iszero").count(), 2, "{out}");
    // The box has area four and misses the entire simplex.
    let out = lp(
        "lp=logdensityof(superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2))),[3.0,3.0])",
    );
    assert_eq!(
        out.matches("builtin_logdensityof Uniform").count(),
        2,
        "{out}"
    );
}

#[test]
fn flatten_before_combining_at_the_crossing() {
    let source = "P=joint(a=A,b=U)\nQ=joint(a=U,b=A)\nH=relabel(pushfwd(x -> 5.0 .* x,Uniform(stdsimplex(2))),[\"a\",\"b\"])\n";
    for parts in [
        "P,Q",
        "superpose(P,Q),H",
        "superpose(P,H),Q",
        "superpose(Q,H),P",
        "P,Q,H",
    ] {
        let out = lp(&format!(
            "{MIX}{source}lp=logdensityof(superpose({parts}),record(a=0.25,b=0.25))"
        ));
        // Both atom lines have density zero at the crossing.
        assert_eq!(out.matches("logsumexp").count(), 1, "{out}");
        assert!(out.matches("iszero").count() >= 2, "{out}");
    }
}

#[test]
fn keep_the_kernel_locations_after_application() {
    let src = "z=elementof(booleans)\nK=functionof(superpose(Dirac(ifelse(z,0.25,0.75)),Uniform(unitinterval)),z)\n";
    for argument in ["true", "false"] {
        let out = lp(&format!("{src}lp=logdensityof(K({argument}),0.75)"));
        // The uniform part is absent at both possible locations.
        assert!(out.matches("iszero").count() >= 2, "{out}");
    }
    let out = lp("n=elementof(integers)\nK=functionof(Dirac(n),n)\nlp=logdensityof(K(2),2)");
    assert!(out.contains("Dirac") && !out.contains("iszero"), "{out}");
    let why = refusal(
        "mu=elementof(reals)\nL=likelihoodof(functionof(superpose(Dirac(mu),Uniform(unitinterval)),mu),0.25)\nlp=logdensityof(L,record(mu=0.5))",
    );
    assert!(why.contains("no density exists"), "{why}");
}

#[test]
fn scaled_mixed_laws_apply_volume_on_each_continuous_factor() {
    for x in ["0.5", "1.5"] {
        // A scales to a point of mass one. U scales to density 1/2.
        let out = lp(&format!("{MIX}lp=logdensityof(pushfwd(x -> 2.0*x,S),{x})"));
        assert!(
            out.contains("ifelse") && out.contains("log") && out.contains("Dirac"),
            "{out}"
        );
        // The second uniform contributes a further 1/2 in both cases.
        let out = lp(&format!(
            "{MIX}lp=logdensityof(locscale(joint(S,U),[0.0,0.0],2.0 .* eye(2)),[{x},1.0])"
        ));
        assert!(
            out.contains("Dirac")
                && !out.contains("logabsdet")
                && out.matches("builtin_logdensityof Uniform").count() == 2,
            "{out}"
        );
    }
}

#[test]
fn the_bernoulli_success_likelihood_uses_only_the_first_coordinate() {
    // L(p) = exp(-p[1]), hence P(p[1]<1/2) = (1-exp(-1/2))/(1-exp(-1)).
    let model = "p ~ Uniform(stdsimplex(2))
y ~ Bernoulli(densityof(pushfwd(x -> exp.(x), Uniform(stdsimplex(2))), exp.(p)))
prior=lawof(record(p=p))
K=kernelof(record(y=y),p=p)
L=likelihoodof(K,record(y=true))
post=bayesupdate(L,prior)";
    let out = common::strip_meta(&lp(&format!(
        "{model}\nlp=logdensityof(post,record(p={POINT}))"
    )));
    assert!(
        out.contains("Bernoulli") && out.contains("(indicesof (zeros 1))"),
        "{out}"
    );
}

#[test]
fn weighting_truncation_and_normalization_keep_the_point_in_the_reference() {
    let model = "mu=elementof(reals)\nL=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)";
    for m in [
        "superpose(weighted(0.0,A),U)",
        "truncate(S,interval(0.5,1.0))",
        "normalize(S)",
    ] {
        // At the point the second summand contributes zero in both paths.
        // The first contributes 0, 0, 1/2, times φ(1/4) after updating.
        let prior = lp(&format!("{MIX}lp=logdensityof(superpose({m},U),0.25)"));
        let posterior = lp(&format!(
            "{MIX}{model}\nP=joint(mu={m})\npost=bayesupdate(L,P)\nlp=logdensityof(superpose(post,joint(mu=U)),record(mu=0.25))"
        ));
        for out in [prior, posterior] {
            assert!(
                out.contains("iszero") && out.contains("ifelse") && out.contains("Dirac"),
                "{out}"
            );
        }
    }
}
