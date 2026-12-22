//! Determiniser lowering of reified-kernel *applications* — `k(input)` where
//! `k = kernelof(...)`. The measure is a `%call(User(k), [input])` node; the
//! reduction substitutes `input`'s fields into the kernel body, yielding the
//! underlying law the existing density rules already lower.
use flatppl_determinizer::determinize;

fn parse_infer(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    m
}

#[test]
fn kernel_application_over_fixed_input_lowers_to_builtin_logdensityof() {
    // A kernel whose ONLY stochastic ancestor is the boundary input `mu`.
    // Applying it at `mu = 1.5` fully pins the law → a plain `Normal(1.5, 2.0)`
    // that `build_density_term` turns into one `builtin_logdensityof`.
    let src = "\
mu = elementof(reals)
y = draw(Normal(mu = mu, sigma = 2.0))
k = kernelof(y, mu = mu)
dist = k(mu = 1.5)
lp = logdensityof(dist, 0.7)";
    let pir = flatppl_flatpir::write(&determinize(&parse_infer(src)).expect("must lower"));
    assert!(pir.contains("builtin_logdensityof"), "got:\n{pir}");
    assert!(
        pir.contains("(record (%field mu 1.5) (%field sigma 2.0))")
            || pir.contains("(%field sigma 2.0)"),
        "kernel body's Normal(mu=1.5, sigma=2.0) must survive reduction; got:\n{pir}"
    );
}

#[test]
fn non_kernel_user_call_does_not_reduce() {
    // `f` is a plain function, not a kernel → application must NOT be treated
    // as a measure; the query refuses (a function is not a measure).
    let src = "\
f = x -> x + 1.0
z = f(2.0)
lp = logdensityof(z, 0.5)";
    let err = determinize(&parse_infer(src)).expect_err("a function value is not a measure");
    assert!(
        format!("{err:?}").contains("primitive measure"),
        "got: {err:?}"
    );
}

#[test]
fn kernel_marginalizing_internal_stochastic_refuses() {
    // `k = kernelof(y, mu = mu)` bounds ONLY `mu`; `sigma` traces to a stochastic
    // `s ~ Exponential`, an internal latent the kernel would have to marginalize.
    // Applying `k` at `mu = 1.5` reduces the body to `Normal(mu = 1.5, sigma = s)`,
    // whose density still depends on the unpinned latent `s` — a kchain-style
    // marginal over an internal stochastic latent → intractable per §06 "Density
    // of composed measures". The determiniser must REFUSE, never emit a
    // `builtin_logdensityof(Normal, record(mu = 1.5, sigma = (%ref self s)), v)`
    // that silently treats the latent as a fixed kwarg.
    //
    // CHARACTERIZATION TEST (not RED→GREEN): the invariant already holds without
    // any dedicated guard. `reduce_kernel_application` does substitute only `mu`,
    // so the reduced measure carries `(%ref self s)`, and `build_density_term`
    // does build a `builtin_logdensityof` referencing it — but that emitted
    // density KEEPS the `s = draw(Exponential(1.0))` binding live, so the driver's
    // next `find_measure_node` scan hits the residual `draw` (a `MEASURE_VOCAB`
    // op) and refuses in `apply_rule`'s "no determinization rule for this
    // measure-layer construct" fallthrough — `determinize` returns `Err`, never an
    // `Ok(module)` carrying the mislowered density. This test pins that so a
    // future change to the sweep / dispatch cannot let the marginal escape.
    let src = "\
mu = elementof(reals)
s = draw(Exponential(1.0))
y = draw(Normal(mu = mu, sigma = s))
k = kernelof(y, mu = mu)
dist = k(mu = 1.5)
lp = logdensityof(dist, 0.7)";
    let err =
        determinize(&parse_infer(src)).expect_err("marginal over an internal latent must refuse");
    let msg = format!("{err:?}");
    // Accept the current refuse wording (names the residual stochastic `draw` /
    // measure-layer construct) OR a future sharpened guard message that names the
    // intractable-marginal / stochastic cause directly.
    assert!(
        msg.contains("draw")
            || msg.contains("marginal")
            || msg.contains("stochastic")
            || msg.contains("kchain"),
        "refuse reason must name the intractable-marginal / residual-draw cause; got: {msg}"
    );
}

#[test]
fn functionof_measure_application_lowers() {
    // `functionof(Normal(mu = _m_, sigma = 1.0), arg1 = _arg1_)` reifies a measure
    // to a kernel (spec §04 "Reification to functions and kernels"); applying it
    // at a POSITIONAL argument `0.0` binds that argument to the sole boundary
    // input by position (unlike the kernelof case, where the argument is a
    // `record(...)` bound by field name).
    let src = "\
mk = fn(Normal(mu = _, sigma = 1.0))
dist = mk(0.0)
lp = logdensityof(dist, 0.3)";
    let pir = flatppl_flatpir::write(&determinize(&parse_infer(src)).expect("must lower"));
    assert!(pir.contains("builtin_logdensityof"), "got:\n{pir}");
}

fn lowered(src: &str) -> String {
    let out = determinize(&parse_infer(src)).unwrap_or_else(|e| panic!("{src}\n{e:?}"));
    flatppl_syntax::print(&out)
}

#[test]
fn countable_kernel_outputs_are_points_at_the_input() {
    for (model, value, input, location, other) in [
        ("z ~ Poisson(3.0)", "z", "2", "2", "4"),
        ("z ~ Poisson(3.0)", "z + 1", "2", "2 + 1", "4"),
        ("z ~ Poisson(3.0)\nx ~ lawof(2 * z)", "x", "2", "2 * 2", "5"),
        (
            "z ~ Bernoulli(0.25)\nx ~ lawof(z)",
            "x",
            "true",
            "true",
            "false",
        ),
        (
            "z ~ iid(Poisson(3.0), 2)\nx ~ lawof(z)",
            "x",
            "[1, 2]",
            "[1, 2]",
            "[2, 1]",
        ),
    ] {
        for point in [location, other] {
            let actual = format!(
                "{model}\nK = kernelof({value}, z = z)\nlp = logdensityof(K({input}), {point})"
            );
            let expected = format!("lp = logdensityof(Dirac({location}), {point})");
            assert_eq!(lowered(&actual), lowered(&expected), "{actual}");
        }
    }
    for set in ["integers", "nonnegintegers", "posintegers"] {
        for law in ["lawof(z)", "Dirac(z)"] {
            let src = format!(
                "z = elementof({set})\nK = functionof({law}, z = z)\nlp = logdensityof(K(2), 2)"
            );
            let expected = format!("z = elementof({set})\nlp = logdensityof(Dirac(2), 2)");
            assert_eq!(lowered(&src), lowered(&expected), "{src}");
        }
    }
}

#[test]
fn conditional_record_and_likelihood_omit_the_input_prior() {
    let model = "z ~ Poisson(3.0)\nx ~ lawof(z)\ny ~ Normal(1.0 * z, 1.0)";
    let record = lowered(&format!(
        "{model}\nK = kernelof(record(z = z, y = y), z = z)\n\
         lp = logdensityof(K(2), record(z = 2, y = 0.5))"
    ));
    assert!(
        record.contains("Dirac") && record.contains("Normal"),
        "{record}"
    );
    assert!(!record.contains("Poisson"), "{record}");
    let query = format!(
        "{model}\nL = likelihoodof(kernelof(x, z = z), 2)\nlp = logdensityof(L, record(z = 3))"
    );
    assert_eq!(lowered(&query), lowered("lp = logdensityof(Dirac(3), 2)"));
}

#[test]
fn a_real_point_family_has_no_kernel_density_even_after_a_prior_query() {
    let model = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\nx ~ lawof(z)";
    for query in [
        "K = kernelof(z, z = z)\nlp = logdensityof(K(0.5), 0.5)",
        "K = kernelof(x, x = x)\nlp = logdensityof(K(0.5), 0.5)",
        "K = kernelof(x + 1.0, z = z)\nlp = logdensityof(K(0.5), 1.5)",
        "L = likelihoodof(kernelof(x, z = z), 0.5)\n\
         P = bayesupdate(L, lawof(record(z = z)))\nlp = logdensityof(P, record(z = 0.5))",
        "v ~ iid(Normal(0.0, 1.0), 2)\nK = kernelof(v, v = v)\n\
         lp = logdensityof(K([0.5, 0.6]), [0.5, 0.6])",
    ] {
        let err = determinize(&parse_infer(&format!("{model}\n{query}"))).unwrap_err();
        assert!(
            format!("{err:?}").contains("uncountably"),
            "{query}\n{err:?}"
        );
    }
}

#[test]
fn conditional_sampling_keeps_only_the_remaining_draws() {
    let model = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\nx ~ lawof(z)\ny ~ Normal(x, 1.0)";
    for (kernel, expected) in [
        ("kernelof(x, x = x)", "Dirac(0.5)"),
        ("kernelof(z, z = z)", "Dirac(0.5)"),
        ("kernelof(x + 1.0, z = z)", "Dirac(0.5 + 1.0)"),
        ("kernelof(x, m = m)", "Normal(0.5, 1.0)"),
        ("kernelof(y, z = z)", "Normal(0.5, 1.0)"),
    ] {
        let draw = format!("{model}\nK = {kernel}\nd = rand(K(0.5), rnginit(0))");
        let direct = format!("d = rand({expected}, rnginit(0))");
        assert_eq!(lowered(&draw), lowered(&direct), "{kernel}");
    }
    let score = format!("{model}\nK = kernelof(y, z = z)\nlp = logdensityof(K(0.5), 0.7)");
    assert_eq!(
        lowered(&score),
        lowered("lp = logdensityof(Normal(0.5, 1.0), 0.7)")
    );
}
