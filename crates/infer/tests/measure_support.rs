//! Spec §11: "for a measure-valued node [the value-set slot] is the measure's
//! support". Draws, `lawof` over draws and records of draws, and the posterior
//! of a record prior carry the §08 supports of the distributions they draw from.

use flatppl_core::Module;

fn infer(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    module
}

fn support(module: &mut Module, name: &str) -> String {
    let symbol = module.intern(name);
    let rhs = module.binding(module.binding_by_name(symbol).unwrap()).rhs;
    let set = module.valueset_of(rhs).expect("a value set").clone();
    module.display_valueset(&set)
}

const MODEL: &str = r#"
theta ~ Normal(mu = 0.0, sigma = 1.0)
s ~ Exponential(rate = 1.0)
p ~ Beta(2.0, 3.0)
w ~ Dirichlet(alpha = [1.0, 1.0, 1.0])
y ~ Normal(mu = theta, sigma = s)
scale = lawof(s)
weights = lawof(w)
prior = lawof(record(theta = theta, s = s, p = p, w = w))
literal = lawof((theta = theta, s = s))
forward = kernelof(record(y = y), theta = theta, s = s, p = p, w = w)
L = likelihoodof(forward, record(y = 1.0))
posterior = bayesupdate(L, prior)
"#;

#[test]
fn long_decimal_endpoints_keep_the_interval() {
    let mut m = infer(
        "x = elementof(interval(0.0, 3.14159265358979323846))
         sigma ~ Uniform(interval(0.1, 3.14159265358979323846))
         theta ~ Uniform(interval(0.0, 6.283185307179586476925))
         prior = lawof(record(theta = theta))",
    );
    let pi = std::f64::consts::PI;
    let tau = std::f64::consts::TAU;
    assert_eq!(support(&mut m, "x"), format!("interval(0, {pi})"));
    assert_eq!(support(&mut m, "sigma"), format!("interval(0.1, {pi})"));
    assert_eq!(
        support(&mut m, "prior"),
        format!("cartprod(theta = interval(0, {tau}))")
    );
}

#[test]
fn draws_carry_their_distribution_supports() {
    let mut module = infer(MODEL);
    assert_eq!(support(&mut module, "theta"), "reals");
    assert_eq!(support(&mut module, "s"), "nonnegreals");
    assert_eq!(support(&mut module, "p"), "unitinterval");
    assert_eq!(support(&mut module, "w"), "stdsimplex(3)");
}

#[test]
fn lawof_a_draw_is_its_support() {
    let mut module = infer(MODEL);
    assert_eq!(support(&mut module, "scale"), "nonnegreals");
    assert_eq!(support(&mut module, "weights"), "stdsimplex(3)");
}

#[test]
fn a_record_prior_is_the_product_of_its_field_supports() {
    let mut module = infer(MODEL);
    assert_eq!(
        support(&mut module, "prior"),
        "cartprod(theta = reals, s = nonnegreals, p = unitinterval, w = stdsimplex(3))"
    );
    assert_eq!(
        support(&mut module, "literal"),
        "cartprod(theta = reals, s = nonnegreals)"
    );
}

#[test]
fn a_posterior_keeps_its_prior_support() {
    let mut module = infer(MODEL);
    assert_eq!(
        support(&mut module, "posterior"),
        "cartprod(theta = reals, s = nonnegreals, p = unitinterval, w = stdsimplex(3))"
    );
}

const COMBINATORS: &str = r#"
a = Exponential(rate = 1.0)
b = Beta(2.0, 3.0)
named = joint(x = a, y = b)
rows = iid(named, 3)
positional = joint(a, b)
records = joint(named, joint(z = Dirichlet(alpha = [1.0, 1.0])))
sum = superpose(a, LogNormal(mu = 0.0, sigma = 1.0))
labelled = relabel(iid(a, 2), ["p", "q"])
point = Dirac(value = 2.0)
"#;

#[test]
fn products_and_sums_combine_their_component_supports() {
    let mut module = infer(COMBINATORS);
    assert_eq!(
        support(&mut module, "named"),
        "cartprod(x = nonnegreals, y = unitinterval)"
    );
    assert_eq!(
        support(&mut module, "rows"),
        "cartpow(cartprod(x = nonnegreals, y = unitinterval), 3)"
    );
    assert_eq!(
        support(&mut module, "positional"),
        "cartprod(nonnegreals, unitinterval)"
    );
    assert_eq!(
        support(&mut module, "records"),
        "cartprod(x = nonnegreals, y = unitinterval, z = stdsimplex(2))"
    );
    // nonnegreals ∪ posreals.
    assert_eq!(support(&mut module, "sum"), "nonnegreals");
}

#[test]
fn relabel_and_dirac_keep_their_argument_sets() {
    let mut module = infer(COMBINATORS);
    // §04 "Interface adaptation": the relabelled iid pair is a record of the two
    // entries, each keeping its set.
    assert_eq!(
        support(&mut module, "labelled"),
        "cartprod(p = nonnegreals, q = nonnegreals)"
    );
    assert_eq!(support(&mut module, "point"), "interval(2, 2)");
}

const CHAINS: &str = r#"
K(t) = LogNormal(mu = t, sigma = 1.0)
chain = jointchain(Normal(mu = 0.0, sigma = 1.0), K)
R(r) = Exponential(rate = exp(r.a))
named = jointchain(a = Normal(mu = 0.0, sigma = 1.0), b = R)
step(s) = Gamma(shape = s + 1.0, rate = 1.0)
trajectory = markovchain(step, 1.0, 4)
mixture = ksuperpose(Exponential, [0.3, 0.7], rate = [1.0, 2.0])
"#;

#[test]
fn jointchain_composes_its_kernels_output_supports() {
    let mut module = infer(CHAINS);
    assert_eq!(support(&mut module, "chain"), "cartprod(reals, posreals)");
    assert_eq!(
        support(&mut module, "named"),
        "cartprod(a = reals, b = nonnegreals)"
    );
}

#[test]
fn markovchain_repeats_its_kernels_output_support() {
    let mut module = infer(CHAINS);
    assert_eq!(
        support(&mut module, "trajectory"),
        "cartpow(nonnegreals, 4)"
    );
}

#[test]
fn ksuperpose_keeps_its_kernels_output_support() {
    let mut module = infer(CHAINS);
    assert_eq!(support(&mut module, "mixture"), "nonnegreals");
}

const TRUNCATIONS: &str = r#"
below = truncate(Exponential(rate = 1.0), interval(-1.0, 2.0))
above = truncate(Normal(mu = 0.0, sigma = 1.0), interval(0.0, inf))
vector = truncate(iid(Exponential(rate = 1.0), 2), cartpow(interval(-1.0, 3.0), 2))
"#;

#[test]
fn iid_repeats_the_cell_support_over_every_size_axis() {
    let mut m = infer(
        r#"
x ~ iid(Exponential(1.0), [2,3])
y ~ Normal(0.0, x[1,1])
P = lawof((x = x))
L = likelihoodof(kernelof(y, x = x), 0.1)
posterior = bayesupdate(L, P)
d = iid(Dirichlet([1.0,1.0,1.0]), [2,3])
"#,
    );
    let matrix = "cartpow(cartpow(nonnegreals, 3), 2)";
    assert_eq!(support(&mut m, "x"), matrix);
    for name in ["P", "posterior"] {
        assert_eq!(support(&mut m, name), format!("cartprod(x = {matrix})"));
    }
    assert_eq!(
        support(&mut m, "d"),
        "cartpow(cartpow(stdsimplex(3), 3), 2)"
    );
}

#[test]
fn truncate_intersects_interval_supports() {
    let mut module = infer(TRUNCATIONS);
    assert_eq!(support(&mut module, "below"), "interval(0, 2)");
    assert_eq!(support(&mut module, "above"), "interval(0, inf)");
    assert_eq!(support(&mut module, "vector"), "cartpow(interval(0, 3), 2)");
}

#[test]
fn broadcasts_keep_the_cell_set_for_named_and_inline_heads() {
    let inputs = r#"
r = [1.0, 2.0, 3.0]
p = [0.2, 0.5, 0.7]
n = [3, 4, 5]
ts ~ iid(Normal(0.0, 1.0), 3)
us ~ iid(Exponential(1.0), 3)
K(x) = Exponential(x)
Alias = Exponential
f(x) = sqrt(x)
g(x) = exp(x)
"#;
    for (binding, set) in [
        ("x ~ Exponential.(r)", "nonnegreals"),
        ("x ~ broadcast(Exponential, r)", "nonnegreals"),
        ("x ~ broadcast(Exponential, rate = r)", "nonnegreals"),
        ("x ~ Gamma.(r, 1.0)", "nonnegreals"),
        ("x ~ Weibull.(r, 1.0)", "nonnegreals"),
        ("x ~ ChiSquared.(r)", "nonnegreals"),
        ("x ~ Rayleigh.(r)", "nonnegreals"),
        ("x ~ broadcast(fn(Exponential(_)), r)", "nonnegreals"),
        ("x ~ K.(r)", "nonnegreals"),
        ("x ~ broadcast(Alias, r)", "nonnegreals"),
        ("x ~ Normal.(0.0, r)", "reals"),
        ("x ~ InverseGamma.(r, 1.0)", "posreals"),
        ("x ~ LogNormal.(r, 1.0)", "posreals"),
        ("x ~ Pareto.(r, 1.0)", "posreals"),
        ("x ~ Beta.(r, 1.0)", "unitinterval"),
        ("x ~ Poisson.(r)", "nonnegintegers"),
        ("x ~ Binomial.(n, p)", "nonnegintegers"),
        ("x ~ Geometric.(p)", "nonnegintegers"),
        ("x ~ NegativeBinomial.(r, p)", "nonnegintegers"),
        ("x ~ Bernoulli.(p)", "booleans"),
        ("x = exp.(ts)", "posreals"),
        ("x = exp.(r)", "posreals"),
        ("x = broadcast(exp, r)", "posreals"),
        ("x = broadcast(fn(exp(_)), ts)", "posreals"),
        ("x = g.(ts)", "posreals"),
        ("x = abs.(ts)", "nonnegreals"),
        ("x = sqrt.(us)", "nonnegreals"),
        ("x = sqrt.(r)", "nonnegreals"),
        ("x = broadcast(f, r)", "nonnegreals"),
        ("x = softplus.(ts)", "nonnegreals"),
        ("x = Exponential.(r)", "nonnegreals"),
    ] {
        let mut module = infer(&format!("{inputs}{binding}"));
        assert_eq!(
            support(&mut module, "x"),
            format!("cartpow({set}, 3)"),
            "{binding}"
        );
    }
}

#[test]
fn broadcasts_lift_the_cell_set_over_the_result_axes() {
    let mut module = infer(
        r#"
rates = elementof(cartpow(posreals, [2, 3]))
z = elementof(cartpow(complexes, 3))
matrix = exp.(rates)
draws ~ Exponential.(rates)
scalar = broadcast(exp, 1.0)
complex_values = broadcast(exp, x = z)
"#,
    );
    for (name, set) in [
        ("matrix", "cartpow(cartpow(posreals, 3), 2)"),
        ("draws", "cartpow(cartpow(nonnegreals, 3), 2)"),
        ("scalar", "posreals"),
        ("complex_values", "cartpow(complexes, 3)"),
    ] {
        assert_eq!(support(&mut module, name), set, "{name}");
    }
}

#[test]
fn vector_cells_keep_the_length_of_the_parameter_inside_each_batch() {
    use flatppl_core::{Dim, Type};

    for (law, cell) in [
        ("Dirichlet.(a)", "stdsimplex(3)"),
        ("broadcast(Dirichlet, alpha = a)", "stdsimplex(3)"),
        ("Multinomial.([1, 2], a)", "cartpow(nonnegintegers, 3)"),
    ] {
        let mut m = infer(&format!("a = [[0.2,0.3,0.5],[0.2,0.3,0.5]]\nx ~ {law}"));
        assert_eq!(support(&mut m, "x"), format!("cartpow({cell}, 2)"), "{law}");
        let x = m.intern("x");
        let rhs = m.binding(m.binding_by_name(x).unwrap()).rhs;
        let Some(Type::Array { elem, .. }) = m.type_of(rhs) else {
            panic!("expected an array for {law}");
        };
        assert!(
            matches!(elem.as_ref(), Type::Array { shape, .. } if **shape == [Dim::Static(3)]),
            "{law}: {elem:?}"
        );
    }
}

#[test]
fn a_broadcast_module_law_repeats_its_cell_support() {
    let mut module = infer(
        "hepphys = standard_module(\"particle-physics\", \"0.1\")\n\
         y = broadcast(hepphys.ContinuedPoisson, [2.0, 3.0])\n",
    );
    assert_eq!(support(&mut module, "y"), "cartpow(nonnegreals, 2)");
}

/// The posterior's support picks a sampler's coordinates, so a scale drawn from a
/// broadcast constructor must stay nonnegative there.
#[test]
fn a_posterior_keeps_its_broadcast_prior_support() {
    for prior in [
        "Exponential.([1.0, 2.0])",
        "broadcast(r -> Exponential(r), [1.0, 2.0])",
    ] {
        let mut module = infer(&format!(
            "s ~ {prior}\n\
             y ~ Normal.(0.0, s)\n\
             prior = lawof(record(s = s))\n\
             L = likelihoodof(kernelof(record(y = y), s = s), record(y = [0.1, -0.5]))\n\
             posterior = bayesupdate(L, prior)\n"
        ));
        for name in ["prior", "posterior"] {
            assert_eq!(
                support(&mut module, name),
                "cartprod(s = cartpow(nonnegreals, 2))",
                "{name} over {prior}"
            );
        }
    }
}

#[test]
fn no_collection_preserves_the_whole_cell() {
    for (call, expected) in [
        (
            "broadcast(Uniform, cartpow(unitinterval, 2))",
            "cartpow(unitinterval, 2)",
        ),
        ("broadcast(eye, 2)", "cartpow(cartpow(reals, 2), 2)"),
        ("eye.(3)", "cartpow(cartpow(reals, 3), 3)"),
        ("broadcast(onehot, 2, 3)", "cartpow(reals, 3)"),
        ("broadcast(linspace, 0.0, 1.0, 3)", "cartpow(reals, 3)"),
        (
            "broadcast(fn(iid(Normal(_, 1.0), 3)), 0.0)",
            "cartpow(reals, 3)",
        ),
        (
            "broadcast(fn(Dirichlet([_, 1.0, 1.0])), 2.0)",
            "stdsimplex(3)",
        ),
        (
            "broadcast(fn(iid(Exponential(_), 3)), 1.0)",
            "cartpow(nonnegreals, 3)",
        ),
    ] {
        let mut m = infer(&format!("x = {call}"));
        assert_eq!(support(&mut m, "x"), expected, "{call}");
    }
    let mut m = infer("f = fn(eye(_))\na = f(2)\nb = broadcast(fn(eye(_)), 2)");
    assert_eq!(support(&mut m, "b"), support(&mut m, "a"));
}

#[test]
fn callable_broadcasts_share_the_direct_cell_rule() {
    for call in [
        "broadcasted(Exponential)(v)",
        "broadcasted(r -> Exponential(r))(v)",
        "B(v)",
    ] {
        let mut m = infer(&format!(
            "B = broadcasted(Exponential)\nv = [1.0,2.0]\nx = {call}"
        ));
        assert_eq!(support(&mut m, "x"), "cartpow(nonnegreals, 2)", "{call}");
    }
    for op in ["gamma", "log2", "log10", "probit"] {
        let mut m = infer(&format!(
            "v = [0.2,0.3]\nA = {op}\nx = {op}.(v)\ny = broadcast(A, v)"
        ));
        for name in ["x", "y"] {
            assert_eq!(support(&mut m, name), "cartpow(reals, 2)", "{op}");
        }
    }
    for op in ["div", "mod"] {
        let mut m = infer(&format!("A = {op}\nx = broadcast(A, [5,7], 2)"));
        assert_eq!(support(&mut m, "x"), "cartpow(integers, 2)", "{op}");
    }
    let mut m = infer("x = softmax.([[1.0,2.0],[3.0,4.0]])\ny = linspace.([0.0,0.2],1.0,3)");
    assert_eq!(support(&mut m, "x"), "cartpow(stdsimplex(2), 2)");
    assert_eq!(support(&mut m, "y"), "cartpow(cartpow(reals, 3), 2)");
}

#[test]
fn aliases_and_axis_free_calls_keep_the_ordinary_result() {
    let mut m = infer(
        "A = softmax\nB = A\ny = B([0.0,1.0])\nE = Exponential\nx = E.(1.0)\nz = broadcast(Exponential,rate = 1.0)\nd = Exponential(1.0)",
    );
    assert_eq!(support(&mut m, "y"), "stdsimplex(2)");
    let mut ty = |name| {
        let name = m.intern(name);
        m.type_of(m.binding(m.binding_by_name(name).unwrap()).rhs)
            .unwrap()
            .clone()
    };
    let distribution = ty("d");
    assert_eq!(ty("x"), distribution);
    assert_eq!(ty("z"), distribution);
}

#[test]
fn a_deferred_broadcast_cell_preserves_the_outer_axes() {
    use flatppl_core::{Dim, Node, Type};

    for expr in [
        "exp.(B ./ (t .* t))",
        "broadcast(exp, B ./ (t .* t))",
        "broadcasted(exp)(B ./ (t .* t))",
        "sqrt.(B ./ (t .* t))",
        "F.(B ./ (t .* t))",
    ] {
        let m = infer(&format!(
            "A = addaxes([1.0,2.0],0,1)
             B = rowstack([[1.0,2.0],[3.0,4.0]])
             F = exp
             f(t) = (A ./ t) .* {expr}
             y = f(1.0)"
        ));
        let (_, f) = m
            .bindings()
            .find(|(_, b)| m.resolve(b.name) == "f")
            .unwrap();
        let Node::Call(call) = m.node(f.rhs) else {
            panic!("expected a reified function");
        };
        assert!(
            matches!(m.type_of(call.args[0]), Some(Type::Array { shape, .. })
            if **shape == [Dim::Static(2), Dim::Static(2)]),
            "{expr}"
        );
    }
}

#[test]
fn a_singleton_axis_can_expand_at_application() {
    for scale in ["t", "sqrt.([1.0, 2.0] .* (t .* t))"] {
        let arg = if scale == "t" { "[1.0, 2.0]" } else { "1.0" };
        let mut m = infer(&format!(
            "K(t) = Normal.([0.0], {scale})
             law = K({arg})
             s = logdensityof(law, [0.5, 1.5])"
        ));
        assert_eq!(support(&mut m, "law"), "cartpow(reals, 2)");
    }
    infer("f(t) = logdensityof(Normal.([0.0], t), [0.5, 1.5])\ns = f([1.0, 2.0])");
}

#[test]
fn unresolved_broadcast_axes_do_not_imply_a_single_cell() {
    for source in ["y = external(anything)", "y ~ Dirac.([1.0, 5.0])"] {
        let mut m = infer(&format!(
            "{source}
             e = exp.(y)
             q = broadcast(exp, y)
             t = broadcasted(exp)(y)
             B = broadcasted(Exponential)
             p = B(rate = y)
             w ~ p
             P = lawof(record(w = w))
             K = v -> Exponential.(v)
             u ~ K(y)"
        ));
        for name in ["e", "q", "t", "p", "w", "P", "u"] {
            assert_eq!(support(&mut m, name), "unknown", "{source}: {name}");
        }
    }
    let mut m = infer("y = external(anything)\nr = broadcast(eye, y)");
    assert_eq!(support(&mut m, "r"), "unknown");
}

#[test]
fn broadcast_lambda_axes_resolve_at_application() {
    let mut m = infer("f = v -> exp.(v)\na = f(1.0)\nb = f([1.0, 2.0])");
    let f = m.intern("f");
    let rhs = m.binding(m.binding_by_name(f).unwrap()).rhs;
    let flatppl_core::Node::Call(call) = m.node(rhs) else {
        panic!("expected a reified function");
    };
    assert_eq!(
        m.valueset_of(call.args[0]),
        Some(&flatppl_core::ValueSet::Unknown)
    );
    assert_eq!(support(&mut m, "a"), "posreals");
    assert_eq!(support(&mut m, "b"), "cartpow(posreals, 2)");
}
