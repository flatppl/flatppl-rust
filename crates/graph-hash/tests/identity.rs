use flatppl_graph_hash::Graph;
use flatppl_infer::{Level, ModuleBundle, infer_module};
use std::collections::HashMap;

fn hash(src: &str, targets: &[&str]) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let bundle = ModuleBundle::new();
    infer_module(&mut m, &bundle, Level::Phase);
    let sources = HashMap::new();
    let mut graph = Graph::new(&m, src, &bundle, &sources);
    if targets.is_empty() {
        graph.model()
    } else {
        graph.target(targets)
    }
    .unwrap()
    .digest()
}

#[test]
fn exact_encoding_and_literals() {
    assert_eq!(
        hash("answer = 2 + 3", &["answer"]),
        "b5c62171acc04f5918abdecb2fbb7269c59b3c78a26e87775d417565a9180b0a"
    );
    assert_eq!(hash("x = 123.4500", &[]), hash("z = 12345e-2", &[]));
    assert_ne!(hash("x = 1.0", &[]), hash("x = 1.000000000000000001", &[]));
    assert_ne!(hash("x = 1", &[]), hash("x = 1.0", &[]));
    assert_ne!(
        hash("x = 1.0\ny = x + 1.0", &["y"]),
        hash("y = 1.0 + 1.0", &["y"])
    );
}

#[test]
fn names_and_layout_do_not_change_edges() {
    let a = "x = elementof(reals)\ny = exp(x) + exp(x)";
    let b = "v = base.add(t, exp(z))\nt = exp(z)\nz = elementof(reals)\n# note";
    let c = "v = t + t\nt = exp(z)\nz = elementof(reals)";
    assert_eq!(hash(a, &[]), hash(b, &[]));
    assert_eq!(hash(a, &["y"]), hash(b, &["v"]));
    assert_ne!(hash(b, &[]), hash(c, &[]));
    let more = format!("{a}\n_unused = sin(x)");
    assert_ne!(hash(a, &[]), hash(&more, &[]));
    assert_eq!(hash(a, &["y"]), hash(&more, &["y"]));
    assert_ne!(
        hash("a ~ Normal(0.0,1.0)\nb = lawof([a,a])", &["b"]),
        hash(
            "a ~ Normal(0.0,1.0)\nc ~ Normal(0.0,1.0)\nb = lawof([a,c])",
            &["b"]
        )
    );
}

#[test]
fn projection_order_and_keyword_wiring() {
    let a = "a = elementof(reals)\nb = elementof(reals)\nf = functionof(a - b)\ny = f(a = 5.0, b = 2.0)";
    let b = "z = elementof(reals)\nb = elementof(reals)\nf = functionof(z - b)\ny = f(b = 2.0, z = 5.0)";
    assert_eq!(hash(a, &["y"]), hash(b, &["y"]));
    assert_ne!(
        hash(a, &["y"]),
        hash(&a.replace("a - b)", "a - b, a, b)"), &["y"])
    );
    assert_ne!(hash(a, &["y", "f"]), hash(a, &["f", "y"]));
    assert_ne!(
        hash("x = record(k=1,l=2)", &[]),
        hash("x = record(l=2,k=1)", &[])
    );
}

#[test]
fn terminal_order_and_symmetric_uses() {
    let terms = ["a = exp(x)", "b = exp(y)", "c = sin(x)"];
    let mut results = std::collections::HashSet::new();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let ops = order.map(|n| terms[n]).join("\n");
        results.insert(hash(
            &format!("x = elementof(reals)\ny = elementof(reals)\n{ops}"),
            &[],
        ));
    }
    assert_eq!(results.len(), 1);
    let base = "p = Normal(0.0,1.0)\na ~ p\nb ~ p\nc ~ p\nd ~ p";
    let cycle = format!("{base}\nw = a-b\nx = b-c\ny = c-d\nz = d-a");
    let pairs = format!("{base}\nw = a-b\nx = b-a\ny = c-d\nz = d-c");
    assert_ne!(hash(&cycle, &[]), hash(&pairs, &[]));
    assert_eq!(
        hash(&cycle, &[]),
        hash(&format!("{base}\ny = c-d\nx = b-c\nw = a-b\nz = d-a"), &[])
    );
}

#[test]
fn aggregate_binders_are_local() {
    let source = "a = [1.0, 2.0]\nx[.i] := a[.i]";
    assert_eq!(hash(source, &[]), hash(&source.replace(".i", ".j"), &[]));
}

#[test]
fn a_port_tracks_only_the_requested_columns() {
    let src = "x = load_data(\"a.csv\",cartpow(cartprod(x=reals,y=reals),2))\na=x.x\nb=x.y";
    let mut m = flatppl_syntax::parse(src).unwrap();
    let bundle = ModuleBundle::new();
    infer_module(&mut m, &bundle, Level::Phase);
    let sources = HashMap::new();
    let mut graph = Graph::new(&m, src, &bundle, &sources);
    let one = graph.target(&["a"]).unwrap();
    assert_eq!(one.ports[0].columns, ["x"]);
    assert_eq!(one.digest(), hash(&src.replace("a.csv", "b.csv"), &["a"]));
    assert_eq!(
        graph.target(&["b", "a"]).unwrap().ports[0].columns,
        ["x", "y"]
    );
    assert!(
        graph.target(&["a", "x"]).unwrap().ports[0]
            .columns
            .is_empty()
    );
}

#[test]
fn splats_preserve_the_projection_and_its_wiring() {
    let y = |params: &str, call: &str| {
        hash(
            &format!("r=record(a=1,b=2)\nt=(1,2)\n{params}\ny=f({call})"),
            &["y"],
        )
    };
    let f = "f(a,b)=a-b";
    assert_ne!(y(f, "r"), y("f(b,a)=b-a", "r"));
    assert_eq!(y(f, "r"), y(f, "a=r.a,b=r.b"));
    assert_eq!(y(f, "t"), y(f, "t[1],t[2]"));
    assert_eq!(y(f, "1,2"), y(f, "b=2,a=1"));
    assert_ne!(y(f, "r"), y(f, "1,2"));
    let projected =
        |params: &str| hash(&format!("{params}\nr=record(g=f)\ny=r.g(a=1,b=2)"), &["y"]);
    assert_ne!(projected(f), projected("f(b,a)=b-a"));
}

#[test]
fn alias_roots_and_observable_derivative_labels() {
    assert_eq!(hash("x=2.0", &[]), hash("x=2.0\na=x", &[]));
    assert_eq!(hash("x=2.0", &["x"]), hash("x=2.0\na=x", &["a"]));
    let grad = "x=2.0\nz=3.0\ny=gradient(x*z,a=x,b=z).a";
    assert_ne!(
        hash(grad, &["y"]),
        hash(&grad.replace("a=x,b=z", "b=x,a=z"), &["y"])
    );
}
