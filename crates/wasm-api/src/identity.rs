use crate::derivatives::Request;
use flatppl_graph_hash::Graph;
use serde::Deserialize;

#[derive(Deserialize)]
struct Query {
    #[serde(flatten)]
    model: Request,
    targets: Option<Vec<String>>,
}

/// Hash all terminal computations, or just an ordered selection of targets.
/// Input locations are returned separately so a host can attach its data.
pub fn graph_hash_str(input: &str) -> Result<String, String> {
    let Query { model, targets } =
        serde_json::from_str(input).map_err(|e| format!("graph request: {e}"))?;
    let mut m = flatppl_syntax::parse(&model.source).map_err(|e| e.message)?;
    let path = model.path.as_deref().unwrap_or("model.flatppl");
    let bundle = model
        .resolve_modules(&m, path)
        .map_err(|e| serde_json::json!(e).to_string())?;
    for diagnostic in flatppl_infer::infer_module(&mut m, &bundle, flatppl_infer::Level::Phase) {
        if diagnostic.severity == flatppl_infer::Severity::Error {
            return Err(diagnostic.message);
        }
    }
    let mut graph = Graph::new(&m, &model.source, &bundle, &model.sources);
    let result = if let Some(targets) = targets {
        if targets.is_empty() {
            return Err("select at least one target".into());
        }
        graph.target(&targets.iter().map(String::as_str).collect::<Vec<_>>())?
    } else {
        graph.model()?
    };
    let ports: Vec<_> = result
        .ports
        .iter()
        .map(|p| (&p.importer, &p.source, &p.columns))
        .collect();
    Ok(serde_json::json!({"version":1,"hash":result.digest(),"ports":ports}).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_an_unused_import_does_not_change_the_target() {
        let hash = |other: i32| {
            graph_hash_str(
                &serde_json::json!({
                    "source": "m = load_module(\"m.flatppl\")\ny = exp(m.x)",
                    "sources": {"m.flatppl": format!("x = 2.0\nother = {other}")},
                    "targets": ["y"]
                })
                .to_string(),
            )
            .unwrap()
        };
        assert_eq!(hash(1), hash(2));
    }

    #[test]
    fn repeated_loads_share_the_resolved_instance() {
        let hash = |other: &str| {
            graph_hash_str(&serde_json::json!({
            "source":format!("a=load_module(\"m.flatppl\")\nb=load_module(\"m.flatppl\")\ny=a.x-{other}.x"),
            "sources":{"m.flatppl":"x=exp(2.0)"},
            "targets":["y"]
        }).to_string()).unwrap()
        };
        assert_eq!(hash("a"), hash("b"));
    }

    #[test]
    fn imported_keywords_bind_in_the_defining_module() {
        let hash = |f: &str, args: &str| {
            graph_hash_str(
                &serde_json::json!({
                    "source":format!("m=load_module(\"m.flatppl\")\ny=m.f({args})"),
                    "sources":{"m.flatppl":f},
                    "targets":["y"]
                })
                .to_string(),
            )
            .unwrap()
        };
        let a = hash("f(a,b)=a-b", "a=1,b=2");
        assert_ne!(a, hash("f(b,a)=b-a", "a=1,b=2"));
        assert_eq!(a, hash("f(z,b)=z-b", "z=1,b=2"));
    }
}
