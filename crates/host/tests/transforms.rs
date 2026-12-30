use flatppl_host::{Context, DerivativeMode, EmitOptions};
use serde_json::json;

#[test]
fn transformed_density_runs_model_checks_inside_its_chart() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let query = context.parse(
        "s = standard_module(\"special-functions\", \"0.1\")\n\
         x = elementof(posreals)\ninputs = x\noutputs = log(s.gammaincc(1.0, x - 2.0))",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let raw = query.compile(&options)?;
    let free = context
        .transform(&query, true)?
        .unconstrained
        .compile(&options)?;
    let codes = raw.runtime_status.unwrap().codes;
    assert!(codes.contains(&12));
    assert_eq!(free.runtime_status.unwrap().codes, codes);
    // Both the floating-point score and its integer status use the chart
    // predicate, so an out-of-chart proposal cannot report a model error.
    let returned = free
        .stablehlo
        .lines()
        .find_map(|line| line.trim().strip_prefix("return "))
        .unwrap();
    let (operands, _) = returned.split_once(" :").unwrap();
    for operand in operands.split(", ") {
        assert!(
            free.stablehlo
                .contains(&format!("{operand} = stablehlo.select"))
        );
    }
    Ok(())
}

#[test]
fn coordinate_queries_retain_imports_and_change_only_free_dimensions()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let model = context.parse("scale = 2.0", None, None)?;
    context.register("model.flatppl", &model)?;
    let query = context.parse(
        r#"
        model = load_module("model.flatppl")
        p = elementof(cartprod(cuts = ordered(3), effects = zerosum(3),
                              weights = cartpow(stdsimplex(4), 2)))
        inputs = p
        outputs = -model.scale * (sum(p.cuts .* p.cuts) + sum(p.effects .* p.effects)
                                  + sum(broadcast(w -> sum(w .* w), p.weights)))
        "#,
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let original = serde_json::to_value(query.compile(&options)?)?;
    let transformed = context.transform(&query, true)?;
    drop(context);
    let free = serde_json::to_value(transformed.unconstrained.compile(&options)?)?;
    let gradient = transformed.unconstrained.compile_source(
        &options,
        None,
        true,
        &[(DerivativeMode::Gradient, vec!["point".into()])],
    )?;
    let forward = serde_json::to_value(transformed.constrain.compile(&options)?)?;
    let inverse = serde_json::to_value(transformed.unconstrain.compile(&options)?)?;
    assert_eq!(original["output"], free["output"]);
    let shapes = |schema: &serde_json::Value| {
        schema["fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|field| field["value"]["shape"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        shapes(&free["inputs"][0]["value"]),
        [json!([3]), json!([2]), json!([2, 3])]
    );
    assert_eq!(
        shapes(&serde_json::to_value(gradient.output)?["items"][1]),
        shapes(&free["inputs"][0]["value"])
    );
    assert_eq!(
        shapes(&forward["output"]),
        [json!([3]), json!([3]), json!([2, 4])]
    );
    assert_eq!(forward["output"], inverse["inputs"][0]["value"]);
    assert_eq!(inverse["output"], free["inputs"][0]["value"]);
    assert_eq!(serde_json::to_value(query.compile(&options)?)?, original);
    Ok(())
}

#[test]
fn array_nesting_is_not_silently_replaced_with_matrix_semantics()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    // Both fields use tensor<2x3x...>, but reductions and broadcasts differ by type.
    let query = context.parse(
        "p = elementof(cartprod(cartprod(rows = cartpow(cartpow(posreals, 3), 2)), \
                               cartprod(matrix = cartpow(posreals, [2, 3]))))\n\
         inputs = p\noutputs = sum(sum.(p.rows)) + sum(p.matrix)",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let original = query.compile(&options)?;
    let maps = context.transform(&query, true)?;
    maps.unconstrained.compile(&options)?;
    let image = maps.constrain.compile(&options)?;
    assert_eq!(
        serde_json::to_value(image.output)?,
        serde_json::to_value(&original.inputs[0].value)?
    );
    Ok(())
}

#[test]
fn complex_record_fields_add_a_trailing_real_coordinate_pair()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "p = elementof(cartprod(z = complexes, a = cartpow(complexes, [2, 3])))\n\
         inputs = p\noutputs = -abs2(p.z) - sum(abs2.(p.a))",
        None,
        None,
    )?;
    let maps = context.transform(&query, true)?;
    let options = EmitOptions::default();
    let inverse = serde_json::to_value(maps.unconstrain.compile(&options)?)?;
    let forward = serde_json::to_value(maps.constrain.compile(&options)?)?;
    let density = serde_json::to_value(maps.unconstrained.compile(&options)?)?;
    let coords = &density["inputs"][0]["value"];
    assert_eq!(coords["fields"][0]["value"]["shape"], json!([2]));
    assert_eq!(coords["fields"][1]["value"]["shape"], json!([2, 3, 2]));
    assert_eq!(coords, &inverse["output"]);
    assert_eq!(coords, &forward["inputs"][0]["value"]);
    assert_eq!(forward["output"], inverse["inputs"][0]["value"]);
    Ok(())
}

#[test]
fn table_coordinates_preserve_rows_and_transform_each_field()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "p = elementof(cartpow(cartprod(gain = complexes, \
             noise = cartprod(scale = posreals, weights = stdsimplex(3))), 4))\n\
         inputs = p\noutputs = -sum(abs2.(p.gain)) - sum(p.noise.scale)",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let original = serde_json::to_value(query.compile(&options)?)?;
    let maps = context.transform(&query, true)?;
    let forward = serde_json::to_value(maps.constrain.compile(&options)?)?;
    let inverse = serde_json::to_value(maps.unconstrain.compile(&options)?)?;
    let score = serde_json::to_value(maps.unconstrained.compile(&options)?)?;
    let free = &forward["inputs"][0]["value"];
    assert_eq!(free["rows"], 4);
    assert_eq!(free["fields"][0]["value"]["shape"], json!([4, 2]));
    let noise = &free["fields"][1]["value"];
    assert_eq!(noise["rows"], 4);
    assert_eq!(noise["fields"][0]["value"]["shape"], json!([4]));
    assert_eq!(noise["fields"][1]["value"]["shape"], json!([4, 2]));
    assert_eq!(*free, inverse["output"]);
    assert_eq!(*free, score["inputs"][0]["value"]);
    assert_eq!(forward["output"], original["inputs"][0]["value"]);
    assert_eq!(forward["output"], inverse["inputs"][0]["value"]);
    Ok(())
}
