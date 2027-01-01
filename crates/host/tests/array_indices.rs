use flatppl_host::{BatchSpec, Context, EmitOptions};

#[test]
fn mapped_indices_reuse_a_single_fixed_table() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "i=external(integers)\nt=[0.1,0.2,0.3,0.4]\ninputs=i\noutputs=log(t[i])",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let batch = BatchSpec {
        shape: vec![32],
        input_axes: vec![vec![Some(0)]],
    };
    let once = flatppl_host::RulePolicy::default().with_evaluations(1);
    let scalar = query.compile_with_rules(&options, &once)?;
    assert!(scalar.stablehlo.contains("stablehlo.log "));
    let mapped = query.compile_batched_with_rules(&options, &batch, &once)?;
    assert!(
        !mapped.stablehlo.contains("stablehlo.log "),
        "{}",
        mapped.stablehlo
    );
    let live = query.compile_batched_with_rules(&options, &batch, &once.with_table_budget(0))?;
    assert!(live.stablehlo.contains("stablehlo.log "));
    Ok(())
}

#[test]
fn onehot_has_a_static_length_with_a_runtime_index() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "k = external(integers)\ninputs = k\noutputs = onehot(k, 3)",
        None,
        None,
    )?;
    let exported = query.compile(&EmitOptions::default())?;
    let schema = serde_json::to_value(exported)?;
    assert_eq!(schema["output"]["shape"], serde_json::json!([3]));
    Ok(())
}

#[test]
fn index_vectors_construct_a_batched_lag_matrix() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "y = external(cartpow(reals, 5))\n\
         times = indicesof(zeros(3)) .+ 2\n\
         lagged(t) = y[t .- indicesof(zeros(2))]\n\
         X = rowstack(lagged.(times))\n\
         inputs = y\noutputs = X",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    query.compile(&options)?;
    query.compile_batched(
        &options,
        &BatchSpec {
            shape: vec![2],
            input_axes: vec![vec![Some(0)]],
        },
    )?;
    Ok(())
}

#[test]
fn index_axes_preserve_array_nesting_and_table_rows() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "matrix = zeros([2, 3])\n\
         nested = [[1, 2, 3], [4, 5, 6]]\n\
         rows = table(x = [1, 2, 3, 4])\n\
         outputs = record(axes = indicesof(matrix), zero_axes = indicesof0(matrix),\n\
           outer = indicesof(nested), rows = indicesof0(rows),\n\
           cells = indicesof0.(nested))",
        None,
        None,
    )?;
    query.compile(&EmitOptions::default())?;
    Ok(())
}
