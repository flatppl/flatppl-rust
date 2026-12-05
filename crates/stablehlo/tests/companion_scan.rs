use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit(n: usize, k: usize, tail: &str, read: &str, target: Target) -> String {
    let body = if k == 1 {
        format!("[{tail}]")
    } else {
        format!("cat(s[1 .+ indicesof(zeros(lengthof(s)-1))],[{tail}])")
    };
    let source = format!(
        "seed=elementof(cartpow(reals,{k}))\n\
         x=elementof(cartpow(reals,{n}))\n\
         w=elementof(cartpow(reals,{k}))\n\
         width={k}\n\
         step(s,t,p)={body}\n\
         states=scan(step,seed,x,w)\n\
         last(s)=s[{read}]\n\
         inputs=(seed,x,w)\noutputs=last.(states)"
    );
    emit_source(&source, target)
}

fn emit_source(source: &str, target: Target) -> String {
    let mut m = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [m.intern("inputs"), m.intern("outputs")];
    let m = flatppl_determinizer::determinize_with_roots(
        &m,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_stablehlo::emit(
        &m,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            target,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn gpu_last_register_history_uses_a_bounded_doubling_solve() {
    for (n, k) in [(3, 1), (3, 5), (7, 3), (67, 14), (128, 32)] {
        for (tail, read) in [
            ("t*sum(s .* p)", k.to_string()),
            ("sum(p .* s)*t", "lengthof(s)".into()),
        ] {
            let ir = emit(n, k, tail, &read, Target::Gpu);
            assert!(!ir.contains("stablehlo.while"), "{ir}");
            assert!(ir.contains("contracting_dims = [1] x [0]"), "{ir}");
            assert!(ir.contains(&format!("tensor<{n}xf64>")), "{ir}");
        }
    }
}

#[test]
fn other_readouts_nonlinear_steps_and_large_histories_keep_the_scan() {
    for (n, k, tail, read, target) in [
        (7, 3, "t*sum(s .* p)", "3", Target::Cpu),
        (7, 3, "t*sum(s .* p)", "1", Target::Gpu),
        (7, 3, "t*sum(s .* s)", "3", Target::Gpu),
        (129, 3, "t*sum(s .* p)", "3", Target::Gpu),
        (7, 33, "t*sum(s .* p)", "33", Target::Gpu),
    ] {
        let ir = emit(n, k, tail, read, target);
        assert!(ir.contains("stablehlo.while"), "{ir}");
    }
}

#[test]
fn gpu_readout_accepts_a_fixed_dimension_alias() {
    let ir = emit(7, 3, "t*sum(s .* p)", "width", Target::Gpu);
    assert!(!ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn a_different_state_shift_keeps_its_original_recurrence() {
    let ir = emit_source(
        "seed=elementof(cartpow(reals,3))\nx=elementof(cartpow(reals,7))\n\
         w=elementof(cartpow(reals,3))\n\
         step(s,t,p)=cat(s[[1,1]],[t*sum(s .* p)])\n\
         states=scan(step,seed,x,w)\nlast(s)=s[lengthof(s)]\n\
         inputs=(seed,x,w)\noutputs=last.(states)",
        Target::Gpu,
    );
    assert!(ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn a_companion_history_inside_an_unbatched_callable_uses_its_concrete_shapes() {
    let source = "seed=elementof(cartpow(reals,5))\nx=elementof(cartpow(reals,3))\n\
         w=elementof(cartpow(reals,5))\n\
         step(s,t,p)=cat(s[1 .+ indicesof(zeros(lengthof(s)-1))],[t*sum(s .* p)])\n\
         states=scan(step,seed,x,w)\nlast(s)=s[lengthof(s)]\n\
         trajectory=functionof((history=last.(states)),seed,x,w)\n\
         result=trajectory(seed,x,w)\ninputs=(seed,x,w)\noutputs=result.history";
    let ir = emit_source(source, Target::Gpu);
    assert!(!ir.contains("stablehlo.while"), "{ir}");
}
