//! Independent, equal-length reductions can share one variadic StableHLO reduction.
//! Keep each result scalar so no stack, transpose or gather enters the graph.

use super::*;

pub(super) struct Reduction<'a> {
    width: u64,
    input: &'a Value,
    op: &'a str,
}

pub(super) fn candidate<'a>(
    out: &Emitter<'_>,
    producer: &'a pointwise::Producer,
) -> Option<Reduction<'a>> {
    let Pointwise::Reduce(v, 0, op, _) = &producer.op else {
        return None;
    };
    let [Some(n)] = shape(&v.ty) else {
        return None;
    };
    // Let GPU codegen fuse mixed reductions itself. A variadic reduction
    // there can require an extra pass over partial results.
    let supported = matches!(
        (out.target, v.elem, op.as_str()),
        (_, ElemKind::Real, "stablehlo.add")
            | (
                crate::Target::Cpu,
                ElemKind::Real,
                "stablehlo.minimum" | "stablehlo.maximum"
            )
            | (
                crate::Target::Cpu,
                ElemKind::Bool,
                "stablehlo.and" | "stablehlo.or"
            )
    );
    if *n < 32 || !supported {
        return None;
    }
    // Large CPU reductions benefit from independent parallel loops. Combining
    // the outer stage of nested reductions can also serialize the inner work.
    if out.target == crate::Target::Cpu && *n > 2048 {
        return None;
    }
    let input = out.pointwise.get(&v.ssa).map(|p| &p.op);
    match (out.target, input) {
        (_, Some(Pointwise::Reduce(..) | Pointwise::Dot(..))) => None,
        // A GPU reduction should be free to fuse a strided or opaque
        // producer separately from a pointwise one.
        (crate::Target::Gpu, None) => None,
        _ => Some(Reduction {
            width: *n,
            input: v,
            op,
        }),
    }
}

/// Each candidate ends a stage. Its consumers run in later stages, so
/// reductions within a stage are independent of one another.
pub(super) fn combine(
    lines: &[&str],
    definitions: &HashMap<&str, usize>,
    reductions: &[(usize, Reduction<'_>)],
    emitter: &Emitter<'_>,
) -> Option<String> {
    if reductions.len() < 2 {
        return None;
    }
    let mut reductions = reductions.iter().peekable();
    let mut levels = Vec::with_capacity(lines.len());
    let mut schedule = Vec::with_capacity(lines.len());
    for (i, &line) in lines.iter().enumerate() {
        let (_, rhs) = line.split_once(" = ")?;
        let level = packing::ssa_uses(rhs)
            .filter_map(|(_, name)| definitions.get(name))
            .map(|&producer| levels[producer])
            .max()
            .unwrap_or(0);
        let reduction = reductions.next_if(|(index, _)| *index == i).map(|(_, r)| r);
        levels.push(level + usize::from(reduction.is_some()));
        schedule.push((level, reduction.map_or(0, |r| r.width), i, reduction));
    }
    schedule.sort_unstable_by_key(|&(level, width, i, _)| (level, width, i));
    let mut body = String::with_capacity(emitter.body.len());
    let mut combined = false;
    for group in schedule.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let width = group[0].1;
        // A short pair fits in the GPU's existing small-reduction fusion.
        // Tying them together can instead force another temporary.
        let min_lanes = if emitter.target == crate::Target::Gpu && width < 256 {
            3
        } else {
            2
        };
        // Bound the live accumulators in mixed reducers. Keep existing
        // all-sum groups intact, even when they have more than four results.
        let mixed = width != 0
            && group.len() > 4
            && group
                .iter()
                .any(|lane| lane.3.is_some_and(|r| r.op != "stablehlo.add"));
        let limit = if mixed { 4 } else { group.len() };
        for lanes in group.chunks(limit) {
            if width != 0 && lanes.len() >= min_lanes {
                emit_group(&mut body, lanes, lines, emitter.dtype)?;
                combined = true;
            } else {
                for &(_, _, i, _) in lanes {
                    body.push_str(lines[i]);
                    body.push('\n');
                }
            }
        }
    }
    combined.then_some(body)
}

/// Each component keeps its initial value, type, operator and result name.
/// StableHLO takes all inputs first, then all initial values.
fn emit_group(
    body: &mut String,
    group: &[(usize, u64, usize, Option<&Reduction<'_>>)],
    lines: &[&str],
    dtype: Dtype,
) -> Option<()> {
    use std::fmt::Write;

    let n = group.len();
    let mut dest = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n);
    let mut inits = Vec::with_capacity(n);
    let mut scalars = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    for &(_, _, i, reduction) in group {
        let (name, rhs) = lines[i].split_once(" = ")?;
        let v = reduction?.input;
        scalars.push(MlirTy::Scalar.render(dtype, v.elem));
        vectors.push(v.ty.render(dtype, v.elem));
        let mut uses = packing::ssa_uses(rhs);
        dest.push(name);
        inputs.push(uses.next()?.1);
        inits.push(uses.next()?.1);
    }
    let output_types = scalars.join(", ");
    let vector_types = vectors.join(", ");
    let args = ["a", "b"]
        .into_iter()
        .flat_map(|x| (0..n).map(move |j| (x, j)))
        .map(|(x, j)| format!("%{x}{j}: {}", scalars[j]))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        body,
        "{} = \"stablehlo.reduce\"({}, {}) <{{dimensions = array<i64: 0>}}> ({{\n  ^bb0({args}):",
        dest.join(", "),
        inputs.join(", "),
        inits.join(", ")
    )
    .unwrap();
    let mut results = Vec::with_capacity(n);
    for j in 0..n {
        results.push(format!("%c{j}"));
        let op = group[j].3?.op;
        writeln!(body, "    %c{j} = {op} %a{j}, %b{j} : {}", scalars[j]).unwrap();
    }
    writeln!(
        body,
        "    stablehlo.return {} : {output_types}\n}}) : ({vector_types}, {output_types}) -> ({output_types})",
        results.join(", ")
    ).unwrap();
    Some(())
}
