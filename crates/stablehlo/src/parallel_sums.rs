//! Independent, equal-length sums can share one variadic StableHLO reduction.
//! Keep each result scalar so no stack, transpose or gather enters the graph.

use super::*;

pub(super) fn size(out: &Emitter<'_>, producer: &pointwise::Producer) -> Option<u64> {
    let Pointwise::Reduce(v, 0, op, _) = &producer.op else {
        return None;
    };
    let [Some(n)] = shape(&v.ty) else {
        return None;
    };
    if *n < 32 || op != "stablehlo.add" || v.elem != ElemKind::Real {
        return None;
    }
    // Large CPU reductions benefit from independent parallel loops. Combining
    // the outer sums of nested reductions can also serialize the inner work.
    if out.target == crate::Target::Cpu && *n > 2048 {
        return None;
    }
    let input = out.pointwise.get(&v.ssa).map(|p| &p.op);
    match (out.target, input) {
        (_, Some(Pointwise::Reduce(..) | Pointwise::Dot(..))) => None,
        // A GPU reduction should be free to fuse a strided or opaque
        // producer separately from a pointwise one.
        (crate::Target::Gpu, None) => None,
        _ => Some(*n),
    }
}

/// Each sum ends a stage. All its consumers must run in later stages, which
/// makes sums of the same size within a stage independent of one another.
pub(super) fn combine(
    lines: &[&str],
    definitions: &HashMap<&str, usize>,
    sizes: &[(usize, u64)],
    emitter: &Emitter<'_>,
) -> Option<String> {
    if sizes.len() < 2 {
        return None;
    }
    let mut sizes = sizes.iter().copied().peekable();
    let mut levels = Vec::with_capacity(lines.len());
    let mut schedule = Vec::with_capacity(lines.len());
    for (i, &line) in lines.iter().enumerate() {
        let (_, rhs) = line.split_once(" = ")?;
        let level = packing::ssa_uses(rhs)
            .filter_map(|(_, name)| definitions.get(name))
            .map(|&producer| levels[producer])
            .max()
            .unwrap_or(0);
        let width = sizes
            .next_if(|&(index, _)| index == i)
            .map_or(0, |(_, n)| n);
        levels.push(level + usize::from(width > 0));
        schedule.push((level, width, i));
    }
    schedule.sort_unstable();
    let mut body = String::with_capacity(emitter.body.len());
    let mut combined = false;
    for group in schedule.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let width = group[0].1;
        // A short pair fits in the GPU's existing small-reduction fusion.
        // Tying them together can instead force another temporary.
        let min_sums = if emitter.target == crate::Target::Gpu && width < 256 {
            3
        } else {
            2
        };
        if width != 0 && group.len() >= min_sums {
            emit_group(&mut body, group, lines, emitter.dtype)?;
            combined = true;
        } else {
            for &(_, _, i) in group {
                body.push_str(lines[i]);
                body.push('\n');
            }
        }
    }
    combined.then_some(body)
}

/// Each component keeps its initial value, scalar addition and result name.
/// StableHLO takes all inputs first, then all initial values.
fn emit_group(
    body: &mut String,
    group: &[(usize, u64, usize)],
    lines: &[&str],
    dtype: Dtype,
) -> Option<()> {
    use std::fmt::Write;

    let n = group.len();
    let mut dest = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n);
    let mut inits = Vec::with_capacity(n);
    for &(_, _, i) in group {
        let (name, rhs) = lines[i].split_once(" = ")?;
        let mut uses = packing::ssa_uses(rhs);
        dest.push(name);
        inputs.push(uses.next()?.1);
        inits.push(uses.next()?.1);
    }
    let scalar = MlirTy::Scalar.render(dtype, ElemKind::Real);
    let vector = MlirTy::Ranked(vec![Some(group[0].1)]).render(dtype, ElemKind::Real);
    let output_types = vec![scalar.as_str(); n].join(", ");
    let vector_types = vec![vector.as_str(); n].join(", ");
    let args = ["a", "b"]
        .into_iter()
        .flat_map(|x| (0..n).map(move |j| (x, j)))
        .map(|(x, j)| format!("%{x}{j}: {scalar}"))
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
        writeln!(body, "    %c{j} = stablehlo.add %a{j}, %b{j} : {scalar}").unwrap();
    }
    writeln!(
        body,
        "    stablehlo.return {} : {output_types}\n}}) : ({vector_types}, {output_types}) -> ({output_types})",
        results.join(", ")
    ).unwrap();
    Some(())
}
