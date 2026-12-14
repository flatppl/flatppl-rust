//! Evaluate template bins together. Each shift acts on a sample bin, each
//! normalization acts on a sample, and the final scatter sums samples by bin.
use super::{Channel, Combination, Interpolation, Modifier, broadcast};
use crate::Result;
use crate::v03::emit::{Lower, flat_name};
use crate::v03::files::{self, Files};
use flatppl_convert::Builder;
use flatppl_core::NodeId;
use flatppl_core::width_classes::{class_width, width_classes};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The same prediction can carry literal columns or read them from a ZIP member.
pub(in crate::v03) struct Columns {
    name: String,
    external: bool,
    values: serde_json::Map<String, Value>,
    fields: Vec<(String, NodeId)>,
}

impl Columns {
    pub(in crate::v03) fn new(id: usize, external: bool) -> Self {
        Self {
            name: format!("hs3_templates_{id}"),
            external,
            values: Default::default(),
            fields: vec![],
        }
    }

    pub(super) fn reals(&mut self, b: &mut Builder, key: &str, values: &[f64]) -> NodeId {
        if self.external {
            self.column(b, key, "reals", values.len(), json!(values))
        } else {
            super::vector(b, values.iter().copied())
        }
    }

    fn indices(&mut self, b: &mut Builder, key: &str, values: &[usize]) -> NodeId {
        if self.external {
            self.column(b, key, "integers", values.len(), json!(values))
        } else {
            let nodes = values
                .iter()
                .map(|&x| b.lit_int(x as i64))
                .collect::<Vec<_>>();
            b.array(&nodes)
        }
    }

    fn column(
        &mut self,
        b: &mut Builder,
        key: &str,
        kind: &str,
        len: usize,
        values: Value,
    ) -> NodeId {
        let domain = files::vector_set(b, kind, len);
        self.fields.push((key.to_owned(), domain));
        self.values.insert(key.to_owned(), values);
        let source = b.self_ref(&self.name);
        let key = b.str_lit(key);
        b.call("get", &[source, key])
    }

    pub(in crate::v03) fn bind(self, b: &mut Builder, files: Option<&mut Files>) -> Result<()> {
        let Some(files) = files.filter(|_| !self.fields.is_empty()) else {
            return Ok(());
        };
        let fields = self
            .fields
            .iter()
            .map(|(key, ty)| (key.as_str(), *ty))
            .collect::<Vec<_>>();
        let domain = b.call_fields("cartprod", &fields);
        let path = format!("templates/{}.json", self.name);
        let source = files::load(b, files, path, Value::Object(self.values), domain)?;
        b.bind(&self.name, source);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Anchor {
    index: usize,
    values: [f64; 2],
}

fn response(
    b: &mut Builder,
    cols: &mut Columns,
    key: &str,
    member: &str,
    center: f64,
    params: NodeId,
    anchors: &[Anchor],
) -> NodeId {
    let endpoints = |i: usize| anchors.iter().map(|a| a.values[i]).collect::<Vec<_>>();
    let low = cols.reals(b, &format!("{key}_lo"), &endpoints(0));
    let high = cols.reals(b, &format!("{key}_hi"), &endpoints(1));
    let indices = anchors.iter().map(|a| a.index).collect::<Vec<_>>();
    let indices = cols.indices(b, &format!("{key}_parameter"), &indices);
    let alpha = b.call("get", &[params, indices]);
    let center = b.lit_real(center);
    let interp = b.module_call("hepphys", member);
    b.call("broadcast", &[interp, low, center, high, alpha])
}

/// Pad rows with neutral responses. A direct product also handles negative
/// and zero factors, which a reduction of logarithms would lose.
fn scales(
    b: &mut Builder,
    cols: &mut Columns,
    params: NodeId,
    member: &str,
    rows: &[Vec<Anchor>],
) -> NodeId {
    let mut order: Vec<_> = (0..rows.len()).filter(|&i| !rows[i].is_empty()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(rows[i].len()));
    let lengths: Vec<_> = order.iter().map(|&i| rows[i].len()).collect();
    let mut gather = vec![1; rows.len()];
    let one = b.lit_real(1.0);
    let mut products = b.array(&[one]);
    let mut start = 0;
    for end in width_classes(&lengths) {
        let width = class_width(lengths[start], end - start);
        let mut anchors = Vec::with_capacity(width * (end - start));
        for i in start..end {
            gather[order[i]] = i + 2;
            anchors.extend_from_slice(&rows[order[i]]);
            anchors.resize(
                (i - start + 1) * width,
                Anchor {
                    index: 1,
                    values: [1.0; 2],
                },
            );
        }
        let values = response(
            b,
            cols,
            &format!("{member}_{start}"),
            member,
            1.0,
            params,
            &anchors,
        );
        let size = [(end - start) as i64, width as i64].map(|n| b.lit_int(n));
        let size = b.array(&size);
        let axes = [1, 2].map(|n| b.lit_int(n));
        let axes = b.array(&axes);
        let matrix = b.call("array", &[values, size, axes]);
        let block = b.row_products(matrix);
        products = b.call("cat", &[products, block]);
        start = end;
    }
    let gather = cols.indices(b, &format!("{member}_row"), &gather);
    b.call("get", &[products, gather])
}

fn compatible(
    slot: &mut Option<&'static str>,
    interp: Interpolation,
    anchors: &[[f64; 2]],
) -> bool {
    let Some(member) = interp.standard_member() else {
        return false;
    };
    *slot.get_or_insert(member) == member && !anchors.iter().any(|&a| interp.zero_exp_tail(a))
}

// A sample can carry several scale factors. Each column holds one
// factor per sample (or per bin), padded with the unit at index one.
fn put_factor(columns: &mut Vec<Vec<usize>>, column: usize, len: usize, row: usize, index: usize) {
    if columns.len() == column {
        columns.push(vec![1; len]);
    }
    columns[column][row] = index;
}

pub(in crate::v03) fn bind_rates(
    lower: &mut Lower,
    obj: &Value,
    channel: &Channel,
    id: usize,
    cols: &mut Columns,
    local: bool,
) -> Result<Option<NodeId>> {
    if channel.samples.len() < 2 {
        return Ok(None);
    }
    // The batch clips all rows together. Keep signed, unshifted templates
    // on the per-sample path so the ROOT shape floor cannot change them.
    if lower.doc.clip_shapes
        && channel
            .samples
            .iter()
            .any(|s| s.nominal.iter().any(|&v| v < 0.0))
    {
        return Ok(None);
    }
    if !channel.references.custom_functions.is_empty() {
        let axes = crate::v03::axes::axes(obj, crate::v03::axes::Usage::Bins)?;
        for name in &channel.references.custom_functions {
            let inputs = lower.doc.variables_of(name)?;
            if axes.iter().any(|(axis, _)| inputs.contains(axis)) {
                return Ok(None);
            }
        }
    }
    let n = channel.samples.len();
    let bins = channel.bins;
    let slots = n * bins;
    let index: BTreeMap<_, _> = channel
        .references
        .parameters
        .keys()
        .chain(&channel.references.custom_functions)
        .enumerate()
        .map(|(i, k)| (k.as_str(), i + 2))
        .collect();
    let mut norm = BTreeMap::new();
    let mut shape = vec![];
    let mut shifted = vec![];
    let mut strengths = Vec::new();
    let mut gammas = Vec::new();
    let mut shape_op = None;
    let mut nominal = Vec::with_capacity(slots);
    for (i, sample) in channel.samples.iter().enumerate() {
        nominal.extend_from_slice(&sample.nominal);
        let (mut strength, mut gamma) = (0, 0);
        for modifier in &sample.modifiers {
            match modifier {
                Modifier::Factor(name) => {
                    put_factor(&mut strengths, strength, n, i, index[*name]);
                    strength += 1;
                }
                Modifier::BinFactors(names) => {
                    for (j, key) in names.iter().enumerate() {
                        put_factor(&mut gammas, gamma, slots, i * bins + j, index[*key]);
                    }
                    gamma += 1;
                }
                Modifier::NormSystematic(name, interp, values)
                    if interp.combination == Combination::Mult
                        && !interp.zero_exp_tail(*values) =>
                {
                    let Some(member) = interp.standard_member() else {
                        return Ok(None);
                    };
                    let rows = norm.entry(member).or_insert_with(|| vec![vec![]; n]);
                    rows[i].push(Anchor {
                        index: index[*name],
                        values: *values,
                    })
                }
                Modifier::ShapeSystematic(name, interp, values)
                    if interp.combination == Combination::Add
                        && compatible(&mut shape_op, *interp, values) =>
                {
                    for (j, &values) in values.iter().enumerate() {
                        shifted.push(i * bins + j + 1);
                        shape.push(Anchor {
                            index: index[*name],
                            values,
                        });
                    }
                }
                _ => return Ok(None),
            }
        }
    }
    let one = lower.b.lit_real(1.0);
    let mut params = vec![one; index.len() + 1];
    for (&name, &slot) in &index {
        params[slot - 1] = if !local && channel.references.custom_functions.contains(name) {
            lower.b.self_ref(&flat_name(name))
        } else {
            lower.scalar(&Value::from(name))?
        };
    }
    let b = &mut lower.b;
    let array = b.array(&params);
    let params = if local {
        array
    } else {
        let param_name = format!("hs3_parameters_{id}");
        b.bind(&param_name, array);
        b.self_ref(&param_name)
    };
    let mut yield_bins = cols.reals(b, "nominal", &nominal);
    if let Some(member) = shape_op {
        let shifts = response(b, cols, "shape", member, 0.0, params, &shape);
        let index = cols.indices(b, "shape_bin", &shifted);
        let size = b.lit_int(slots as i64);
        let shifts = b.call("scatter", &[shifts, size, index]);
        yield_bins = broadcast(b, "add", yield_bins, shifts);
        if lower.doc.clip_shapes {
            yield_bins = super::nonnegative_shape(b, yield_bins);
        }
    }
    let mut scale = None;
    for (member, rows) in norm {
        let values = scales(b, cols, params, member, &rows);
        scale = Some(scale.map_or(values, |x| broadcast(b, "mul", x, values)));
    }
    for (i, strengths) in strengths.iter().enumerate() {
        let index = cols.indices(b, &format!("strength_{i}"), strengths);
        let values = b.call("get", &[params, index]);
        scale = Some(scale.map_or(values, |x| broadcast(b, "mul", x, values)));
    }
    if let Some(scale) = scale {
        let sample = (0..slots).map(|i| i / bins + 1).collect::<Vec<_>>();
        let index = cols.indices(b, "sample", &sample);
        let scale = b.call("get", &[scale, index]);
        yield_bins = broadcast(b, "mul", yield_bins, scale);
    }
    for (i, gammas) in gammas.iter().enumerate() {
        let index = cols.indices(b, &format!("bin_factor_{i}"), gammas);
        let factors = b.call("get", &[params, index]);
        yield_bins = broadcast(b, "mul", yield_bins, factors);
    }
    let bin = (0..slots).map(|i| i % bins + 1).collect::<Vec<_>>();
    let indices = cols.indices(b, "bin", &bin);
    let size = b.lit_int(bins as i64);
    Ok(Some(b.call("scatter", &[yield_bins, size, indices])))
}
