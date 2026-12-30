//! Differentiate logsumexp(log(w) + l) before forming the singular
//! derivative of log(w). The partials in w and l have log numerators
//! l and log(w) + l respectively, including at a zero weight (§06).

use crate::{Boundary, Emitter, Error, Key, callbacks, pointwise_call, real, tensor};
use flatppl_core::{BuiltinId, ConstRef, Module, Node, NodeId, Scalar, graph};

pub(super) struct WeightedSum {
    terms: NodeId,
    layout: Layout,
    partials: Vec<Partial>,
}

enum Layout {
    Scalars,
    Vector,
    Rows(Vec<NodeId>),
}

pub(super) fn weighted_columns(
    m: &Module,
    inputs: &std::collections::HashSet<flatppl_core::BindingId>,
    cells: &[NodeId],
) -> bool {
    partials(m, cells, |id| callbacks::resolve_unpromoted(m, inputs, id)).is_some()
}

struct Partial {
    argument: NodeId,
    numerator: Option<NodeId>,          // None denotes log(1).
    weighted: Option<(NodeId, NodeId)>, // weighted term and its log weight
    gate: Option<NodeId>,
}

fn partials(
    m: &Module,
    cells: &[NodeId],
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<Vec<Partial>> {
    let call = |id| pointwise_call(m, resolve(id)?);
    let log_arg = |id| {
        let (BuiltinId::Log, &[w], _) = call(id)? else {
            return None;
        };
        // Preserve the existing log(exp(x)) chain rule.
        if matches!(call(w), Some((BuiltinId::Exp, _, _))) {
            return None;
        }
        Some(w)
    };
    let mut partials = Vec::new();
    let mut weighted = false;
    for &cell in cells {
        // A support gate drops the entire summand, including its weight derivative.
        let (term, gate) = match call(cell) {
            Some((BuiltinId::Ifelse, &[cond, yes, no], _))
                if matches!(m.node(no),Node::Lit(Scalar::Real(x)) if *x == f64::NEG_INFINITY)
                    || matches!(call(no),Some((BuiltinId::Neg,&[inf],false)) if m.const_ref(inf)==Some(ConstRef::Builtin(BuiltinId::Inf))) =>
            {
                (yes, Some(cond))
            }
            _ => (cell, None),
        };
        let mut add = |argument, numerator, weighted| {
            partials.push(Partial {
                argument,
                numerator,
                weighted,
                gate,
            })
        };
        if let Some(w) = log_arg(term) {
            weighted = true;
            add(w, None, None);
        } else if let Some((BuiltinId::Add, &[a, b], _)) = call(term)
            && (log_arg(a).is_some() || log_arg(b).is_some())
        {
            weighted = true;
            for (factor, other) in [(a, b), (b, a)] {
                if let Some(w) = log_arg(factor) {
                    add(w, Some(other), Some((cell, factor)));
                } else {
                    add(factor, Some(term), None);
                }
            }
        } else {
            add(term, Some(term), None);
        }
    }
    weighted.then_some(partials)
}

impl WeightedSum {
    pub(super) fn read(m: &Module, query: &Boundary, node: NodeId) -> Option<Self> {
        // Never look through a selected input, even if its definition is known.
        let resolve = |id| match query.key(m, id).ok()? {
            Key::Node(id) => Some(id),
            _ => None,
        };
        let (terms, layout, partials) =
            if let Some(cells) = callbacks::mapped_vector(m, node, Some(BuiltinId::Logsumexp)) {
                (
                    node,
                    Layout::Rows(cells.to_vec()),
                    partials(m, cells, resolve)?,
                )
            } else {
                let [terms] = *graph::expect_call(m, node, BuiltinId::Logsumexp)?.args else {
                    return None;
                };
                let [_] = tensor::real_shape(m, terms)? else {
                    return None;
                };
                let (cells, layout) = match pointwise_call(m, resolve(terms)?)? {
                    (BuiltinId::Vector, cells, false) => (cells, Layout::Scalars),
                    _ => (std::slice::from_ref(&terms), Layout::Vector),
                };
                (terms, layout, partials(m, cells, resolve)?)
            };
        Some(Self {
            terms,
            layout,
            partials,
        })
    }

    pub(super) fn args(&self) -> Vec<NodeId> {
        self.partials.iter().map(|p| p.argument).collect()
    }

    pub(super) fn prepare<'a>(&'a self, emitter: &mut Emitter) -> Shifted<'a> {
        // Shift the weighted terms together, retaining relative precision
        // even when a large common offset would round away the log total.
        let (shift, total) = if let Layout::Rows(columns) = &self.layout {
            let columns: Vec<_> = columns.iter().map(|&id| emitter.primal(id)).collect();
            let shift = columns
                .iter()
                .copied()
                .reduce(|a, b| tensor::broadcast(&mut emitter.module, BuiltinId::Max, &[a, b]))
                .unwrap();
            let shift = emitter.name_adjoint("_ad_max", shift);
            // Match the primal logaddexp, including its saturation guard,
            // so the forward pass and the partials share the same correction.
            let m = &mut emitter.module;
            let total = if let &[a, b] = columns.as_slice() {
                let saturated = tensor::broadcast(m, BuiltinId::Isinf, &[shift]);
                let zero = real(m, 0.);
                let gap = tensor::broadcast(m, BuiltinId::Sub, &[a, b]);
                let gap = tensor::broadcast(m, BuiltinId::Ifelse, &[saturated, zero, gap]);
                let gap = tensor::broadcast(m, BuiltinId::Abs, &[gap]);
                let gap = tensor::broadcast(m, BuiltinId::Neg, &[gap]);
                let relative = tensor::broadcast(m, BuiltinId::Exp, &[gap]);
                tensor::broadcast(m, BuiltinId::Log1p, &[relative])
            } else {
                let shifted: Vec<_> = columns
                    .into_iter()
                    .map(|x| tensor::broadcast(m, BuiltinId::Sub, &[x, shift]))
                    .collect();
                callbacks::map_vector(m, &shifted, Some(BuiltinId::Logsumexp))
            };
            (shift, total)
        } else {
            let terms = emitter.primal(self.terms);
            let shift = graph::call(&mut emitter.module, BuiltinId::Maximum, &[terms]);
            let shift = emitter.name_adjoint("_ad_max", shift);
            let shifted = tensor::broadcast(&mut emitter.module, BuiltinId::Sub, &[terms, shift]);
            let total = graph::call(&mut emitter.module, BuiltinId::Logsumexp, &[shifted]);
            (shift, total)
        };
        let total = emitter.name_adjoint("_ad_log_total", total);
        Shifted {
            sum: self,
            shift,
            total,
        }
    }
}

pub(super) struct Shifted<'a> {
    sum: &'a WeightedSum,
    shift: NodeId,
    total: NodeId,
}

impl Shifted<'_> {
    pub(super) fn product(
        &self,
        emitter: &mut Emitter,
        slot: usize,
        seed: NodeId,
        forward: bool,
    ) -> Result<NodeId, Error> {
        let p = &self.sum.partials[slot];
        let call = if !matches!(self.sum.layout, Layout::Scalars) {
            tensor::broadcast
        } else {
            graph::call
        };
        let log = match p.numerator {
            Some(id) => emitter.primal(id),
            None => real(&mut emitter.module, 0.),
        };
        let weighted = p
            .weighted
            .map(|(cell, weight)| (emitter.primal(cell), emitter.primal(weight)));
        let m = &mut emitter.module;
        let mut shifted = call(m, BuiltinId::Sub, &[log, self.shift]);
        if let Some((cell, weight)) = weighted {
            // At the maximum, l_i - (log(w_i) + l_i) is exactly -log(w_i).
            // Subtracting the large, rounded log densities loses that residual.
            let gap = call(m, BuiltinId::Sub, &[cell, self.shift]);
            let largest = call(m, BuiltinId::Iszero, &[gap]);
            let residual = call(m, BuiltinId::Neg, &[weight]);
            shifted = call(m, BuiltinId::Ifelse, &[largest, residual, shifted]);
        }
        let ratio = call(m, BuiltinId::Sub, &[shifted, self.total]);
        let mut slope = call(m, BuiltinId::Exp, &[ratio]);
        if let Some(cond) = p.gate {
            let zero = real(m, 0.);
            slope = call(m, BuiltinId::Ifelse, &[cond, slope, zero]);
        }
        let mut product = call(m, BuiltinId::Mul, &[slope, seed]);
        if !matches!(self.sum.layout, Layout::Vector) {
            return Ok(product);
        }
        let terms = self.sum.terms;
        if p.numerator.and_then(|id| tensor::numeric_shape(m, id)) != tensor::real_shape(m, terms) {
            product = tensor::expand_like(emitter, product, terms)?;
        }
        if forward {
            Ok(graph::call(&mut emitter.module, BuiltinId::Sum, &[product]))
        } else {
            tensor::sum_to_shape(emitter, product, terms, p.argument)
        }
    }
}
