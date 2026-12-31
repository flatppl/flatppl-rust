//! Move fixed reductions and QR results across the declared preparation boundary.

use super::{
    PREFIX, ProofCache, bind_summary, binding, data_only_cached, operation, resolve, summary_set,
};
use flatppl_core::{
    BuiltinId, Call, CallHead, Dim, Idx, Module, Node, NodeId, Phase, RefNs, Symbol, Type, graph,
    query,
};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Default)]
struct Dependencies {
    qr: bool,
    reduction: bool,
    input: bool,
}

struct Cut<'a> {
    inputs: &'a HashSet<Symbol>,
    data: &'a HashSet<Symbol>,
    proofs: &'a mut ProofCache,
    dependencies: Vec<Option<Dependencies>>,
    rewritten: HashMap<(NodeId, Option<query::Component>), NodeId>,
    summaries: HashSet<Symbol>,
    serial: usize,
}

fn reduction(op: &str) -> bool {
    matches!(
        op,
        "sum"
            | "prod"
            | "mean"
            | "var"
            | "std"
            | "minimum"
            | "maximum"
            | "median"
            | "quantile"
            | "lall"
            | "lany"
            | "logsumexp"
            | "l1norm"
            | "l2norm"
            | "linfnorm"
            | "aggregate"
    )
}

// A callable, conditional, empty broadcast or projection can leave a producer unused.
fn evaluated_children(m: &Module, id: NodeId, call: &Call) -> usize {
    let Some((op, _)) = operation(m, id) else {
        return 0;
    };
    let broadcast = call.head == CallHead::Builtin(BuiltinId::Broadcast);
    if broadcast
        && !matches!(m.type_of(id), Some(Type::Array { shape, .. })
            if shape.iter().all(|d| matches!(d, Dim::Static(n) if *n > 0)))
    {
        return 0;
    }
    let all = call.args.len() + call.named.len();
    match op {
        // Only the first operand is unconditional. A broadcast starts with its head.
        "ifelse" | "land" | "lor" => 1 + usize::from(broadcast),
        "add" | "sub" | "mul" | "divide" | "pow" | "neg" | "max" | "min" | "abs" | "abs2"
        | "lt" | "le" | "gt" | "ge" | "equal" | "lnot" | "iszero" | "real" | "integer" | "exp"
        | "expm1" | "log" | "log1p" | "log1mexp" | "logaddexp" | "sqrt" | "softplus"
        | "invlogit" | "logit" | "tanh" | "sin" | "cos" | "transpose" | "record" | "tuple"
        | "table" | "vector" => all,
        // Aggregate binds its own axes. Only move a closed aggregate as a whole.
        op if op != "aggregate" && reduction(op) => all,
        _ => 0,
    }
}

impl Cut<'_> {
    fn available(&mut self, m: &Module, id: NodeId) -> bool {
        if self.data.is_empty() {
            m.phase_of(id) == Some(Phase::Fixed)
        } else {
            data_only_cached(m, id, self.data, self.inputs, self.proofs)
        }
    }

    fn selected_component(&self, m: &Module, id: NodeId) -> Option<NodeId> {
        let (base, part) = query::component(m, id)?;
        let Node::Call(call) = m.node(resolve(m, base, self.inputs)) else {
            return None;
        };
        match (call.head, part) {
            (
                CallHead::Builtin(BuiltinId::Record | BuiltinId::Table),
                query::Component::Field(name),
            ) => call
                .named
                .iter()
                .find(|field| m.resolve(field.name) == name)
                .map(|field| field.value),
            (CallHead::Builtin(BuiltinId::Tuple), query::Component::Index(index)) => {
                call.args.get(index).copied()
            }
            _ => None,
        }
    }

    fn dependencies(&mut self, m: &Module, id: NodeId) -> Dependencies {
        if let Some(result) = self.dependencies[id.index()] {
            return result;
        }
        let mut result = Dependencies::default();
        match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                if self.inputs.contains(&r.name) {
                    result.input = !self.data.contains(&r.name);
                } else if let Some(bid) = m.binding_by_name(r.name) {
                    let b = m.binding(bid);
                    // A previous preparation may itself be split into design
                    // and response. Keep summaries already available intact.
                    if b.synthetic
                        && (m.resolve(b.name).starts_with(PREFIX)
                            || m.resolve(b.name).starts_with(super::regression::DESIGN))
                        && data_only_cached(m, b.rhs, self.data, self.inputs, self.proofs)
                    {
                        result.input = true;
                    } else {
                        result = self.dependencies(m, b.rhs);
                    }
                }
            }
            Node::Call(_) if let Some(selected) = self.selected_component(m, id) => {
                result = self.dependencies(m, selected);
            }
            Node::Call(call) => {
                result.qr = call.head == CallHead::Builtin(BuiltinId::Qr);
                result.reduction =
                    matches!(call.head, CallHead::Builtin(h) if reduction(m.resolve(h)));
                m.for_each_child(id, |child| {
                    let child = self.dependencies(m, child);
                    result.qr |= child.qr;
                    result.reduction |= child.reduction;
                    result.input |= child.input;
                });
                if matches!(
                    call.head,
                    CallHead::Builtin(
                        BuiltinId::Lengthof
                            | BuiltinId::Sizeof
                            | BuiltinId::Indicesof
                            | BuiltinId::Indicesof0
                    )
                ) {
                    result.qr = false;
                    result.reduction = false;
                }
            }
            _ => {}
        }
        self.dependencies[id.index()] = Some(result);
        result
    }

    fn rewrite(&mut self, m: &mut Module, id: NodeId) -> NodeId {
        let deps = self.dependencies(m, id);
        if !deps.qr && !deps.reduction {
            return id;
        }
        // Reading the same field twice can produce distinct get nodes.
        let key = query::component(m, id).map_or((id, None), |(base, field)| {
            (resolve(m, base, self.inputs), Some(field))
        });
        if let Some(&result) = self.rewritten.get(&key) {
            return result;
        }
        let exportable = !deps.input
            && matches!(m.node(id), Node::Call(_))
            // A scalar statistic may feed an arbitrarily large broadcast.
            // Keep the expansion in the score and pass just the statistic.
            && (deps.qr || matches!(m.type_of(id), Some(Type::Scalar(_))))
            // Both Q and transpose(Q) can feed the response. Pass Q once.
            && graph::expect_call(m, id, BuiltinId::Transpose).is_none()
            && self.available(m, id)
            && m.type_of(id)
                .cloned()
                .is_some_and(|ty| summary_set(m, &ty).is_some());
        let result = match m.node(id) {
            // Rewrite this use. Another use of the same binding can belong to
            // a callable with its own inputs or to an untaken branch.
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                let rhs = m.binding(m.binding_by_name(r.name).unwrap()).rhs;
                let result = self.rewrite(m, rhs);
                if result == rhs { id } else { result }
            }
            Node::Call(_) if exportable => {
                let (name, reference) = bind_summary(m, id, &mut self.serial);
                self.summaries.insert(name);
                reference
            }
            Node::Call(_) if let Some(selected) = self.selected_component(m, id) => {
                let result = self.rewrite(m, selected);
                if result == selected { id } else { result }
            }
            Node::Call(call)
                if call.inputs.is_none()
                    && !m.is_guarded_likelihood(id)
                    && !m.is_sample_result(id)
                    && let count @ 1.. = evaluated_children(m, id, call) =>
            {
                let children = m.node(id).children();
                let mut updated = children.clone();
                for child in updated.iter_mut().take(count) {
                    *child = self.rewrite(m, *child);
                }
                if updated == children {
                    id
                } else {
                    graph::rebuild_with_children(m, id, &updated)
                }
            }
            _ => id,
        };
        self.rewritten.insert(key, result);
        result
    }
}

pub(super) fn prepare(
    m: &mut Module,
    inputs: &HashSet<Symbol>,
    data: &HashSet<Symbol>,
    proofs: &mut ProofCache,
) -> HashSet<Symbol> {
    if !(0..m.node_count()).any(|i| {
        matches!(m.node(NodeId::from_usize(i)), Node::Call(call)
            if matches!(call.head, CallHead::Builtin(h) if h == BuiltinId::Qr || reduction(m.resolve(h))))
    }) {
        return HashSet::new();
    }
    let output = binding(m, "outputs").expect("preparation requires an output");
    let mut cut = Cut {
        inputs,
        data,
        proofs,
        dependencies: vec![None; m.node_count()],
        rewritten: HashMap::new(),
        summaries: HashSet::new(),
        serial: 0,
    };
    let rewritten = cut.rewrite(m, output);
    if rewritten != output {
        let name = m.intern("outputs");
        m.set_binding_rhs(m.binding_by_name(name).unwrap(), rewritten);
    }
    cut.summaries
}
