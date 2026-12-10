//! Callback bodies of recurrences: read, substitute and bind.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use std::collections::{HashMap, HashSet};

use flatppl_core::calling::reified_inputs;

use crate::record;
use flatppl_core::graph::{rebuild_with_children, resolve_ref_one};
use flatppl_core::{
    Binding, BindingId, Call, CallHead, DEFAULT_MAX_DEPTH, Inputs, Module, Node, NodeId, Ref,
    RefNs, Scalar,
};

fn resolve_unpromoted(
    module: &Module,
    inputs: &HashSet<BindingId>,
    mut value: NodeId,
) -> Option<NodeId> {
    for _ in 0..=DEFAULT_MAX_DEPTH {
        let (rhs, Some(binding)) = resolve_ref_one(module, value) else {
            return Some(value);
        };
        if inputs.contains(&binding) {
            return None;
        }
        value = rhs;
    }
    None
}

pub(super) fn callback(
    module: &Module,
    inputs: &HashSet<BindingId>,
    function: NodeId,
) -> Option<(NodeId, Vec<Ref>)> {
    let function = resolve_unpromoted(module, inputs, function)?;
    let callable = graph::expect_call(module, function, BuiltinId::Functionof)?;
    let [body] = *callable.args.as_ref() else {
        return None;
    };
    let entries = reified_inputs(module, function, callable.inputs.as_ref()?)?;
    let params = entries.iter().map(|&(_, reference)| reference).collect();
    Some((body, params))
}

/// The references to differentiable query inputs that a callable body reaches through its
/// free names, one per input binding. A relation differentiates them as implicit parameters;
/// a passive input stays a constant of the body.
pub(super) fn captured_inputs(
    module: &Module,
    inputs: &HashSet<BindingId>,
    body: NodeId,
) -> Vec<NodeId> {
    let mut captured: Vec<(BindingId, NodeId)> = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![(body, 0)];
    while let Some((node, depth)) = stack.pop() {
        if depth > DEFAULT_MAX_DEPTH || !visited.insert(node) {
            continue;
        }
        if let Node::Ref(reference) = module.node(node) {
            if reference.ns == RefNs::Local {
                continue;
            }
            let (rhs, binding) = resolve_ref_one(module, node);
            match binding {
                Some(binding) if inputs.contains(&binding) => {
                    let differentiable = module
                        .type_of(node)
                        .is_some_and(|ty| record::is_differentiable(ty) && !record::is_passive(ty));
                    if differentiable && !captured.iter().any(|&(seen, _)| seen == binding) {
                        captured.push((binding, node));
                    }
                }
                Some(_) => stack.push((rhs, depth + 1)),
                None => {}
            }
            continue;
        }
        stack.extend(
            module
                .node(node)
                .children()
                .into_iter()
                .map(|child| (child, depth + 1)),
        );
    }
    captured.sort_by_key(|&(binding, _)| binding);
    captured.into_iter().map(|(_, node)| node).collect()
}

pub(super) fn substitute(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
    bindings: &[(Ref, NodeId)],
    memo: &mut HashMap<NodeId, NodeId>,
    depth: usize,
) -> Option<NodeId> {
    substitute_in(module, inputs, node, bindings, &[], memo, depth)
}

/// `substitute` inside a scope whose own formals `bound` stay as they are.
fn substitute_in(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
    bindings: &[(Ref, NodeId)],
    bound: &[Ref],
    memo: &mut HashMap<NodeId, NodeId>,
    depth: usize,
) -> Option<NodeId> {
    if depth > DEFAULT_MAX_DEPTH {
        return None;
    }
    if let Some(&previous) = memo.get(&node) {
        return Some(previous);
    }
    let replacement = match module.node(node) {
        Node::Ref(reference) => {
            if bound.contains(reference) {
                node
            } else if let Some((_, actual)) =
                bindings.iter().find(|(formal, _)| formal == reference)
            {
                *actual
            } else if reference.ns == RefNs::Local {
                return None;
            } else {
                let (rhs, binding) = resolve_ref_one(module, node);
                if binding.is_some_and(|binding| !inputs.contains(&binding)) {
                    let replaced =
                        substitute_in(module, inputs, rhs, bindings, bound, memo, depth + 1)?;
                    if replaced == rhs { node } else { replaced }
                } else {
                    node
                }
            }
        }
        // A nested callable keeps its own formals; a capture of an outer formal is replaced.
        Node::Call(call) if call.inputs.is_some() => {
            let [body] = *call.args else {
                return None;
            };
            if !call.named.is_empty() || call.head != CallHead::Builtin(BuiltinId::Functionof) {
                return None;
            }
            let entries = reified_inputs(module, node, call.inputs.as_ref()?)?.to_vec();
            let scope: Vec<_> = bound
                .iter()
                .copied()
                .chain(entries.iter().map(|&(_, reference)| reference))
                .collect();
            let shadowed: Vec<_> = bindings
                .iter()
                .filter(|(formal, _)| !scope.contains(formal))
                .copied()
                .collect();
            let replaced = substitute_in(
                module,
                inputs,
                body,
                &shadowed,
                &scope,
                &mut HashMap::new(),
                depth + 1,
            )?;
            if replaced == body {
                node
            } else {
                let function = module.alloc(Node::Call(Call {
                    head: CallHead::Builtin(BuiltinId::Functionof),
                    args: Box::new([replaced]),
                    named: Box::new([]),
                    inputs: Some(Inputs::Spec(entries.into())),
                }));
                if let Some(ty) = module.type_of(node).cloned() {
                    module.set_type(function, ty);
                }
                function
            }
        }
        _ => {
            let children = module.node(node).children();
            let args: Vec<_> = children
                .iter()
                .map(|&child| {
                    substitute_in(module, inputs, child, bindings, bound, memo, depth + 1)
                })
                .collect::<Option<_>>()?;
            if graph::expect_call(module, node, BuiltinId::Get).is_some()
                && let [receiver, selector] = *args.as_slice()
                && let Some(field) = record_field(module, inputs, receiver, selector)
            {
                field
            } else {
                rebuild(module, node, children, args)
            }
        }
    };
    memo.insert(node, replacement);
    Some(replacement)
}

fn record_field(
    module: &Module,
    inputs: &HashSet<BindingId>,
    receiver: NodeId,
    selector: NodeId,
) -> Option<NodeId> {
    let Node::Lit(Scalar::Str(field)) = module.node(selector) else {
        return None;
    };
    let receiver = resolve_unpromoted(module, inputs, receiver)?;
    let record = graph::expect_call(module, receiver, BuiltinId::Record)?;
    record
        .named
        .iter()
        .find(|arg| module.resolve(arg.name) == field.as_ref())
        .map(|arg| arg.value)
}
pub(super) fn bind_value(module: &mut Module, rhs: NodeId, prefix: &str) -> Option<NodeId> {
    let mut index = module.node_count();
    let name = loop {
        let name = module.intern(&format!("{prefix}_{index}"));
        if module.binding_by_name(name).is_none() {
            break name;
        }
        index += 1;
    };
    let ty = module.type_of(rhs)?.clone();
    module.add_binding(Binding {
        name,
        rhs,
        doc: None,
        public: false,
        synthetic: false,
    });
    let reference = module.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }));
    module.set_type(reference, ty);
    Some(reference)
}

fn rebuild(module: &mut Module, node: NodeId, before: Vec<NodeId>, after: Vec<NodeId>) -> NodeId {
    if before == after {
        node
    } else {
        rebuild_with_children(module, node, &after)
    }
}
