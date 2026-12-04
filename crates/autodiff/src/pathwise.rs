//! Canonical transports on the active paths of one derivative request.

use std::collections::{HashMap, HashSet};

use flatppl_core::{BuiltinId, Module, Node, NodeId};

use crate::{Boundary, Error, Key};

/// Keep draw identity in the primal graph; expose its transport only to AD.
/// The caller owns `transports` for the whole graph transformation so repeated
/// requests use the same reference variate for each original draw.
pub(super) fn prepare(
    module: &mut Module,
    roots: &[NodeId],
    boundary: &Boundary,
    derivatives: &HashMap<NodeId, NodeId>,
    transports: &mut HashMap<NodeId, (NodeId, NodeId)>,
) -> Result<HashMap<NodeId, NodeId>, Error> {
    enum Visit {
        Enter(Key),
        Finish(NodeId, Vec<Key>),
    }

    let selected: HashSet<_> = boundary.wrt.iter().map(|input| input.key).collect();
    if selected.is_empty() {
        return Ok(HashMap::new());
    }
    let mut activity = HashMap::new();
    let mut pending = HashSet::new();
    let mut draws = Vec::new();
    for &root in roots {
        let mut work = vec![Visit::Enter(boundary.key(module, root)?)];
        while let Some(visit) = work.pop() {
            match visit {
                Visit::Enter(key) => {
                    if activity.contains_key(&key) {
                        continue;
                    }
                    if selected.contains(&key) {
                        activity.insert(key, true);
                        continue;
                    }
                    let Key::Node(node) = key else {
                        activity.insert(key, false);
                        continue;
                    };
                    if boundary.passive.contains(&node) {
                        activity.insert(key, false);
                        continue;
                    }
                    if !pending.insert(key) {
                        return Err(Error::new(Some(node), "cyclic derivative dependency"));
                    }
                    let children = derivatives.get(&node).map_or_else(
                        || value_children(module.node(node)),
                        |&replacement| vec![replacement],
                    );
                    let children = children
                        .iter()
                        .map(|&child| boundary.key(module, child))
                        .collect::<Result<Vec<_>, _>>()?;
                    let continuation = work.len();
                    work.extend(children.iter().rev().copied().map(Visit::Enter));
                    work.insert(continuation, Visit::Finish(node, children));
                }
                Visit::Finish(node, children) => {
                    let key = Key::Node(node);
                    let active = children.iter().any(|child| activity[child]);
                    if active
                        && matches!(module.node(node), Node::Call(call)
                            if matches!(call.head.builtin(), Some(BuiltinId::Draw | BuiltinId::BuiltinSample)))
                    {
                        draws.push(node);
                    }
                    pending.remove(&key);
                    activity.insert(key, active);
                }
            }
        }
    }

    let mut expansions = HashMap::new();
    for draw in draws {
        let transport = match transports.entry(draw) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let pair = flatppl_determinizer::pathwise_transport(module, draw)
                    .map_err(|error| Error::new(Some(error.node), error.reason))?;
                entry.insert(pair)
            }
        }
        .0;
        expansions.insert(draw, transport);
    }
    Ok(expansions)
}

fn value_children(node: &Node) -> Vec<NodeId> {
    let Node::Call(call) = node else {
        return Vec::new();
    };
    // Callback legalization exposes application bodies before this pass. A
    // remaining callable value owns a separate scope, rather than a value path.
    if call.is_reification() {
        return Vec::new();
    }
    match call.head.builtin() {
        Some(BuiltinId::Checked) => call.args.first().copied().into_iter().collect(),
        // RNG state and sample dimensions are fixed during the product.
        Some(BuiltinId::BuiltinSample) => call.args.get(2).copied().into_iter().collect(),
        Some(
            BuiltinId::Lengthof
            | BuiltinId::Sizeof
            | BuiltinId::Indicesof
            | BuiltinId::Indicesof0
            | BuiltinId::Bincounts,
        ) => Vec::new(),
        _ => node.children(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Input;

    fn model(source: &str) -> Module {
        let mut module = flatppl_syntax::parse(source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics
                .iter()
                .all(|diagnostic| diagnostic.severity != flatppl_infer::Severity::Error),
            "{diagnostics:?}"
        );
        module
    }

    fn rhs(module: &Module, name: &str) -> NodeId {
        module
            .bindings()
            .find(|(_, binding)| module.resolve(binding.name) == name)
            .unwrap()
            .1
            .rhs
    }

    fn boundary(module: &Module, name: &str) -> Boundary {
        let (binding, value) = module
            .bindings()
            .find(|(_, binding)| module.resolve(binding.name) == name)
            .unwrap();
        Boundary {
            inputs: HashSet::from([binding]),
            wrt: vec![Input {
                name: value.name,
                key: Key::Input(binding),
                reference: value.rhs,
            }],
            selected_nodes: HashMap::from([(value.rhs, binding)]),
            graph: true,
            ..Boundary::default()
        }
    }

    #[test]
    fn shared_draws_reuse_their_reference_across_requests() {
        let mut module =
            model("x = elementof(reals)\na ~ Normal(x, 1.0)\nb ~ Normal(x, 1.0)\ny = a + a + b\n");
        let selected = boundary(&module, "x");
        let roots = [rhs(&module, "y")];
        let a = rhs(&module, "a");
        let b = rhs(&module, "b");
        let mut transports = HashMap::new();
        let first = prepare(
            &mut module,
            &roots,
            &selected,
            &HashMap::new(),
            &mut transports,
        )
        .unwrap();
        assert_eq!(first.len(), 2);
        assert_ne!(transports[&a].1, transports[&b].1);
        let nodes = module.node_count();
        let second = prepare(
            &mut module,
            &roots,
            &selected,
            &HashMap::new(),
            &mut transports,
        )
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.node_count(), nodes);
    }

    #[test]
    fn inactive_and_selected_draws_need_no_transport() {
        let mut module = model(
            "x = elementof(reals)\nz = elementof(reals)\na ~ Gamma(exp(x), 1.0)\ny = z + a\n",
        );
        let y = rhs(&module, "y");
        let a = rhs(&module, "a");
        let mut transports = HashMap::new();
        let selected = boundary(&module, "z");
        assert!(
            prepare(
                &mut module,
                &[y],
                &selected,
                &HashMap::new(),
                &mut transports
            )
            .unwrap()
            .is_empty()
        );
        let selected = Boundary {
            wrt: vec![Input {
                name: module.intern("a"),
                key: Key::Node(a),
                reference: a,
            }],
            graph: true,
            ..Boundary::default()
        };
        assert!(
            prepare(
                &mut module,
                &[a],
                &selected,
                &HashMap::new(),
                &mut transports
            )
            .unwrap()
            .is_empty()
        );
        assert!(transports.is_empty());
    }
}
