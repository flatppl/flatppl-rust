//! Spec §05 axis-position checks: where an `Axis` and an `AxisList` may appear.
//!
//! §05 "Axis names and aggregation": "an axis name is legal only as an entry in
//! `aggregate`'s `output_axes` axis list, as an index inside `[...]` within the
//! body, or as a binder on the left-hand side of `:=`. Used anywhere else it is
//! a static error."
//!
//! §05 "Note on axis names": "The grammar likewise admits `AxisList` as a
//! `Primary`, but it is legal only as the `output_axes` argument of an
//! `aggregate` or `metricsum` call and as the axis-list binder of an
//! `AggregateBinding` or `MetricsumBinding`; anywhere else it is a static
//! error. Unlike `ArrayLiteral`, `AxisList` may be empty".
//!
//! Both rules are *positional*, so they need the parent chain the memoised
//! type trace does not carry — hence a separate structural pre-pass.
//!
//! The two `:=` statement forms need no case of their own: the parser lowers
//! `C[.i] := e` to `aggregate(sum, [.i], e)` and `g: C[.i^] := e` to
//! `metricsum(g, [.i^], e)`, so a binder and a spelled-out `output_axes`
//! argument are the same IR position.

use flatppl_core::BuiltinId;
use flatppl_core::{CallHead, Idx, Module, Node, NodeId};

use crate::Diagnostic;

/// The position a node occupies, for the two §05 rules.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// The `output_axes` argument of an `aggregate` / `metricsum` call — the
    /// only place an `AxisList` is legal, and where both `:=` binders land.
    OutputAxes,
    /// An index argument of a `get` lexically inside an aggregation body — the
    /// only place a bare axis name is legal. §04 "Multi-axis aggregation" spells
    /// both surface forms out: "array indexing may contain axis names, like
    /// `A[.i, 1, .j]` or `get(A, .i, 1, .j)`".
    Index,
    /// Any other expression position: neither an `Axis` nor an `AxisList`.
    Value,
}

enum Work {
    Enter(NodeId, Slot, bool),
    Leave(NodeId, bool, usize),
}

/// Every §05 axis-position violation in `module`, as `(offending node,
/// diagnostic)`. The caller marks each node `Failed` before the type trace runs,
/// so a refused bracket raises exactly one error rather than a cascade.
pub(crate) fn position_errors(m: &Module) -> Vec<(NodeId, Diagnostic)> {
    let mut out = Vec::new();
    let mut valid = vec![[false; 2]; m.node_count()];
    // Schedule in reverse to preserve source order for diagnostics.
    let mut pending: Vec<_> = m
        .bindings()
        .map(|(_, b)| Work::Enter(b.rhs, Slot::Value, false))
        .collect();
    pending.reverse();
    while let Some(work) = pending.pop() {
        let (id, slot, in_body) = match work {
            Work::Enter(id, slot, in_body) => (id, slot, in_body),
            Work::Leave(id, in_body, before) => {
                // Invalid uses still report a diagnostic at each occurrence.
                if out.len() == before {
                    valid[id.index()][usize::from(in_body)] = true;
                }
                continue;
            }
        };
        let node = m.node(id);
        let Node::Call(c) = node else {
            if let Node::Axis(ax) = node
                && slot != Slot::Index
            {
                out.push((id, axis_error(m, id, ax.name)));
            }
            continue;
        };

        // A call sets its own argument slots. Only the enclosing body
        // changes their legality. Bare axes and axis lists always use their slot.
        if valid[id.index()][usize::from(in_body)] {
            continue;
        }
        if is_axis_list(m, c) {
            if slot != Slot::OutputAxes {
                out.push((id, axis_list_error(id, c.args.is_empty())));
            }
            // Reported through the bracket either way: the entries of a legal
            // list are legal, and refused entries add nothing.
            continue;
        }

        pending.push(Work::Leave(id, in_body, out.len()));

        let head = c.head.bare_name(m);
        match head {
            // `aggregate(f_reduction, output_axes, expr)` /
            // `metricsum(metric, output_axes, expr)` (spec §04).
            Some("aggregate" | "metricsum") => {
                for (i, &a) in c.args.iter().enumerate().rev() {
                    let child = if i == 1 {
                        Slot::OutputAxes
                    } else {
                        Slot::Value
                    };
                    pending.push(Work::Enter(a, child, in_body || i == 2));
                }
                // No keyword branch: distinguished inputs cannot be passed by
                // keyword (§04 Calling conventions); special_arity_check
                // refuses that spelling before the axis scan.
            }
            Some("get") => {
                pending.extend(
                    c.named
                        .iter()
                        .rev()
                        .map(|n| Work::Enter(n.value, Slot::Value, in_body)),
                );
                let index_slot = if in_body { Slot::Index } else { Slot::Value };
                for (i, &a) in c.args.iter().enumerate().rev() {
                    let child = if i == 0 { Slot::Value } else { index_slot };
                    pending.push(Work::Enter(a, child, in_body));
                }
            }
            _ => {
                pending.extend(
                    c.named
                        .iter()
                        .rev()
                        .map(|n| Work::Enter(n.value, Slot::Value, in_body)),
                );
                pending.extend(
                    c.args
                        .iter()
                        .rev()
                        .map(|&a| Work::Enter(a, Slot::Value, in_body)),
                );
            }
        }
        if let CallHead::User(callee) = c.head {
            pending.push(Work::Enter(callee, Slot::Value, in_body));
        }
    }
    out
}

/// Is this `vector` call an `AxisList` rather than an `ArrayLiteral`?
///
/// Both print as the same `vector` call, so the entries decide. An empty one is
/// an `AxisList`: §05's `ArrayLiteral ::= "[" Expression ("," Expression)* ","?
/// "]"` admits no empty form, while "Unlike `ArrayLiteral`, `AxisList` may be
/// empty".
fn is_axis_list(m: &Module, c: &flatppl_core::Call) -> bool {
    if !matches!(c.head, CallHead::Builtin(BuiltinId::Vector)) {
        return false;
    }
    if !c.named.is_empty() {
        return false;
    }
    c.args.iter().all(|&a| matches!(m.node(a), Node::Axis(_)))
}

fn axis_list_error(id: NodeId, empty: bool) -> Diagnostic {
    let empty_note = if empty {
        " `[]` has no other reading: §05's `ArrayLiteral` admits no empty form, so this is an \
         empty axis list, not an empty vector — a derived size (`filter`, `selectbins`, \
         `lengthof`) is how an empty array arises."
    } else {
        ""
    };
    Diagnostic::error_at(
        id,
        format!(
            "an axis list is legal only as `output_axes` (spec §05 \"Note on axis names\": \"The \
             grammar likewise admits `AxisList` as a `Primary`, but it is legal only as the \
             `output_axes` argument of an `aggregate` or `metricsum` call and as the axis-list \
             binder of an `AggregateBinding` or `MetricsumBinding`; anywhere else it is a static \
             error\").{empty_note}"
        ),
    )
}

fn axis_error(m: &Module, id: NodeId, name: flatppl_core::Symbol) -> Diagnostic {
    Diagnostic::error_at(
        id,
        format!(
            "axis name `.{}` is out of position (spec §05 \"Axis names and aggregation\": \"an \
             axis name is legal only as an entry in `aggregate`'s `output_axes` axis list, as an \
             index inside `[...]` within the body, or as a binder on the left-hand side of `:=`. \
             Used anywhere else it is a static error\"); axis names are not values",
            m.resolve(name)
        ),
    )
}
