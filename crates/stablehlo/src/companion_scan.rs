//! A bounded GPU solve for a companion scan's last-register history.

use super::*;

impl Emitter<'_> {
    pub(super) fn lower_companion_history(
        &mut self,
        args: &[NodeId],
    ) -> Option<Result<Value, EmitError>> {
        let &[project, scan] = args else { return None };
        if self.target != crate::Target::Gpu
            || self.region_depth != 0
            || !self.broadcast_frame.is_empty()
            || !self.call_frame.is_empty()
            || self.host_batch
            || self.runtime_batch_rank != 0
        {
            return None;
        }
        let scan = self.resolve_ref_one(scan);
        let call = flatppl_core::graph::expect_call(self.m, scan, BuiltinId::Scan)?;
        let &[function, initial, items, weights] = call.args.as_ref() else {
            return None;
        };
        // Transposed vectors share the physical shape but have different products.
        if !call.named.is_empty()
            || ![initial, weights].into_iter().all(|node| {
                matches!(self.type_of(node), Some(Type::Array { elem, .. })
                    if matches!(elem.as_ref(), Type::Scalar(flatppl_core::ScalarType::Real)))
            })
        {
            return None;
        }
        let (body, entries) = self.callable_parts(project).ok()?;
        let &[(_, formal)] = entries.as_slice() else {
            return None;
        };
        let call = flatppl_core::graph::expect_call(self.m, body, BuiltinId::Get)?;
        let &[state, index] = call.args.as_ref() else {
            return None;
        };
        if !call.named.is_empty() || !matches!(self.m.node(state), Node::Ref(r) if *r == formal) {
            return None;
        }
        let mut trial = self.clone();
        let [initial, items, weights] =
            [initial, items, weights].map(|node| trial.lower_node(node));
        let (initial, items, weights) = (initial.ok()?, items.ok()?, weights.ok()?);
        let vector_length = |value: &Value| match &value.ty {
            MlirTy::Ranked(dims)
                if value.elem == ElemKind::Real && trial.batch_rank(value) == 0 =>
            {
                match dims.as_slice() {
                    [Some(n)] => Some(*n),
                    _ => None,
                }
            }
            _ => None,
        };
        let n = vector_length(&items)?;
        let k = vector_length(&initial)?;
        // Dense doubling is cubic in the number of steps. Keep the CPU and
        // long histories on their serial recurrence, and bound GPU code/data.
        // Tiny reverse-mode loops already unroll more cheaply than this solve.
        if !(8..=128).contains(&n) || !(1..=32).contains(&k) || vector_length(&weights)? != k {
            return None;
        }
        let inputs = flatppl_core::query::promoted_input_names(self.m)
            .into_iter()
            .filter_map(|name| self.m.binding_by_name(name))
            .collect();
        flatppl_optimise::companion_scan_step(self.m, &inputs, function, k as u32)?;
        let last = flatppl_core::graph::expect_call(self.m, index, BuiltinId::Lengthof)
            .is_some_and(|c| {
                matches!(c.args.as_ref(), [node]
                if matches!(self.m.node(*node), Node::Ref(r) if *r == formal))
            });
        if !last {
            let index = trial.lower_node(index).ok()?;
            if trial.constant_int(&index) != Some(k as i64) {
                return None;
            }
        }
        let result = trial.companion_history(scan, initial, items, weights, n, k);
        if result.is_ok() {
            *self = trial;
        }
        Some(result)
    }

    fn companion_history(
        &mut self,
        id: NodeId,
        initial: Value,
        items: Value,
        weights: Value,
        n: u64,
        k: u64,
    ) -> Result<Value, EmitError> {
        let zero = self.constant(0.0, MlirTy::Ranked(vec![Some(1)]));
        let padded = self.concatenate(id, &[zero.clone(), weights, zero])?;
        // Row t reads z[t..t+k] in original register/coefficient order,
        // where z = [initial, output]. All other coefficients are zero.
        let indices = (0..n)
            .flat_map(|t| (0..k + n).map(move |j| if j >= t && j < t + k { j - t + 1 } else { 0 }))
            .map(|index| index.to_string())
            .collect::<Vec<_>>();
        let count = n * (k + n);
        let ty = MlirTy::Ranked(vec![Some(count)]);
        let text = ty.render(self.dtype, ElemKind::Int);
        let ssa = self.pure(format!(
            "stablehlo.constant dense<[{}]> : {text}",
            indices.join(", ")
        ));
        let indices = Value {
            ssa,
            ty,
            elem: ElemKind::Int,
        };
        let band = self.gather_axis(&padded, &indices, 0, 0);
        let band = self.reshape(&band, MlirTy::Ranked(vec![Some(n), Some(k + n)]));
        let prefix = self.slice(&band, &[0, 0], &[n, k], &[1, 1]);
        let mut rhs = self.matvec(&prefix, &initial);
        rhs = self.mul(&items, &rhs);
        let band = self.slice(&band, &[0, k], &[n, k + n], &[1, 1]);
        let factors = self.broadcast_in_dim(&items, &[0], band.ty.clone());
        let mut power = self.mul(&factors, &band);
        // y = b + P y, with P strictly lower triangular. After each level,
        // rhs contains twice as many terms of its finite Neumann series.
        let mut span = 1;
        while span < n {
            let contribution = self.matvec(&power, &rhs);
            rhs = self.add(&rhs, &contribution);
            span *= 2;
            if span < n {
                power = self.matmat(&power, &power);
            }
        }
        Ok(rhs)
    }
}
