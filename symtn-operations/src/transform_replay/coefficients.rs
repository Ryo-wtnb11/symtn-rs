use super::*;

pub(super) fn ensure_recoupling_coefficients<D, C>(
    workspace: &mut TreeTransformWorkspace<D>,
    task: TreeTransformTaskView<'_, C>,
    structure_identity: &Arc<()>,
) -> Result<bool, OperationError>
where
    D: RecouplingCoefficientAction<C>,
    C: Copy,
{
    let plan = task.recoupling_plan();
    // Why not key by the shared categorical payload alone: different layout
    // bindings can reorder Multi jobs by element count and therefore require
    // different packed RHS orders for the same categorical matrices.
    let same_structure = workspace
        .coefficient_structure_identity
        .as_ref()
        .and_then(Weak::upgrade)
        .is_some_and(|identity| Arc::ptr_eq(&identity, structure_identity));
    if same_structure && workspace.coefficient_scratch.len() == plan.coefficient_len() {
        return Ok(false);
    }

    // Why first: a refill that fails partway must not leave the previous
    // structure's identity over a partly rewritten pack, which a later call of
    // that structure would reuse whenever the partial length equals its own.
    workspace.coefficient_structure_identity = None;
    workspace.coefficient_scratch.clear();
    workspace
        .coefficient_scratch
        .reserve(plan.coefficient_len());
    // Preserve entry order: each job's rhs_offset addresses this exact pack.
    for (block_index, _) in plan.entries() {
        let block = recoupling_multi_block(task, block_index)?;
        let TreeTransformBlock::Multi {
            dst_count,
            src_count,
            ..
        } = *block
        else {
            continue;
        };
        let coefficient_len = src_count
            .checked_mul(dst_count)
            .ok_or_else(|| OperationError::ElementCountOverflow)?;
        let coefficients = task.block_matrix(block_index).unwrap_or_default();
        if coefficients.len() != coefficient_len {
            return Err(OperationError::CoefficientCountMismatch {
                expected: coefficient_len,
                actual: coefficients.len(),
            });
        }
        workspace.coefficient_scratch.extend(
            coefficients
                .iter()
                .map(|&coefficient| D::coefficient_as_data(coefficient)),
        );
    }
    if workspace.coefficient_scratch.len() != plan.coefficient_len() {
        return Err(OperationError::CoefficientCountMismatch {
            expected: plan.coefficient_len(),
            actual: workspace.coefficient_scratch.len(),
        });
    }
    workspace.coefficient_structure_identity = Some(Arc::downgrade(structure_identity));
    #[cfg(any(test, feature = "testing"))]
    {
        workspace.coefficient_pack_builds += 1;
    }
    Ok(true)
}

#[cfg(test)]
mod coefficient_cache_tests;
