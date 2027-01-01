use super::*;

/// Internal, unstable owned-output path for the built-in host executor:
/// takes the destination uninitialised, a large one from the engine's kept
/// blocks, and writes every element exactly once. Returns `Ok(None)` without
/// allocating output when the destination does not have a proof of exact
/// physical overwrite coverage.
///
/// The writer runs on the same route as the initialised replay ([`replay`]).
/// Nothing is published unless every write succeeded. A forced batch policy `dense` cannot honor is refused first,
/// as the initialised replay refuses it, even where `Ok(None)` would follow.
///
/// `profile` accumulates the same phases as the initialised profiled replay
/// (benches and tests only; production callers pass `None`).
///
/// Why public: `symtn-tensors` is a separate crate. This executor seam is not
/// a general backend API; downstream callers must not rely on it.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn try_tree_transform_structure_overwrite_owned_raw<E, D, C>(
    engine: &mut dyn Engine,
    dense: &mut E,
    workspace: &mut TreeTransformWorkspace<D>,
    structure: &TreeTransformStructure<C>,
    dst_structure: &Arc<BlockStructure>,
    src_structure: &Arc<BlockStructure>,
    nout: usize,
    src_data: &[D],
    alpha: D,
    mut profile: Option<&mut TreeTransformReplayProfile>,
) -> Result<Option<Vec<D>>, OperationError>
where
    E: DenseExecutor,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    refuse_unhonored_policy(engine, dense)?;
    let total_start = profile.as_ref().map(|_| std::time::Instant::now());
    let Some(proof) = PhysicalOverwriteProof::new(
        structure,
        dst_structure,
        src_structure,
        src_data.len(),
        nout,
    )?
    else {
        return Ok(None);
    };
    let task = structure.task_view()?;
    task.validate_workspace_requirements::<D>()?;
    if let (Some(profile), Some(start)) = (profile.as_deref_mut(), total_start) {
        profile.validate += start.elapsed();
    }
    if !task.recoupling_plan().is_empty() {
        let start = profile.as_ref().map(|_| std::time::Instant::now());
        if ensure_recoupling_coefficients(workspace, task, structure.identity_marker())? {
            if let (Some(profile), Some(start)) = (profile.as_deref_mut(), start) {
                profile.multi_coefficient_prepare += start.elapsed();
            }
        }
    }
    let writer = OwnedWriter {
        task: ReplayParts::new(task),
        alpha,
    };
    let len = proof.required_len;
    let block = take_block(engine, len);
    let output = initialize_block::<D, OperationError>(block, len, |dst_data| {
        replay(
            engine,
            workspace,
            task,
            structure.parallel_schedule(),
            dst_data,
            src_data,
            &writer,
            &mut (),
            profile.as_deref_mut(),
        )
    })?;
    if let (Some(profile), Some(start)) = (profile, total_start) {
        profile.total += start.elapsed();
    }
    Ok(Some(output))
}

/// Writes one role into uninitialized memory: a Strided plan across
/// `exec` when [`leaf_widens`] admits it, the span leaf otherwise.
#[allow(clippy::too_many_arguments)]
// Measured per-item call overhead requires inlining into serial and leaf loops.
#[inline(always)]
pub(super) fn write_role_uninit<D, F>(
    exec: Exec<'_>,
    gate: &mut LeafGate,
    role: crate::BakedFusedLayout<'_>,
    elements: usize,
    dst: &mut [MaybeUninit<D>],
    src: &[D],
    dst_offset: isize,
    src_offset: isize,
    fused_index: &mut [usize],
    map: F,
) -> Result<(), OperationError>
where
    D: Copy + Send + Sync + Mul<D, Output = D> + One + PartialEq,
    F: Fn(D) -> D + Send + Sync,
{
    if leaf_widens(role, elements, &exec, gate) {
        return wide_write_uninit(role, dst, src, dst_offset, src_offset, exec, map);
    }
    let Some(index) = fused_index.get_mut(..role.dims().len()) else {
        return Err(OperationError::InvalidArgument {
            message: "fused traversal scratch is shorter than the normalized rank",
        });
    };
    span::<Uninit, _, D>(dst, src, role, dst_offset, src_offset, index, &Write(map));
    Ok(())
}

#[cfg(test)]
mod owned_overwrite_tests;
