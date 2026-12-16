use super::*;

pub(crate) fn validate_replay_storage_len(
    structure: &BlockStructure,
    actual_len: usize,
) -> Result<(), OperationError> {
    let expected = structure.required_len();
    if actual_len != expected {
        return Err(OperationError::ElementCountMismatch {
            expected,
            actual: actual_len,
        });
    }
    Ok(())
}

pub(crate) fn zero_tree_transform_destination<A, D>(
    mut exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    dst_structure: &BlockStructure,
    dst_data: &mut [D],
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy + Zero + One,
{
    validate_replay_storage_len(dst_structure, dst_data.len())?;
    let zero = [D::zero()];
    let mut dst_strides = Vec::new();
    for block_index in 0..dst_structure.block_count() {
        let block = dst_structure.block(block_index)?;
        zero_strides.clear();
        zero_strides.resize(block.shape().len(), 0);
        dst_strides.clear();
        for &stride in block.strides() {
            dst_strides
                .push(isize::try_from(stride).map_err(|_| OperationError::ElementCountOverflow)?);
        }
        kernels.copy_scale_strided_baked(
            exec.reborrow(),
            dst_data,
            &zero,
            block.shape(),
            &dst_strides,
            zero_strides,
            offset_to_isize(block.offset())?,
            0,
            false,
            D::one(),
            None,
            None,
        )?;
    }
    Ok(())
}

/// One Single block of compiled replay on the caller's token share, into
/// `dst_data` whose first element is destination element `dst_start`: the
/// adapter's planned overwrite when Strided widens the block on that share
/// ([`admitted_plan`]), the strided kernel otherwise.
#[allow(clippy::too_many_arguments)]
// Leaf paths walk each item inline into their item-list loop (see `span`).
#[inline(always)]
pub(super) fn tree_transform_single_on_token<A, D, C>(
    mut exec: crate::host_pool::Exec<'_>,
    gate: &mut LeafGate<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    fused_index: Option<&mut [usize]>,
    layouts: &TreeTransformLayoutTable,
    dst_index: usize,
    src_index: usize,
    coefficient: C,
    source_conjugate: bool,
    dst_data: &mut [D],
    dst_start: isize,
    src_data: &[D],
    alpha: D,
    mode: DestinationMode<D>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy
        + Send
        + Sync
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + RecouplingCoefficientAction<C>,
    C: Copy + Sync,
{
    let role = layouts.role(dst_index)?;
    let dst = layouts.entry(dst_index);
    let dst_offset = dst.offset - dst_start;
    let src_offset = layouts.entry(src_index).offset;
    let scale = TransformScale::new(alpha, coefficient);
    if mode.overwrites() {
        if let Some(plan) = admitted_plan(role, dst.element_count, &exec, gate) {
            if let Some(result) = kernels.planned_transform(
                exec.reborrow(),
                plan,
                role,
                dst_data,
                src_data,
                dst_offset,
                src_offset,
                source_conjugate,
                scale,
            ) {
                return result;
            }
        }
    }
    kernels.transform_strided_baked(
        exec,
        zero_strides,
        dst_data,
        src_data,
        role.dims(),
        role.dst_strides(),
        role.src_strides(),
        dst_offset,
        src_offset,
        source_conjugate,
        scale,
        match mode {
            DestinationMode::Axpby(beta) => Some(beta),
            DestinationMode::Overwrite => None,
        },
        Some(role),
        fused_index,
    )
}

#[cfg(any(test, feature = "testing"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn tree_transform_single_with_strided_kernel<A, D, C>(
    exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    fused_index: Option<&mut [usize]>,
    layouts: &TreeTransformLayoutTable,
    dst_index: usize,
    src_index: usize,
    coefficient: C,
    source_conjugate: bool,
    dst_data: &mut [D],
    src_data: &[D],
    alpha: D,
    mode: DestinationMode<D>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy + One + PartialEq + RecouplingCoefficientAction<C>,
    C: Copy,
{
    let role = layouts.role(dst_index)?;
    kernels.transform_strided_baked(
        exec,
        zero_strides,
        dst_data,
        src_data,
        role.dims(),
        role.dst_strides(),
        role.src_strides(),
        layouts.entry(dst_index).offset,
        layouts.entry(src_index).offset,
        source_conjugate,
        TransformScale::new(alpha, coefficient),
        match mode {
            DestinationMode::Axpby(beta) => Some(beta),
            DestinationMode::Overwrite => None,
        },
        Some(role),
        fused_index,
    )
}

/// Applies a batch of Multi-block recoupling matrices over shared flat scratch
/// buffers: per job, the column-major
/// (element_count x dst_count) destination block receives `source_block *
/// U^T`, with `recoupling_coefficients_dst_src` (row-major `U[dst, src]`)
/// reinterpreted as the column-major (src_count x dst_count) matrix `U^T`.
/// This is TensorKit's `_add_transform_multi!` `mul!` step submitted as one
/// grouped call; the naive per-element loop in the kernel adapter remains
/// only for adapters without a dense executor. Job offsets are relative to the
/// supplied chunk scratch, matching the trusted-view validation contract.
pub(super) fn recoupling_gemm_batch<E, D>(
    engine: &mut dyn Engine,
    dense: &mut E,
    destination: &mut [D],
    source: &[D],
    coefficients: &[D],
    jobs: &[DenseGemmBatchJob],
    runs: &[usize],
) -> Result<(), OperationError>
where
    E: DenseExecutor,
    D: DenseRecouplingScalar,
{
    let dst_shape = [destination.len()];
    let lhs_shape = [source.len()];
    let rhs_shape = [coefficients.len()];
    let flat_strides = [1];
    let lhs = D::dense_read(symtn_dense::DenseView::new_trusted(
        source,
        &lhs_shape,
        &flat_strides,
        0,
    ));
    let rhs = D::dense_read(symtn_dense::DenseView::new_trusted(
        coefficients,
        &rhs_shape,
        &flat_strides,
        0,
    ));
    let output = D::dense_write(symtn_dense::DenseViewMut::new_trusted(
        destination,
        &dst_shape,
        &flat_strides,
        0,
    ));
    dense
        .matmul_batch_axpby_into(
            engine,
            output,
            lhs,
            rhs,
            jobs,
            runs,
            [symtn_dense::MatrixOp::Identity; 2],
            D::one().dense_scalar(),
            D::zero().dense_scalar(),
        )
        .map_err(OperationError::Dense)
}

#[cfg(any(test, feature = "testing"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn tree_transform_multi_with_pack_gemm_scatter<A, D, C>(
    exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    workspace: &mut TreeTransformWorkspace<D>,
    layouts: &TreeTransformLayoutTable,
    dst_layout_start: usize,
    dst_count: usize,
    src_layout_start: usize,
    src_count: usize,
    element_count: usize,
    recoupling_coefficients_dst_src: &[C],
    source_conjugate: bool,
    dst_data: &mut [D],
    src_data: &[D],
    alpha: D,
    mode: DestinationMode<D>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy + Zero + One + RecouplingCoefficientAction<C>,
    C: Copy,
{
    let source_len = element_count
        .checked_mul(src_count)
        .ok_or_else(|| OperationError::ElementCountOverflow)?;
    let destination_len = element_count
        .checked_mul(dst_count)
        .ok_or_else(|| OperationError::ElementCountOverflow)?;
    workspace.prepare_packed_buffers(source_len, destination_len, D::zero());
    let TreeTransformWorkspace {
        zero_strides,
        packed,
        fused_indices,
        ..
    } = workspace;
    tree_transform_multi_with_scratch_buffers(
        exec,
        kernels,
        zero_strides,
        Some(fused_indices.as_mut_slice()),
        packed,
        layouts,
        dst_layout_start,
        dst_count,
        src_layout_start,
        src_count,
        element_count,
        recoupling_coefficients_dst_src,
        source_conjugate,
        dst_data,
        src_data,
        alpha,
        mode,
    )
}

#[cfg(any(test, feature = "testing"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn tree_transform_multi_with_scratch_buffers<A, D, C>(
    mut exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    mut fused_index: Option<&mut [usize]>,
    scratch: &mut TreeTransformScratchBuffers<D>,
    layouts: &TreeTransformLayoutTable,
    dst_layout_start: usize,
    dst_count: usize,
    src_layout_start: usize,
    src_count: usize,
    element_count: usize,
    recoupling_coefficients_dst_src: &[C],
    source_conjugate: bool,
    dst_data: &mut [D],
    src_data: &[D],
    alpha: D,
    mode: DestinationMode<D>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy + One + RecouplingCoefficientAction<C>,
    C: Copy,
{
    for src_index in 0..src_count {
        pack_layout_into_column(
            exec.reborrow(),
            kernels,
            fused_index.as_deref_mut(),
            layouts,
            src_layout_start + src_index,
            src_data,
            scratch.source_mut().as_mut_slice(),
            src_index * element_count,
            source_conjugate,
        )?;
    }

    {
        let (source, destination) = scratch.source_and_destination_mut();
        kernels.recoupling_src_times_u_transpose(
            exec.reborrow(),
            destination.as_mut_slice(),
            source.as_slice(),
            recoupling_coefficients_dst_src,
            element_count,
            src_count,
            dst_count,
        )?;
    }

    for dst_index in 0..dst_count {
        scatter_column_into_layout(
            exec.reborrow(),
            kernels,
            zero_strides,
            fused_index.as_deref_mut(),
            layouts,
            dst_layout_start + dst_index,
            scratch.destination().as_slice(),
            dst_index * element_count,
            dst_data,
            alpha,
            mode,
        )?;
    }
    Ok(())
}

#[cfg(any(test, feature = "testing"))]
#[expect(
    clippy::too_many_arguments,
    reason = "the packing kernel keeps layout authority, source and destination slices, offset, and conjugation explicit"
)]
pub(super) fn pack_layout_into_column<A, T>(
    exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    fused_index: Option<&mut [usize]>,
    layouts: &TreeTransformLayoutTable,
    entry_index: usize,
    src_data: &[T],
    packed: &mut [T],
    packed_offset: usize,
    source_conjugate: bool,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<T>,
    T: Copy + One,
{
    let role = layouts.role(entry_index)?;
    let packed_offset = offset_to_isize(packed_offset)?;
    kernels.copy_scale_strided_baked(
        exec,
        packed,
        src_data,
        role.dims(),
        role.dst_strides(),
        role.src_strides(),
        packed_offset,
        layouts.entry(entry_index).offset,
        source_conjugate,
        T::one(),
        Some(role),
        fused_index,
    )
}

/// One recoupling scatter column of compiled replay on the caller's token
/// share, into `dst_data` whose first element is destination element
/// `dst_start`: the adapter's planned overwrite when Strided widens the
/// column on that share ([`admitted_plan`]), the strided scatter otherwise.
#[allow(clippy::too_many_arguments)]
// Leaf paths walk each item inline into their item-list loop (see `span`).
#[inline(always)]
pub(super) fn scatter_column_on_token<A, T>(
    mut exec: crate::host_pool::Exec<'_>,
    gate: &mut LeafGate<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    fused_index: Option<&mut [usize]>,
    layouts: &TreeTransformLayoutTable,
    entry_index: usize,
    packed: &[T],
    packed_offset: usize,
    dst_data: &mut [T],
    dst_start: isize,
    alpha: T,
    mode: DestinationMode<T>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<T>,
    T: Copy
        + Send
        + Sync
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue,
{
    let role = layouts.role(entry_index)?;
    let dst = layouts.entry(entry_index);
    let dst_offset = dst.offset - dst_start;
    let packed_offset = offset_to_isize(packed_offset)?;
    if mode.overwrites() {
        if let Some(plan) = admitted_plan(role, dst.element_count, &exec, gate) {
            if let Some(result) = kernels.planned_scatter(
                exec.reborrow(),
                plan,
                role,
                dst_data,
                packed,
                dst_offset,
                packed_offset,
                alpha,
            ) {
                return result;
            }
        }
    }
    scatter_role(
        exec,
        kernels,
        zero_strides,
        fused_index,
        role,
        dst_offset,
        packed,
        packed_offset,
        dst_data,
        alpha,
        mode,
    )
}

#[cfg(any(test, feature = "testing"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_column_into_layout<A, T>(
    exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    fused_index: Option<&mut [usize]>,
    layouts: &TreeTransformLayoutTable,
    entry_index: usize,
    packed: &[T],
    packed_offset: usize,
    dst_data: &mut [T],
    alpha: T,
    mode: DestinationMode<T>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<T>,
    T: Copy,
{
    let role = layouts.role(entry_index)?;
    scatter_role(
        exec,
        kernels,
        zero_strides,
        fused_index,
        role,
        layouts.entry(entry_index).offset,
        packed,
        offset_to_isize(packed_offset)?,
        dst_data,
        alpha,
        mode,
    )
}

/// A scatter column's strided kernel over its resolved role and offsets.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_role<A, T>(
    exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    fused_index: Option<&mut [usize]>,
    role: crate::BakedFusedLayout<'_>,
    offset: isize,
    packed: &[T],
    packed_offset: isize,
    dst_data: &mut [T],
    alpha: T,
    mode: DestinationMode<T>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<T>,
    T: Copy,
{
    match mode {
        DestinationMode::Axpby(beta) => {
            zero_strides.clear();
            kernels.axpby_strided_baked(
                exec,
                dst_data,
                packed,
                role.dims(),
                role.dst_strides(),
                role.src_strides(),
                offset,
                packed_offset,
                alpha,
                beta,
                Some(role),
                fused_index,
            )
        }
        DestinationMode::Overwrite => kernels.copy_scale_strided_baked(
            exec,
            dst_data,
            packed,
            role.dims(),
            role.dst_strides(),
            role.src_strides(),
            offset,
            packed_offset,
            false,
            alpha,
            Some(role),
            fused_index,
        ),
    }
}

/// The fields of a [`TreeTransformBlock::Multi`] that replay reads.
#[derive(Clone, Copy)]
pub(super) struct MultiBlock {
    pub(super) dst_layout_start: usize,
    pub(super) dst_count: usize,
    pub(super) src_layout_start: usize,
    pub(super) src_count: usize,
    pub(super) coefficient_start: usize,
    pub(super) element_count: usize,
}

/// The Multi block `index` of `blocks`, which a recoupling plan entry names.
pub(super) fn recoupling_multi_block(
    blocks: &[TreeTransformBlock],
    index: usize,
) -> Result<MultiBlock, OperationError> {
    match blocks.get(index) {
        Some(&TreeTransformBlock::Multi {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            coefficient_start,
            element_count,
            ..
        }) => Ok(MultiBlock {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            coefficient_start,
            element_count,
        }),
        Some(TreeTransformBlock::Single { .. }) => Err(OperationError::InvalidArgument {
            message: "tree transform recoupling plan references a single block",
        }),
        None => Err(OperationError::BlockIndexOutOfBounds {
            tensor: "recoupling block",
            index,
            count: blocks.len(),
        }),
    }
}

#[cfg(any(test, feature = "testing"))]
pub(super) fn scale_inactive_destinations<A, D, C>(
    mut exec: crate::host_pool::Exec<'_>,
    kernels: &mut A,
    zero_strides: &mut Vec<isize>,
    task: TreeTransformTaskView<'_, C>,
    dst_data: &mut [D],
    mode: DestinationMode<D>,
) -> Result<(), OperationError>
where
    A: HostKernelAdapter<D>,
    D: Copy + PartialEq + Zero + One,
    C: Copy,
{
    match mode {
        DestinationMode::Axpby(beta) => {
            if beta == D::one() {
                return Ok(());
            }
            // Scaling the complete storage would also mutate padding not owned by any
            // block, so compile only the destination layouts with no active replay.
            for &layout_index in task.inactive_destination_layouts() {
                let (dims, strides) = task.layouts().inactive_role(layout_index)?;
                kernels.scale_strided(
                    exec.reborrow(),
                    dst_data,
                    dims,
                    strides,
                    task.layouts().entry(layout_index).offset,
                    beta,
                )?;
            }
        }
        DestinationMode::Overwrite => {
            let zero = [D::zero()];
            for &layout_index in task.inactive_destination_layouts() {
                let (dims, strides) = task.layouts().inactive_role(layout_index)?;
                zero_strides.clear();
                zero_strides.resize(dims.len(), 0);
                kernels.copy_scale_strided_baked(
                    exec.reborrow(),
                    dst_data,
                    &zero,
                    dims,
                    strides,
                    zero_strides,
                    task.layouts().entry(layout_index).offset,
                    0,
                    false,
                    D::one(),
                    None,
                    None,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod allocation_replay_tests;
