use std::sync::Arc;

use symtn_core::{BlockStructure, Placement};
use symtn_dense::{DefaultDenseExecutor, DenseExecutor, Engine};

use crate::ReportsPlacement;

use crate::{
    ConjugateValue, DenseRecouplingScalar, HostKernelAdapter, OperationError,
    RecouplingCoefficientAction, StridedHostKernelAdapter, TreeTransformReplayProfile,
    TreeTransformScalar, TreeTransformStructure, TreeTransformWorkspace,
};

/// Tree-transform execution contract over host-accessible data.
///
/// The raw replay methods take host slices. Placement-aware (device or
/// distributed) transform traits do not inherit from this raw-slice API.
pub trait TreeTransformBackend<D, C>
where
    D: TreeTransformScalar,
    C: Copy,
{
    type Workspace;

    #[expect(
        clippy::too_many_arguments,
        reason = "the raw backend contract keeps workspace, replay structures, buffers, and alpha/beta explicit"
    )]
    fn tree_transform_structure_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>;

    /// Overwrites `dst` with `alpha * T(src)`, the move writing destination
    /// block `b` scaled by `θ_b` from `destination_scales` (`(b, θ_b)`,
    /// strictly increasing offsets; unlisted blocks have `θ_b = 1`).
    ///
    /// The provided implementation has no per-move access: after its zero
    /// and accumulate passes it scales each listed block in place, one extra
    /// pass over those blocks. The structural-recoupling backends fold the
    /// scales into their moves instead.
    #[expect(
        clippy::too_many_arguments,
        reason = "the overwrite backend contract keeps workspace, replay structures, buffers, alpha and destination scales explicit"
    )]
    fn tree_transform_structure_overwrite_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        destination_scales: &[(usize, C)],
    ) -> Result<(), OperationError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        validate_destination_scales(destination_scales)?;
        structure.validate_replay_structures(dst_structure, src_structure)?;
        crate::transform_replay::validate_replay_storage_len(src_structure, src_data.len())?;
        let mut kernels = StridedHostKernelAdapter::default();
        let mut zero_strides = Vec::new();
        // The zero fill never forks: the engine is only admitted, and the
        // fill runs on a serial token rather than one taken from it.
        crate::host_pool::admit(engine)?;
        crate::transform_replay::zero_tree_transform_destination(
            crate::host_pool::Exec::serial(),
            &mut kernels,
            &mut zero_strides,
            dst_structure,
            dst_data,
        )?;
        self.tree_transform_structure_into_raw(
            engine,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            D::one(),
        )?;
        // The block scale never forks: the engine is only admitted, with the
        // entry's own refusals, and the scale runs on a serial token.
        crate::host_pool::admit(engine)?;
        if destination_scales.is_empty() {
            return Ok(());
        }
        scale_destination_blocks(
            crate::host_pool::Exec::serial(),
            &mut kernels,
            dst_structure,
            dst_data,
            destination_scales,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_transform_structure_into_raw_profiled(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        beta: D,
        profile: &mut TreeTransformReplayProfile,
    ) -> Result<(), OperationError> {
        let start = std::time::Instant::now();
        let result = self.tree_transform_structure_into_raw(
            engine,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            beta,
        );
        profile.total += start.elapsed();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_transform_structure_overwrite_into_raw_profiled(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        destination_scales: &[(usize, C)],
        profile: &mut TreeTransformReplayProfile,
    ) -> Result<(), OperationError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let start = std::time::Instant::now();
        let result = self.tree_transform_structure_overwrite_into_raw(
            engine,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            destination_scales,
        );
        profile.total += start.elapsed();
        result
    }
}

fn validate_destination_scales<C>(scales: &[(usize, C)]) -> Result<(), OperationError> {
    if scales.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
        return Err(OperationError::InvalidArgument {
            message: "tree transform destination scales must have strictly increasing offsets",
        });
    }
    Ok(())
}

/// Multiplies every non-empty destination block whose offset `scales` lists
/// by its `θ_b` in place: the provided overwrite's explicit scale pass.
fn scale_destination_blocks<D, C>(
    mut exec: crate::host_pool::Exec<'_>,
    kernels: &mut StridedHostKernelAdapter,
    dst_structure: &BlockStructure,
    dst_data: &mut [D],
    scales: &[(usize, C)],
) -> Result<(), OperationError>
where
    D: TreeTransformScalar + RecouplingCoefficientAction<C>,
    C: Copy,
{
    for index in 0..dst_structure.block_count() {
        let block = dst_structure
            .block(index)
            .map_err(OperationError::from_core_preserving_context)?;
        if block.shape().contains(&0) {
            continue;
        }
        let Ok(at) = scales.binary_search_by_key(&block.offset(), |&(offset, _)| offset) else {
            continue;
        };
        kernels.scale_strided(
            exec.reborrow(),
            dst_data,
            block.shape(),
            &crate::strided::strides_to_isize(block.strides())?,
            crate::strided::offset_to_isize(block.offset())?,
            D::coefficient_as_data(scales[at].1),
        )?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct DenseTreeTransformOperations<E = DefaultDenseExecutor> {
    dense: E,
}

impl DenseTreeTransformOperations<DefaultDenseExecutor> {
    pub fn default_executor() -> Self {
        Self::new(DefaultDenseExecutor::new())
    }
}

impl<E> DenseTreeTransformOperations<E> {
    pub fn new(dense: E) -> Self {
        Self { dense }
    }

    #[inline]
    pub fn placement(&self) -> Placement {
        Placement::Host
    }

    pub fn dense(&self) -> &E {
        &self.dense
    }

    pub fn dense_mut(&mut self) -> &mut E {
        &mut self.dense
    }

    #[inline]
    fn kernel_adapter(&self) -> StridedHostKernelAdapter {
        StridedHostKernelAdapter::default()
    }
}

impl<E: DenseExecutor> DenseTreeTransformOperations<E> {
    /// Owned-output transform on this backend's replay route, exactly as
    /// `tree_transform_structure_overwrite_into_raw` would replay into a
    /// caller buffer of the same length.
    ///
    /// Internal and unstable; see
    /// [`crate::try_tree_transform_structure_overwrite_owned_raw`].
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_tree_transform_structure_overwrite_owned_raw<D, C>(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut TreeTransformWorkspace<D>,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        nout: usize,
        src_data: &[D],
        alpha: D,
    ) -> Result<Option<Vec<D>>, OperationError>
    where
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
        C: Copy + Sync,
    {
        crate::try_tree_transform_structure_overwrite_owned_raw(
            engine,
            &mut self.dense,
            workspace,
            structure,
            dst_structure,
            src_structure,
            nout,
            src_data,
            alpha,
            None,
        )
    }
}

impl<E> ReportsPlacement for DenseTreeTransformOperations<E> {
    #[inline]
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

impl Default for DenseTreeTransformOperations<DefaultDenseExecutor> {
    fn default() -> Self {
        Self::default_executor()
    }
}

impl<E, D, C> TreeTransformBackend<D, C> for DenseTreeTransformOperations<E>
where
    E: DenseExecutor,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    type Workspace = TreeTransformWorkspace<D>;

    fn tree_transform_structure_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError> {
        crate::tree_transform_structure_with_structural_recoupling_raw(
            engine,
            &mut self.kernel_adapter(),
            &mut self.dense,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            beta,
        )
    }

    fn tree_transform_structure_overwrite_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        destination_scales: &[(usize, C)],
    ) -> Result<(), OperationError> {
        crate::tree_transform_structure_overwrite_with_structural_recoupling_raw(
            engine,
            &mut self.kernel_adapter(),
            &mut self.dense,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            destination_scales,
        )
    }

    fn tree_transform_structure_into_raw_profiled(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        beta: D,
        profile: &mut TreeTransformReplayProfile,
    ) -> Result<(), OperationError> {
        crate::tree_transform_structure_with_structural_recoupling_raw_profiled(
            engine,
            &mut self.kernel_adapter(),
            &mut self.dense,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            beta,
            profile,
        )
    }

    fn tree_transform_structure_overwrite_into_raw_profiled(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        src_data: &[D],
        alpha: D,
        destination_scales: &[(usize, C)],
        profile: &mut TreeTransformReplayProfile,
    ) -> Result<(), OperationError> {
        crate::tree_transform_structure_overwrite_with_structural_recoupling_raw_profiled(
            engine,
            &mut self.kernel_adapter(),
            &mut self.dense,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            destination_scales,
            profile,
        )
    }
}

#[cfg(test)]
mod tests;
