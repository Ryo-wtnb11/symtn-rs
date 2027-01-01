use num_traits::One;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use symtn_core::Placement;
use symtn_dense::Engine;
use symtn_dense::{DenseExecutor, DenseView, DenseViewMut};
use symtn_operations::fusion_replay::{ContractDestinationInit, MatrixOp, Rank2GemmBatchJob};

use symtn_operations::fusion_replay::Rank2Gemm;

use super::fusion_block::{BackendRank2Gemm, ZeroThenInto};

use crate::{
    ConjugateValue, DenseBlockScalar, DenseTreeTransformOperations, OperationError,
    RecouplingCoefficientAction, ReportsPlacement,
};

/// Tensor-contraction execution contract over host-accessible data.
///
/// The raw replay methods take host slices. Placement-aware (device or
/// distributed) contraction traits do not inherit from this raw-slice API.
pub trait TensorContractBackend<D, C = f64>
where
    D: DenseBlockScalar + ConjugateValue + RecouplingCoefficientAction<C>,
    C: Copy + One,
{
    type Workspace;

    /// Batched accumulate-form rank-2 GEMM addressed by element offsets into
    /// shared column-major buffers (see [`Rank2GemmBatchJob`]): each job's
    /// destination block receives
    /// `alpha * ops[0](lhs_block) * ops[1](rhs_block) + beta * dst_block`
    /// (BLAS semantics) with the `beta` of `init`, for each of `members`
    /// stacked members, member `i` of the destination, `lhs` and `rhs` lying
    /// `i * strides` elements after member 0 (`strides` is not read for one
    /// member). The caller guarantees that every job stays inside one member
    /// and a member's destination ranges are pairwise disjoint, so
    /// implementations may run jobs and members in any order or concurrently.
    /// One GEMM is a one-job batch of one member.
    ///
    /// `runs` is the batch's plan-time run partition, a routing hint for
    /// backends that route runs.
    #[expect(
        clippy::too_many_arguments,
        reason = "the raw backend trait keeps shared buffers, jobs, run partition, members, operand ops, alpha and the destination's state explicit"
    )]
    fn matmul_rank2_batch_axpby_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        dst_data: &mut [D],
        lhs_data: &[D],
        rhs_data: &[D],
        jobs: &[Rank2GemmBatchJob],
        runs: &[usize],
        members: usize,
        strides: [usize; 3],
        ops: [MatrixOp; 2],
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>;

    /// Batched overwrite GEMM into uninitialized job segments, reporting
    /// each finished job: [`Rank2Gemm::matmul_rank2_batch_fresh`] at this
    /// boundary. The default zero-fills each job's piece and runs it through
    /// [`Self::matmul_rank2_batch_axpby_into_raw`] with `beta = 0`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn matmul_rank2_batch_fresh_raw<'a>(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        segments: &mut [(usize, &'a mut [MaybeUninit<D>])],
        lhs_data: &[D],
        rhs_data: &[D],
        jobs: &[Rank2GemmBatchJob],
        ops: [MatrixOp; 2],
        alpha: D,
        written: &mut dyn FnMut(usize, &'a mut [D]),
    ) -> Result<(), OperationError> {
        ZeroThenInto(BackendRank2Gemm::<Self, Self::Workspace, C>::new(
            self, workspace,
        ))
        .matmul_rank2_batch_fresh(
            engine, segments, lhs_data, rhs_data, jobs, ops, alpha, written,
        )
    }
}

/// The Host contraction workspace. The Host batch GEMM keeps no scratch of
/// its own, so this carries only the scalar type the backend is bound to.
#[derive(Clone, Debug)]
pub struct TensorContractWorkspace<T>(PhantomData<T>);

impl<T> Default for TensorContractWorkspace<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T> ReportsPlacement for TensorContractWorkspace<T> {
    #[inline]
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

impl<E, D, C> TensorContractBackend<D, C> for DenseTreeTransformOperations<E>
where
    E: DenseExecutor,
    D: DenseBlockScalar + ConjugateValue + RecouplingCoefficientAction<C>,
    C: Copy + One,
{
    type Workspace = TensorContractWorkspace<D>;

    fn matmul_rank2_batch_axpby_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        _workspace: &mut Self::Workspace,
        dst_data: &mut [D],
        lhs_data: &[D],
        rhs_data: &[D],
        jobs: &[Rank2GemmBatchJob],
        runs: &[usize],
        members: usize,
        strides: [usize; 3],
        ops: [MatrixOp; 2],
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        let dense = self.dense_mut();
        let new_memory = matches!(init, ContractDestinationInit::Zeroed);
        with_flat_batch_views(
            dst_data,
            new_memory,
            lhs_data,
            rhs_data,
            |output, lhs, rhs| {
                let (alpha, beta) = (alpha.dense_scalar(), init.active_beta().dense_scalar());
                dense.matmul_batch_axpby_into(
                    engine, output, lhs, rhs, jobs, runs, members, strides, ops, alpha, beta,
                )
            },
        )
    }

    fn matmul_rank2_batch_fresh_raw<'a>(
        &mut self,
        engine: &mut dyn Engine,
        _workspace: &mut Self::Workspace,
        segments: &mut [(usize, &'a mut [MaybeUninit<D>])],
        lhs_data: &[D],
        rhs_data: &[D],
        jobs: &[Rank2GemmBatchJob],
        ops: [MatrixOp; 2],
        alpha: D,
        written: &mut dyn FnMut(usize, &'a mut [D]),
    ) -> Result<(), OperationError> {
        let (lhs_shape, rhs_shape, flat_strides) = ([lhs_data.len()], [rhs_data.len()], [1]);
        let lhs = D::dense_read(DenseView::new_trusted(
            lhs_data,
            &lhs_shape,
            &flat_strides,
            0,
        ));
        let rhs = D::dense_read(DenseView::new_trusted(
            rhs_data,
            &rhs_shape,
            &flat_strides,
            0,
        ));
        self.dense_mut()
            .matmul_batch_fresh(
                engine,
                D::dense_fresh_segments(segments, written),
                lhs,
                rhs,
                jobs,
                ops,
                alpha.dense_scalar(),
            )
            .map_err(OperationError::Dense)
    }
}

/// Runs one dense batch call over whole Host buffers as flat rank-1 views;
/// the batch jobs carry the per-matrix offsets. Layout is validated at plan
/// compile: replay hands slices whose lengths the plan bounds-checked, so the
/// views use the trusted constructors (debug builds re-validate).
pub(super) fn with_flat_batch_views<D: DenseBlockScalar>(
    dst_data: &mut [D],
    new_memory: bool,
    lhs_data: &[D],
    rhs_data: &[D],
    batch: impl FnOnce(
        symtn_dense::DenseWrite<'_>,
        symtn_dense::DenseRead<'_>,
        symtn_dense::DenseRead<'_>,
    ) -> Result<(), symtn_dense::DenseError>,
) -> Result<(), OperationError> {
    let dst_shape = [dst_data.len()];
    let lhs_shape = [lhs_data.len()];
    let rhs_shape = [rhs_data.len()];
    let flat_strides = [1];
    let lhs = D::dense_read(DenseView::new_trusted(
        lhs_data,
        &lhs_shape,
        &flat_strides,
        0,
    ));
    let rhs = D::dense_read(DenseView::new_trusted(
        rhs_data,
        &rhs_shape,
        &flat_strides,
        0,
    ));
    let mut output = DenseViewMut::new_trusted(dst_data, &dst_shape, &flat_strides, 0);
    if new_memory {
        output = output.in_new_memory();
    }
    let output = D::dense_write(output);
    batch(output, lhs, rhs).map_err(OperationError::Dense)
}

#[cfg(test)]
mod tests;
