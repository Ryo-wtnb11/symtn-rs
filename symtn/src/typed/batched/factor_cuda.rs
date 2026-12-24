//! The device body of every stacked factorization: the admission of all
//! members in one launch, then the device core on the stack's jobs.

use super::super::cuda_factor::{cuda_factor, CudaFactors, FactorFault, FactorJobs};
use super::super::cuda_storage::CudaAdmission;
use super::factor::{CudaStackOp, StackPayloads, StackRoutes};
use super::*;
use crate::typed::ensure_cuda_owns;
use symtn_dense::{CudaSmallFactorJob, CudaSmallFactorOp, DenseError};
use symtn_matrixalgebra::seam::MemberBlock;

/// The jobs of a stack from its routes, whose blocks must be the solver's
/// own compact operands and factors.
fn stack_jobs<R>(
    op: CudaSmallFactorOp,
    routes: &StackRoutes<R>,
    (members, source_len): (usize, usize),
) -> Result<FactorJobs, Error> {
    let layout = || internal_layout_error("a stacked CUDA factorization has a non-compact block");
    let mut regions = routes
        .source_regions
        .iter()
        .enumerate()
        .filter(|(_, region)| region.rows() != 0 && region.cols() != 0);
    let (left, right) = (
        routes.payload.first().ok_or_else(layout)?,
        routes.payload.get(1),
    );
    let mut blocks = Vec::with_capacity(routes.shapes.len());
    for (index, (&[rows, cols], source)) in routes.shapes.iter().zip(&routes.sources).enumerate() {
        // The routes list the nonempty coupled sectors in the source's order.
        let (region, extent) = regions.next().ok_or_else(layout)?;
        let rank = rows.min(cols);
        let compact = |block: &MemberBlock, rows| block.strides == [1, rows];
        let left = &left.blocks[index];
        let right = right.map(|right| &right.blocks[index]);
        let diagonal = routes.real.as_ref().map(|real| &real.blocks[index]);
        if (extent.range().start, extent.rows(), extent.cols()) != (source.offset, rows, cols)
            || !compact(source, rows)
            || !compact(left, rows)
            || !right.is_none_or(|right| compact(right, rank))
            || !diagonal.is_none_or(|diagonal| diagonal.strides[0] == rank + 1)
        {
            return Err(layout());
        }
        blocks.push((
            region,
            CudaSmallFactorJob {
                src_offset: source.offset,
                rows,
                cols,
                left_offset: left.offset,
                right_offset: right.map_or(0, |right| right.offset),
                diagonal_offset: diagonal.map_or(0, |diagonal| diagonal.offset),
            },
        ));
    }
    Ok(FactorJobs {
        op,
        blocks,
        members,
        source_len,
        left_len: left.member_len(),
        right_len: right.map_or(0, |right| right.member_len()),
        middle_len: routes.real.as_ref().map_or(0, |real| real.member_len()),
    })
}

/// The CUDA counterpart of `factor_stack_host`. Every buffer it drops, on any
/// path, is freed in stream order by the runtime that owns it, so work
/// already submitted on it finishes first.
pub(super) fn factor_stack_cuda<R, D, O>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D, CudaStorage<D>>,
    routes: &StackRoutes<R>,
    op: &O,
) -> Result<StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R>,
    D: CudaFactorizationPayload,
    O: CudaStackOp<R, D>,
{
    let (members, len) = (source.members, source.member_len);
    let jobs = stack_jobs(CudaSmallFactorOp::Eigh, routes, (members, len))?;
    let mut lease =
        crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, &source.storage))?;
    let cuda = &mut *lease;
    ensure_cuda_owns(cuda, O::NAME, &[&source.storage.0])?;

    let admission: Vec<(usize, usize)> = routes
        .source_regions
        .iter()
        .map(|region| (region.range().start, region.rows()))
        .collect();
    let accepted = symtn_dense::cuda_hermitian_regions_batched::<D>(
        cuda,
        &source.storage.0,
        &admission,
        members,
        len,
        op.hermitian_tol()
            .resolve(<D as FactorScalar>::epsilon())
            .map_err(Error::from)?,
    )
    .map_err(dense_err)?;
    let rejected: Vec<_> = accepted
        .chunks(admission.len().max(1))
        .enumerate()
        .filter(|(_, member)| member.contains(&false))
        .map(|(member, _)| (member, MemberFault::NotHermitian))
        .collect();
    if !rejected.is_empty() {
        return Err(BatchError::MemberRejected { members: rejected });
    }

    let CudaFactors {
        left,
        right,
        middle,
    } = cuda_factor(cuda, &source.storage, &jobs)?;
    Ok(StackPayloads {
        payload: std::iter::once(left).chain(right).collect(),
        real: middle,
    })
}

impl From<FactorFault> for BatchError {
    fn from(fault: FactorFault) -> Self {
        match fault {
            // Only the solver's own status names a block; argument, bounds
            // and backend failures are the operation's.
            FactorFault::Solver {
                region,
                error: error @ DenseError::NumericalFailure { .. },
            } => Self::Solver {
                block: region,
                source: dense_err(error),
            },
            FactorFault::Solver { error, .. } => Self::Operation(dense_err(error)),
            FactorFault::NonFinite(members) => Self::MemberRejected {
                members: members
                    .into_iter()
                    .map(|(member, _)| (member, MemberFault::NonFiniteEigenvalue))
                    .collect(),
            },
            FactorFault::Call(error) => Self::Operation(error),
        }
    }
}
