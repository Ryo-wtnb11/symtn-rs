//! The device body of every stacked factorization: the admission of all
//! members in one launch, then the device core on the stack's jobs.

use super::super::cuda_factor::{cuda_factor, CudaFactors, FactorFault, FactorJobs};
use super::super::cuda_polar::{cuda_polar, HermitianSide};
use super::super::cuda_storage::CudaAdmission;
use super::factor::{StackOp, StackPayloads, StackRoutes};
use super::routes::Read;
use super::*;
use crate::typed::{ensure_cuda_owns, require_finite_cuda_input};
use symtn_dense::{
    destination_outputs, CudaDenseContext, CudaEighForm, CudaQrColumns, CudaQrForm,
    CudaSmallFactorJob, CudaSmallFactorOp, CudaSvdForm, DenseError, DenseFactorization,
    DestinationOutput,
};
use symtn_matrixalgebra::seam::MemberBlock;

/// The device jobs of `kernel` on the blocks of `routes`, which must be the
/// solver's own compact operands and factors, and whether the device's left
/// factor is the second of the routes: the device's only LQ is the QR of the
/// transpose, whose `Q` is the LQ's right factor. A polar's jobs are the
/// compact SVD in its factors' places ([`cuda_polar`]).
pub(super) fn routed_jobs<R>(
    kernel: DenseFactorization,
    routes: &StackRoutes<R>,
    (members, source_len): (usize, usize),
) -> Result<(FactorJobs, bool), Error> {
    let layout = || internal_layout_error("a CUDA factorization has a non-compact block");
    let swapped = kernel == DenseFactorization::Lq;
    let transposed = routes.read == Read::Transposed;
    let qr = |columns| {
        CudaSmallFactorOp::Qr(CudaQrForm {
            columns,
            transposed: transposed != swapped,
        })
    };
    let op = match kernel {
        DenseFactorization::Eigh => CudaSmallFactorOp::Eigh(CudaEighForm::Full),
        DenseFactorization::Qr | DenseFactorization::Lq => qr(CudaQrColumns::Compact),
        DenseFactorization::QrFull => qr(CudaQrColumns::Full),
        DenseFactorization::QrNull => qr(CudaQrColumns::Null),
        DenseFactorization::Svd
        | DenseFactorization::LeftPolar
        | DenseFactorization::RightPolar => CudaSmallFactorOp::Svd(CudaSvdForm::Compact),
        DenseFactorization::SvdFull => CudaSmallFactorOp::Svd(CudaSvdForm::Full),
        _ => {
            return Err(Error::UnsupportedOnDevice(format!(
                "the factorization {kernel:?} has no CUDA kernel"
            )))
        }
    };
    let (left, right) = match (routes.payload.as_slice(), swapped) {
        ([left], false) => (left, None),
        ([left, right], false) | ([right, left], true) => (left, Some(right)),
        _ => return Err(layout()),
    };
    let spectrum = match kernel {
        DenseFactorization::LeftPolar => right,
        DenseFactorization::RightPolar => Some(left),
        _ => routes.spectrum.as_ref(),
    };
    let compact = |block: &MemberBlock, [rows, cols]: [usize; 2]| {
        block.strides
            == match transposed {
                true => [cols, 1],
                false => [1, rows],
            }
    };
    let mut regions = routes.source_regions.iter().enumerate();
    let mut blocks = Vec::with_capacity(routes.shapes.len());
    for (index, (&[rows, cols], source)) in routes.shapes.iter().zip(&routes.sources).enumerate() {
        // The routes list the solved coupled sectors in the source's order.
        let (region, extent) = regions
            .find(|(_, region)| region.range().start == source.offset && !region.range().is_empty())
            .ok_or_else(layout)?;
        let stored = match transposed {
            true => [extent.cols(), extent.rows()],
            false => [extent.rows(), extent.cols()],
        };
        let outputs = destination_outputs(kernel, [rows, cols]);
        let factors = outputs.iter().flatten().filter_map(|output| match *output {
            DestinationOutput::Factor(extents) => Some(extents),
            DestinationOutput::Spectrum(_) => None,
        });
        let step = match kernel {
            DenseFactorization::SvdFull => rows,
            _ => rows.min(cols),
        } + 1;
        if stored != [rows, cols]
            || !compact(source, stored)
            || !routes
                .payload
                .iter()
                .zip(factors)
                .all(|(output, extents)| compact(&output.blocks[index], extents))
            || !routes
                .spectrum
                .as_ref()
                .is_none_or(|real| real.blocks[index].strides[0] == step)
        {
            return Err(layout());
        }
        let [rows, cols] = if swapped { [cols, rows] } else { [rows, cols] };
        blocks.push((
            region,
            CudaSmallFactorJob {
                src_offset: source.offset,
                rows,
                cols,
                left_offset: left.blocks[index].offset,
                right_offset: right.map_or(0, |right| right.blocks[index].offset),
                diagonal_offset: spectrum.map_or(0, |spectrum| spectrum.blocks[index].offset),
            },
        ));
    }
    let jobs = FactorJobs {
        op,
        blocks,
        members,
        source_len,
        left_len: left.member_len(),
        right_len: right.map_or(0, |right| right.member_len()),
        middle_len: spectrum.map_or(0, |spectrum| spectrum.member_len()),
        identities: [Some(left), right]
            .map(|factor| factor.map_or_else(Vec::new, |factor| factor.identities.clone())),
    };
    Ok((jobs, swapped))
}

/// `kernel` on the blocks of `routes` of `members` admitted members, each
/// `source_len` elements of `source`: the factors in the routes' order. One
/// tensor is a stack of one.
pub(in crate::typed) fn factor_routed<R, D>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    kernel: DenseFactorization,
    routes: &StackRoutes<R>,
    (members, source_len): (usize, usize),
) -> Result<StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>, FactorFault>
where
    D: CudaFactorizationPayload,
{
    let (jobs, swapped) = routed_jobs(kernel, routes, (members, source_len))?;
    let mut factors = cuda_factor(cuda, source, &jobs)?;
    let side = match kernel {
        DenseFactorization::LeftPolar => Some(HermitianSide::Right),
        DenseFactorization::RightPolar => Some(HermitianSide::Left),
        _ => None,
    };
    if let Some(side) = side {
        factors = cuda_polar(cuda, &jobs, factors, side)?;
    }
    let CudaFactors {
        left,
        right,
        middle,
    } = factors;
    let mut payload: Vec<_> = std::iter::once(left).chain(right).collect();
    if swapped {
        payload.reverse();
    }
    Ok(StackPayloads {
        payload,
        spectrum: middle,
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
    O: StackOp<R, D>,
{
    let (members, len) = (source.members, source.member_len);
    let mut lease =
        crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, &source.storage))?;
    let cuda = &mut *lease;
    admit_members(cuda, source, routes, op)?;
    let layout = (members, len);
    Ok(factor_routed(
        cuda,
        &source.storage,
        O::KERNEL.0,
        routes,
        layout,
    )?)
}

/// The content admission of every member of `source` for `op`, before any
/// solve.
pub(super) fn admit_members<R, D, O>(
    cuda: &mut CudaDenseContext,
    source: &StackedTensorMap<R, D, CudaStorage<D>>,
    routes: &StackRoutes<R>,
    op: &O,
) -> Result<(), BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: CudaFactorizationPayload,
    O: StackOp<R, D>,
{
    ensure_cuda_owns(cuda, O::NAME, &[&source.storage.0])?;
    match (op.hermitian_tol(), O::FAMILY) {
        (Some(tol), _) => require_hermitian_members(cuda, source, routes, tol)?,
        // Eager's refusal names no member, so one scan of the whole stack
        // decides it.
        (None, Some(family)) => require_finite_cuda_input::<D>(cuda, &source.storage.0, family)?,
        (None, None) => {}
    }
    Ok(())
}

/// Refuses every member of `source` with a coupled block that is not
/// Hermitian to `tol`, a non-finite entry included: one launch and one
/// download for the stack.
fn require_hermitian_members<R, D>(
    cuda: &mut CudaDenseContext,
    source: &StackedTensorMap<R, D, CudaStorage<D>>,
    routes: &StackRoutes<R>,
    tol: HermitianTol,
) -> Result<(), BatchError>
where
    D: CudaFactorizationPayload,
{
    let admission: Vec<(usize, usize)> = routes
        .source_regions
        .iter()
        .map(|region| (region.range().start, region.rows()))
        .collect();
    let accepted = symtn_dense::cuda_hermitian_regions_batched::<D>(
        cuda,
        &source.storage.0,
        &admission,
        source.members,
        source.member_len,
        tol.resolve(<D as FactorScalar>::epsilon())
            .map_err(Error::from)?,
    )
    .map_err(dense_err)?;
    let rejected: Vec<_> = accepted
        .chunks(admission.len().max(1))
        .enumerate()
        .filter(|(_, member)| member.contains(&false))
        .map(|(member, _)| (member, MemberFault::NotHermitian))
        .collect();
    if rejected.is_empty() {
        Ok(())
    } else {
        Err(BatchError::MemberRejected { members: rejected })
    }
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
