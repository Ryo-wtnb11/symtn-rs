//! The device body of the values-only factorizations.

use super::super::cuda_factor::{
    launch_kernel_blocks, require_converged, require_finite_eigenvalues, zeroed_members,
    FactorFault, FactorJobs, RegionError,
};
use super::super::cuda_ops::{cuda_require_hermitian, device_error};
use super::super::cuda_storage::CudaAdmission;
use super::factor::{StackOp, StackRoutes};
use super::factor_cuda::admit_members;
use super::values::{sector_spectra, SolvedValues, SpectraExec};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::RealSpectra;
use crate::typed::{require_finite_cuda_input, ExecToken};
use symtn_dense::{
    cuda_copy_spectrum_into, cuda_eigh_values_region, cuda_svd_values_region, CudaDenseContext,
    CudaEighForm, CudaSmallFactorJob, CudaSmallFactorOp, CudaSvdForm, DenseFactorization,
};
use symtn_matrixalgebra::seam::{
    op::{EighVals, SvdVals},
    order_eigh_values,
};

/// The device form of the values-only solver `kernel`. Evaluated at compile
/// time, so an op without one does not compile on CUDA storage.
const fn values_form(kernel: DenseFactorization) -> CudaSmallFactorOp {
    match kernel {
        DenseFactorization::EighVals => CudaSmallFactorOp::Eigh(CudaEighForm::Values),
        DenseFactorization::SvdVals => CudaSmallFactorOp::Svd(CudaSvdForm::Values),
        _ => panic!("the solver has no values-only form on CUDA"),
    }
}

impl<R, D> SpectraExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>
        + CudaAdmission<R>
        + TypedTensorRootDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    fn eigh_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.cuda_values(engines, &EighVals { hermitian_tol })
        })
    }

    fn svd_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.cuda_values(engines, &SvdVals)
        })
    }

    fn stack_values<O: StackOp<R, D, Spectrum = RealOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<SolvedValues<RealOf<D>>, BatchError> {
        let (members, len) = (source.members, source.member_len);
        let storage = &source.storage;
        let mut lease =
            crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, storage))?;
        admit_members(&mut lease, source, routes, op)?;
        Ok(solve_values(
            &mut lease,
            storage,
            const { values_form(O::KERNEL.0) },
            routes,
            (members, len),
        )?)
    }
}

impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>
        + CudaAdmission<R>
        + TypedTensorRootDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    /// The spectra of the values-only `op` on the current split: the solve of
    /// the stacked form, for one member.
    fn cuda_values<O: StackOp<R, D>>(
        &self,
        engines: &mut Engines<'_>,
        op: &O,
    ) -> Result<RealSpectra<R, D>, Error> {
        self.direct_cuda_storage(O::NAME)?;
        let routes = op.routes(self.logical_space()).map_err(device_error::<R>)?;
        let source = self.cuda_factor_source(engines, O::NAME, None)?;
        let solve = |cuda: &mut CudaDenseContext| {
            if let Some(family) = O::FAMILY {
                require_finite_cuda_input::<D>(cuda, &source.0, family)?;
            }
            if let Some(tol) = op.hermitian_tol() {
                cuda_require_hermitian(cuda, source, &routes.source_regions, tol)?;
            }
            let form = const { values_form(O::KERNEL.0) };
            solve_values(cuda, source, form, &routes, (1, source.len()))
                .map_err(|fault| RegionError::from(fault).error)
        };
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let solved = solve(&mut lease).map_err(device_error::<R>)?;
        drop(lease);
        sector_spectra(self.logical_space(), &routes, solved)
    }
}

/// The spectra of the values form `op` on the blocks of `routes` of `members` admitted
/// members, each `source_len` elements of `source`.
///
/// The small-factor rule splits the blocks as in
/// [`cuda_factor`](super::super::cuda_factor::cuda_factor). The kernel writes
/// the values of a block and its status, the provider the values, into one
/// buffer, so the call makes one download whatever the member count.
fn solve_values<R, D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    op: CudaSmallFactorOp,
    routes: &StackRoutes<R>,
    (members, source_len): (usize, usize),
) -> Result<SolvedValues<RealOf<D>>, FactorFault> {
    // A block's values, then its status, which stays zero, converged, where
    // the provider solves.
    let mut len = 0;
    let regions = routes.source_regions.iter().enumerate();
    let blocks: Vec<_> = regions
        .filter(|(_, region)| !region.range().is_empty())
        .map(|(index, region)| {
            let job = CudaSmallFactorJob {
                src_offset: region.range().start,
                rows: region.rows(),
                cols: region.cols(),
                left_offset: 0,
                right_offset: 0,
                diagonal_offset: len,
            };
            len += job.rows.min(job.cols) + 1;
            (index, job)
        })
        .collect();
    if members == 0 || blocks.is_empty() {
        return Ok(vec![Vec::new(); blocks.len()]);
    }
    let jobs = FactorJobs {
        op,
        blocks,
        members,
        source_len,
        left_len: 0,
        right_len: 0,
        middle_len: len,
        identities: Default::default(),
    };
    let mut output = zeroed_members::<RealOf<D>>(cuda, len, members)?;
    let kernel = launch_kernel_blocks(cuda, source, &jobs, [None, None, Some(&mut output.0)])?;
    for (&(region, job), _) in jobs
        .blocks
        .iter()
        .zip(&kernel.routed)
        .filter(|(_, routed)| !**routed)
    {
        let (offset, rows, cols) = (job.src_offset, job.rows, job.cols);
        let source = &source.0;
        let values = match op {
            CudaSmallFactorOp::Eigh(_) => {
                cuda_eigh_values_region::<D>(cuda, source, offset, cols, members, source_len)
            }
            _ => {
                let shape = [rows, cols];
                cuda_svd_values_region::<D>(cuda, source, offset, shape, members, source_len)
            }
        }
        .map_err(|error| kernel.solver_fault(cuda, &jobs, region, error))?;
        let target = job.diagonal_offset;
        cuda_copy_spectrum_into::<RealOf<D>>(cuda, values, &mut output.0, target, 1, len)?;
    }

    let mut values = output.download(cuda).map_err(Error::from)?;
    decode_values(&jobs, &mut values)
}

/// The spectra in the downloaded output of `jobs`: per member, every block's
/// values and then its status word. Refuses the call when a block reached its
/// sweep cap, and an eigenvalue problem when a value is not finite.
pub(in crate::typed) fn decode_values<T: Copy + Into<f64>>(
    jobs: &FactorJobs,
    values: &mut [T],
) -> Result<SolvedValues<T>, FactorFault> {
    let FactorJobs {
        op,
        members,
        middle_len: len,
        ..
    } = *jobs;
    let mut statuses = Vec::with_capacity(jobs.blocks.len() * members);
    let mut nonfinite = Vec::new();
    let mut solved = Vec::with_capacity(jobs.blocks.len());
    for &(region, job) in &jobs.blocks {
        let count = job.rows.min(job.cols);
        let mut all = Vec::with_capacity(count * members);
        for (member, values) in values.chunks_exact_mut(len).enumerate() {
            let own = &mut values[job.diagonal_offset..][..=count];
            let (own, status) = own.split_at_mut(count);
            let status: f64 = status[0].into();
            statuses.push(((region, member), status as i64));
            if matches!(op, CudaSmallFactorOp::Eigh(_)) && order_eigh_values(own).is_err() {
                nonfinite.push((member, region));
            }
            all.extend_from_slice(own);
        }
        solved.push(all);
    }
    require_converged(op, members, &statuses, usize::MAX)?;
    require_finite_eigenvalues(nonfinite)?;
    Ok(solved)
}
