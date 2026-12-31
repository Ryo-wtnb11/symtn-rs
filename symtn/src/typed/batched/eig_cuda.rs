//! The device body of the general eigendecomposition.

use super::super::cuda_eig::{cuda_eig_pairs, cuda_eig_spectra, eig_error};
use super::super::cuda_ops::device_error;
use super::super::cuda_storage::CudaAdmission;
use super::eig::{EigExec, EigOf};
use super::factor::{StackOp, StackPayloads, StackRoutes};
use super::factor_cuda::{admit_members, routed_jobs};
use super::values::{sector_spectra, SolvedValues};
use super::*;
use crate::typed::dispatch::{TypedTensorTransformDispatch, TypedTruncationDispatch};
use crate::typed::factorize::truncate_bond;
use crate::typed::{
    require_finite_cuda_input, AdvancedLinalgScalar, Eig, ExecToken, TruncatedSelection, Truncation,
};
use num_complex::Complex64;
use symtn_dense::DenseFactorization;
use symtn_matrixalgebra::seam::{op::EigVals, FactorFamily};

impl<R, D> EigExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>
        + CudaAdmission<R>
        + TypedTensorRootDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload + AdvancedLinalgScalar + FactorScalar<Eig: CudaPayload>,
{
    type Factor = CudaStorage<EigOf<D>>;

    fn eig_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<Tensor<R, EigOf<D>, Self::Factor>>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| t.eig_full_matrix(engines))
    }

    fn eig_trunc(
        exec: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<
        (
            Eig<Tensor<R, EigOf<D>, Self::Factor>>,
            TruncatedSelection<R>,
        ),
        Error,
    >
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    {
        let Eig { d, v } = Self::eig_full(exec, engines, t, rows, cols)?;
        let spectra = d.cuda_spectrum(engines, "eig_trunc")?;
        let (v, d, found) = truncate_bond(engines, &v, &d, &spectra, truncation)?;
        Ok((Eig { d, v }, found))
    }

    fn eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<SectorSpectrum<R::Sector, Complex64>>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let name = <EigVals as StackOp<R, D>>::NAME;
            t.direct_cuda_storage(name)?;
            let space = t.logical_space();
            let routes = StackOp::<R, D>::routes(&EigVals, space).map_err(device_error::<R>)?;
            let source = t.cuda_factor_source(engines, name, None)?;
            let mut cuda =
                crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
            let solved = require_finite_cuda_input::<D>(&mut cuda, &source.0, FactorFamily::Eig)
                .and_then(|()| {
                    let layout = (1, source.len());
                    cuda_eig_spectra(&mut cuda, source, &routes.source_regions, layout)
                        .map_err(eig_error)
                })
                .map_err(device_error::<R>)?;
            drop(cuda);
            sector_spectra(space, &routes, solved)
        })
    }

    fn stack_eig_full<O: StackOp<R, D, Factor = EigOf<D>, Spectrum = EigOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Self::Factor, Self::Factor>, BatchError> {
        let storage = &source.storage;
        let mut cuda = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, storage))?;
        admit_members(&mut cuda, source, routes, op)?;
        // The factors of an EIGH lie in the same places.
        let layout = (source.members, source.member_len);
        let (jobs, _) = routed_jobs(DenseFactorization::Eigh, routes, layout)?;
        let (d, v) = cuda_eig_pairs(&mut cuda, storage, &jobs)?;
        Ok(StackPayloads {
            payload: vec![v],
            spectrum: Some(d),
        })
    }

    fn stack_eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<SolvedValues<Complex64>, BatchError> {
        let storage = &source.storage;
        let mut cuda = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, storage))?;
        admit_members(&mut cuda, source, routes, &EigVals)?;
        let layout = (source.members, source.member_len);
        let regions = &routes.source_regions;
        Ok(cuda_eig_spectra(&mut cuda, storage, regions, layout)?)
    }
}
