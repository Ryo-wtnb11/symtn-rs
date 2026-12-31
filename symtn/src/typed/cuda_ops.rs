use super::batched::{factor_routed, routes, RoutedOp, StackPayloads, StackRoutes};
use super::cuda_eig::{cuda_eig_pairs, eig_error};
use super::cuda_factor::{cuda_factor, missing_factor, CudaFactors, FactorJobs};
use super::cuda_storage::CudaAdmission;
use super::*;
use crate::typed::factorize::{RoutedExec, RoutedOutput, SpectrumMap};
use symtn_dense::{CudaEighForm, CudaQrForm, CudaSmallFactorOp, CudaSvdForm};

/// A factor-plan failure of the rule's fusion mode, as the facade reports it
/// on the Host.
pub(super) fn plan_error<R>(
    error: <R::Mode as symtn_matrixalgebra::seam::FactorMode<R>>::Error,
) -> Error
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    R::Mode::map_factor_error(EXEC, error)
}

fn operation_plan_error<R>(error: OperationError) -> Error
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    plan_error::<R>(error.into())
}

/// A failure of a check or stage the Host factorization also runs (input
/// admission, the Hermitian check, a dense solver failure): an operation error
/// is classified as the Host classifies the same failure, so both placements
/// report one variant. Engine and placement refusals are device-only and never
/// pass through here; they stay facade errors, as for every device operation.
pub(super) fn device_error<R>(error: Error) -> Error
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    match error {
        Error::Operation(error) => operation_plan_error::<R>(*error),
        other => other,
    }
}

/// Device compact SVD (`svd_compact`) and Hermitian eigendecomposition
/// (`eigh_full`) over either device payload (`f64` or `Complex64`).
///
/// [`Tensor::svd_trunc`], [`Tensor::eigh_trunc`] and [`Tensor::eig_trunc`]
/// run on the device too: for the decision only the `K` singular values or
/// eigenvalues move to the host, and the factors are restricted on the
/// device:
///
/// ```no_run
/// use symtn::sector::{charge, U1};
/// use symtn::{CpuEngine, CudaDeviceId, CudaEngine, GradedSpace, Svd, Tensor, Truncation};
///
/// # fn main() -> Result<(), symtn::Error> {
/// let engine = &mut CpuEngine::serial();
/// let cuda = &mut CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
/// let leg = GradedSpace::new(U1, [(charge(0), 4)])?;
/// let device = Tensor::<_, f64>::from_subblock_fn(engine, [&leg], [&leg], |_, index| {
///     (index[0] + 2 * index[1]) as f64
/// })?
/// .place(cuda)?;
///
/// let (Svd { u, s, vh }, found) = device.svd_trunc(cuda, &[0], &[1], &Truncation::rank(2))?;
/// # let _ = (u, s, vh, found.error);
/// # Ok(())
/// # }
/// ```
///
/// `u` and `vh` follow the Host largest-pivot gauge for every payload, as
/// TensorKit's (MatrixAlgebraKit `gaugefix!`) does. `eigh_full`
/// admits a block only when it equals its *conjugate* transpose, so a
/// complex-symmetric non-Hermitian block is rejected before any
/// factorization.
///
/// Compact QR is not here: it lives in its own impl below.
///
/// Checked Generic providers (multiplicity included) have the same device
/// factorizations: the plan publishes their factor spaces through the checked
/// authority the Host factorization uses, and the per-sector kernels and gauges
/// do not depend on the fusion mode.
///
/// ```
/// use num_complex::Complex64;
/// use symtn::sector::{GenericFusion, Lie};
/// use symtn::{CudaStorage, HermitianTol, Tensor};
///
/// fn checked_generic_device_factorizations(engine: &mut dyn symtn::Engine, tensor: &Tensor<Lie<GenericFusion>, f64, CudaStorage>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
///     let _ = tensor.qr_compact(engine, &[0], &[1]);
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
///
/// fn checked_generic_complex_device_svd(engine: &mut dyn symtn::Engine, tensor: &Tensor<Lie<GenericFusion>, Complex64, CudaStorage<Complex64>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// Compact SVD has a deliberately narrow typed CUDA surface.
/// The device payload marker alone does not admit a device factorization, and
/// neither does it together with the *host* factorization marker: the gate is
/// [`CudaFactorizationPayload`]. Every payload implements it, but
/// a *generic* body must still name it — the two bounds below are not enough,
/// because neither says anything about the device gauge or the device
/// Hermitian rule.
///
/// ```compile_fail
/// use symtn::sector::U1;
/// use symtn::{CudaStorage, Tensor};
/// use symtn::bounds::CudaPayload;
///
/// fn device_payload_only<D: CudaPayload>(engine: &mut dyn symtn::Engine, tensor: &Tensor<U1, D, CudaStorage<D>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```compile_fail
/// use symtn::sector::U1;
/// use symtn::bounds::{CudaPayload, FactorizationScalar};
/// use symtn::{CudaStorage, Tensor};
///
/// fn device_payload_and_host_factorizing<D: CudaPayload + FactorizationScalar>(engine: &mut dyn symtn::Engine,
///     tensor: &Tensor<U1, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```
/// use symtn::sector::U1;
/// use symtn::{CudaStorage, Tensor};
/// use symtn::bounds::CudaFactorizationPayload;
///
/// fn device_factorizing<D: CudaFactorizationPayload>(engine: &mut dyn symtn::Engine,
///     tensor: &Tensor<U1, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// Concretely, at all four device payloads — the single-precision twins of the
/// `f64`/`Complex64` pins, which differ only in the dtype:
///
/// ```
/// use symtn::sector::U1;
/// use symtn::{CudaStorage, Tensor};
///
/// fn f32_device_svd(engine: &mut dyn symtn::Engine, tensor: &Tensor<U1, f32, CudaStorage<f32>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
///
/// fn f64_device_svd(engine: &mut dyn symtn::Engine, tensor: &Tensor<U1, f64, CudaStorage<f64>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```
/// use num_complex::{Complex32, Complex64};
/// use symtn::sector::U1;
/// use symtn::{CudaStorage, HermitianTol, Tensor};
///
/// fn c32_device_eigh(engine: &mut dyn symtn::Engine, tensor: &Tensor<U1, Complex32, CudaStorage<Complex32>>) {
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
///
/// fn c64_device_eigh(engine: &mut dyn symtn::Engine, tensor: &Tensor<U1, Complex64, CudaStorage<Complex64>>) {
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
/// ```
impl<R, D> Tensor<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    /// The Host compact factor plan of this tensor's matrix view: the one
    /// authority for the bond, the factor spaces and the sector routes, built
    /// by the rule's own fusion mode.
    pub(super) fn compact_factor_plan(&self) -> Result<CompactFactorPlan, Error> {
        compact_factor_routes::<R::Mode, R>(self.logical_space()).map_err(plan_error::<R>)
    }

    /// The left factor space `codomain <- W` of `plan`.
    fn left_factor_space(
        &self,
        plan: &CompactFactorPlan,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        plan.left_space(self.logical_space())
            .map_err(operation_plan_error::<R>)
    }

    /// The right factor space `W <- domain` of `plan`.
    fn right_factor_space(
        &self,
        plan: &CompactFactorPlan,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        plan.right_space(self.logical_space())
            .map_err(operation_plan_error::<R>)
    }

    /// The bond factor space `W <- W` of `plan`, by the rule's fusion mode.
    fn bond_factor_space(
        &self,
        plan: &CompactFactorPlan,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        plan.bond_space::<R::Mode, R>(self.logical_space())
            .map_err(plan_error::<R>)
    }

    /// [`Self::cuda_factor_source`], then the Host compact factor plan; each
    /// operation then builds only the factor spaces it publishes.
    fn cuda_factor_preflight(
        &self,
        engines: &mut Engines<'_>,
        operation: &'static str,
        endomorphism: Option<symtn_matrixalgebra::seam::EndomorphismFamily>,
    ) -> Result<(&CudaStorage<D>, CompactFactorPlan), Error> {
        let source = self.cuda_factor_source(engines, operation, endomorphism)?;
        Ok((source, self.compact_factor_plan()?))
    }

    /// The admission every device factorization shares, in one order:
    /// dense storage, the matrix algebra's endomorphism admission of
    /// `endomorphism` (if any), regions, then placement. No device lock is
    /// held and no output exists yet.
    ///
    /// The input checks the Host factorization also makes are classified as
    /// the Host classifies them; the engine and placement refusals are facade
    /// errors, as for every device operation.
    pub(super) fn cuda_factor_source(
        &self,
        engines: &mut Engines<'_>,
        operation: &'static str,
        endomorphism: Option<symtn_matrixalgebra::seam::EndomorphismFamily>,
    ) -> Result<&CudaStorage<D>, Error> {
        let source = self.direct_cuda_storage(operation)?;
        let source_space = self.logical_space().space();
        let admit = || -> Result<_, Error> {
            if let Some(family) = endomorphism {
                family.require_endomorphism(source_space.homspace())?;
            }
            let required_len = source_space.required_len();
            // Region admission precedes the placement preflight; the plan
            // reads the same cached regions.
            let regions = sector_regions(source_space.structure(), source_space.nout())?;
            if let Some(family) = endomorphism {
                if regions.iter().any(|region| region.rows() != region.cols()) {
                    return Err(internal_layout_error(
                        "CUDA eigendecomposition source contains a non-square coupled-sector region",
                    ));
                }
                symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(&regions, family)?;
            }
            Ok(required_len)
        };
        let required_len = admit().map_err(device_error::<R>)?;
        {
            // Preflight only: opens no device work; a non-CUDA engine is
            // refused here, before any output exists.
            let cuda =
                crate::engine_lease::cuda_context(crate::typed::cuda_engine(engines, source))?;
            ensure_cuda_owns(&cuda, operation, &[&source.0])?;
            Self::validate_cuda_owned_len(required_len, source.len())?;
        }
        Ok(source)
    }

    /// [`Tensor::svd_compact`] on the current split.
    #[allow(clippy::type_complexity)]
    fn svd_compact_matrix(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Svd<Self, SpectrumMap<R, D, CudaStorage<D>>>, Error> {
        // As for typed CUDA QR, all provider work and final-space admission
        // complete before the execution lock and before any output exists.
        let (source, plan) = self.cuda_factor_preflight(engines, "svd_compact", None)?;
        let spaces = (
            self.left_factor_space(&plan)?,
            self.right_factor_space(&plan)?,
            self.bond_factor_space(&plan)?,
        );
        self.svd_compact_device(engines, source, &plan, spaces)
            .map_err(device_error::<R>)
    }

    /// The device stage of [`Self::svd_compact_matrix`].
    #[allow(clippy::type_complexity)]
    fn svd_compact_device(
        &self,
        engines: &mut Engines<'_>,
        source: &CudaStorage<D>,
        plan: &CompactFactorPlan,
        (left_space, right_space, middle_space): (
            BoundDynamicFusionMapSpace<R>,
            BoundDynamicFusionMapSpace<R>,
            BoundDynamicFusionMapSpace<R>,
        ),
    ) -> Result<Svd<Self, SpectrumMap<R, D, CudaStorage<D>>>, Error> {
        let middle_regions = sector_regions(
            middle_space.space().structure(),
            middle_space.space().nout(),
        )?;
        let middle_len = middle_space.space().required_len();
        let (left_data, middle_data, right_data) = {
            let mut lease =
                crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
            let cuda = &mut *lease;
            require_finite_cuda_input::<D>(
                cuda,
                &source.0,
                symtn_matrixalgebra::seam::FactorFamily::Svd,
            )?;
            cuda_svd_compact_regions(cuda, source, plan, &middle_regions, middle_len)?
        };

        Ok(Svd {
            u: Tensor::published(left_space, left_data),
            s: Tensor::published(middle_space, middle_data),
            vh: Tensor::published(right_space, right_data),
        })
    }

    /// [`Tensor::eigh_full`] on the current split.
    #[allow(clippy::type_complexity)]
    fn eigh_full_matrix(
        &self,
        engines: &mut Engines<'_>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, SpectrumMap<R, D, CudaStorage<D>>>, Error> {
        // The Host compact factor plan: an endomorphism's compact bond keeps
        // every eigenpair (`min(n, n) = n`), so its left route is EIGH's.
        let (source, plan) = self.cuda_factor_preflight(
            engines,
            "eigh_full",
            Some(symtn_matrixalgebra::seam::EndomorphismFamily::EighFull),
        )?;
        let left_space = self.left_factor_space(&plan)?;
        let middle_space = self.bond_factor_space(&plan)?;
        self.eigh_full_device(
            engines,
            source,
            &plan,
            left_space,
            middle_space,
            hermitian_tol,
        )
        .map_err(device_error::<R>)
    }

    /// The device stage of [`Self::eigh_full_matrix`].
    #[allow(clippy::type_complexity)]
    fn eigh_full_device(
        &self,
        engines: &mut Engines<'_>,
        source: &CudaStorage<D>,
        plan: &CompactFactorPlan,
        left_space: BoundDynamicFusionMapSpace<R>,
        middle_space: BoundDynamicFusionMapSpace<R>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, SpectrumMap<R, D, CudaStorage<D>>>, Error> {
        // Admission is complete. Validate every block before the first EIGH so
        // a late nonfinite or non-Hermitian sector cannot trigger partial
        // numerical work; finiteness first, as on the Host.
        {
            let mut lease =
                crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
            let cuda = &mut *lease;
            require_finite_cuda_input::<D>(
                cuda,
                &source.0,
                symtn_matrixalgebra::seam::FactorFamily::Eigh,
            )?;
            cuda_require_hermitian::<D>(cuda, source, plan.source_regions(), hermitian_tol)?;
        }

        let diagonal_len = middle_space.space().required_len();
        let middle_regions = sector_regions(
            middle_space.space().structure(),
            middle_space.space().nout(),
        )?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let (diagonal_data, vector_data) =
            cuda_eigh_full_regions::<D>(&mut lease, source, plan, &middle_regions, diagonal_len)?;
        drop(lease);

        Ok(Eigh {
            d: Tensor::published(middle_space, diagonal_data),
            v: Tensor::published(left_space, vector_data),
        })
    }

    /// [`Tensor::eig_full`] on the current split.
    #[allow(clippy::type_complexity)]
    pub(super) fn eig_full_matrix(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Eig<Tensor<R, D::Eig, CudaStorage<D::Eig>>>, Error>
    where
        D: FactorScalar<Eig: CudaPayload>,
    {
        let (source, plan) = self.cuda_factor_preflight(
            engines,
            "eig_full",
            Some(symtn_matrixalgebra::seam::EndomorphismFamily::EigFull),
        )?;
        let left_space = self.left_factor_space(&plan)?;
        let middle_space = self.bond_factor_space(&plan)?;
        let middle = middle_space.space();
        let middle_regions = sector_regions(middle.structure(), middle.nout())?;
        // The factors of an EIGH lie in the same places.
        let jobs = FactorJobs::of_plan(
            CudaSmallFactorOp::Eigh(CudaEighForm::Full),
            &plan,
            source.len(),
            Some((&middle_regions, middle.required_len())),
        )?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let family = symtn_matrixalgebra::seam::FactorFamily::Eig;
        let (d, v) = require_finite_cuda_input::<D>(&mut lease, &source.0, family)
            .and_then(|()| cuda_eig_pairs(&mut lease, source, &jobs).map_err(eig_error))
            .map_err(device_error::<R>)?;
        drop(lease);
        Ok(Eig {
            d: Tensor::published(middle_space, d),
            v: Tensor::published(left_space, v),
        })
    }
}

/// Device compact QR, every device factorization payload (`f64`, `f32`,
/// `Complex64`, `Complex32`).
///
/// `qr_compact` returns the Host gauge exactly: positive diagonal (`R_jj` real
/// and non-negative, phase 1 kept where `R_jj == 0`, MatrixAlgebraKit
/// `positive = true`: `Q -> Q D`, `R -> D^H R` with `D = diag(R_jj / |R_jj|)`).
///
/// Blocks whose working set fits one thread block's shared memory, and that
/// the device's crossover (`CudaSmallFactorCosts`) sends there, are solved
/// together in one launch of symtn's small-block QR (LAPACK's Householder
/// `geqr2`/`ung2r`, one thread block per block, gauged and written straight
/// into `q` and `r`); every other block runs the backend's own QR primitive
/// (`QrGauge::PositiveDiagonal`). For a full-rank block the route changes
/// only speed and rounding-level values; columns of `q` past a block's rank
/// are determined by rounding on either route and may differ by `O(1)`. A
/// call that sends a block to the kernel adds one
/// table upload and one launch (`small_factor_launches`), and downloads
/// nothing beyond the finite-input scan.
///
/// The payload dtype is the only degree of freedom; the plan, the routes and
/// the assembly are the ones the device SVD shares.
///
/// Checked Generic providers have it too (see the example above).
///
/// ```
/// use symtn::sector::U1;
/// use symtn::{CudaStorage, Tensor};
/// use symtn::bounds::CudaFactorizationPayload;
///
/// fn device_qr<D: CudaFactorizationPayload>(engine: &mut dyn symtn::Engine,
///     tensor: &Tensor<U1, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.qr_compact(engine, &[0], &[1]);
/// }
/// ```
impl<R, D> Tensor<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    /// [`Tensor::qr_compact`] on the current split.
    fn qr_compact_matrix(&self, engines: &mut Engines<'_>) -> Result<Qr<Self>, Error> {
        // Provider queries and final HomSpace admission belong outside the
        // execution lock; the plan owns every source-to-factor route.
        let (source, plan) = self.cuda_factor_preflight(engines, "qr_compact", None)?;
        let left_space = self.left_factor_space(&plan)?;
        let right_space = self.right_factor_space(&plan)?;
        self.qr_compact_device(engines, source, &plan, left_space, right_space)
            .map_err(device_error::<R>)
    }

    /// The device stage of [`Self::qr_compact_matrix`].
    fn qr_compact_device(
        &self,
        engines: &mut Engines<'_>,
        source: &CudaStorage<D>,
        plan: &CompactFactorPlan,
        left_space: BoundDynamicFusionMapSpace<R>,
        right_space: BoundDynamicFusionMapSpace<R>,
    ) -> Result<Qr<Self>, Error> {
        let (left_data, right_data) = {
            let mut lease =
                crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
            let cuda = &mut *lease;
            require_finite_cuda_input::<D>(
                cuda,
                &source.0,
                symtn_matrixalgebra::seam::FactorFamily::Qr,
            )?;
            cuda_qr_compact_regions(cuda, source, plan)?
        };

        Ok(Qr {
            q: Self {
                repr: owned_repr(TypedTensorBody::dense(left_space, left_data)),
            },
            r: Self {
                repr: owned_repr(TypedTensorBody::dense(right_space, right_data)),
            },
        })
    }
}

impl<R, D> Tensor<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    /// The factors of `O` on the current split, with the routes that place
    /// them: the body of the stacked form, for one member.
    #[allow(clippy::type_complexity)]
    pub(super) fn routed_factors<O: RoutedOp>(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<
        (
            StackRoutes<R>,
            StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>,
        ),
        Error,
    > {
        let source = self.cuda_factor_source(engines, O::NAME, None)?;
        let routes = routes::<R, O>(self.logical_space())?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let factors = require_finite_cuda_input::<D>(&mut lease, &source.0, O::FAMILY)
            .and_then(|()| {
                let kernel = O::KERNEL.0;
                let layout = (1, source.len());
                let factors = factor_routed(&mut lease, source, kernel, &routes, layout);
                Ok(factors.map_err(RegionError::from)?)
            })
            .map_err(device_error::<R>)?;
        Ok((routes, factors))
    }
}

/// The device factorizations that are nothing but their routes.
impl<R, D, O> RoutedExec<R, D, O> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
    O: RoutedOp,
{
    type Spectrum = CudaStorage<RealOf<D>>;

    fn factor(
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RoutedOutput<R, D, Self, O>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let (routes, factors) = t.routed_factors::<O>(engines)?;
            let mut payload = routes.payload.into_iter().zip(factors.payload);
            O::output(
                || {
                    let (output, data) = payload.next().ok_or_else(missing_factor)?;
                    Ok(Tensor::published(output.space, data))
                },
                || {
                    let (output, data) = routes
                        .spectrum
                        .zip(factors.spectrum)
                        .ok_or_else(missing_factor)?;
                    Ok(Tensor::published(output.space, data))
                },
            )
        })
    }
}

/// The device Hermitian admission of EIGH, after the finite-input check:
/// every one of the source `regions` equals its conjugate transpose within
/// `hermitian_tol`, measured on the device (one flag per region downloaded).
pub(crate) fn cuda_require_hermitian<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    regions: &[CoupledSectorRegion],
    hermitian_tol: HermitianTol,
) -> Result<(), Error> {
    let regions: Vec<_> = regions
        .iter()
        .map(|region| (region.range().start, region.rows()))
        .collect();
    let tol = hermitian_tol.resolve(<D as FactorScalar>::epsilon())?;
    if cuda_hermitian_regions::<D>(cuda, &source.0, &regions, tol)?.contains(&false) {
        return Err(symtn_tensors::OperationError::InvalidArgument {
            message: symtn_matrixalgebra::seam::EIGH_NOT_HERMITIAN,
        }
        .into());
    }
    Ok(())
}

/// The device compute step of EIGH, after the finite-input and Hermitian
/// admissions: `d` (of `middle_len`, the eigenvalues on the diagonals of
/// `middle_regions`) and `v` of every nonzero-order sector of `plan`.
///
/// This and its two siblings are [`cuda_factor()`] on the jobs of one plan: a
/// whole payload's, or that of a part of a mixed-residency payload
/// ([`CompactFactorPlan::restrict`], with its part of the bond's regions),
/// where the small-factor rule sees only that part's blocks.
pub(crate) fn cuda_eigh_full_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
    middle_len: usize,
) -> Result<(CudaStorage<RealOf<D>>, CudaStorage<D>), RegionError> {
    let middle = Some((middle_regions, middle_len));
    let jobs = FactorJobs::of_plan(
        CudaSmallFactorOp::Eigh(CudaEighForm::Full),
        plan,
        source.len(),
        middle,
    )?;
    let CudaFactors { left, middle, .. } = cuda_factor(cuda, source, &jobs)?;
    Ok((middle.ok_or_else(missing_factor)?, left))
}

/// The device compute step of compact SVD, after the finite-input check:
/// `u`, `s` (of `middle_len`, the singular values on the diagonals of
/// `middle_regions`) and `vh` of every nonzero-rank route of `plan`.
#[allow(clippy::type_complexity)]
pub(crate) fn cuda_svd_compact_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
    middle_len: usize,
) -> Result<(CudaStorage<D>, CudaStorage<RealOf<D>>, CudaStorage<D>), RegionError> {
    let middle = Some((middle_regions, middle_len));
    let op = CudaSmallFactorOp::Svd(CudaSvdForm::Compact);
    let jobs = FactorJobs::of_plan(op, plan, source.len(), middle)?;
    let CudaFactors {
        left,
        right,
        middle,
    } = cuda_factor(cuda, source, &jobs)?;
    Ok((
        left,
        middle.ok_or_else(missing_factor)?,
        right.ok_or_else(missing_factor)?,
    ))
}

/// The device compute step of compact QR, after the finite-input check: `q`
/// and `r` of every nonzero-rank route of `plan`.
pub(crate) fn cuda_qr_compact_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
) -> Result<(CudaStorage<D>, CudaStorage<D>), RegionError> {
    let jobs = FactorJobs::of_plan(
        CudaSmallFactorOp::Qr(CudaQrForm::COMPACT),
        plan,
        source.len(),
        None,
    )?;
    let CudaFactors { left, right, .. } = cuda_factor(cuda, source, &jobs)?;
    Ok((left, right.ok_or_else(missing_factor)?))
}

/// Per entry of `diagonals`, that diagonal of each of the `members` members
/// of `member_len` elements in `source`, in member order, on the host: one
/// move launch gathers them all into one device buffer, and one download
/// brings that buffer over, after the work queued before it. Nothing is
/// launched or downloaded when there is no entry.
pub(super) fn cuda_diagonals<D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &CudaStorage<D>,
    (member_len, members): (usize, usize),
    diagonals: &[super::inspection::BlockDiagonal],
    operation: &'static str,
) -> Result<Vec<Vec<D>>, Error> {
    let mut len = 0usize;
    let mut items = Vec::with_capacity(diagonals.len());
    for diagonal in diagonals.iter().filter(|diagonal| diagonal.count > 0) {
        items.push(symtn_dense::CudaMoveItem {
            kind: symtn_dense::CudaMoveKind::Move,
            dims: vec![diagonal.count, members],
            dst_strides: vec![1, diagonal.count],
            src_strides: vec![diagonal.step, member_len],
            dst_offset: len,
            src_offset: diagonal.offset,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        });
        len += diagonal.count * members;
    }
    if len == 0 {
        return Ok(vec![Vec::new(); diagonals.len()]);
    }
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
    let cuda = &mut *lease;
    ensure_cuda_owns(cuda, operation, &[&source.0])?;
    let values = super::cuda_transfer::cuda_unit_moves(cuda, source, len, None, &items, operation)?
        .download(cuda)
        .map_err(Error::from)?;
    let mut rest = values.as_slice();
    Ok(diagonals
        .iter()
        .map(|diagonal| {
            let values;
            (values, rest) = rest.split_at(diagonal.count * members);
            values.to_vec()
        })
        .collect())
}

/// The reverse of [`cuda_diagonals`]: `members` members of `member_len`
/// elements, zero but for `diagonals`, whose entries `values` lists in the
/// order that function reads them. One upload of the entries and one move
/// launch.
pub(super) fn cuda_diagonal_blocks<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    values: Vec<D>,
    (member_len, members): (usize, usize),
    diagonals: &[super::inspection::BlockDiagonal],
    operation: &'static str,
) -> Result<CudaStorage<D>, Error> {
    let mut start = 0;
    let mut items = Vec::with_capacity(diagonals.len());
    for diagonal in diagonals.iter().filter(|diagonal| diagonal.count > 0) {
        items.push(symtn_dense::CudaMoveItem {
            kind: symtn_dense::CudaMoveKind::Move,
            dims: vec![diagonal.count, members],
            dst_strides: vec![diagonal.step, member_len],
            src_strides: vec![1, diagonal.count],
            dst_offset: diagonal.offset,
            src_offset: start,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        });
        start += diagonal.count * members;
    }
    let values = CudaStorage::upload_owned(cuda, values)?;
    let stacked = (members != 1).then_some(members);
    super::cuda_transfer::cuda_unit_moves(cuda, &values, member_len, stacked, &items, operation)
}

impl<R, D> Tensor<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: CudaPayload,
{
    /// `diagview` of this dense device `bond <- bond` map, for the host
    /// truncation decision: one move launch gathers the `K = Σ_c k_c`
    /// diagonal entries into a `K`-element device buffer, and one download
    /// brings that buffer to the host; the download waits for the work
    /// queued before it. `K = 0` launches and downloads nothing. `operation`
    /// names the caller in an error.
    pub(super) fn cuda_spectrum(
        &self,
        engines: &mut Engines<'_>,
        operation: &'static str,
    ) -> Result<Vec<SectorSpectrum<R::Sector, D>>, Error> {
        let source = self.direct_cuda_storage(operation)?;
        let len = self.logical_space().space().required_len();
        Self::validate_cuda_owned_len(len, source.len())?;
        let diagonals = super::inspection::dense_diagonals(self.logical_space(), operation)?;
        let values = cuda_diagonals(engines, source, (len, 1), &diagonals, operation)?;
        let raw = diagonals
            .iter()
            .zip(values)
            .map(|(diagonal, values)| symtn_matrixalgebra::SectorSpectrum {
                sector: diagonal.sector,
                values,
            })
            .collect();
        super::inspection::labelled_spectra(self.logical_space(), raw)
    }
}

impl<R, D> FactorExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    type Spectrum = CudaStorage<RealOf<D>>;

    fn with_factor_view<T>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&Tensor<R, D, Self>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        t.with_leg_roles(engines, rows, cols, op)
    }

    fn permute_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        stack: &StackedTensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<StackedTensor<R, D, Self>, Error> {
        stack.permuted(engines, rows, cols)
    }

    fn qr_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Qr<Tensor<R, D, Self>>, Error> {
        t.qr_compact_matrix(engines)
    }

    fn svd_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Svd<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        t.svd_compact_matrix(engines)
    }

    fn svd_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<crate::typed::factorize::TruncatedSvd<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let factors = t.svd_compact_matrix(engines)?;
            let spectra = factors.s.cuda_spectrum(engines, "svd_trunc")?;
            crate::typed::factorize::truncate_svd(engines, factors, &spectra, truncation)
        })
    }

    fn eigh_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        t.eigh_full_matrix(engines, hermitian_tol)
    }

    fn eigh_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
        truncation: &Truncation,
    ) -> Result<crate::typed::factorize::TruncatedEigh<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let Eigh { d, v } = t.eigh_full_matrix(engines, hermitian_tol)?;
            let spectra = d.cuda_spectrum(engines, "eigh_trunc")?;
            let (v, d, found) =
                crate::typed::factorize::truncate_bond(engines, &v, &d, &spectra, truncation)?;
            Ok((Eigh { d, v }, found))
        })
    }
}
