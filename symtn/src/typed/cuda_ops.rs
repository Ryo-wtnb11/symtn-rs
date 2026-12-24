use super::cuda_storage::CudaAdmission;
use super::*;
use crate::typed::factorize::SpectrumMap;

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
/// [`TensorMap::svd_trunc`] runs on the device too: only the `K` singular
/// values move to the host, for the decision, and the factors are restricted
/// on the device:
///
/// ```no_run
/// use symtn::sector::{charge, U1FusionRule};
/// use symtn::{CpuEngine, CudaDeviceId, CudaEngine, GradedSpace, Svd, TensorMap, Truncation};
///
/// # fn main() -> Result<(), symtn::Error> {
/// let engine = &mut CpuEngine::serial();
/// let cuda = &mut CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
/// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 4)])?;
/// let device = TensorMap::<_, f64>::from_subblock_fn(engine, [&leg], [&leg], |_, index| {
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
/// There is no device `eigh` truncation entry; the `d` and `v` of
/// `eigh_full` are truncated by composition: `d.place(engine)`, `diagview`,
/// [`GradedSpace::find_truncated`], then device `restrict_leg` on `d` and
/// `v`. Only `d` moves to the host.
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
/// use symtn::sector::LieGroupFusionRule;
/// use symtn::{CudaStorage, HermitianTol, TensorMap};
///
/// fn checked_generic_device_factorizations(engine: &mut dyn symtn::Engine, tensor: &TensorMap<LieGroupFusionRule, f64, CudaStorage>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
///     let _ = tensor.qr_compact(engine, &[0], &[1]);
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
///
/// fn checked_generic_complex_device_svd(engine: &mut dyn symtn::Engine, tensor: &TensorMap<LieGroupFusionRule, Complex64, CudaStorage<Complex64>>) {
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
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, TensorMap};
/// use symtn::bounds::CudaPayload;
///
/// fn device_payload_only<D: CudaPayload>(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, D, CudaStorage<D>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```compile_fail
/// use symtn::sector::U1FusionRule;
/// use symtn::bounds::{CudaPayload, FactorizationScalar};
/// use symtn::{CudaStorage, TensorMap};
///
/// fn device_payload_and_host_factorizing<D: CudaPayload + FactorizationScalar>(engine: &mut dyn symtn::Engine,
///     tensor: &TensorMap<U1FusionRule, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, TensorMap};
/// use symtn::bounds::CudaFactorizationPayload;
///
/// fn device_factorizing<D: CudaFactorizationPayload>(engine: &mut dyn symtn::Engine,
///     tensor: &TensorMap<U1FusionRule, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// Concretely, at all four device payloads — the single-precision twins of the
/// `f64`/`Complex64` pins, which differ only in the dtype:
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, TensorMap};
///
/// fn f32_device_svd(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, f32, CudaStorage<f32>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
///
/// fn f64_device_svd(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, f64, CudaStorage<f64>>) {
///     let _ = tensor.svd_compact(engine, &[0], &[1]);
/// }
/// ```
///
/// ```
/// use num_complex::{Complex32, Complex64};
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, HermitianTol, TensorMap};
///
/// fn c32_device_eigh(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, Complex32, CudaStorage<Complex32>>) {
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
///
/// fn c64_device_eigh(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, Complex64, CudaStorage<Complex64>>) {
///     let _ = tensor.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT);
/// }
/// ```
impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R>,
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

    /// The admission every device factorization shares, in one order:
    /// dense storage, the matrix algebra's endomorphism admission of
    /// `endomorphism` (if any), regions, placement, then the Host compact
    /// factor plan. No device lock is held and no output exists yet; each
    /// operation then builds only the factor spaces it publishes.
    ///
    /// The input checks the Host factorization also makes are classified as
    /// the Host classifies them; the engine and placement refusals are facade
    /// errors, as for every device operation.
    fn cuda_factor_preflight(
        &self,
        engines: &mut Engines<'_>,
        operation: &'static str,
        endomorphism: Option<symtn_matrixalgebra::seam::EndomorphismFamily>,
    ) -> Result<(&CudaStorage<D>, CompactFactorPlan), Error> {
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
                        "CUDA EIGH source contains a non-square coupled-sector region",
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
        Ok((source, self.compact_factor_plan()?))
    }

    /// [`TensorMap::svd_compact`] on the current split.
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
            u: TensorMap::published(left_space, left_data),
            s: TensorMap::published(middle_space, middle_data),
            vh: TensorMap::published(right_space, right_data),
        })
    }

    /// [`TensorMap::eigh_full`] on the current split.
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
            cuda_require_hermitian::<D>(cuda, source, plan, hermitian_tol)?;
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
            d: TensorMap::published(middle_space, diagonal_data),
            v: TensorMap::published(left_space, vector_data),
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
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, TensorMap};
/// use symtn::bounds::CudaFactorizationPayload;
///
/// fn device_qr<D: CudaFactorizationPayload>(engine: &mut dyn symtn::Engine,
///     tensor: &TensorMap<U1FusionRule, D, CudaStorage<D>>,
/// ) {
///     let _ = tensor.qr_compact(engine, &[0], &[1]);
/// }
/// ```
impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R>,
    D: CudaFactorizationPayload,
{
    /// [`TensorMap::qr_compact`] on the current split.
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

/// The device Hermitian admission of EIGH, after the finite-input check:
/// every source region of `plan` equals its conjugate transpose within
/// `hermitian_tol`, measured on the device (one flag per region downloaded).
pub(crate) fn cuda_require_hermitian<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
    hermitian_tol: HermitianTol,
) -> Result<(), Error> {
    let regions: Vec<_> = plan
        .source_regions()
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
/// admissions: every nonzero-order sector of `plan` from `source` into fresh
/// zeroed `d` (of `middle_len`, the eigenvalues on the diagonals of
/// `middle_regions`) and `v` buffers, the small blocks in one kernel launch
/// first and every other block by its own cuSOLVER `syevd`.
///
/// The one device body of a whole payload (the plan itself) and of a part
/// of a mixed-residency payload ([`CompactFactorPlan::restrict`], with its
/// part of the bond's regions); the small-factor rule then sees only that
/// part's blocks.
pub(crate) fn cuda_eigh_full_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
    middle_len: usize,
) -> Result<(CudaStorage<RealOf<D>>, CudaStorage<D>), RegionError> {
    let mut diagonal_data = CudaStorage::zeros(cuda, middle_len)?;
    let mut vector_data = CudaStorage::zeros(cuda, plan.left_len())?;
    // The small blocks in one launch first, then every other block by
    // its own cuSOLVER `syevd`.
    let (kernel, launch) = small_eigh_routes::<D>(
        cuda,
        plan,
        middle_regions,
        &source.0,
        &mut vector_data,
        &mut diagonal_data,
    )?;
    let kernel_statuses = |cuda: &CudaDenseContext| -> Result<Vec<(usize, i64)>, Error> {
        launch
            .as_ref()
            .map_or(Ok(Vec::new()), |launch| launch.statuses(cuda))
    };

    let (spectra, mut raw_vectors, orders, permuted) = {
        let mut device_spectra = Vec::with_capacity(plan.source_regions().len());
        let mut vectors = Vec::with_capacity(plan.source_regions().len());
        for (index, region) in plan.source_regions().iter().enumerate() {
            let n = region.rows();
            if n == 0 || kernel[index] {
                vectors.push(None);
                continue;
            }
            let solved = typed_cuda_eigh_region::<D>(cuda, &source.0, region.range().start, n);
            #[cfg(test)]
            let solved = solved.and_then(|solved| {
                inject_cuda_eigh_failure("decomposition")?;
                Ok(solved)
            });
            let (values, vector) = match solved {
                Ok(solved) => solved,
                // A kernel sector below this one that failed its solve
                // is the call's error, as on the per-block route.
                Err(error) => {
                    return Err(first_status(
                        &kernel_statuses(cuda)?,
                        symtn_dense::STATUS_SWEEP_CAP,
                        index,
                    )
                    .map_or(RegionError::at(plan, index, error), |region| {
                        RegionError::at(
                            plan,
                            region,
                            sweep_cap_error(
                                symtn_dense::CudaSmallFactorOp::Eigh,
                                plan.global_region(region),
                            ),
                        )
                    }))
                }
            };
            device_spectra.push(values);
            vectors.push(Some(vector));
        }
        let mut downloaded = cuda_download_spectra::<D>(cuda, &device_spectra)?.into_iter();
        let statuses = kernel_statuses(cuda)?;
        if let Some(region) = first_status(
            &statuses,
            symtn_dense::STATUS_SWEEP_CAP,
            plan.source_regions().len(),
        ) {
            return Err(RegionError::at(
                plan,
                region,
                sweep_cap_error(
                    symtn_dense::CudaSmallFactorOp::Eigh,
                    plan.global_region(region),
                ),
            ));
        }
        let nonfinite = || {
            OperationError::Dense(symtn_dense::DenseError::NumericalFailure {
                backend: symtn_dense::DenseBackend::Cuda,
                op: symtn_matrixalgebra::seam::EIGH_EIGENVALUE_CHECK,
                message: "eigenvalues must be finite".to_string(),
            })
        };
        let mut spectra = Vec::with_capacity(plan.source_regions().len());
        let mut orders = Vec::with_capacity(plan.source_regions().len());
        let mut permuted = false;
        for (index, region) in plan.source_regions().iter().enumerate() {
            let n = region.rows();
            if kernel[index] {
                // The kernel wrote this sector sorted; only its verdict
                // on finite eigenvalues is checked here, in sector order.
                if first_status(&statuses, symtn_dense::STATUS_NONFINITE, index + 1) == Some(index)
                {
                    return Err(RegionError::at(plan, index, nonfinite()));
                }
                orders.push(Vec::new());
                continue;
            }
            let values = if n == 0 {
                Vec::new()
            } else {
                downloaded.next().ok_or_else(|| {
                    internal_layout_error("CUDA EIGH spectrum count does not match its blocks")
                })?
            };
            if values.iter().any(|&value| !value.into().is_finite()) {
                return Err(RegionError::at(plan, index, nonfinite()));
            }
            let mut order = vec![0; n];
            let reorder = symtn_matrixalgebra::seam::ascending_eigh_order(&values, &mut order);
            let sorted = if reorder {
                permuted = true;
                order.iter().map(|&index| values[index]).collect()
            } else {
                values
            };
            spectra.push(symtn_matrixalgebra::SectorSpectrum {
                sector: region.coupled(),
                values: sorted,
            });
            orders.push(order);
        }
        (spectra, vectors, orders, permuted)
    };

    let kernel_sectors: HashSet<SectorId> = plan
        .source_regions()
        .iter()
        .zip(&kernel)
        .filter(|(_, kernel)| **kernel)
        .map(|(region, _)| region.coupled())
        .collect();
    write_diagonal_values(
        cuda,
        middle_regions,
        &mut diagonal_data,
        &spectra,
        &kernel_sectors,
    )?;
    let per_block = || executed_routes(plan).filter(|(route, _, _)| !kernel[route.source_region()]);
    // Every per-block route's `full_rank x kept` column selector, packed
    // back to back so the call makes one upload whatever its route count.
    let mut selector_offsets = Vec::with_capacity(plan.routes().len());
    let mut selector_len = 0usize;
    for (route, _, _) in per_block() {
        if route.rank() > orders[route.source_region()].len() {
            return Err(
                internal_layout_error("CUDA EIGH rank exceeds its eigenvector order").into(),
            );
        }
        selector_offsets.push(selector_len);
        selector_len += route.rank() * route.rank();
    }
    // cuSOLVER `syevd` is ascending, so every order is normally the
    // identity: then each route is a plain column copy and no selector is
    // uploaded or multiplied.
    let selector = if selector_len == 0 || !permuted {
        None
    } else {
        Some(upload_selector(
            cuda,
            selector_len,
            1,
            per_block()
                .zip(&selector_offsets)
                .flat_map(|((route, _, _), &offset)| {
                    let n = route.rank();
                    orders[route.source_region()][..n]
                        .iter()
                        .enumerate()
                        .map(move |(column, &row)| (offset + row + n * column, 0, D::ONE))
                }),
        )?)
    };
    for ((route, left, _), &selector_offset) in per_block().zip(&selector_offsets) {
        #[cfg(test)]
        inject_cuda_eigh_failure("assembly")?;
        let mut raw = raw_vectors[route.source_region()]
            .take()
            .ok_or_else(|| internal_layout_error("CUDA EIGH route has no eigenvectors"))?;
        // The Host gauge: the first largest-|v| entry of each
        // eigenvector real and non-negative. Per column, so it commutes
        // with the ascending reorder below.
        cuda_column_gauge::<D>(cuda, &mut raw, None).map_err(dense_err)?;
        let left_region = &plan.left_regions()[left];
        if !plan.left_preserves_trees(route) {
            return Err(internal_layout_error(
                "a CUDA EIGH eigenvector region does not reproduce its source tree layout",
            )
            .into());
        }
        let n = route.rank();
        match selector.as_ref() {
            None => copy_whole_factor(cuda, &mut vector_data, left_region, &raw)?,
            Some(selector) => assemble_aligned_left_factor(
                cuda,
                &mut vector_data,
                left_region,
                &raw,
                n,
                selector,
                selector_offset,
                n,
            )?,
        }
    }
    Ok((diagonal_data, vector_data))
}

#[cfg(test)]
fn inject_cuda_eigh_failure(stage: &'static str) -> Result<(), Error> {
    if probe::fires(probe::Fault::CudaEigh(stage)) {
        return Err(Error::InvalidArgument(format!(
            "injected CUDA EIGH {stage} failure"
        )));
    }
    Ok(())
}

/// The device compute step of compact SVD, after the finite-input check:
/// every nonzero-rank route of `plan` from `source` into fresh zeroed `u`,
/// `s` and `vh` buffers (`s` of `middle_len`, the singular values on the
/// diagonals of `middle_regions`), the small blocks in one kernel launch
/// first and every other block by its own cuSOLVER SVD.
///
/// The one device body of a whole payload (the plan itself) and of a part
/// of a mixed-residency payload ([`CompactFactorPlan::restrict`], with its
/// part of the bond's regions); the small-factor rule then sees only that
/// part's blocks.
#[allow(clippy::type_complexity)]
pub(crate) fn cuda_svd_compact_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
    middle_len: usize,
) -> Result<(CudaStorage<D>, CudaStorage<RealOf<D>>, CudaStorage<D>), RegionError> {
    let diagonals = validate_cuda_svd_middle_regions(plan, middle_regions)?;
    let mut left_data = CudaStorage::zeros(cuda, plan.left_len())?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaSvdZeroOutput);
    let mut right_data = CudaStorage::zeros(cuda, plan.right_len())?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaSvdZeroOutput);
    // Every value of the zeroed outputs then arrives by a device copy.
    let mut middle_data = CudaStorage::zeros(cuda, middle_len)?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaSvdZeroOutput);

    let routes: Vec<_> = executed_routes(plan).collect();
    for &(route, _, _) in &routes {
        require_aligned_route(plan, route)?;
    }
    // The small blocks in one launch first, then every other block
    // by its own cuSOLVER SVD.
    let (kernel, launch) = small_svd_routes::<D>(
        cuda,
        plan,
        &routes,
        &diagonals,
        &source.0,
        [&mut left_data, &mut right_data],
        &mut middle_data,
    )?;
    // A kernel job below `below` that reached its sweep cap.
    let capped = |cuda: &CudaDenseContext, below: usize| -> Result<Option<RegionError>, Error> {
        let Some(launch) = &launch else {
            return Ok(None);
        };
        Ok(first_status(
            &launch.statuses(cuda)?,
            symtn_dense::STATUS_SWEEP_CAP,
            below,
        )
        .map(|region| {
            RegionError::at(
                plan,
                region,
                sweep_cap_error(
                    symtn_dense::CudaSmallFactorOp::Svd,
                    plan.global_region(region),
                ),
            )
        }))
    };
    for ((&(route, left, right), &diagonal), _) in routes
        .iter()
        .zip(&diagonals)
        .zip(&kernel)
        .filter(|(_, kernel)| !**kernel)
    {
        let rank = route.rank();
        let source_region = &plan.source_regions()[route.source_region()];
        let left_region = &plan.left_regions()[left];
        let right_region = &plan.right_regions()[right];
        let solved = cuda_svd_region::<D>(
            cuda,
            &source.0,
            source_region.range().start,
            source_region.rows(),
            source_region.cols(),
        );
        #[cfg(test)]
        let solved = solved.and_then(|solved| {
            if probe::fires(probe::Fault::CudaSvd) {
                return Err(Error::InvalidArgument(
                    "injected CUDA SVD decomposition failure".into(),
                ));
            }
            Ok(solved)
        });
        // A kernel sector below this one that failed its solve is
        // the call's error, as on the per-block route.
        let (mut u, spectrum, mut vh) = match solved {
            Ok(solved) => solved,
            Err(error) => {
                return Err(capped(cuda, route.source_region())?
                    .unwrap_or_else(|| RegionError::at(plan, route.source_region(), error)))
            }
        };
        if spectrum.len() != rank {
            return Err(internal_layout_error(
                "compact SVD spectrum length does not match its source route",
            )
            .into());
        }
        // The Host gauge: the first largest-|U| entry of each column
        // real and non-negative.
        cuda_column_gauge::<D>(cuda, &mut u, Some(&mut vh)).map_err(dense_err)?;
        // The scratch owns all route-local allocations. It is dropped
        // at the end of this iteration, bounding peak raw-factor
        // storage independently of the number of sectors.
        let scratch = TypedCudaSvdScratch::<D>::new(u, vh);
        // Compact SVD keeps the full rank by construction, so the same
        // proved layout identity applies as for QR.
        copy_whole_factor(cuda, &mut left_data, left_region, &scratch.left)?;
        copy_whole_factor(cuda, &mut right_data, right_region, &scratch.right)?;
        symtn_dense::cuda_copy_spectrum_into::<RealOf<D>>(
            cuda,
            spectrum,
            &mut middle_data.0,
            diagonal,
            rank + 1,
        )
        .map_err(dense_err)?;
    }
    if let Some(error) = capped(cuda, plan.source_regions().len())? {
        return Err(error);
    }
    Ok((left_data, middle_data, right_data))
}

/// The device compute step of compact QR, after the finite-input check:
/// every nonzero-rank route of `plan` from `source` into fresh zeroed `q`
/// and `r` buffers of the plan's factor lengths, the small blocks in one
/// kernel launch first and every other block by its own cuSOLVER QR.
///
/// The one device body of a whole payload (the plan itself) and of a part
/// of a mixed-residency payload ([`CompactFactorPlan::restrict`]); the
/// small-factor rule then sees only that part's blocks.
pub(crate) fn cuda_qr_compact_regions<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    plan: &CompactFactorPlan,
) -> Result<(CudaStorage<D>, CudaStorage<D>), RegionError> {
    let mut left_data = CudaStorage::zeros(cuda, plan.left_len())?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaQrZeroOutput);
    let mut right_data = CudaStorage::zeros(cuda, plan.right_len())?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaQrZeroOutput);
    let routes: Vec<_> = executed_routes(plan).collect();
    for &(route, _, _) in &routes {
        require_aligned_route(plan, route)?;
    }
    let kernel = small_qr_routes::<D>(
        cuda,
        plan,
        &routes,
        &source.0,
        &mut left_data,
        &mut right_data,
    )?;
    for (&(route, left, right), _) in routes.iter().zip(&kernel).filter(|(_, kernel)| !**kernel) {
        let source_region = &plan.source_regions()[route.source_region()];
        let left_region = &plan.left_regions()[left];
        let right_region = &plan.right_regions()[right];
        let (raw_left, raw_right) = cuda_qr_region::<D>(
            cuda,
            &source.0,
            source_region.range().start,
            source_region.rows(),
            source_region.cols(),
        )
        .map_err(|error| RegionError::at(plan, route.source_region(), error))?;
        let scratch = TypedCudaQrScratch::new(raw_left, raw_right);
        copy_whole_factor(cuda, &mut left_data, left_region, &scratch.left)?;
        copy_whole_factor(cuda, &mut right_data, right_region, &scratch.right)?;
    }
    Ok((left_data, right_data))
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
        let mut item = symtn_dense::CudaMoveItem {
            kind: symtn_dense::CudaMoveKind::Move,
            dims: vec![diagonal.count],
            dst_strides: vec![1],
            src_strides: vec![diagonal.step],
            dst_offset: len,
            src_offset: diagonal.offset,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        };
        if members > 1 {
            item.dims.push(members);
            item.dst_strides.push(diagonal.count);
            item.src_strides.push(member_len);
        }
        items.push(item);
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

impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: CudaPayload,
{
    /// `diagview` of this dense device `bond <- bond` map, for the host
    /// truncation decision: one move launch gathers the `K = Σ_c k_c`
    /// diagonal entries into a `K`-element device buffer, and one download
    /// brings that buffer to the host; the download waits for the work
    /// queued before it. `K = 0` launches and downloads nothing.
    fn cuda_spectrum(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Vec<SectorSpectrum<R::Sector, D>>, Error> {
        const OPERATION: &str = "svd_trunc";
        let source = self.direct_cuda_storage(OPERATION)?;
        let len = self.logical_space().space().required_len();
        Self::validate_cuda_owned_len(len, source.len())?;
        let diagonals = super::inspection::dense_diagonals(self.logical_space(), OPERATION)?;
        let values = cuda_diagonals(engines, source, (len, 1), &diagonals, OPERATION)?;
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
    R::Mode: FusionMode<R> + CudaAdmission<R>,
    D: CudaFactorizationPayload,
{
    type Spectrum = CudaStorage<RealOf<D>>;

    fn with_factor_view<T>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&TensorMap<R, D, Self>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        t.with_leg_roles(engines, rows, cols, op)
    }

    fn qr_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Qr<TensorMap<R, D, Self>>, Error> {
        t.qr_compact_matrix(engines)
    }

    fn svd_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Svd<TensorMap<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        t.svd_compact_matrix(engines)
    }

    fn svd_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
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
            let spectra = factors.s.cuda_spectrum(engines)?;
            crate::typed::factorize::truncate_svd(engines, factors, &spectra, truncation)
        })
    }

    fn eigh_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        t.eigh_full_matrix(engines, hermitian_tol)
    }

    fn eigh_full_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &super::batched::EighRoutes<R>,
        hermitian_tol: HermitianTol,
    ) -> Result<super::batched::StackEigh<R, D, Self>, BatchError> {
        super::batched::eigh_stack_cuda(engines, source, routes, hermitian_tol)
    }
}
