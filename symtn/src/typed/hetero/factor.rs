//! The factorizations with a device route (`qr_compact`, `svd_compact`,
//! `eigh_full`) on a [`Mixed`] payload: each part factors its own coupled
//! sectors on its own device, through the one Host body and the one device
//! body of each operation, run on the part's plan
//! ([`CompactFactorPlan::restrict`]). Nothing moves between devices.
//!
//! A factor's block `c` is computed from the input's block `c`, so it lives
//! where that block lives: each factor's residency, the bond factor's
//! (`s`, `d`) included, is the input's, mapped by coupled sector onto the
//! factor's layout (rebuilt per call, O(#regions)). The bond factor is dense
//! on its bond space with the spectrum on its diagonal, as on CUDA.
//!
//! The admission is the device admission, made once for every part before
//! any works: an owned payload whose parts belong to the context's engines,
//! for `eigh_full` an endomorphism with square, stackable sectors, the
//! compact factor plan in the rule's own fusion mode (also for a checked
//! Generic rule, as on CUDA), and every route aligned. A part's fault ranks
//! by phase, in the single-device order (the finite-input scan, then for
//! `eigh_full` the Hermitian check, then the solves), and then by block: a
//! device solve fault by the block it names, so the minimum is the block one
//! device reports, and any other fault by the part's first block. The whole
//! call returns every factor or none.
//!
//! Why a device part allocates its factors in its body, not at admission
//! as the elementwise family does: the device body is the single-device one,
//! which allocates after its admission scans. A preallocated variant would
//! be a second device body, and a factorization has no destination that a
//! refusal must keep intact.
//!
//! Why a valid moved leg-role split is refused rather than permuted inside:
//! a permute on [`Mixed`] moves blocks between devices by its own residency
//! rule, which a factorization must not hide, so the caller permutes to the
//! split first. Malformed leg roles get the permute's own error.

use symtn_core::PartRegions;
use symtn_matrixalgebra::seam::{
    CompactFactorPlan, EndomorphismFamily, ExecutorLease, FactorFamily,
};
use symtn_matrixalgebra::SectorSpectrum;

use super::super::cuda_factor::{
    executed_routes, require_aligned_route, validate_cuda_svd_middle_regions, RegionError,
};
use super::super::cuda_ops::{
    cuda_eigh_full_regions, cuda_qr_compact_regions, cuda_require_hermitian,
    cuda_svd_compact_regions, device_error, plan_error,
};
use super::super::cuda_storage::CudaAdmission;
use super::super::factorize::DenseStage;
use super::elementwise::{admit_operands, collect, first_block, owned, PartOut};
use super::*;
use crate::typed::factorize::SpectrumMap;

/// The finite-input scan, which every part completes before any solve
/// would on one device.
pub(super) const FINITE: u8 = 0;
/// The Hermitian check of `eigh_full`, after every finite-input scan.
pub(super) const HERMITIAN: u8 = 1;
/// The solves and the factor assembly.
pub(super) const SOLVE: u8 = 2;

/// One part of a factorization: its source, its part of the plan, and its
/// regions of the bond factor (none for QR), rebased to the part.
struct FactorPart<'a, D: CudaPayload> {
    source: Part<'a, D>,
    plan: CompactFactorPlan,
    middle: Vec<CoupledSectorRegion>,
    middle_len: usize,
}

/// The refusal of a truncated decomposition, whose decision needs the spectrum
/// of every part on one host.
fn several_devices(operation: &str) -> Error {
    Error::UnsupportedOnDevice(format!(
        "{operation} of a tensor whose blocks span several devices: place it on one device first"
    ))
}

/// The admitted input of a factorization on [`Mixed`]: its payload and
/// compact factor plan, every route aligned. `endomorphism` admits an
/// endomorphism with square, stackable sectors first, as on CUDA.
fn admit<'t, R, D>(
    engines: &mut Engines<'_>,
    t: &'t Tensor<R, D, Mixed<D>>,
    operation: &'static str,
    endomorphism: Option<EndomorphismFamily>,
) -> Result<(&'t Mixed<D>, CompactFactorPlan), Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: CudaPayload,
{
    let x = owned(t, operation)?;
    if let Some(family) = endomorphism {
        let space = t.logical_space().space();
        let structural = || -> Result<(), Error> {
            family.require_endomorphism(space.homspace())?;
            let regions = sector_regions(space.structure(), space.nout())?;
            if regions.iter().any(|region| region.rows() != region.cols()) {
                return Err(internal_layout_error(
                    "an EIGH source contains a non-square coupled-sector region",
                ));
            }
            symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(&regions, family)?;
            Ok(())
        };
        structural().map_err(device_error::<R>)?;
    }
    admit_operands(engines, operation, &[x])?;
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(t.logical_space())
        .map_err(plan_error::<R>)?;
    for (route, _, _) in executed_routes(&plan) {
        require_aligned_route(&plan, route)?;
    }
    Ok((x, plan))
}

/// A factor's residency: the input's, mapped by coupled sector onto
/// `regions` of `space`.
fn factor_residency<R>(
    x: &Mixed<impl CudaPayload>,
    plan: &CompactFactorPlan,
    space: &BoundDynamicFusionMapSpace<R>,
    regions: &[CoupledSectorRegion],
) -> Result<Arc<Residency>, Error> {
    let space = space.space();
    Ok(Arc::new(x.residency.by_sector(
        plan.source_regions(),
        Arc::clone(space.structure()),
        space.nout(),
        regions,
    )?))
}

/// The part of `plan` on `device`: its source regions at `from`'s part
/// starts, and each factor's regions at that factor's.
pub(super) fn part_plan(
    plan: &CompactFactorPlan,
    device: Device,
    from: &Residency,
    factors: [(&Residency, &[CoupledSectorRegion]); 2],
) -> Result<CompactFactorPlan, Error> {
    let [(left, left_regions), (right, right_regions)] = factors;
    Ok(plan.restrict(
        part_regions(from, plan.source_regions(), device)?,
        part_regions(left, left_regions, device)?,
        part_regions(right, right_regions, device)?,
    )?)
}

/// The subset of `regions` the part of `residency` on `device` holds.
fn part_regions<'a>(
    residency: &'a Residency,
    regions: &'a [CoupledSectorRegion],
    device: Device,
) -> Result<PartRegions<'a>, symtn_core::CoreError> {
    PartRegions::new(
        regions,
        residency.starts(device),
        residency.part_len(device),
    )
}

/// The regions of `residency`'s part on `device`, rebased to their starts
/// in it.
pub(super) fn rebased(
    residency: &Residency,
    regions: &[CoupledSectorRegion],
    device: Device,
) -> Vec<CoupledSectorRegion> {
    regions
        .iter()
        .zip(residency.starts(device))
        .filter_map(|(region, start)| start.map(|start| region.with_start(start)))
        .collect()
}

/// The bond factor's layout and residency, for SVD and EIGH.
type Bond<'a, R> = (
    BoundDynamicFusionMapSpace<R>,
    Arc<[CoupledSectorRegion]>,
    Arc<Residency>,
);

/// Every part of `x` with its part of `plan` and of the bond (when given),
/// Host first.
fn factor_parts<'a, D: CudaPayload, R>(
    x: &'a Mixed<D>,
    plan: &CompactFactorPlan,
    factors: [(&Residency, &[CoupledSectorRegion]); 2],
    bond: Option<&Bond<'_, R>>,
) -> Result<Vec<(Device, FactorPart<'a, D>)>, Error> {
    let from = &x.residency;
    x.parts()
        .map(|(device, source)| {
            let (middle, middle_len) = bond.map_or((Vec::new(), 0), |(_, regions, residency)| {
                (
                    rebased(residency, regions, device),
                    residency.part_len(device),
                )
            });
            Ok((
                device,
                FactorPart {
                    source,
                    plan: part_plan(plan, device, from, factors)?,
                    middle,
                    middle_len,
                },
            ))
        })
        .collect()
}

/// The bond of `plan` on `t`'s logical space, with its residency.
fn bond<'a, R, D>(
    x: &Mixed<D>,
    t: &Tensor<R, D, Mixed<D>>,
    plan: &CompactFactorPlan,
) -> Result<Bond<'a, R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: CudaPayload,
{
    let space = plan
        .bond_space::<R::Mode, R>(t.logical_space())
        .map_err(plan_error::<R>)?;
    let regions = sector_regions(space.space().structure(), space.space().nout())?;
    let residency = factor_residency(x, plan, &space, &regions)?;
    Ok((space, regions, residency))
}

/// A dense bond-factor part: `spectra` (per route of `plan`, in route
/// order) on the diagonals of `middle`, the part's bond regions.
fn host_diagonal<D: CudaPayload>(
    plan: &CompactFactorPlan,
    middle: &[CoupledSectorRegion],
    middle_len: usize,
    spectra: &[SectorSpectrum<D>],
) -> Result<Vec<D>, Error> {
    let diagonals = validate_cuda_svd_middle_regions(plan, middle)?;
    let mut data = vec![D::ZERO; middle_len];
    for ((route, _, _), start) in plan.executed_routes().zip(diagonals) {
        let rank = route.rank();
        let values = spectra
            .get(route.source_region())
            .filter(|entry| entry.values.len() == rank)
            .ok_or_else(|| internal_layout_error("a solved route has no spectrum"))?;
        for (index, &value) in values.values.iter().enumerate() {
            data[start + index * (rank + 1)] = value;
        }
    }
    Ok(data)
}

/// The Host part of `eigh_full`, in the single-device phase order: its
/// finite-input scan, its Hermitian check, then its solves; `d` dense on
/// the part's bond regions. A fault reports block `at`.
#[allow(clippy::too_many_arguments)]
pub(super) fn host_eigh_part<D: CudaPayload + FactorizationScalar>(
    engine: &mut dyn Engine,
    data: &[D],
    plan: &CompactFactorPlan,
    middle: &[CoupledSectorRegion],
    middle_len: usize,
    hermitian_tol: HermitianTol,
    at: usize,
) -> Result<(Vec<RealOf<D>>, Vec<D>), Fault> {
    let fault = |phase| move |error: OperationError| Fault::new(phase, at, Error::from(error));
    symtn_matrixalgebra::seam::require_finite_factor_input(data, FactorFamily::Eigh)
        .map_err(fault(FINITE))?;
    symtn_matrixalgebra::seam::validate_hermitian_regions(
        data,
        plan.source_regions(),
        hermitian_tol,
    )
    .map_err(fault(HERMITIAN))?;
    let (v, eigenvalues) = DenseStage
        .run(|dense| symtn_matrixalgebra::seam::eigh_full_regions(engine, dense, data, plan))
        .map_err(fault(SOLVE))?;
    let d = host_diagonal(plan, middle, middle_len, &eigenvalues)
        .map_err(|error| Fault::new(SOLVE, at, error))?;
    Ok((d, v))
}

/// A device body's solve fault, ranked by the region it names, else by the
/// part's first block `at`.
fn solve(at: usize) -> impl Fn(RegionError) -> Fault {
    move |error| Fault::new(SOLVE, error.region.unwrap_or(at), error.error)
}

/// As on CUDA, the factorizations exist for the admission modes with device
/// kernels and the device factorization payloads: a family exists on Mixed
/// only where it exists on both storages.
impl<R, D> FactorExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R>,
    D: CudaFactorizationPayload,
{
    type Spectrum = Mixed<RealOf<D>>;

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
        if t.axes_are_identity(rows, cols) {
            return op(t, engines);
        }
        // Malformed leg roles get the permute's own error, as on one device.
        let axes: Vec<usize> = rows.iter().chain(cols).copied().collect();
        super::super::block_layout::validate_axis_permutation(&axes, t.rank())?;
        Err(Error::UnsupportedOnDevice(
            "a factorization of Mixed storage on moved leg roles: permute to the split \
             first, then factor the current split"
                .into(),
        ))
    }

    fn qr_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Qr<Tensor<R, D, Self>>, Error> {
        let (x, plan) = admit(engines, t, "qr_compact", None)?;
        let input = t.logical_space();
        let left_space = plan.left_space(input).map_err(Error::from)?;
        let right_space = plan.right_space(input).map_err(Error::from)?;
        let left = factor_residency(x, &plan, &left_space, plan.left_regions())?;
        let right = factor_residency(x, &plan, &right_space, plan.right_regions())?;
        let factors = [
            (&*left, plan.left_regions()),
            (&*right, plan.right_regions()),
        ];
        let parts = factor_parts::<D, R>(x, &plan, factors, None)?;
        let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
            let at = first_block(&x.residency, label);
            let fault = |phase| move |error: Error| Fault::new(phase, at, error);
            let plan = &part.plan;
            match part.source {
                Part::Host(data) => {
                    symtn_matrixalgebra::seam::require_finite_factor_input(data, FactorFamily::Qr)
                        .map_err(|error| fault(FINITE)(error.into()))?;
                    let (q, r) = DenseStage
                        .run(|dense| {
                            symtn_matrixalgebra::seam::qr_compact_regions(engine, dense, data, plan)
                        })
                        .map_err(|error| fault(SOLVE)(error.into()))?;
                    Ok([PartOut::Host(q), PartOut::Host(r)])
                }
                Part::Cuda(source) => {
                    let mut lease =
                        crate::engine_lease::cuda_call(engine).map_err(fault(FINITE))?;
                    require_finite_cuda_input::<D>(&mut lease, &source.0, FactorFamily::Qr)
                        .map_err(fault(FINITE))?;
                    let (q, r) =
                        cuda_qr_compact_regions(&mut lease, source, plan).map_err(solve(at))?;
                    Ok([PartOut::Cuda(q), PartOut::Cuda(r)])
                }
            }
        })
        .map_err(device_error::<R>)?;
        let [q, r] = split(outputs);
        Ok(Qr {
            q: Tensor::published(left_space, collect(&left, q)),
            r: Tensor::published(right_space, collect(&right, r)),
        })
    }

    fn svd_trunc(
        _: ExecToken,
        _: &mut Engines<'_>,
        _: &Tensor<R, D, Self>,
        _: &[usize],
        _: &[usize],
        _: &Truncation,
    ) -> Result<crate::typed::factorize::TruncatedSvd<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        Err(several_devices("svd_trunc"))
    }

    fn eigh_trunc(
        _: ExecToken,
        _: &mut Engines<'_>,
        _: &Tensor<R, D, Self>,
        _: &[usize],
        _: &[usize],
        _: HermitianTol,
        _: &Truncation,
    ) -> Result<crate::typed::factorize::TruncatedEigh<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        Err(several_devices("eigh_trunc"))
    }

    fn svd_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Svd<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        let (x, plan) = admit(engines, t, "svd_compact", None)?;
        let input = t.logical_space();
        let left_space = plan.left_space(input).map_err(Error::from)?;
        let right_space = plan.right_space(input).map_err(Error::from)?;
        let bond = bond(x, t, &plan)?;
        let left = factor_residency(x, &plan, &left_space, plan.left_regions())?;
        let right = factor_residency(x, &plan, &right_space, plan.right_regions())?;
        let factors = [
            (&*left, plan.left_regions()),
            (&*right, plan.right_regions()),
        ];
        let parts = factor_parts::<D, R>(x, &plan, factors, Some(&bond))?;
        let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
            let at = first_block(&x.residency, label);
            let fault = |phase| move |error: Error| Fault::new(phase, at, error);
            let plan = &part.plan;
            match part.source {
                Part::Host(data) => {
                    symtn_matrixalgebra::seam::require_finite_factor_input(data, FactorFamily::Svd)
                        .map_err(|error| fault(FINITE)(error.into()))?;
                    let (u, vh, spectra) = DenseStage
                        .run(|dense| {
                            symtn_matrixalgebra::seam::svd_compact_regions(
                                engine, dense, data, plan,
                            )
                        })
                        .map_err(|error| fault(SOLVE)(error.into()))?;
                    let s = host_diagonal(plan, &part.middle, part.middle_len, &spectra)
                        .map_err(fault(SOLVE))?;
                    Ok(([PartOut::Host(u), PartOut::Host(vh)], PartOut::Host(s)))
                }
                Part::Cuda(source) => {
                    let mut lease =
                        crate::engine_lease::cuda_call(engine).map_err(fault(FINITE))?;
                    require_finite_cuda_input::<D>(&mut lease, &source.0, FactorFamily::Svd)
                        .map_err(fault(FINITE))?;
                    let (u, s, vh) = cuda_svd_compact_regions(
                        &mut lease,
                        source,
                        plan,
                        &part.middle,
                        part.middle_len,
                    )
                    .map_err(solve(at))?;
                    Ok(([PartOut::Cuda(u), PartOut::Cuda(vh)], PartOut::Cuda(s)))
                }
            }
        })
        .map_err(device_error::<R>)?;
        let (vectors, s) = unzip(outputs);
        let [u, vh] = split(vectors);
        let (bond_space, _, bond_residency) = bond;
        Ok(Svd {
            u: Tensor::published(left_space, collect(&left, u)),
            s: Tensor::published(bond_space, collect(&bond_residency, s)),
            vh: Tensor::published(right_space, collect(&right, vh)),
        })
    }

    fn eigh_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error> {
        let (x, plan) = admit(engines, t, "eigh_full", Some(EndomorphismFamily::EighFull))?;
        let left_space = plan.left_space(t.logical_space()).map_err(Error::from)?;
        let bond = bond(x, t, &plan)?;
        let left = factor_residency(x, &plan, &left_space, plan.left_regions())?;
        // EIGH publishes no right factor, but the plan routes one; its
        // residency only places the part's plan.
        let right_space = plan.right_space(t.logical_space()).map_err(Error::from)?;
        let right = factor_residency(x, &plan, &right_space, plan.right_regions())?;
        let factors = [
            (&*left, plan.left_regions()),
            (&*right, plan.right_regions()),
        ];
        let parts = factor_parts::<D, R>(x, &plan, factors, Some(&bond))?;
        let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
            let at = first_block(&x.residency, label);
            let fault = |phase| move |error: Error| Fault::new(phase, at, error);
            let plan = &part.plan;
            match part.source {
                Part::Host(data) => {
                    let (d, v) = host_eigh_part(
                        engine,
                        data,
                        plan,
                        &part.middle,
                        part.middle_len,
                        hermitian_tol,
                        at,
                    )?;
                    Ok((PartOut::Host(d), PartOut::Host(v)))
                }
                Part::Cuda(source) => {
                    let mut lease =
                        crate::engine_lease::cuda_call(engine).map_err(fault(FINITE))?;
                    require_finite_cuda_input::<D>(&mut lease, &source.0, FactorFamily::Eigh)
                        .map_err(fault(FINITE))?;
                    cuda_require_hermitian::<D>(
                        &mut lease,
                        source,
                        plan.source_regions(),
                        hermitian_tol,
                    )
                    .map_err(fault(HERMITIAN))?;
                    let (d, v) = cuda_eigh_full_regions::<D>(
                        &mut lease,
                        source,
                        plan,
                        &part.middle,
                        part.middle_len,
                    )
                    .map_err(solve(at))?;
                    Ok((PartOut::Cuda(d), PartOut::Cuda(v)))
                }
            }
        })
        .map_err(device_error::<R>)?;
        let (d, v) = unzip(outputs);
        let (bond_space, _, bond_residency) = bond;
        Ok(Eigh {
            d: Tensor::published(bond_space, collect(&bond_residency, d)),
            v: Tensor::published(left_space, collect(&left, v)),
        })
    }
}

/// Every part's output pair as one list per element, in part order: the
/// spectrum factor has another dtype than the vectors.
#[allow(clippy::type_complexity)]
fn unzip<A, B>(outputs: Vec<(Device, (A, B))>) -> (Vec<(Device, A)>, Vec<(Device, B)>) {
    outputs
        .into_iter()
        .map(|(label, (a, b))| ((label, a), (label, b)))
        .unzip()
}

/// Per factor, every part's output of it, in part order.
fn split<D: CudaPayload, const N: usize>(
    outputs: Vec<(Device, [PartOut<D>; N])>,
) -> [Vec<(Device, PartOut<D>)>; N] {
    let mut factors: [Vec<(Device, PartOut<D>)>; N] = std::array::from_fn(|_| Vec::new());
    for (label, parts) in outputs {
        for (factor, part) in factors.iter_mut().zip(parts) {
            factor.push((label, part));
        }
    }
    factors
}
