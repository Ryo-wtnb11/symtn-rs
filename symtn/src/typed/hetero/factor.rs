//! The factorizations with a device route (`qr_compact`, `svd_compact`,
//! `eigh_full`) on a [`Mixed`] payload: each part factors its own coupled
//! sectors on its own device, through the one Host body and the one device
//! body of each operation, run on the part's plan
//! ([`CompactFactorPlan::restrict`]). Nothing moves between devices.
//!
//! A factor's block `c` is computed from the input's block `c`, so it lives
//! where that block lives: each factor's residency is the input's, mapped by
//! coupled sector onto the factor's layout (rebuilt per call, O(#regions)).
//!
//! The admission is the device admission, made once for every part before
//! any works: an owned payload whose parts belong to the context's engines,
//! the compact factor plan in the rule's own fusion mode (also for a checked
//! Generic rule, as on CUDA), and every route aligned. A part's fault ranks
//! by phase (the finite-input scan before the solves, as on one device) and
//! then by the part's first block; the whole call returns every factor or
//! none.
//!
//! Why a device part allocates its factors in its body, not at admission
//! as the elementwise family does: the device body is the single-device one,
//! which allocates after its finite-input scan. A preallocated variant would
//! be a second device body, and a factorization has no destination that a
//! refusal must keep intact.
//!
//! Why a moved leg-role split is refused rather than permuted: [`Mixed`] has
//! no transform family yet, so the factorizations run on the current split
//! only.

use symtn_core::PartRegions;
use symtn_matrixalgebra::seam::{CompactFactorPlan, ExecutorLease, FactorFamily};

use super::super::cuda_factor::{executed_routes, require_aligned_route};
use super::super::cuda_ops::{cuda_qr_compact_regions, device_error, plan_error};
use super::super::cuda_storage::CudaAdmission;
use super::super::factorize::RuntimeDense;
use super::elementwise::{admit_operands, collect, first_block, owned, PartOut};
use super::*;

/// The finite-input scan, which every part completes before any solve
/// would on one device.
const FINITE: u8 = 0;
/// The solves and the factor assembly.
const SOLVE: u8 = 1;

/// One part of a factorization: its source and its part of the plan.
enum FactorPart<'a, D: CudaPayload> {
    Host(&'a [D], CompactFactorPlan),
    Cuda(&'a CudaStorage<D>, CompactFactorPlan),
}

/// The admitted input of a factorization on [`Mixed`]: its payload and
/// compact factor plan, every route aligned.
fn admit<'t, R, D>(
    engines: &mut Engines<'_>,
    t: &'t TensorMap<R, D, Mixed<D>>,
    operation: &'static str,
) -> Result<(&'t Mixed<D>, CompactFactorPlan), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: CudaPayload,
{
    let x = owned(t, operation)?;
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

/// Every part of `x` with its part of `plan`, Host first.
fn factor_parts<'a, D: CudaPayload>(
    x: &'a Mixed<D>,
    plan: &CompactFactorPlan,
    factors: [(&Residency, &[CoupledSectorRegion]); 2],
) -> Result<Vec<(Device, FactorPart<'a, D>)>, Error> {
    let from = &x.residency;
    let mut parts = Vec::with_capacity(x.devices.len() + 1);
    if from.part_len(Device::Host) > 0 {
        let part = part_plan(plan, Device::Host, from, factors)?;
        parts.push((Device::Host, FactorPart::Host(&x.host, part)));
    }
    for storage in &x.devices {
        let device = Device::Cuda(storage.0.device());
        let part = part_plan(plan, device, from, factors)?;
        parts.push((device, FactorPart::Cuda(storage, part)));
    }
    Ok(parts)
}

/// A factor on `space` from every part's output on `residency`.
fn factor_tensor<R, D: CudaPayload>(
    t: &TensorMap<R, D, Mixed<D>>,
    space: BoundDynamicFusionMapSpace<R>,
    residency: &Arc<Residency>,
    outputs: Vec<(Device, PartOut<D>)>,
) -> TensorMap<R, D, Mixed<D>> {
    TensorMap {
        runtime: t.runtime.clone(),
        repr: owned_repr(TypedTensorBody::dense(space, collect(residency, outputs))),
    }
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
    fn with_factor_view<T>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&TensorMap<R, D, Self>, &mut Engines<'_>) -> Result<T, FacadeError<R>>,
    ) -> Result<T, FacadeError<R>>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        if t.axes_are_identity(rows, cols) {
            return op(t, engines);
        }
        Err(Error::UnsupportedOnDevice(
            "a factorization of Mixed storage on moved leg roles: Mixed has no permute; \
             factor the current split, or place the tensor on one device first"
                .into(),
        )
        .into())
    }

    fn qr_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Qr<TensorMap<R, D, Self>>, FacadeError<R>> {
        let (x, plan) = admit(engines, t, "qr_compact")?;
        let input = t.logical_space();
        let left_space = plan.left_space(input).map_err(Error::from)?;
        let right_space = plan.right_space(input).map_err(Error::from)?;
        let left = factor_residency(x, &plan, &left_space, plan.left_regions())?;
        let right = factor_residency(x, &plan, &right_space, plan.right_regions())?;
        let parts = factor_parts(
            x,
            &plan,
            [(&left, plan.left_regions()), (&right, plan.right_regions())],
        )?;
        let runtime = &t.runtime;
        let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
            let at = first_block(&x.residency, label);
            let fault = |phase| move |error: Error| Fault::new(phase, at, error);
            match part {
                FactorPart::Host(data, plan) => {
                    symtn_matrixalgebra::seam::require_finite_factor_input(data, FactorFamily::Qr)
                        .map_err(|error| fault(FINITE)(error.into()))?;
                    let (q, r) = RuntimeDense(runtime)
                        .run(|dense| {
                            symtn_matrixalgebra::seam::qr_compact_regions(
                                engine, dense, data, &plan,
                            )
                        })
                        .map_err(|error| fault(SOLVE)(error.into()))?;
                    Ok((PartOut::Host(q), PartOut::Host(r)))
                }
                FactorPart::Cuda(source, plan) => {
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault(FINITE))?;
                    require_finite_cuda_input::<D>(&mut lease, &source.0, FactorFamily::Qr)
                        .map_err(fault(FINITE))?;
                    let (q, r) =
                        cuda_qr_compact_regions(&mut lease, source, &plan).map_err(fault(SOLVE))?;
                    Ok((PartOut::Cuda(q), PartOut::Cuda(r)))
                }
            }
        })
        .map_err(device_error::<R>)?;
        let (q, r): (Vec<_>, Vec<_>) = outputs
            .into_iter()
            .map(|(label, (q, r))| ((label, q), (label, r)))
            .unzip();
        Ok(Qr {
            q: factor_tensor(t, left_space, &left, q),
            r: factor_tensor(t, right_space, &right, r),
        })
    }

    fn svd_compact(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
    ) -> Result<Svd<TensorMap<R, D, Self>>, FacadeError<R>> {
        Err(Error::UnsupportedOnDevice("svd_compact of Mixed storage".into()).into())
    }

    fn eigh_full(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
        _: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D, Self>>, FacadeError<R>> {
        Err(Error::UnsupportedOnDevice("eigh_full of Mixed storage".into()).into())
    }

    fn eigh_full_stack(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &EighFullPlan<R, D, Self>,
        _: &StackedTensorMap<R, D, Self>,
        _: &mut Option<super::super::batched::StackPair<R, D, Self>>,
        _: &mut EighFullWorkspace<R, D, Self>,
    ) -> Result<(), BatchError>
    where
        R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    {
        Err(BatchError::from(Error::UnsupportedOnDevice(
            "a stack has no Mixed placement".into(),
        )))
    }
}
