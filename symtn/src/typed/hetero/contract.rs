//! `contract`, `compose` and `contract_into` on [`Mixed`] payloads: the
//! route is planned once on the Host slot, as for every storage, and each
//! coupled sector's GEMM runs on one device.
//!
//! Each core job runs where its larger operand region lies (a tie on the
//! caller's `lhs`): a borrowed operand's region where it is stored, a copied
//! one's where most of its source elements are
//! ([`symtn_tensors::ContractStages::core_sites`]). The core destination
//! follows its jobs; a core that writes an `_into` destination runs where
//! that destination's blocks live. Each device replays its restriction of
//! the route ([`symtn_tensors::ContractStages::restrict`]) through the
//! storage's own route executor: its source transforms write the operand
//! regions its jobs read, from the local part or a view whose remote blocks
//! are staged in, then its GEMMs. An owned result behind an output
//! transform follows its data; an `_into` destination keeps its residency.
//! When every device's output reads only its own core part and every core
//! part has a result part beside it, the output transform is part of each
//! device's share: one pass writes the core into the route executor's kept
//! scratch and the output into the result part, as on one device. Otherwise
//! (some device's output reads another's core regions) the core destination
//! is a temporary [`Mixed`] on the core sites, moved into the result as the
//! tree transforms do ([`super::transform`]).
//!
//! alpha and beta ride the stage that writes the destination, as on one
//! device: the core GEMMs on a route without an output transform, else the
//! output transform (with alpha on the core, except for CopyC).
//!
//! Every part is admitted and every restriction built before anything is
//! allocated or staged, so a refused call moves nothing.

use std::sync::Mutex;

use symtn_operations::{follow_data, SubsetSource};
use symtn_tensors::{
    tree_transform_contributions, ContractDestinationInit, ContractStages, PartRoute,
    StorageContractResolution,
};

use super::super::contract_ops::{ContractReplay, OwnedRouteReplay, RouteReplay};
use super::super::cuda_storage::CudaAdmission;
use super::elementwise::{admit_operands, collect, part_fault, poisoned, written, PartOut};
use super::transform::{
    allocate_parts, buffers, part_devices, replay_parts, restricted_parts, restrictions,
    source_buffer, DestinationPart, HostReplay, PartOutput, SourceBuffer, Subset,
};
use super::*;

/// One device's share of the route, its operand buffers and its output.
struct CorePart<'a, D: CudaPayload, C> {
    resolution: StorageContractResolution<C>,
    lhs: SourceBuffer<'a, D>,
    rhs: SourceBuffer<'a, D>,
    output: PartOutput<'a, D>,
}

/// The Host replays and the layouts every core part reads.
struct CoreCall<'r, 'l, D, C> {
    lease: &'r Mutex<&'l mut crate::runtime::ContextLease>,
    execute: RouteReplay<D, C>,
    execute_owned: OwnedRouteReplay<D, C>,
    /// The structure the parts write: the core destination's, or on a
    /// folded call the result's (each part reads its own from its route).
    core: &'r Arc<BlockStructure>,
    lhs: &'r Arc<BlockStructure>,
    rhs: &'r Arc<BlockStructure>,
    /// Whether a fresh Host part is a two-stage output route's temporary:
    /// zeroed, then the GEMMs write it through the initialized core entry,
    /// as the single-device route writes its core scratch. Otherwise it is
    /// an owned result's part (alpha is one), written by the owned route
    /// entry as on one device: by the GEMMs, or on a folded output route by
    /// the output transform out of the kept core scratch. Why not the owned
    /// entry for a temporary: it takes the backend's fresh-output GEMM
    /// route, which may round differently from the single-device route.
    host_zeroed: bool,
}

/// Runs every core part where it lives: `alpha · route + init(dst)` into its
/// output, the route being the core, or core and output stage on a folded
/// call. Returns the fresh parts.
fn run_core<D, C>(
    engines: &mut Engines<'_>,
    call: &CoreCall<'_, '_, D, C>,
    residency: &Residency,
    parts: Vec<(Device, CorePart<'_, D, C>)>,
    alpha: D,
    beta: D,
) -> Result<Vec<(Device, PartOut<D>)>, Error>
where
    D: CudaPayload + RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
{
    let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
        let fault = part_fault(residency, label);
        let replay = |error: TransformExecError| fault(error.into());
        let CorePart {
            resolution,
            lhs,
            rhs,
            output,
        } = part;
        match output {
            PartOutput::HostOwned | PartOutput::Into(DestinationPart::Host(_)) => {
                let mut lease = call.lease.lock().map_err(|error| fault(poisoned(error)))?;
                let context = lease.context();
                let lhs = (call.lhs, lhs.host().map_err(fault)?);
                let rhs = (call.rhs, rhs.host().map_err(fault)?);
                match output {
                    PartOutput::HostOwned if !call.host_zeroed => {
                        (call.execute_owned)(engine, context, &resolution, call.core, lhs, rhs)
                            .map(|data| Some(PartOut::Host(data)))
                            .map_err(replay)
                    }
                    PartOutput::Into(DestinationPart::Host(destination)) => (call.execute)(
                        engine,
                        context,
                        &resolution,
                        (call.core, destination),
                        lhs,
                        rhs,
                        alpha,
                        ContractDestinationInit::Axpby(beta),
                    )
                    .map(|()| None)
                    .map_err(replay),
                    _ => {
                        let len = residency.part_len(label);
                        let mut data = symtn_tensors::zeroed_payload::<D>(len);
                        (call.execute)(
                            engine,
                            context,
                            &resolution,
                            (call.core, &mut data),
                            lhs,
                            rhs,
                            alpha,
                            ContractDestinationInit::Zeroed,
                        )
                        .map_err(replay)?;
                        Ok(Some(PartOut::Host(data)))
                    }
                }
            }
            PartOutput::CudaOwned(mut destination) => {
                cuda_core(
                    engine,
                    call,
                    &resolution,
                    &mut destination,
                    (&lhs, &rhs),
                    alpha,
                    None,
                )
                .map_err(fault)?;
                Ok(Some(PartOut::Cuda(destination)))
            }
            PartOutput::Into(DestinationPart::Cuda(destination)) => {
                cuda_core(
                    engine,
                    call,
                    &resolution,
                    destination,
                    (&lhs, &rhs),
                    alpha,
                    Some(beta),
                )
                .map_err(fault)?;
                Ok(None)
            }
        }
    })?;
    Ok(written(outputs))
}

/// One part's route on its CUDA engine: into a zeroed fresh part (`beta =
/// None`) or `alpha · core + beta · destination`.
fn cuda_core<D, C>(
    engine: &mut dyn Engine,
    call: &CoreCall<'_, '_, D, C>,
    resolution: &StorageContractResolution<C>,
    destination: &mut CudaStorage<D>,
    (lhs, rhs): (&SourceBuffer<'_, D>, &SourceBuffer<'_, D>),
    alpha: D,
    beta: Option<D>,
) -> Result<(), Error>
where
    D: CudaPayload + RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
{
    let mut lease = crate::runtime::cuda_call(engine)?;
    let (cuda, transforms, scratch, core_gemms) = lease.split_contract();
    symtn_tensors::execute_storage_contract_resolution_on_cuda(
        cuda,
        transforms,
        scratch,
        core_gemms,
        resolution,
        (call.core, destination),
        (call.lhs, lhs.cuda()?),
        (call.rhs, rhs.cuda()?),
        alpha,
        beta.map_or(
            ContractDestinationInit::Zeroed,
            ContractDestinationInit::Axpby,
        ),
    )?;
    Ok(())
}

/// One device's lhs and rhs buffers.
type Operands<'a, D> = (SourceBuffer<'a, D>, SourceBuffer<'a, D>);

/// Each device's operand buffers for its route, staged in device order.
fn stage_operands<'a, D: CudaPayload, C>(
    engines: &mut Engines<'_>,
    stages: &ContractStages<'_, C>,
    (lhs, rhs): (&'a Mixed<D>, &'a Mixed<D>),
    devices: &[Device],
    routes: &[PartRoute<C>],
) -> Result<Vec<Operands<'a, D>>, Error>
where
    C: symtn_tensors::DenseBlockScalar,
{
    // ponytail: each core device stages its own operand views, so a block
    // read by jobs on two other devices is moved once per device, and a
    // borrowed operand partly remote on a device copies its resident read
    // regions into one view there (at most that operand's resident bytes per
    // call). Upgrade if the mixed-contraction measurement shows it: split a
    // device's jobs by where each reads.
    let [lhs_regions, rhs_regions] = stages.payload_regions();
    devices
        .iter()
        .zip(routes)
        .map(|(&device, route)| {
            Ok((
                source_buffer(engines, lhs, lhs_regions, device, &route.lhs)?,
                source_buffer(engines, rhs, rhs_regions, device, &route.rhs)?,
            ))
        })
        .collect()
}

/// Each device's output part, in device order.
type PartOutputs<'a, D> = Vec<(Device, PartOutput<'a, D>)>;

/// One [`CorePart`] per device, zipped in device order.
fn core_parts<'a, D: CudaPayload, C>(
    routes: Vec<PartRoute<C>>,
    operands: Vec<Operands<'a, D>>,
    outputs: PartOutputs<'a, D>,
) -> Vec<(Device, CorePart<'a, D, C>)> {
    routes
        .into_iter()
        .zip(operands)
        .zip(outputs)
        .map(|((route, (lhs, rhs)), (device, output))| {
            (
                device,
                CorePart {
                    resolution: route.resolution,
                    lhs,
                    rhs,
                    output,
                },
            )
        })
        .collect()
}

/// Where each stage of a call runs and every restriction it replays, decided
/// before any part is allocated or staged, so a refused call moves nothing.
struct Placement<C> {
    /// What the core stage writes: the core destination, or on a folded call
    /// the result.
    core: Arc<Residency>,
    /// The owned result or the caller's destination.
    result: Arc<Residency>,
    /// The core stage's devices and each one's route, in device order.
    targets: Vec<Device>,
    routes: Vec<PartRoute<C>>,
    /// The output stage's restrictions on a two-stage call with an output
    /// transform.
    output: Option<Vec<Subset<C>>>,
    /// Whether the output transform runs in each device's core share.
    fold: bool,
}

/// Places the core on its sites and the result after its data, and builds
/// every restriction: `dst` is the result's layout, `into` the caller's
/// destination.
fn placement<C>(
    stages: &ContractStages<'_, C>,
    dst: (&Arc<BlockStructure>, usize),
    (lhs, rhs): (&Residency, &Residency),
    into: Option<&Arc<Residency>>,
) -> Result<Placement<C>, Error>
where
    C: symtn_tensors::DenseBlockScalar,
{
    let (lhs_at, rhs_at) = (lhs.device_list(), rhs.device_list());
    let output = stages.output();
    // A core that writes the caller's destination runs where its blocks
    // live, so the destination never moves.
    let forced = into
        .map(|residency| residency.device_list())
        .filter(|_| output.is_none());
    let sites = stages.core_sites(lhs_at, rhs_at, forced)?;
    let core = output.map_or(dst, |(_, core, _)| core);
    let core_residency = match (into, output) {
        (Some(residency), None) => Arc::clone(residency),
        _ => Arc::new(Residency::new(
            Arc::clone(core.0),
            core.1,
            stages.core_regions(),
            &sites.destination,
        )),
    };
    // The owned result: the core destination, or what the output transform
    // makes of it, following its data.
    let result_residency = match (into, output) {
        (Some(residency), _) => Arc::clone(residency),
        (None, None) => Arc::clone(&core_residency),
        (None, Some((transform, _, _))) => {
            let dst_regions = sector_regions(dst.0, dst.1)?;
            let table = tree_transform_contributions(transform, dst.1, core.1)?;
            let devices = follow_data(dst_regions.len(), &sites.destination, table.iter());
            Arc::new(Residency::new(
                Arc::clone(dst.0),
                dst.1,
                &dst_regions,
                &devices,
            ))
        }
    };

    let core_targets = part_devices(&core_residency);
    let result_targets = part_devices(&result_residency);
    let output_subsets = output
        .map(|(transform, _, _)| {
            restrictions(
                transform,
                &result_residency,
                &core_residency,
                &result_targets,
            )
        })
        .transpose()?;
    // The output stage folds into each device's share when no device's
    // output reads another's core part and every core part has a result part
    // beside it to write.
    // ponytail: all or nothing per call; a device whose core part feeds
    // another device keeps the whole call on the two-stage path. Upgrade if
    // the mixed-residency rows show it: fold per device, which needs to know
    // which devices read each core part.
    let fold = output_subsets.as_ref().is_some_and(|subsets| {
        subsets
            .iter()
            .all(|(_, subset)| matches!(subset.source(), SubsetSource::Part))
            && core_targets
                .iter()
                .all(|device| result_targets.contains(device))
    });
    if fold {
        // Each result device replays its sources, core and output in one
        // pass, its core part in the route executor's kept scratch.
        let routes = output_subsets
            .unwrap_or_default()
            .into_iter()
            .map(|(device, subset)| stages.restrict(&sites, lhs_at, rhs_at, device, Some(subset)))
            .collect::<Result<Vec<PartRoute<C>>, _>>()?;
        return Ok(Placement {
            core: Arc::clone(&result_residency),
            result: result_residency,
            targets: result_targets,
            routes,
            output: None,
            fold,
        });
    }
    let routes = core_targets
        .iter()
        .map(|&device| stages.restrict(&sites, lhs_at, rhs_at, device, None))
        .collect::<Result<Vec<PartRoute<C>>, _>>()?;
    Ok(Placement {
        core: core_residency,
        result: result_residency,
        targets: core_targets,
        routes,
        output: output_subsets,
        fold,
    })
}

/// The core stage: stages each device's operands for its route, in device
/// order, and runs it into `fresh` parts or, given `into`, that
/// destination's parts. Returns the fresh parts.
fn core_stage<'a, D, C>(
    engines: &mut Engines<'_>,
    call: &CoreCall<'_, '_, D, C>,
    stages: &ContractStages<'_, C>,
    operands: (&'a Mixed<D>, &'a Mixed<D>),
    (residency, targets, routes): (&Residency, &[Device], Vec<PartRoute<C>>),
    (fresh, into): (PartOutputs<'a, D>, Option<&'a mut Mixed<D>>),
    (alpha, beta): (D, D),
) -> Result<Vec<(Device, PartOut<D>)>, Error>
where
    D: CudaPayload + RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
{
    let operands = stage_operands(engines, stages, operands, targets, &routes)?;
    let outputs = match into {
        Some(mixed) => mixed.outputs_mut()?,
        None => fresh,
    };
    let parts = core_parts(routes, operands, outputs);
    run_core(engines, call, residency, parts, alpha, beta)
}

/// The caller's destination of an `_into` call and its `beta`.
type IntoDest<'d, D> = (&'d mut Mixed<D>, D);

/// The one body of the three entries: an owned result (`into = None`,
/// `alpha` one) or `alpha · contract + beta · destination`.
fn contract_mixed<D, C>(
    engines: &mut Engines<'_>,
    replay: ContractReplay<'_, D, C>,
    (lhs, rhs): (&Mixed<D>, &Mixed<D>),
    mut into: Option<IntoDest<'_, D>>,
    alpha: D,
) -> Result<Option<Mixed<D>>, Error>
where
    D: CudaPayload + RecouplingCoefficientAction<C>,
    C: symtn_tensors::DenseBlockScalar,
{
    let ContractReplay {
        lease,
        execute,
        execute_owned,
        transform_owned,
        transform_into,
        resolution,
        destination: dst_structure,
        destination_nout,
        lhs: lhs_structure,
        rhs: rhs_structure,
        ..
    } = replay;
    let dst = (dst_structure, destination_nout);
    let stages = resolution.stages(
        dst,
        (lhs_structure, lhs.residency.nout),
        (rhs_structure, rhs.residency.nout),
    )?;
    let Placement {
        core: core_residency,
        result: result_residency,
        targets,
        routes,
        output: output_subsets,
        fold,
    } = placement(
        &stages,
        dst,
        (&lhs.residency, &rhs.residency),
        into.as_ref().map(|(mixed, _)| &mixed.residency),
    )?;
    let owned = into.is_none();
    // The output transform of a two-stage call: none on a folded call or a
    // route without one, where the core stage writes the result.
    let second = stages.output().filter(|_| !fold);

    // Device outputs, device first: the core stage's fresh parts, then an
    // owned result's behind a two-stage output transform.
    let core_fresh = match &into {
        Some(_) if second.is_none() => Vec::new(),
        _ => allocate_parts(engines, &core_residency)?,
    };
    let result_fresh = match (&into, second) {
        (None, Some(_)) => allocate_parts(engines, &result_residency)?,
        _ => Vec::new(),
    };

    // alpha and beta split as on one device; a folded share applies both.
    let (core_alpha, output_alpha) = match second {
        Some((_, _, true)) => (D::one(), alpha),
        _ => (alpha, D::one()),
    };
    let into_beta = into.as_ref().map(|&(_, beta)| beta);
    let lease = Mutex::new(lease);
    let call = CoreCall {
        lease: &lease,
        execute,
        execute_owned,
        core: second.map_or(dst.0, |(_, core, _)| core.0),
        lhs: lhs_structure,
        rhs: rhs_structure,
        host_zeroed: second.is_some(),
    };
    let core_outputs = core_stage(
        engines,
        &call,
        &stages,
        (lhs, rhs),
        (&core_residency, &targets, routes),
        (
            core_fresh,
            into.as_mut()
                .filter(|_| second.is_none())
                .map(|(mixed, _)| &mut **mixed),
        ),
        (core_alpha, into_beta.unwrap_or_else(D::zero)),
    )?;

    let (Some((transform, _, _)), Some(subsets)) = (second, output_subsets) else {
        return Ok(owned.then(|| collect(&core_residency, core_outputs)));
    };
    // A poisoned lease means a part panicked holding it, and `run_stage`
    // resumes that panic, so only the output stage, which takes the lease
    // back, needs to check.
    let lease = lease.into_inner().map_err(poisoned)?;
    // The core destination as a temporary on the core sites.
    // ponytail: two-stage path only: its parts are allocated per call (one
    // zeroed allocation per core device), the same order as the staging of
    // those parts across devices that follows. Upgrade if the mixed-residency
    // rows show it: lend the lease's `core_dst` Host scratch and the engine's
    // device contraction scratch `dst` slot to the temporary and take them
    // back after the output stage.
    let temporary = collect(&core_residency, core_outputs);
    let src_regions = sector_regions(transform.src_structure(), temporary.residency.nout)?;
    let inputs = buffers(
        engines,
        &src_regions,
        &temporary,
        subsets,
        symtn_operations::TreeTransformSubset::source,
    )?;
    let outputs = match &mut into {
        Some((mixed, _)) => mixed.outputs_mut()?,
        None => result_fresh,
    };
    let parts = restricted_parts(inputs, outputs);
    let host = HostReplay {
        lease,
        owned: transform_owned,
        into: transform_into,
    };
    let outputs = replay_parts(
        engines,
        host,
        &result_residency,
        parts,
        output_alpha,
        into_beta,
    )?;
    Ok(owned.then(|| collect(&result_residency, outputs)))
}

/// As on CUDA, contraction exists for the admission modes with device
/// kernels. A lazy-adjoint operand is read through its parent, which keeps
/// its residency.
impl<R, D> ContractExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn contract_owned<C: symtn_tensors::DenseBlockScalar>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: ContractReplay<'_, D, C>,
        lhs: &TensorMap<R, D, Self>,
        rhs: &TensorMap<R, D, Self>,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let (lhs, rhs) = (stored(lhs)?.0, stored(rhs)?.0);
        admit_operands(engines, "contract", &[lhs, rhs])?;
        contract_mixed(engines, replay, (lhs, rhs), None, D::one())?
            .ok_or_else(|| internal_layout_error("an owned contraction returns its result").into())
    }

    fn contract_into<C: symtn_tensors::DenseBlockScalar>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: ContractReplay<'_, D, C>,
        lhs: &TensorMap<R, D, Self>,
        rhs: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let (lhs, rhs) = (stored(lhs)?.0, stored(rhs)?.0);
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !destination.parts_unique() {
            return Err(Error::DestinationShared.into());
        }
        admit_operands(engines, "contract_into", &[lhs, rhs, destination])?;
        contract_mixed(
            engines,
            replay,
            (lhs, rhs),
            Some((destination, beta)),
            alpha,
        )?;
        Ok(())
    }
}
