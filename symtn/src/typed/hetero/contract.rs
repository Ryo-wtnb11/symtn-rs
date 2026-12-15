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
//! are staged in, then its GEMMs. A route with an output transform then
//! moves the core destination, a temporary [`Mixed`] on the core sites, into
//! the result as the tree transforms do ([`super::transform`]): an owned
//! result follows its data, an `_into` destination keeps its residency.
//!
//! alpha and beta ride the stage that writes the destination, as on one
//! device: the core GEMMs on a route without an output transform, else the
//! output transform (with alpha on the core, except for CopyC).
//!
//! Every part is admitted and every restriction built before anything is
//! staged, so a refused call moves nothing.

use std::sync::Mutex;

use symtn_operations::follow_data;
use symtn_tensors::{
    tree_transform_contributions, ContractDestinationInit, PartRoute, StorageContractResolution,
};

use super::super::contract_ops::{ContractReplay, OwnedRouteReplay, RouteReplay};
use super::super::cuda_storage::CudaAdmission;
use super::elementwise::{admit_operands, collect, first_block, PartOut, COMPUTE};
use super::transform::{
    allocate_parts, buffers, destination_parts, part_devices, replay_parts, restrictions,
    source_buffer, DestinationPart, HostReplay, Output, SourceBuffer, TransformPart,
};
use super::*;

/// The stored payload a contraction operand reads: its own, or a lazy
/// adjoint's parent's (which keeps its parent's residency).
fn stored<R, D: CudaPayload>(t: &TensorMap<R, D, Mixed<D>>) -> Result<&Mixed<D>, Error> {
    match t.storage_body().data.as_ref() {
        TypedData::Dense(mixed) => Ok(mixed),
        TypedData::Diagonal(_) => Err(internal_layout_error("Mixed storage is dense only")),
    }
}

/// Where a core part writes.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
enum CoreOut<'a, D: CudaPayload> {
    /// A fresh Host part of an owned result the GEMMs write (alpha is one):
    /// the owned core entry, as on one device.
    HostOwned,
    /// A fresh Host part of an output route's temporary: zeroed, then the
    /// GEMMs write it through the initialized core entry, as the
    /// single-device route writes its core scratch. Why not the owned entry
    /// for an owned call: it takes the backend's fresh-output GEMM route,
    /// which may round differently from the single-device route.
    HostZeroed,
    /// A fresh zeroed device part.
    Cuda(CudaStorage<D>),
    /// A part of the caller's destination.
    Into(DestinationPart<'a, D>),
}

/// One device's share of the route, its operand buffers and its output.
struct CorePart<'a, D: CudaPayload, C> {
    resolution: StorageContractResolution<C>,
    lhs: SourceBuffer<'a, D>,
    rhs: SourceBuffer<'a, D>,
    output: CoreOut<'a, D>,
}

/// The Host replays and the layouts every core part reads.
struct CoreCall<'r, 'l, D, C> {
    lease: &'r Mutex<&'l mut crate::runtime::ContextLease>,
    execute: RouteReplay<D, C>,
    execute_owned: OwnedRouteReplay<D, C>,
    core: &'r Arc<BlockStructure>,
    lhs: &'r Arc<BlockStructure>,
    rhs: &'r Arc<BlockStructure>,
}

/// Runs every core part where it lives: `alpha · core + init(dst)` into its
/// output. Returns the fresh parts.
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
        let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
        let replay = |error: TransformExecError| fault(error.into());
        let CorePart {
            resolution,
            lhs,
            rhs,
            output,
        } = part;
        match output {
            CoreOut::HostOwned | CoreOut::HostZeroed | CoreOut::Into(DestinationPart::Host(_)) => {
                let mut lease = call
                    .lease
                    .lock()
                    .map_err(|_| fault(Error::Internal("the Host replay context is poisoned")))?;
                let context = lease.context();
                let lhs = (call.lhs, lhs.host().map_err(fault)?);
                let rhs = (call.rhs, rhs.host().map_err(fault)?);
                match output {
                    CoreOut::HostOwned => {
                        (call.execute_owned)(engine, context, &resolution, call.core, lhs, rhs)
                            .map(|data| Some(PartOut::Host(data)))
                            .map_err(replay)
                    }
                    CoreOut::Into(DestinationPart::Host(destination)) => (call.execute)(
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
            CoreOut::Cuda(mut destination) => {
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
            CoreOut::Into(DestinationPart::Cuda(destination)) => {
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
    Ok(outputs
        .into_iter()
        .filter_map(|(label, output)| output.map(|output| (label, output)))
        .collect())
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

/// The caller's destination of an `_into` call and its `beta`.
type IntoDest<'d, D> = (&'d mut Mixed<D>, D);

/// The one body of the three entries: an owned result (`into = None`,
/// `alpha` one) or `alpha · contract + beta · destination`.
fn contract_mixed<D, C>(
    engines: &mut Engines<'_>,
    replay: ContractReplay<'_, D, C>,
    (lhs, rhs): (&Mixed<D>, &Mixed<D>),
    into: Option<IntoDest<'_, D>>,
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
    let (lhs_at, rhs_at) = (lhs.residency.device_list(), rhs.residency.device_list());
    let output = stages.output();
    // D8: a core that writes the caller's destination runs where its blocks
    // live.
    let forced = into
        .as_ref()
        .map(|(mixed, _)| mixed.residency.device_list())
        .filter(|_| output.is_none());
    let sites = stages.core_sites(lhs_at, rhs_at, forced)?;
    let core = output.map_or(dst, |(_, core, _)| core);
    let core_residency = match (&into, output) {
        (Some((mixed, _)), None) => Arc::clone(&mixed.residency),
        _ => Arc::new(Residency::new(
            Arc::clone(core.0),
            core.1,
            stages.core_regions(),
            &sites.destination,
        )),
    };
    // The owned result: the core destination, or what the output transform
    // makes of it, following its data.
    let result_residency = match (&into, output) {
        (Some((mixed, _)), _) => Arc::clone(&mixed.residency),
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

    // Device outputs, device first: the core's fresh parts, then an owned
    // result's behind an output transform.
    let core_targets = part_devices(&core_residency);
    let result_targets = part_devices(&result_residency);
    let core_fresh = match (&into, output) {
        (Some(_), None) => Vec::new(),
        _ => allocate_parts::<D>(engines, &core_residency, &core_targets)?,
    };
    let result_fresh = match (&into, output) {
        (None, Some(_)) => allocate_parts::<D>(engines, &result_residency, &result_targets)?,
        _ => Vec::new(),
    };

    // Every restriction before any staging.
    let routes = core_targets
        .iter()
        .map(|&device| stages.restrict(&sites, lhs_at, rhs_at, device))
        .collect::<Result<Vec<PartRoute<C>>, _>>()?;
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

    // ponytail: each core device stages its own operand views, so a block
    // read by jobs on two other devices is moved once per device, and a
    // borrowed operand partly remote on a device copies its resident read
    // regions into one view there (at most that operand's resident bytes per
    // call). Upgrade if the mixed-contraction measurement shows it: split a
    // device's jobs by where each reads.
    let [lhs_regions, rhs_regions] = stages.payload_regions();
    let mut operands = Vec::with_capacity(routes.len());
    for (&device, route) in core_targets.iter().zip(&routes) {
        operands.push((
            source_buffer(engines, lhs, lhs_regions, device, &route.lhs)?,
            source_buffer(engines, rhs, rhs_regions, device, &route.rhs)?,
        ));
    }

    let (core_alpha, output_alpha) = match output {
        Some((_, _, true)) => (D::one(), alpha),
        _ => (alpha, D::one()),
    };
    let into_beta = into.as_ref().map(|&(_, beta)| beta);
    let owned = into.is_none();
    let mut destination = into;
    let core_outputs: Vec<CoreOut<'_, D>> = match (&mut destination, output) {
        (Some((mixed, _)), None) => destination_parts(mixed)?
            .into_iter()
            .map(|(_, part)| CoreOut::Into(part))
            .collect(),
        _ => core_fresh
            .into_iter()
            .map(|part| match (part, owned && output.is_none()) {
                (Some(storage), _) => CoreOut::Cuda(storage),
                (None, true) => CoreOut::HostOwned,
                (None, false) => CoreOut::HostZeroed,
            })
            .collect(),
    };
    let parts = core_targets
        .iter()
        .zip(routes)
        .zip(operands)
        .zip(core_outputs)
        .map(|(((&device, route), (lhs, rhs)), output)| {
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
        .collect();
    let lease = Mutex::new(lease);
    let call = CoreCall {
        lease: &lease,
        execute,
        execute_owned,
        core: core.0,
        lhs: lhs_structure,
        rhs: rhs_structure,
    };
    let beta = into_beta.unwrap_or_else(D::zero);
    let core_outputs = run_core(engines, &call, &core_residency, parts, core_alpha, beta)?;
    let lease = lease
        .into_inner()
        .map_err(|_| Error::Internal("the Host replay context is poisoned"))?;

    let (Some((transform, _, _)), Some(subsets)) = (output, output_subsets) else {
        return Ok(owned.then(|| collect(&core_residency, core_outputs)));
    };
    // The core destination as a temporary on the core sites.
    // ponytail: its parts are allocated per call (one zeroed allocation per
    // device per call on output routes). Upgrade if measured: lend the
    // engines' scratch core-destination buffers to the call.
    let temporary = collect(&core_residency, core_outputs);
    let inputs = buffers(engines, transform, &temporary, subsets)?;
    let outputs: Vec<Output<'_, D>> = match &mut destination {
        Some((mixed, _)) => destination_parts(mixed)?
            .into_iter()
            .map(|(_, part)| match part {
                DestinationPart::Host(data) => Output::Host(data),
                DestinationPart::Cuda(storage) => Output::Cuda(storage),
            })
            .collect(),
        None => result_fresh
            .into_iter()
            .map(|part| part.map_or(Output::HostOwned, Output::CudaOwned))
            .collect(),
    };
    let parts = inputs
        .into_iter()
        .zip(outputs)
        .map(|((device, subset, source), output)| {
            (
                device,
                TransformPart {
                    subset,
                    source,
                    output,
                },
            )
        })
        .collect();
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
        let (lhs, rhs) = (stored(lhs)?, stored(rhs)?);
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
        let (lhs, rhs) = (stored(lhs)?, stored(rhs)?);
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
