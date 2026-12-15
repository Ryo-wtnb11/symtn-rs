//! Tree transforms (`permute`, `braid`, `transpose`, `repartition` and their
//! `_into`) on [`Mixed`] payloads: each destination block is computed on
//! the device that holds it, by that device's restriction of the compiled
//! transform ([`tree_transform_subset`]), reading one source buffer there.
//!
//! An owned result follows its data (the device holding the most source
//! elements feeding each block: [`follow_data`] over the transform's cached
//! contribution table, [`tree_transform_contributions`]); an
//! `_into` destination keeps its residency. Each device's source buffer is
//! its own part read in place when that part holds every contributing
//! source block; otherwise a view of the contributing blocks, whose remote
//! blocks are staged there (one download per source device, one upload per
//! destination device; counted transfers) and whose local ones are copied
//! in on the device. A view of remote blocks only is the staged buffer
//! itself. Each device stages its own view, so with more than one GPU a
//! source block feeding two other devices is downloaded once for each.
//!
//! Each device's prepared replay state is the CUDA executor's entry for the
//! cached restriction, kept by the device's engine: a warm call uploads only
//! its staging.

use std::borrow::Cow;

use symtn_operations::{
    follow_data, CudaTreeTransformDestination, SubsetSource, TreeTransformSubset,
};
use symtn_tensors::{tree_transform_contributions, tree_transform_subset, RegionDevices};

use super::super::cuda_storage::CudaAdmission;
use super::elementwise::{admit_operands, collect, first_block, owned, PartOut, COMPUTE};
use super::stage::{gather_cuda, gather_host};
use super::*;

/// One part's source buffer on its device.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
pub(super) enum SourceBuffer<'a, D: CudaPayload> {
    Host(Cow<'a, [D]>),
    Resident(&'a CudaStorage<D>),
    Staged(CudaStorage<D>),
}

impl<'a, D: CudaPayload> SourceBuffer<'a, D> {
    pub(super) fn host(&self) -> Result<&[D], Error> {
        match self {
            Self::Host(data) => Ok(data),
            _ => Err(internal_layout_error("a Host part reads a Host buffer")),
        }
    }

    pub(super) fn cuda(&self) -> Result<&CudaStorage<D>, Error> {
        match self {
            Self::Resident(storage) => Ok(storage),
            Self::Staged(storage) => Ok(storage),
            Self::Host(_) => Err(internal_layout_error("a device part reads a device buffer")),
        }
    }
}

/// The buffer a restriction on `device` reads from `source` (laid out as
/// `regions`): the local part in place for [`SubsetSource::Part`], else the
/// view of `regions` it lists, remote ones staged in.
pub(super) fn source_buffer<'a, D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &'a Mixed<D>,
    regions: &[CoupledSectorRegion],
    device: Device,
    view: &SubsetSource,
) -> Result<SourceBuffer<'a, D>, Error> {
    let SubsetSource::View { regions: held, len } = view else {
        return Ok(match device {
            Device::Host => SourceBuffer::Host(Cow::Borrowed(source.host.as_slice())),
            Device::Cuda(ordinal) => match source
                .devices
                .iter()
                .find(|part| part.0.device() == ordinal)
            {
                Some(part) => SourceBuffer::Resident(part),
                // Nothing contributes and nothing lives here: the replay
                // reads no element.
                None => {
                    let mut cuda = crate::runtime::cuda_context(engines.cuda(Some(ordinal)))?;
                    SourceBuffer::Staged(CudaStorage::zeros(&mut cuda, 0)?)
                }
            },
        });
    };
    // ponytail: each device stages its own view, so with more than one GPU a
    // source block feeding two other devices is downloaded once per device.
    // Upgrade when multi-GPU transforms matter: stage each remote block once
    // to the Host and upload it to every device that reads it.
    let from = Source::mixed(source);
    let mut to: Box<[Device]> = from.region.iter().map(|&(d, _)| d).collect();
    let mut at = vec![None; regions.len()];
    for &(region, offset) in held.iter() {
        to[region] = device;
        at[region] = Some(offset);
    }
    let plan = Plan::new(
        &from.region,
        regions.iter().map(|region| region.range().len()).collect(),
        to,
    );
    let mut staged = stage::stage(engines, &from, &plan)?;
    Ok(match device {
        Device::Host => SourceBuffer::Host(Cow::Owned(gather_host(
            &plan,
            &from,
            &mut staged,
            &at,
            *len,
        )?)),
        Device::Cuda(ordinal) => SourceBuffer::Staged(gather_cuda(
            engines.cuda(Some(ordinal)),
            &plan,
            &from,
            &mut staged,
            ordinal,
            &at,
            *len,
        )?),
    })
}

/// One part of a transform: its restriction, its source buffer, and on a
/// device the output it writes.
pub(super) struct TransformPart<'a, D: CudaPayload, C> {
    pub(super) subset: Arc<TreeTransformSubset<C>>,
    pub(super) source: SourceBuffer<'a, D>,
    pub(super) output: Output<'a, D>,
}

/// Where a part writes.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
pub(super) enum Output<'a, D: CudaPayload> {
    /// A fresh Host part, returned.
    HostOwned,
    /// A fresh device part, allocated at admission.
    CudaOwned(CudaStorage<D>),
    /// An existing destination part.
    Host(&'a mut Vec<D>),
    Cuda(&'a mut CudaStorage<D>),
}

/// The Host part's lane replays, run with the staging's context.
pub(super) struct HostReplay<'l, D, C> {
    pub(super) lease: &'l mut crate::runtime::ContextLease,
    pub(super) owned: super::super::transform_ops::OwnedReplay<D, C>,
    pub(super) into: super::super::transform_ops::IntoReplay<D, C>,
}

/// A device and its restriction.
pub(super) type Subset<C> = (Device, Arc<TreeTransformSubset<C>>);

/// A device, its restriction and its source buffer.
pub(super) type Restricted<'a, D, C> = (Device, Arc<TreeTransformSubset<C>>, SourceBuffer<'a, D>);

/// The restriction of `structure` to every device in `targets`, from a
/// source on `source` to a destination on `destination`. Nothing moves.
pub(super) fn restrictions<C: Copy + Send + Sync + 'static>(
    structure: &symtn_tensors::TreeTransformStructure<C>,
    destination: &Residency,
    source: &Residency,
    targets: &[Device],
) -> Result<Vec<Subset<C>>, Error> {
    let dst = RegionDevices {
        nout: destination.nout,
        devices: destination.device_list(),
    };
    let src = RegionDevices {
        nout: source.nout,
        devices: source.device_list(),
    };
    targets
        .iter()
        .map(|&device| Ok((device, tree_transform_subset(structure, dst, src, device)?)))
        .collect()
}

/// Each restriction's source buffer read from `source`, staged in turn.
pub(super) fn buffers<'a, D: CudaPayload, C: Copy + Send + Sync + 'static>(
    engines: &mut Engines<'_>,
    structure: &symtn_tensors::TreeTransformStructure<C>,
    source: &'a Mixed<D>,
    restricted: Vec<Subset<C>>,
) -> Result<Vec<Restricted<'a, D, C>>, Error> {
    let src_regions = sector_regions(structure.src_structure(), source.residency.nout)?;
    restricted
        .into_iter()
        .map(|(device, subset)| {
            let buffer = source_buffer(engines, source, &src_regions, device, subset.source())?;
            Ok((device, subset, buffer))
        })
        .collect()
}

/// The restriction of `structure` to every device in `targets`, and each
/// one's source buffer, after every part was admitted.
fn subsets<'a, D: CudaPayload, C: Copy + Send + Sync + 'static>(
    engines: &mut Engines<'_>,
    structure: &symtn_tensors::TreeTransformStructure<C>,
    destination: &Residency,
    source: &'a Mixed<D>,
    targets: &[Device],
) -> Result<Vec<Restricted<'a, D, C>>, Error> {
    // Every restriction is built before any staging, so a structural error
    // moves nothing.
    let restricted = restrictions(structure, destination, &source.residency, targets)?;
    buffers(engines, structure, source, restricted)
}

/// The devices holding a part of `residency`, Host first.
pub(super) fn part_devices(residency: &Residency) -> Vec<Device> {
    residency.parts().map(|(device, _)| device).collect()
}

/// Runs every part's restricted replay where it lives: `alpha · T(source)`
/// into a fresh part (`beta = None`), or `alpha · T(source) + beta ·
/// destination` into the destination's part.
pub(super) fn replay_parts<D, C>(
    engines: &mut Engines<'_>,
    host: HostReplay<'_, D, C>,
    residency: &Residency,
    parts: Vec<(Device, TransformPart<'_, D, C>)>,
    alpha: D,
    beta: Option<D>,
) -> Result<Vec<(Device, PartOut<D>)>, Error>
where
    D: CudaPayload + RecouplingCoefficientAction<C>,
    C: Copy + Send + Sync + 'static,
{
    let HostReplay { lease, owned, into } = host;
    // The Host part alone takes the staging's context; it runs on the
    // calling thread, the device parts on their engines' threads.
    let lease = std::sync::Mutex::new(lease);
    let nout = residency.nout;
    let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
        let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
        let TransformPart {
            subset,
            source,
            output,
        } = part;
        let transform = subset.transform();
        let (dst, src) = (transform.dst_structure(), transform.src_structure());
        match output {
            Output::HostOwned | Output::Host(_) => {
                let mut lease = lease
                    .lock()
                    .map_err(|_| fault(Error::Internal("the Host replay context is poisoned")))?;
                let context = lease.context();
                let source = source.host().map_err(fault)?;
                match output {
                    Output::Host(destination) => {
                        into(
                            engine,
                            context,
                            transform,
                            dst,
                            src,
                            destination,
                            source,
                            alpha,
                            beta.unwrap_or_else(D::zero),
                        )
                        .map_err(|error| fault(error.into()))?;
                        Ok(None)
                    }
                    _ => owned(engine, context, transform, dst, src, nout, source, alpha)
                        .map(|data| Some(PartOut::Host(data)))
                        .map_err(|error| fault(error.into())),
                }
            }
            Output::CudaOwned(mut destination) => {
                let mut call = crate::runtime::cuda_call(engine).map_err(fault)?;
                let (cuda, executor) = call.split();
                executor
                    .replay(
                        cuda,
                        transform,
                        dst,
                        src,
                        &mut destination,
                        source.cuda().map_err(fault)?,
                        alpha,
                        CudaTreeTransformDestination::Overwrite,
                    )
                    .map_err(|error| fault(error.into()))?;
                Ok(Some(PartOut::Cuda(destination)))
            }
            Output::Cuda(destination) => {
                let mut call = crate::runtime::cuda_call(engine).map_err(fault)?;
                let (cuda, executor) = call.split();
                executor
                    .replay(
                        cuda,
                        transform,
                        dst,
                        src,
                        destination,
                        source.cuda().map_err(fault)?,
                        alpha,
                        CudaTreeTransformDestination::Axpby(beta.unwrap_or_else(D::zero)),
                    )
                    .map_err(|error| fault(error.into()))?;
                Ok(None)
            }
        }
    })?;
    Ok(outputs
        .into_iter()
        .filter_map(|(label, output)| output.map(|output| (label, output)))
        .collect())
}

impl<D: CudaPayload> Mixed<D> {
    /// Every part of [`Residency::parts`] as a write target, in its order.
    /// The caller checked that this payload alone holds every part.
    pub(super) fn parts_mut(&mut self) -> Result<Vec<(Device, DestinationPart<'_, D>)>, Error> {
        let Self {
            host,
            devices,
            residency,
        } = self;
        let mut host = Some(host);
        let mut cuda = devices.iter_mut();
        residency
            .parts()
            .map(|(device, _)| {
                let unique = || internal_layout_error("unique parts checked above");
                let part = match device {
                    Device::Host => DestinationPart::Host(
                        host.take().and_then(Arc::get_mut).ok_or_else(unique)?,
                    ),
                    Device::Cuda(ordinal) => {
                        let part = cuda.next().and_then(Arc::get_mut).ok_or_else(unique)?;
                        debug_assert_eq!(part.0.device(), ordinal);
                        DestinationPart::Cuda(part)
                    }
                };
                Ok((device, part))
            })
            .collect()
    }
}

/// One part of an existing destination.
pub(super) enum DestinationPart<'a, D: CudaPayload> {
    Host(&'a mut Vec<D>),
    Cuda(&'a mut CudaStorage<D>),
}

/// A device output for each device of `targets`, allocated on the calling
/// thread before any staging, device first.
pub(super) fn allocate_parts<D: CudaPayload>(
    engines: &mut Engines<'_>,
    residency: &Residency,
    targets: &[Device],
) -> Result<Vec<Option<CudaStorage<D>>>, Error> {
    targets
        .iter()
        .map(|&device| match device {
            Device::Host => Ok(None),
            Device::Cuda(ordinal) => {
                let mut cuda = crate::runtime::cuda_context(engines.cuda(Some(ordinal)))?;
                // ponytail: zero-fills the whole output part, which the
                // replay then overwrites: one device fill of the output bytes
                // per owned op (likewise the element-wise outputs, staging
                // downloads, gathers and CUDA placement). Upgrade when the
                // dense backend offers uninitialized device allocation.
                Ok(Some(CudaStorage::zeros(
                    &mut cuda,
                    residency.part_len(device),
                )?))
            }
        })
        .collect()
}

impl<R, D> TransformExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn replay_owned<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: TreeReplay<'_, D, C>,
        t: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let source = owned(t, "transform")?;
        admit_operands(engines, "transform", &[source])?;
        let TreeReplay {
            lease,
            owned: owned_replay,
            into,
            structure,
            destination,
            nout,
            ..
        } = replay;
        let dst_regions = sector_regions(destination, nout)?;
        let table = tree_transform_contributions(structure, nout, source.residency.nout)
            .map_err(Error::from)?;
        let devices = follow_data(
            dst_regions.len(),
            source.residency.device_list(),
            table.iter(),
        );
        let residency = Arc::new(Residency::new(
            Arc::clone(destination),
            nout,
            &dst_regions,
            &devices,
        ));
        let targets = part_devices(&residency);
        let outputs = allocate_parts::<D>(engines, &residency, &targets)?;
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = inputs
            .into_iter()
            .zip(outputs)
            .map(|((device, subset, source), output)| {
                let output = match output {
                    Some(storage) => Output::CudaOwned(storage),
                    None => Output::HostOwned,
                };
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
            owned: owned_replay,
            into,
        };
        let outputs = replay_parts(engines, host, &residency, parts, alpha, None)?;
        Ok(collect(&residency, outputs))
    }

    fn replay_into<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: TreeReplay<'_, D, C>,
        source: TransformIntoSource<'_, D, Self, C>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let TransformIntoSource::Stored(source) = source else {
            return Err(internal_layout_error("Mixed tensors hold no compact data").into());
        };
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !destination.parts_unique() {
            return Err(Error::DestinationShared.into());
        }
        admit_operands(engines, "transform_into", &[source, destination])?;
        let TreeReplay {
            lease,
            owned: owned_replay,
            into,
            structure,
            ..
        } = replay;
        let residency = Arc::clone(&destination.residency);
        let targets = part_devices(&residency);
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = inputs
            .into_iter()
            .zip(destination.parts_mut()?)
            .map(|((device, subset, source), (part_device, part))| {
                debug_assert_eq!(device, part_device);
                let output = match part {
                    DestinationPart::Host(data) => Output::Host(data),
                    DestinationPart::Cuda(storage) => Output::Cuda(storage),
                };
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
            owned: owned_replay,
            into,
        };
        replay_parts(engines, host, &residency, parts, alpha, Some(beta))?;
        Ok(())
    }
}
