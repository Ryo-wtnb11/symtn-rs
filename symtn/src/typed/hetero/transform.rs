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
use super::super::transform_ops::TransformIntoSource;
use super::elementwise::{admit_operands, collect, owned, part_fault, poisoned, written, PartOut};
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
                    let mut cuda = crate::engine_lease::cuda_context(engines.cuda(Some(ordinal)))?;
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

/// One part of a transform or trace: its restriction, its source buffer,
/// and where it writes.
pub(super) struct RestrictedPart<'a, D: CudaPayload, S> {
    pub(super) subset: Arc<S>,
    pub(super) source: SourceBuffer<'a, D>,
    pub(super) output: PartOutput<'a, D>,
}

/// Each restricted part paired with its output, both in [`Residency::parts`]
/// order.
pub(super) fn restricted_parts<'a, D: CudaPayload, S>(
    inputs: Vec<Restricted<'a, D, S>>,
    outputs: Vec<(Device, PartOutput<'a, D>)>,
) -> Vec<(Device, RestrictedPart<'a, D, S>)> {
    inputs
        .into_iter()
        .zip(outputs)
        .map(|((device, subset, source), (part_device, output))| {
            debug_assert_eq!(device, part_device);
            let part = RestrictedPart {
                subset,
                source,
                output,
            };
            (device, part)
        })
        .collect()
}

/// Where a part writes.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
pub(super) enum PartOutput<'a, D: CudaPayload> {
    /// A fresh Host part, returned.
    HostOwned,
    /// A fresh zeroed device part, allocated at admission.
    CudaOwned(CudaStorage<D>),
    /// An existing destination part.
    Into(DestinationPart<'a, D>),
}

/// The Host part's lane replays, run with the staging's context.
pub(super) struct HostReplay<'l, D, C> {
    pub(super) lease: &'l mut crate::engine_lease::ContextLease,
    pub(super) owned: super::super::transform_ops::OwnedReplay<D, C>,
    pub(super) into: super::super::transform_ops::IntoReplay<D, C>,
}

/// A device and its restriction.
pub(super) type Subset<C> = (Device, Arc<TreeTransformSubset<C>>);

/// A device, its restriction and its source buffer.
pub(super) type Restricted<'a, D, S> = (Device, Arc<S>, SourceBuffer<'a, D>);

/// The devices of every block of `residency`, as the restrictions read them.
pub(super) fn region_devices(residency: &Residency) -> RegionDevices<'_> {
    RegionDevices {
        nout: residency.nout,
        devices: residency.devices(),
    }
}

/// The restriction of `structure` to every device in `targets`, from a
/// source on `source` to a destination on `destination`. Nothing moves.
pub(super) fn restrictions<C: Copy + Send + Sync + 'static>(
    structure: &symtn_tensors::TreeTransformStructure<C>,
    destination: &Residency,
    source: &Residency,
    targets: &[Device],
) -> Result<Vec<Subset<C>>, Error> {
    let (dst, src) = (region_devices(destination), region_devices(source));
    targets
        .iter()
        .map(|&device| Ok((device, tree_transform_subset(structure, dst, src, device)?)))
        .collect()
}

/// Each restriction's source buffer read from `source` (laid out as
/// `src_regions`), staged in turn; `view` is a restriction's source view.
pub(super) fn buffers<'a, D: CudaPayload, S>(
    engines: &mut Engines<'_>,
    src_regions: &[CoupledSectorRegion],
    source: &'a Mixed<D>,
    restricted: Vec<(Device, Arc<S>)>,
    view: impl Fn(&S) -> &SubsetSource,
) -> Result<Vec<Restricted<'a, D, S>>, Error> {
    restricted
        .into_iter()
        .map(|(device, subset)| {
            let buffer = source_buffer(engines, source, src_regions, device, view(&subset))?;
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
) -> Result<Vec<Restricted<'a, D, TreeTransformSubset<C>>>, Error> {
    // Every restriction is built before any staging, so a structural error
    // moves nothing.
    let restricted = restrictions(structure, destination, &source.residency, targets)?;
    let src_regions = sector_regions(structure.src_structure(), source.residency.nout)?;
    buffers(
        engines,
        &src_regions,
        source,
        restricted,
        TreeTransformSubset::source,
    )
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
    parts: Vec<(Device, RestrictedPart<'_, D, TreeTransformSubset<C>>)>,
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
        let fault = part_fault(residency, label);
        let RestrictedPart {
            subset,
            source,
            output,
        } = part;
        let transform = subset.transform();
        let (dst, src) = (transform.dst_structure(), transform.src_structure());
        match output {
            PartOutput::HostOwned | PartOutput::Into(DestinationPart::Host(_)) => {
                let mut lease = lease.lock().map_err(|error| fault(poisoned(error)))?;
                let context = lease.context();
                let source = source.host().map_err(fault)?;
                match output {
                    PartOutput::Into(DestinationPart::Host(destination)) => {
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
            PartOutput::CudaOwned(mut destination) => {
                let mut call = crate::engine_lease::cuda_call(engine).map_err(fault)?;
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
            PartOutput::Into(DestinationPart::Cuda(destination)) => {
                let mut call = crate::engine_lease::cuda_call(engine).map_err(fault)?;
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
    Ok(written(outputs))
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

    /// [`Self::parts_mut`] as part outputs.
    pub(super) fn outputs_mut(&mut self) -> Result<Vec<(Device, PartOutput<'_, D>)>, Error> {
        Ok(self
            .parts_mut()?
            .into_iter()
            .map(|(device, part)| (device, PartOutput::Into(part)))
            .collect())
    }
}

/// One part of an existing destination.
pub(super) enum DestinationPart<'a, D: CudaPayload> {
    Host(&'a mut Vec<D>),
    Cuda(&'a mut CudaStorage<D>),
}

/// A fresh output for every part of `residency`, in its order: each device
/// part zeroed on the calling thread before any staging or work, so an
/// exhausted device refuses the call before any part works.
pub(super) fn allocate_parts<'a, D: CudaPayload>(
    engines: &mut Engines<'_>,
    residency: &Residency,
) -> Result<Vec<(Device, PartOutput<'a, D>)>, Error> {
    residency
        .parts()
        .map(|(device, len)| match device {
            Device::Host => Ok((device, PartOutput::HostOwned)),
            Device::Cuda(ordinal) => {
                let mut cuda = crate::engine_lease::cuda_context(engines.cuda(Some(ordinal)))?;
                // ponytail: zero-fills the whole output part, which the
                // replay then overwrites: one device fill of the output bytes
                // per owned op (likewise the element-wise outputs, staging
                // downloads, gathers and CUDA placement). tenferro's
                // `alloc_output_uninit` would skip it, but yields an owned
                // tensor only through `unsafe` `UninitOutput::assume_init`.
                let storage = CudaStorage::zeros(&mut cuda, len)?;
                Ok((device, PartOutput::CudaOwned(storage)))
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
        let devices = follow_data(dst_regions.len(), source.residency.devices(), table.iter());
        let residency = Arc::new(Residency::new(
            Arc::clone(destination),
            nout,
            &dst_regions,
            &devices,
        ));
        let targets = part_devices(&residency);
        let outputs = allocate_parts(engines, &residency)?;
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = restricted_parts(inputs, outputs);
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
        let parts = restricted_parts(inputs, destination.outputs_mut()?);
        let host = HostReplay {
            lease,
            owned: owned_replay,
            into,
        };
        replay_parts(engines, host, &residency, parts, alpha, Some(beta))?;
        Ok(())
    }
}
