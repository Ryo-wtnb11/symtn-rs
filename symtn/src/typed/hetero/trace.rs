//! `trace_pairs` and `trace_pairs_into` on [`Mixed`] payloads: each
//! destination block is traced on the device that holds it, by that
//! device's restriction of the compiled terms ([`trace_subset`]), reading
//! one source buffer there, as the transforms do ([`super::transform`]).
//!
//! An owned result follows its data; an `_into` destination keeps its
//! residency and receives its `beta` pass part by part.

use symtn_tensors::{trace_subset, RegionDevices, TensorTraceFusionStructure, TraceSubset};

use super::super::cuda_storage::CudaAdmission;
use super::elementwise::{admit_operands, collect, first_block, PartOut, COMPUTE};
use super::transform::{
    allocate_parts, destination_parts, part_devices, source_buffer, DestinationPart, SourceBuffer,
};
use super::*;

/// One part of a trace: its restriction, its source buffer, and where it
/// writes.
struct TracePart<'a, D: CudaPayload> {
    subset: Arc<TraceSubset<f64>>,
    source: SourceBuffer<'a, D>,
    output: TraceOutput<'a, D>,
}

/// Where a trace part writes.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
enum TraceOutput<'a, D: CudaPayload> {
    /// A fresh Host part, returned.
    HostOwned,
    /// A fresh zeroed device part, allocated at admission.
    CudaOwned(CudaStorage<D>),
    /// An existing destination part.
    Into(DestinationPart<'a, D>),
}

/// The stored payload a trace reads: its own, or a lazy adjoint's parent's.
fn stored<R, D: CudaPayload>(source: &TensorMap<R, D, Mixed<D>>) -> Result<&Mixed<D>, Error> {
    match source.storage_body().data.as_ref() {
        TypedData::Dense(mixed) => Ok(mixed),
        TypedData::Diagonal(_) => Err(internal_layout_error("Mixed storage is dense only")),
    }
}

/// A restriction and its source buffer.
type Restricted<'a, D> = (Arc<TraceSubset<f64>>, SourceBuffer<'a, D>);

/// The restriction of `structure` to every device in `targets`, and each
/// one's source buffer; every restriction is built before any staging.
fn subsets<'a, D: CudaPayload>(
    engines: &mut Engines<'_>,
    structure: &TensorTraceFusionStructure<f64>,
    destination: &Residency,
    source: &'a Mixed<D>,
    targets: &[Device],
) -> Result<Vec<Restricted<'a, D>>, Error> {
    let src_regions = sector_regions(structure.src_structure(), source.residency.nout)?;
    let dst = RegionDevices {
        nout: destination.nout,
        devices: destination.device_list(),
    };
    let src = RegionDevices {
        nout: source.residency.nout,
        devices: source.residency.device_list(),
    };
    let restricted = targets
        .iter()
        .map(|&device| Ok((device, trace_subset(structure, dst, src, device)?)))
        .collect::<Result<Vec<_>, Error>>()?;
    restricted
        .into_iter()
        .map(|(device, subset)| {
            let buffer = source_buffer(engines, source, &src_regions, device, subset.source())?;
            Ok((subset, buffer))
        })
        .collect()
}

/// Runs every part's restricted trace where it lives: `alpha · trace` into
/// a fresh part, or `alpha · trace + beta · destination` into the
/// destination's part.
fn trace_parts<D: CudaPayload>(
    engines: &mut Engines<'_>,
    residency: &Residency,
    parts: Vec<(Device, TracePart<'_, D>)>,
    alpha: D,
    beta: D,
) -> Result<Vec<(Device, PartOut<D>)>, Error> {
    let nout = residency.nout;
    let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
        let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
        let TracePart {
            subset,
            source,
            output,
        } = part;
        let trace = subset.trace();
        let (dst, src) = (trace.dst_structure(), trace.src_structure());
        match output {
            TraceOutput::HostOwned => {
                let source = source.host().map_err(fault)?;
                symtn_operations::host_pool::region(
                    engine,
                    symtn_operations::host_pool::HostPoolSite::Strided,
                    |exec| {
                        symtn_tensors::tensortrace_fusion_structure_owned_host(
                            exec, trace, nout, src, source, alpha,
                        )
                    },
                )
                .and_then(|result| result)
                .map(|data| Some(PartOut::Host(data)))
                .map_err(|error| fault(error.into()))
            }
            TraceOutput::Into(DestinationPart::Host(destination)) => {
                let source = source.host().map_err(fault)?;
                symtn_operations::host_pool::region(
                    engine,
                    symtn_operations::host_pool::HostPoolSite::Strided,
                    |exec| {
                        symtn_tensors::tensortrace_fusion_structure_into_host(
                            exec,
                            trace,
                            destination,
                            src,
                            source,
                            alpha,
                            beta,
                        )
                    },
                )
                .and_then(|result| result)
                .map(|()| None)
                .map_err(|error| fault(error.into()))
            }
            TraceOutput::CudaOwned(mut destination) => {
                let mut call = crate::runtime::cuda_call(engine).map_err(fault)?;
                // The accumulating replay starts from the admitted zeros.
                symtn_tensors::tensortrace_fusion_structure_into_on_cuda(
                    &mut call,
                    trace,
                    dst,
                    &mut destination,
                    src,
                    source.cuda().map_err(fault)?,
                    alpha,
                    D::from_real(1.0),
                )
                .map_err(|error| fault(error.into()))?;
                Ok(Some(PartOut::Cuda(destination)))
            }
            TraceOutput::Into(DestinationPart::Cuda(destination)) => {
                let mut call = crate::runtime::cuda_call(engine).map_err(fault)?;
                symtn_tensors::tensortrace_fusion_structure_into_on_cuda(
                    &mut call,
                    trace,
                    dst,
                    destination,
                    src,
                    source.cuda().map_err(fault)?,
                    alpha,
                    beta,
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

/// As on CUDA, the trace exists for the admission modes with device
/// kernels; a lazy adjoint is read through its parent, which keeps its
/// residency.
impl<R, D> TraceExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn trace_owned(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &TensorTraceFusionStructure<f64>,
        dst_nout: usize,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError> {
        if compact.is_some() {
            return Err(internal_layout_error("Mixed tensors hold no compact data").into());
        }
        let source = stored(source)?;
        admit_operands(engines, "trace", &[source])?;
        let src_regions = sector_regions(structure.src_structure(), source.residency.nout)?;
        let dst_regions = sector_regions(structure.dst_structure(), dst_nout)?;
        // ponytail: walks every trace term per call, O(terms log terms).
        // Upgrade if a small trace shows it: cache the trace's contribution
        // table, as the tree transforms do, and run `follow_data` over it.
        let devices = structure
            .destination_devices(&dst_regions, &src_regions, source.residency.device_list())
            .map_err(Error::from)?;
        let residency = Arc::new(Residency::new(
            Arc::clone(structure.dst_structure()),
            dst_nout,
            &dst_regions,
            &devices,
        ));
        let targets = part_devices(&residency);
        let outputs = allocate_parts::<D>(engines, &residency, &targets)?;
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = targets
            .into_iter()
            .zip(inputs.into_iter().zip(outputs))
            .map(|(device, ((subset, source), output))| {
                let output = match output {
                    Some(storage) => TraceOutput::CudaOwned(storage),
                    None => TraceOutput::HostOwned,
                };
                (
                    device,
                    TracePart {
                        subset,
                        source,
                        output,
                    },
                )
            })
            .collect();
        let outputs = trace_parts(engines, &residency, parts, alpha, D::zero())?;
        Ok(collect(&residency, outputs))
    }

    fn trace_into(
        engines: &mut Engines<'_>,
        _: ExecToken,
        structure: &TensorTraceFusionStructure<f64>,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError> {
        if compact.is_some() {
            return Err(internal_layout_error("Mixed tensors hold no compact data").into());
        }
        let source = stored(source)?;
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !destination.parts_unique() {
            return Err(Error::DestinationShared.into());
        }
        admit_operands(engines, "trace_into", &[source, destination])?;
        let residency = Arc::clone(&destination.residency);
        let targets = part_devices(&residency);
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = destination_parts(destination)?
            .into_iter()
            .zip(inputs)
            .map(|((device, part), (subset, source))| {
                (
                    device,
                    TracePart {
                        subset,
                        source,
                        output: TraceOutput::Into(part),
                    },
                )
            })
            .collect();
        trace_parts(engines, &residency, parts, alpha, beta)?;
        Ok(())
    }
}
