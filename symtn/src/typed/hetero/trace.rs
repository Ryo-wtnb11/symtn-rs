//! `trace_pairs` and `trace_pairs_into` on [`Mixed`] payloads: each
//! destination block is traced on the device that holds it, by that
//! device's restriction of the compiled terms ([`trace_subset`]), reading
//! one source buffer there, as the transforms do ([`super::transform`]).
//!
//! An owned result follows its data; an `_into` destination keeps its
//! residency and receives its `beta` pass part by part.

use symtn_operations::follow_data;
use symtn_tensors::{trace_contributions, trace_subset, TensorTraceFusionStructure, TraceSubset};

use super::super::cuda_storage::CudaAdmission;
use super::elementwise::{admit_operands, collect, part_fault, written, PartOut};
use super::transform::{
    allocate_parts, buffers, part_devices, region_devices, restricted_parts, DestinationPart,
    PartOutput, Restricted, RestrictedPart,
};
use super::*;

/// The restriction of `structure` to every device in `targets`, and each
/// one's source buffer; every restriction is built before any staging.
fn subsets<'a, D: CudaPayload, C: Copy + Send + Sync + 'static>(
    engines: &mut Engines<'_>,
    structure: &TensorTraceFusionStructure<C>,
    destination: &Residency,
    source: &'a Mixed<D>,
    targets: &[Device],
) -> Result<Vec<Restricted<'a, D, TraceSubset<C>>>, Error> {
    let src_regions = sector_regions(structure.src_structure(), source.residency.nout)?;
    let (dst, src) = (
        region_devices(destination),
        region_devices(&source.residency),
    );
    let restricted = targets
        .iter()
        .map(|&device| Ok((device, trace_subset(structure, dst, src, device)?)))
        .collect::<Result<Vec<_>, Error>>()?;
    buffers(
        engines,
        &src_regions,
        source,
        restricted,
        TraceSubset::source,
    )
}

/// Runs every part's restricted trace where it lives: `alpha · trace` into
/// a fresh part, or `alpha · trace + beta · destination` into the
/// destination's part.
fn trace_parts<D: CudaPayload + RecouplingCoefficientAction<C>, C: Copy + Send + Sync + 'static>(
    engines: &mut Engines<'_>,
    residency: &Residency,
    parts: Vec<(Device, RestrictedPart<'_, D, TraceSubset<C>>)>,
    alpha: D,
    beta: D,
) -> Result<Vec<(Device, PartOut<D>)>, Error> {
    let nout = residency.nout;
    let outputs = run_stage(engines.stage(), parts, |label, part, engine| {
        let fault = part_fault(residency, label);
        let RestrictedPart {
            subset,
            source,
            output,
        } = part;
        let trace = subset.trace();
        let (dst, src) = (trace.dst_structure(), trace.src_structure());
        match output {
            PartOutput::HostOwned => {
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
            PartOutput::Into(DestinationPart::Host(destination)) => {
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
            PartOutput::CudaOwned(mut destination) => {
                let mut call = crate::engine_lease::cuda_call(engine).map_err(fault)?;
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
            PartOutput::Into(DestinationPart::Cuda(destination)) => {
                let mut call = crate::engine_lease::cuda_call(engine).map_err(fault)?;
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
    Ok(written(outputs))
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
    fn trace_owned<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        structure: &TensorTraceFusionStructure<C>,
        dst_nout: usize,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        if compact.is_some() {
            return Err(internal_layout_error("Mixed tensors hold no compact data").into());
        }
        let source = stored(source)?.0;
        admit_operands(engines, "trace", &[source])?;
        let dst_regions = sector_regions(structure.dst_structure(), dst_nout)?;
        let table =
            trace_contributions(structure, dst_nout, source.residency.nout).map_err(Error::from)?;
        let devices = follow_data(dst_regions.len(), source.residency.devices(), table.iter());
        let residency = Arc::new(Residency::new(
            Arc::clone(structure.dst_structure()),
            dst_nout,
            &dst_regions,
            &devices,
        ));
        let targets = part_devices(&residency);
        let outputs = allocate_parts(engines, &residency)?;
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = restricted_parts(inputs, outputs);
        let outputs = trace_parts(engines, &residency, parts, alpha, D::zero())?;
        Ok(collect(&residency, outputs))
    }

    fn trace_into<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        structure: &TensorTraceFusionStructure<C>,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        if compact.is_some() {
            return Err(internal_layout_error("Mixed tensors hold no compact data").into());
        }
        let source = stored(source)?.0;
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !destination.parts_unique() {
            return Err(Error::DestinationShared.into());
        }
        admit_operands(engines, "trace_into", &[source, destination])?;
        let residency = Arc::clone(&destination.residency);
        let targets = part_devices(&residency);
        let inputs = subsets(engines, structure, &residency, source, &targets)?;
        let parts = restricted_parts(inputs, destination.outputs_mut()?);
        trace_parts(engines, &residency, parts, alpha, beta)?;
        Ok(())
    }
}
