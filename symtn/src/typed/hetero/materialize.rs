//! `materialize` on a [`Mixed`] payload: each part writes its own blocks on
//! its own device, through the one materialize body of each storage on the
//! part's [`PartRegions`]. Nothing moves between devices.
//!
//! An owned payload is copied part by part and keeps its residency. A lazy
//! adjoint's block `c` is the adjoint of its parent's block `c`, so the
//! output's block `c` lives where the parent's does: the output residency is
//! the parent's, mapped by coupled sector onto the adjoint layout, and each
//! part transposes its own parent part on its device.
//!
//! Why a device part allocates its output in its kernel, not at admission
//! as the other families do: the device body is the single-device one (a
//! payload-sized gather, or for a complex adjoint an element-table gather
//! and a conjugation), whose primitives allocate their outputs. A
//! preallocated variant would be a second device body. A refusal still
//! returns no output, and materialize has no destination to keep intact.

use symtn_core::PartRegions;

use super::super::cuda_storage::CudaAdmission;
use super::super::cuda_transfer::{cuda_adjoint_lowering, cuda_materialize, CudaAdjointLowering};
use super::elementwise::{admit_operands, collect, first_block, PartOut, COMPUTE};
use super::*;

/// One part of a materialize: its source, and on a device its lowered
/// adjoint (none for a copy).
enum MaterializePart<'a, D: CudaPayload> {
    Host(&'a [D]),
    Cuda(&'a CudaStorage<D>, Option<CudaAdjointLowering>),
}

/// As on CUDA, materialize exists for the admission modes with device
/// kernels: a family exists on Mixed only where it exists on both storages.
impl<R, D> MaterializeExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn materialize(
        engines: &mut Engines<'_>,
        _: ExecToken,
        _t: &TensorMap<R, D, Self>,
        source: &Self,
        map: Option<&symtn_tensors::AdjointBlockMap<'_>>,
    ) -> Result<Self, Error> {
        admit_operands(engines, "materialize", &[source])?;
        let from = &source.residency;
        let mut inputs = Vec::with_capacity(source.devices.len() + 1);
        if from.part_len(Device::Host) > 0 {
            inputs.push((Device::Host, MaterializePart::Host(&source.host)));
        }
        let Some(map) = map else {
            for storage in &source.devices {
                let device = Device::Cuda(storage.0.device());
                inputs.push((device, MaterializePart::Cuda(storage, None)));
            }
            let outputs = run_stage(engines.stage(), inputs, |label, part, engine| {
                let fault = |error: Error| Fault::new(COMPUTE, first_block(from, label), error);
                match part {
                    MaterializePart::Host(data) => Ok(PartOut::Host(data.to_vec())),
                    MaterializePart::Cuda(storage, _) => {
                        let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                        cuda_materialize(&mut lease, storage, storage.len(), None)
                            .map(PartOut::Cuda)
                            .map_err(fault)
                    }
                }
            })?;
            return Ok(collect(from, outputs));
        };

        let parent_space = map.parent_space();
        let adjoint_space = map.adjoint_space();
        let parent_regions = sector_regions(parent_space.structure(), parent_space.nout())?;
        let adjoint_regions = sector_regions(adjoint_space.structure(), adjoint_space.nout())?;
        let devices = adjoint_regions
            .iter()
            .map(|region| {
                let parent = parent_regions
                    .binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled)
                    .map_err(|_| internal_layout_error("an adjoint sector has a parent sector"))?;
                Ok(from.region[parent].0)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let to = Arc::new(Residency::new(
            Arc::clone(adjoint_space.structure()),
            adjoint_space.nout(),
            &adjoint_regions,
            &devices,
        ));
        let parts = |device: Device, len: usize| {
            Ok::<_, Error>((
                PartRegions::new(&parent_regions, from.starts(device), len)?,
                PartRegions::new(&adjoint_regions, to.starts(device), to.part_len(device))?,
            ))
        };
        for storage in &source.devices {
            let device = Device::Cuda(storage.0.device());
            let (parent, adjoint) = parts(device, storage.len())?;
            let lowering = cuda_adjoint_lowering(map, D::IS_COMPLEX, parent, adjoint)?;
            inputs.push((device, MaterializePart::Cuda(storage, Some(lowering))));
        }
        let outputs = run_stage(engines.stage(), inputs, |label, part, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(&to, label), error);
            match part {
                MaterializePart::Host(data) => {
                    let (parent, adjoint) = parts(Device::Host, data.len()).map_err(fault)?;
                    symtn_tensors::materialize_adjoint_data_dyn(
                        parent_space,
                        adjoint_space,
                        data,
                        parent,
                        adjoint,
                    )
                    .map(PartOut::Host)
                    .map_err(|error| fault(error.into()))
                }
                MaterializePart::Cuda(storage, adjoint) => {
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                    cuda_materialize(&mut lease, storage, to.part_len(label), adjoint)
                        .map(PartOut::Cuda)
                        .map_err(fault)
                }
            }
        })?;
        Ok(collect(&to, outputs))
    }
}
