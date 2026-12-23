//! The twist on a [`Mixed`] payload: each part scales its own blocks on its
//! own device, through the one twist body of each storage on the part's
//! [`PartRegions`]. The output keeps the input's residency; nothing moves.

use symtn_core::PartRegions;

use super::super::block_layout::{non_identity, scale_blocks_impl};
use super::super::cuda_storage::CudaAdmission;
use super::super::cuda_transform::{cuda_scale_regions_into, cuda_twist_regions};
use super::super::twist_flip::TwistExec;
use super::elementwise::{admit_operands, collect, owned, part_fault, PartOut};
use super::transform::{allocate_parts, PartOutput};
use super::*;

/// One part of a twist: its source, and on a device its lowered blocks and
/// its zeroed output.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
enum TwistPart<'a, D: CudaPayload> {
    Host(&'a [D]),
    Cuda(
        &'a CudaStorage<D>,
        Vec<(symtn_dense::CudaRegion, D)>,
        CudaStorage<D>,
    ),
}

/// As on CUDA, the twist exists for the admission modes with device
/// kernels: a family exists on Mixed only where it exists on both storages.
impl<R, D> TwistExec<R, D> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn scale_blocks<C: TwistCoefficient<D>>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        factor_of: &dyn Fn(&BlockKey) -> C,
        operation: &'static str,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let x = owned(t, operation)?;
        admit_operands(engines, operation, &[x])?;
        let space = t.logical_space().space();
        let residency = &x.residency;
        let regions = sector_regions(space.structure(), space.nout())?;
        // Each coefficient is evaluated once, here on the calling thread: the
        // factor function is not shared with the parts' threads, which get
        // plain values.
        let structure = space.structure();
        let factors = (0..structure.block_count())
            .map(|index| Ok(factor_of(structure.block(index)?.key())))
            .collect::<Result<Vec<C>, Error>>()?;
        let outputs = allocate_parts(engines, residency)?;
        let mut inputs = Vec::with_capacity(x.devices.len() + 1);
        let mut host_factors = Vec::new();
        for ((device, part), (_, output)) in x.parts().zip(outputs) {
            let part = match part {
                Part::Host(data) => {
                    host_factors = factors.iter().map(|&factor| non_identity(factor)).collect();
                    TwistPart::Host(data)
                }
                Part::Cuda(source) => {
                    let part = PartRegions::new(&regions, residency.starts(device), source.len())?;
                    let blocks = cuda_twist_regions::<D, C, _>(
                        space,
                        part,
                        &|index, _| factors[index],
                        operation,
                    )?;
                    let PartOutput::CudaOwned(output) = output else {
                        return Err(Error::Internal("one output per device part"));
                    };
                    TwistPart::Cuda(source, blocks, output)
                }
            };
            inputs.push((device, part));
        }
        let host_starts = residency.starts(Device::Host);
        let outputs = run_stage(engines.stage(), inputs, |label, part, engine| {
            let fault = part_fault(residency, label);
            match part {
                TwistPart::Host(source) => {
                    let mut data = source.to_vec();
                    let part = PartRegions::new(&regions, host_starts, data.len())
                        .map_err(|error| fault(error.into()))?;
                    scale_blocks_impl(space, part, &mut data, |index, _| host_factors[index])
                        .map_err(fault)?;
                    Ok(PartOut::Host(data))
                }
                TwistPart::Cuda(source, blocks, mut output) => {
                    let mut lease = crate::engine_lease::cuda_call(engine).map_err(fault)?;
                    cuda_scale_regions_into(&mut lease, source, &blocks, &mut output)
                        .map_err(fault)?;
                    Ok(PartOut::Cuda(output))
                }
            }
        })?;
        Ok(t.with_mixed(collect(residency, outputs)))
    }
}
