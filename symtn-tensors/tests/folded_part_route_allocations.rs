//! A device part of a contraction route with its output stage folded in
//! ([`symtn_tensors::ContractStages::restrict`] given its output subset)
//! replays into a kept destination part without allocating once warm: its
//! core part is the route executor's kept scratch, as on one device: the
//! same CopyC temporary the whole route writes. One thread, a serial CPU
//! engine.

use std::sync::Arc;

use symtn_core::{
    Device, FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg, U1FusionRule, U1Irrep,
};
use symtn_tensors::{
    tree_transform_subset, BoundDynamicFusionMapSpace, ContractDestinationInit, FusionOperand,
    OutputAxisOrder, RegionDevices, RuleIdentity, TensorContractFusionExecutionContext,
};

use crate::counting_alloc;

type Context = TensorContractFusionExecutionContext<f64, RuleIdentity>;

/// U(1) charges `-2..=2`, degeneracy two for charge zero, else one.
fn leg() -> SectorLeg {
    SectorLeg::new(
        (-2..=2).map(|charge| {
            (
                SectorId::from(U1Irrep::new(charge).unwrap()),
                if charge == 0 { 2 } else { 1 },
            )
        }),
        false,
    )
}

fn region_count(space: &BoundDynamicFusionMapSpace<U1FusionRule>) -> usize {
    let space = space.space();
    space
        .structure()
        .coupled_sector_regions(space.nout())
        .unwrap()
        .unwrap()
        .len()
}

/// Regions alternate between the Host and `Cuda(0)`; the label only names
/// a part, every replay runs on the CPU engine.
fn alternate(count: usize) -> Vec<Device> {
    (0..count)
        .map(|region| [Device::Host, Device::Cuda(0)][region % 2])
        .collect()
}

/// TensorKit's `copyC` route `X·X` over `[v, v] ← [v, v]` with a permuted
/// output: each coupled sector stays in place, so every part folds.
#[test]
fn folded_part_warm() {
    let _serial = counting_alloc::serial();
    let engine = &mut symtn_dense::CpuEngine::serial();
    let square = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(U1FusionRule),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg(), leg()]),
            FusionProductSpace::new([leg(), leg()]),
        ),
    )
    .unwrap();
    let (lhs_axes, rhs_axes, output) = ([3, 2], [1, 0], [1, 0, 3, 2]);
    let dst = BoundDynamicFusionMapSpace::contracted_multiplicity_free_ordered(
        &square,
        &square,
        &lhs_axes,
        &rhs_axes,
        OutputAxisOrder::from_axes(&output),
    )
    .unwrap();
    let mut context = Context::default();
    let resolution = context
        .plan_contract::<_>(
            engine,
            &dst,
            FusionOperand::direct(square.space()),
            FusionOperand::direct(square.space()),
            &lhs_axes,
            &rhs_axes,
            &output,
        )
        .unwrap();
    assert!(resolution.copy_c().is_some());
    fn layout(space: &BoundDynamicFusionMapSpace<U1FusionRule>) -> symtn_tensors::Layout<'_> {
        (space.space().structure(), space.space().nout())
    }
    let stages = resolution
        .stages(layout(&dst), layout(&square), layout(&square))
        .unwrap();
    let at = alternate(region_count(&square));
    let sites = stages.core_sites(&at, &at, None).unwrap();
    let (transform, core, _) = stages.output().unwrap();
    let dst_at = alternate(region_count(&dst));
    let operand: Vec<f64> = (0..square.space().required_len().unwrap())
        .map(|index| (index as f64 * 0.37).sin())
        .collect();
    let mut out = vec![0.0; dst.space().required_len().unwrap()];
    // The whole route sizes the CopyC temporary to the full core; each part's
    // core part is a sub-range of it, so a part reusing that temporary
    // retains nothing more.
    context
        .execute_contract_resolution_host(
            engine,
            &resolution,
            (dst.space().structure(), &mut out),
            (square.space().structure(), &operand),
            (square.space().structure(), &operand),
            2.0,
            ContractDestinationInit::Axpby(0.5),
        )
        .unwrap();
    let whole_retained = context.retained_bytes();
    for device in [Device::Host, Device::Cuda(0)] {
        let subset = tree_transform_subset(
            transform,
            RegionDevices {
                nout: dst.space().nout(),
                devices: &dst_at,
            },
            RegionDevices {
                nout: core.1,
                devices: &sites.destination,
            },
            device,
        )
        .unwrap();
        let part = stages
            .restrict(&sites, &at, &at, device, Some(subset))
            .unwrap();
        // Each part reads its local operand part; the values are arbitrary,
        // only the part lengths matter here.
        assert!(matches!(part.lhs, symtn_operations::SubsetSource::Part));
        let len = |devices: &[Device], space: &BoundDynamicFusionMapSpace<U1FusionRule>| {
            let regions = space
                .space()
                .structure()
                .coupled_sector_regions(space.space().nout())
                .unwrap()
                .unwrap();
            regions
                .iter()
                .zip(devices)
                .filter(|&(_, &at)| at == device)
                .map(|(region, _)| region.range().len())
                .sum::<usize>()
        };
        let lhs = &operand[..len(&at, &square)];
        let dst_part = &mut out[..len(&dst_at, &dst)];
        let mut replay = || {
            counting_alloc::measure(|| {
                context
                    .execute_contract_resolution_host(
                        engine,
                        &part.resolution,
                        (dst.space().structure(), &mut *dst_part),
                        (square.space().structure(), lhs),
                        (square.space().structure(), lhs),
                        2.0,
                        ContractDestinationInit::Axpby(0.5),
                    )
                    .unwrap()
            })
            .1
        };
        replay();
        let warm = replay();
        assert_eq!(warm.calls, 0, "{device:?}: {warm:?}");
        assert_eq!(context.retained_bytes(), whole_retained, "{device:?}");
    }
}
