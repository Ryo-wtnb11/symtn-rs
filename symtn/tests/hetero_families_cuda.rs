//! The on-site families on Host + CUDA payloads: each part works on its own
//! device, on its own blocks, and the result keeps the input's residency.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_families_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, ProductSector, U1FusionRule, U1Irrep,
};
use symtn::typed::{
    BlockShape, CpuEngine, Direction, FactorKind, GradedSpace, HeteroEngine, Runtime, TensorMap,
    Work,
};

use crate::common::cuda_engine;

type Rule = symtn::sector::ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

fn fermionic(cpu: &mut CpuEngine) -> TensorMap<Rule, f64> {
    let rule = Arc::new(Rule::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
    let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
    let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
    let v =
        GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)]).unwrap();
    let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
    TensorMap::rand_with_seed(cpu, &Runtime::new(), [&v, &w], [&v], 9).unwrap()
}

fn alternating(block: BlockShape) -> Device {
    if block.index % 2 == 1 {
        Device::Cuda(0)
    } else {
        Device::Host
    }
}

#[test]
#[ignore = "needs CUDA"]
fn the_twist_of_a_split_payload_equals_the_host_twist_and_moves_nothing() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(
        CpuEngine::serial(),
        [cuda_engine()],
        Work::Factor(FactorKind::Svd),
    )
    .unwrap();
    let tensor = fermionic(cpu);
    let expected = tensor.twist(cpu, &[0, 1], Direction::Forward).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    // The engine uploads the one-element `1` its region moves read on its
    // first one, and keeps it; that is not data movement.
    mixed.twist(&mut hx, &[0, 1], Direction::Forward).unwrap();
    reset_cuda_transfer_stats();
    let twisted = mixed.twist(&mut hx, &[0, 1], Direction::Forward).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!((stats.h2d_bytes, stats.d2h_bytes), (0, 0));
    assert_eq!(twisted.residency(), mixed.residency());
    let back = twisted.place(cpu).unwrap();
    // A twist is a ±1 scaling per block: exact on both devices.
    assert_eq!(back.dense_data().unwrap(), expected.dense_data().unwrap());
}

/// Materializing a split lazy adjoint transposes each part on its own
/// device: the values equal the Host materialize, block `c` stays with the
/// parent's block `c`, and the only upload is the 8-byte index of the one
/// device part's payload-sized gather (a real payload); nothing downloads.
#[test]
#[ignore = "needs CUDA"]
fn materializing_a_split_adjoint_equals_the_host_materialize_on_site() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(
        CpuEngine::serial(),
        [cuda_engine()],
        Work::Factor(FactorKind::Svd),
    )
    .unwrap();
    let tensor = fermionic(cpu);
    let expected = tensor.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    let adjoint = mixed.adjoint(&mut hx).unwrap();
    // The engine uploads the one-element `1` its region moves read on its
    // first one, and keeps it; that is not data movement.
    adjoint.materialize(&mut hx).unwrap();
    reset_cuda_transfer_stats();
    let materialized = adjoint.materialize(&mut hx).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!((stats.h2d_bytes, stats.d2h_bytes), (8, 0));
    assert_eq!(
        materialized.residency().devices().collect::<Vec<_>>(),
        mixed.residency().devices().collect::<Vec<_>>()
    );
    let back = materialized.place(cpu).unwrap();
    // A real transpose: exact on both devices.
    assert_eq!(back.dense_data().unwrap(), expected.dense_data().unwrap());
}
