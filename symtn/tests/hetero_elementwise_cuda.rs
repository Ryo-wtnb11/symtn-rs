//! The elementwise family on Host + CUDA payloads.
//!
//! - Each operation equals the Host operation on the gathered values.
//! - An operand on another residency is staged block by block: the transfer
//!   bytes are those of the blocks that change device.
//! - `axpby_into` keeps the destination's residency.
//! - A device part's counters reach the caller's thread from its scoped
//!   thread exactly as they count when it runs on the calling thread.
//! - A foreign part is refused before any transfer or write.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_elementwise_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{
    BlockShape, CpuEngine, Dest, Error, FactorKind, GradedSpace, HeteroEngine, Mixed, Runtime,
    TensorMap, Work,
};

use crate::common::cuda_engine;

type Host = TensorMap<U1FusionRule, f64>;
type Split = TensorMap<U1FusionRule, f64, Mixed<f64>>;

fn hetero() -> HeteroEngine {
    HeteroEngine::new(
        CpuEngine::serial(),
        [cuda_engine()],
        Work::Factor(FactorKind::Svd),
    )
    .unwrap()
}

fn fixture(cpu: &mut CpuEngine, runtime: &Runtime, seed: u64) -> Host {
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 1),
            (U1Irrep::new(2).unwrap(), 4),
        ],
    )
    .unwrap();
    TensorMap::rand_with_seed(cpu, runtime, [&leg], [&leg], seed).unwrap()
}

/// Odd blocks on device 0, even blocks on the Host.
fn odd_on_device(block: BlockShape) -> Device {
    if block.index % 2 == 1 {
        Device::Cuda(0)
    } else {
        Device::Host
    }
}

/// Even blocks on device 0, odd blocks on the Host.
fn even_on_device(block: BlockShape) -> Device {
    if block.index.is_multiple_of(2) {
        Device::Cuda(0)
    } else {
        Device::Host
    }
}

/// Bytes of the even and of the odd blocks, from the block shapes.
fn even_odd_bytes(tensor: &Host) -> (u64, u64) {
    let (mut even, mut odd) = (0, 0);
    for (index, (_, block)) in tensor.blocks().unwrap().enumerate() {
        let bytes = (block.rows() * block.cols() * std::mem::size_of::<f64>()) as u64;
        if index.is_multiple_of(2) {
            even += bytes;
        } else {
            odd += bytes;
        }
    }
    (even, odd)
}

fn gathered(tensor: &Split) -> Host {
    tensor.place(&mut CpuEngine::serial()).unwrap()
}

fn assert_close(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{what}: {g} vs {w}"
        );
    }
}

#[test]
#[ignore = "needs CUDA"]
fn the_elementwise_family_on_a_split_payload_equals_the_host_operation() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let (x, y) = (fixture(cpu, &runtime, 1), fixture(cpu, &runtime, 2));
    let mx = x.place(&mut hx.by(odd_on_device)).unwrap();
    // On the other residency: every binary operation stages it.
    let my = y.place(&mut hx.by(even_on_device)).unwrap();

    let scaled = mx.scale(&mut hx, 3.0).unwrap();
    assert_eq!(scaled.residency(), mx.residency());
    assert_close(
        "scale",
        gathered(&scaled).dense_data().unwrap(),
        x.scale(cpu, 3.0).unwrap().dense_data().unwrap(),
    );
    let sum = mx.axpby(&mut hx, 2.0, &my, -1.5).unwrap();
    assert_eq!(sum.residency(), mx.residency());
    assert_close(
        "axpby",
        gathered(&sum).dense_data().unwrap(),
        x.axpby(cpu, 2.0, &y, -1.5).unwrap().dense_data().unwrap(),
    );
    let zeros = mx.zeros_like(&mut hx).unwrap();
    assert_eq!(zeros.residency(), mx.residency());
    assert!(gathered(&zeros)
        .dense_data()
        .unwrap()
        .iter()
        .all(|&v| v == 0.0));
    let inner = mx.inner(&mut hx, &my).unwrap();
    let want = x.inner(cpu, &y).unwrap();
    assert!((inner - want).abs() <= 1e-12 * want.abs().max(1.0));
    let norm = mx.norm(&mut hx, 2.0).unwrap();
    let want = x.norm(cpu, 2.0).unwrap();
    assert!((norm - want).abs() <= 1e-12 * want);
}

#[test]
#[ignore = "needs CUDA"]
fn axpby_into_keeps_the_destination_residency_and_stages_only_remote_blocks() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let (x, y) = (fixture(cpu, &runtime, 3), fixture(cpu, &runtime, 4));
    let (even_bytes, odd_bytes) = even_odd_bytes(&x);
    let source = x.place(&mut hx.by(odd_on_device)).unwrap();
    let mut destination = y.place(&mut hx.by(even_on_device)).unwrap();

    reset_cuda_transfer_stats();
    source
        .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let first = cuda_transfer_stats();
    reset_cuda_transfer_stats();
    source
        .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let warm = cuda_transfer_stats();
    // Even blocks move Host -> device, odd blocks device -> Host, on every
    // call. The first call on a fresh engine also uploads the one-element
    // `1` its region moves read, which the engine keeps.
    let one = std::mem::size_of::<f64>() as u64;
    assert_eq!((first.h2d_calls, first.h2d_bytes), (2, even_bytes + one));
    assert_eq!((warm.h2d_calls, warm.h2d_bytes), (1, even_bytes));
    for stats in [first, warm] {
        assert_eq!((stats.d2h_calls, stats.d2h_bytes), (1, odd_bytes));
    }
    assert_eq!(
        destination.residency().devices().collect::<Vec<_>>(),
        [Device::Cuda(0), Device::Host, Device::Cuda(0), Device::Host]
    );
    let mut expected = y.scale(cpu, 1.0).unwrap();
    for _ in 0..2 {
        x.axpby_into(cpu, Dest::scaled(&mut expected, 2.0, 0.5))
            .unwrap();
    }
    assert_close(
        "axpby_into",
        gathered(&destination).dense_data().unwrap(),
        expected.dense_data().unwrap(),
    );
}

#[test]
#[ignore = "needs CUDA"]
fn a_spawned_device_part_counts_on_the_caller_as_on_the_calling_thread() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let x = fixture(cpu, &runtime, 5);
    // With a Host part, the device part runs on a scoped thread; alone, it
    // runs on the calling thread. `scale` counts the same calls on one
    // device part whatever its length: one zeroed output and one move.
    let split = x.place(&mut hx.by(odd_on_device)).unwrap();
    let all_device = x.place(&mut hx.by(|_| Device::Cuda(0))).unwrap();
    // Warm both paths: the engine uploads its scalar templates once.
    split.scale(&mut hx, 2.0).unwrap();
    all_device.scale(&mut hx, 2.0).unwrap();

    reset_cuda_transfer_stats();
    all_device.scale(&mut hx, 2.0).unwrap();
    let calling_thread = cuda_transfer_stats();
    reset_cuda_transfer_stats();
    split.scale(&mut hx, 2.0).unwrap();
    let spawned = cuda_transfer_stats();
    assert_ne!(calling_thread, Default::default());
    assert_eq!(spawned, calling_thread);
}

#[test]
#[ignore = "needs CUDA"]
fn a_foreign_destination_part_is_refused_before_any_transfer_or_write() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let mut other = hetero();
    let (x, y) = (fixture(cpu, &runtime, 6), fixture(cpu, &runtime, 7));
    let source = x.place(&mut hx.by(odd_on_device)).unwrap();
    let mut destination = y.place(&mut other.by(even_on_device)).unwrap();
    let before = gathered(&destination).dense_data().unwrap().to_vec();

    reset_cuda_transfer_stats();
    assert_eq!(
        source
            .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
            .unwrap_err(),
        Error::PlacementMismatch
    );
    let stats = cuda_transfer_stats();
    assert_eq!(
        (stats.h2d_bytes, stats.d2h_bytes, stats.copy_calls),
        (0, 0, 0)
    );
    assert_eq!(gathered(&destination).dense_data().unwrap(), before);
}
