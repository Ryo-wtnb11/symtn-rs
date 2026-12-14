//! Tree transforms and `trace_pairs` on Host + CUDA payloads: each
//! destination block is computed on the device that holds it; only the
//! source blocks a device reads from elsewhere move, and a warm call moves
//! nothing else (each device's prepared replay is cached on its engine).
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_transform_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{BlockShape, CpuEngine, Dest, GradedSpace, HeteroEngine, Runtime, TensorMap};

use crate::common::cuda_engine;

const H: Device = Device::Host;
const G: Device = Device::Cuda(0);
const F64: u64 = std::mem::size_of::<f64>() as u64;

fn leg() -> GradedSpace<U1FusionRule> {
    GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap()
}

/// U(1) `V ← V`. Blocks run in sector-id order, which is zigzag (0, -1,
/// 1): sectors 0, -1 and 1, of 9, 4 and 4 elements.
fn matrix(cpu: &mut CpuEngine) -> TensorMap<U1FusionRule, f64> {
    TensorMap::rand_with_seed(cpu, &Runtime::new(), [&leg()], [&leg()], 5).unwrap()
}

/// Blocks on `[H, G, H]`: sector -1 on the device.
fn alternating(block: BlockShape) -> Device {
    if block.index % 2 == 1 {
        G
    } else {
        H
    }
}

/// `(H2D, D2H)` bytes of `run`.
fn moved(run: impl FnOnce()) -> (u64, u64) {
    reset_cuda_transfer_stats();
    run();
    let stats = cuda_transfer_stats();
    (stats.h2d_bytes, stats.d2h_bytes)
}

fn assert_close(actual: &TensorMap<U1FusionRule, f64>, expected: &TensorMap<U1FusionRule, f64>) {
    let cpu = &mut CpuEngine::serial();
    let error = actual
        .axpby(cpu, 1.0, expected, -1.0)
        .unwrap()
        .norm(cpu, 2.0)
        .unwrap();
    assert!(
        error <= 1e-12 * expected.norm(cpu, 2.0).unwrap().max(1.0),
        "{error}"
    );
}

/// The transpose of `V ← V` maps the block of sector `c` to the block of
/// sector `-c`. In block order (0, -1, 1) the result's blocks read the
/// source's sectors 0 (Host), 1 (Host) and -1 (device), so it follows its
/// data to `[H, H, G]` and moves nothing. The first call after a cache clear
/// also uploads the device restriction's prepared replay; the second
/// uploads nothing.
#[test]
#[ignore = "needs CUDA"]
fn owned_permute_follows_its_data() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let tensor = matrix(cpu);
    let expected = tensor.permute(cpu, &[1], &[0]).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    symtn::cache::clear();
    let (cold, _) = moved(|| {
        mixed.permute(&mut hx, &[1], &[0]).unwrap();
    });
    let mut result = None;
    let warm = moved(|| result = Some(mixed.permute(&mut hx, &[1], &[0]).unwrap()));
    assert_eq!(warm, (0, 0));
    assert!(cold > 0);
    let result = result.unwrap();
    assert_eq!(result.residency().devices().collect::<Vec<_>>(), [H, H, G]);
    assert_close(&result.place(cpu).unwrap(), &expected);
}

/// `permute_into` a destination on `[G, H, H]` keeps that residency.
/// Destination sector 0 (device) reads source sector 0, 9 elements on the
/// Host: one upload of 72 bytes, which is the device's whole view.
/// Destination sector 1 (Host) reads source sector -1, 4 elements on the
/// device: one download of 32 bytes, the whole device part. The Host view
/// mixes that download with source sector 1, which is local. A warm call
/// moves exactly those bytes.
#[test]
#[ignore = "needs CUDA"]
fn permute_into_keeps_the_destination_residency() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let tensor = matrix(cpu);
    let start = tensor
        .permute(cpu, &[1], &[0])
        .unwrap()
        .scale(cpu, 3.0)
        .unwrap();
    let mut expected = start.scale(cpu, 1.0).unwrap();
    tensor
        .permute_into(cpu, &[1], &[0], Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    let first = |block: BlockShape| if block.index == 0 { G } else { H };
    let mut destination = start.place(&mut hx.by(first)).unwrap();
    mixed
        .permute_into(
            &mut hx,
            &[1],
            &[0],
            Dest::scaled(&mut destination, 2.0, 0.5),
        )
        .unwrap();
    let mut destination = start.place(&mut hx.by(first)).unwrap();
    let warm = moved(|| {
        mixed
            .permute_into(
                &mut hx,
                &[1],
                &[0],
                Dest::scaled(&mut destination, 2.0, 0.5),
            )
            .unwrap();
    });
    assert_eq!(warm, (9 * F64, 4 * F64));
    assert_eq!(
        destination.residency().devices().collect::<Vec<_>>(),
        [G, H, H]
    );
    assert_close(&destination.place(cpu).unwrap(), &expected);
}

/// A transform with recoupling (a rank-(2, 2) repartition and a braid), a
/// lazy-adjoint source, on split payloads: the values equal the Host's.
#[test]
#[ignore = "needs CUDA"]
fn split_transforms_equal_the_host() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let v = leg();
    let tensor: TensorMap<U1FusionRule, f64> =
        TensorMap::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 7).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    assert_close(
        &mixed.repartition(&mut hx, 1).unwrap().place(cpu).unwrap(),
        &tensor.repartition(cpu, 1).unwrap(),
    );
    assert_close(
        &mixed
            .braid(&mut hx, &[1, 0], &[3, 2], &[0, 1, 2, 3])
            .unwrap()
            .place(cpu)
            .unwrap(),
        &tensor.braid(cpu, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap(),
    );
    assert_close(
        &mixed
            .adjoint(&mut hx)
            .unwrap()
            .permute(&mut hx, &[2, 0], &[1, 3])
            .unwrap()
            .place(cpu)
            .unwrap(),
        &tensor
            .adjoint(cpu)
            .unwrap()
            .permute(cpu, &[2, 0], &[1, 3])
            .unwrap(),
    );
    assert_close(
        &mixed
            .trace_pairs(&mut hx, &[(0, 2)])
            .unwrap()
            .place(cpu)
            .unwrap(),
        &tensor.trace_pairs(cpu, &[(0, 2)]).unwrap(),
    );
}

/// `trace_pairs_into` a destination held whole on the device, from a source
/// held whole on the Host: every source block feeds the trace, so one warm
/// call uploads the whole source (the device's view, as staged) and
/// downloads nothing.
#[test]
#[ignore = "needs CUDA"]
fn trace_into_a_device_destination_stages_the_source() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let v = leg();
    let tensor: TensorMap<U1FusionRule, f64> =
        TensorMap::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 3).unwrap();
    let start = tensor.trace_pairs(cpu, &[(0, 2)]).unwrap();
    let mut expected = start.scale(cpu, 1.0).unwrap();
    tensor
        .trace_pairs_into(cpu, &[(0, 2)], Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    let mixed = tensor.place(&mut hx.by(|_| H)).unwrap();
    let mut destination = start.place(&mut hx.by(|_| G)).unwrap();
    mixed
        .trace_pairs_into(&mut hx, &[(0, 2)], Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let mut destination = start.place(&mut hx.by(|_| G)).unwrap();
    let source_bytes = tensor.dense_data().unwrap().len() as u64 * F64;
    let warm = moved(|| {
        mixed
            .trace_pairs_into(&mut hx, &[(0, 2)], Dest::scaled(&mut destination, 2.0, 0.5))
            .unwrap();
    });
    assert_eq!(warm, (source_bytes, 0));
    assert!(destination.residency().devices().all(|d| d == G));
    assert_close(&destination.place(cpu).unwrap(), &expected);
}

/// A Mixed transform between warm all-device transforms evicts nothing:
/// the all-device call after it still uploads nothing.
#[test]
#[ignore = "needs CUDA"]
fn an_interleaved_mixed_call_keeps_the_device_entry() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let v = leg();
    let tensor: TensorMap<U1FusionRule, f64> =
        TensorMap::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 11).unwrap();
    let device = tensor.place(hx.cuda_mut(0).unwrap()).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    for _ in 0..2 {
        device.repartition(hx.cuda_mut(0).unwrap(), 1).unwrap();
    }
    mixed.repartition(&mut hx, 1).unwrap();
    let warm = moved(|| {
        device.repartition(hx.cuda_mut(0).unwrap(), 1).unwrap();
    });
    assert_eq!(warm, (0, 0));
}

/// A source part another engine owns is refused before anything moves.
#[test]
#[ignore = "needs CUDA"]
fn a_foreign_part_is_refused_before_any_transfer() {
    let cpu = &mut CpuEngine::serial();
    let mut owner = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let mut other = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let mixed = matrix(cpu).place(&mut owner.by(alternating)).unwrap();
    let mut result = None;
    let moved = moved(|| result = Some(mixed.permute(&mut other, &[1], &[0])));
    assert!(matches!(
        result.unwrap(),
        Err(symtn::typed::Error::PlacementMismatch)
    ));
    assert_eq!(moved, (0, 0));
}
