//! Tree transforms and `trace_pairs` on Host + CUDA payloads: each
//! destination block is computed on the device that holds it; only the
//! source blocks a device reads from elsewhere move, and a warm call moves
//! nothing else (each device's prepared replay is cached on its engine).
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_transform_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::sector::U1FusionRule;
use symtn::typed::{BlockShape, CpuEngine, Dest, GradedSpace, Runtime, TensorMap};

use crate::fixtures::{alternating, assert_tensors_close, block_bytes, hetero, moved, G, H};
use crate::legs::u1_leg;

fn leg() -> GradedSpace<U1FusionRule> {
    u1_leg(&[(-1, 2), (0, 3), (1, 2)])
}

/// U(1) `V ← V`. Blocks run in sector-id order, which is zigzag (0, -1,
/// 1): sectors 0, -1 and 1, of 9, 4 and 4 elements; [`alternating`] puts
/// them on `[H, G, H]`.
fn matrix(cpu: &mut CpuEngine) -> TensorMap<U1FusionRule, f64> {
    TensorMap::rand_with_seed(cpu, &Runtime::new(), [&leg()], [&leg()], 5).unwrap()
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
    let mut hx = hetero();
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
    assert_tensors_close!(cpu, result.place(cpu).unwrap(), &expected);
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
fn permute_into_keeps_residency() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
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
    let bytes = block_bytes(&tensor);
    assert_eq!(warm, (bytes[0], bytes[1]));
    assert_eq!(
        destination.residency().devices().collect::<Vec<_>>(),
        [G, H, H]
    );
    assert_tensors_close!(cpu, destination.place(cpu).unwrap(), &expected);
}

/// A transform with recoupling (a rank-(2, 2) repartition and a braid), a
/// lazy-adjoint source, on split payloads: the values equal the Host's.
#[test]
#[ignore = "needs CUDA"]
fn split_transforms() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let v = leg();
    let tensor: TensorMap<U1FusionRule, f64> =
        TensorMap::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v, &v], 7).unwrap();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    assert_tensors_close!(
        cpu,
        mixed.repartition(&mut hx, 1).unwrap().place(cpu).unwrap(),
        &tensor.repartition(cpu, 1).unwrap(),
    );
    assert_tensors_close!(
        cpu,
        mixed
            .braid(&mut hx, &[1, 0], &[3, 2], &[0, 1, 2, 3])
            .unwrap()
            .place(cpu)
            .unwrap(),
        &tensor.braid(cpu, &[1, 0], &[3, 2], &[0, 1, 2, 3]).unwrap(),
    );
    assert_tensors_close!(
        cpu,
        mixed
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
    assert_tensors_close!(
        cpu,
        mixed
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
fn trace_into_device() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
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
    let source_bytes = block_bytes(&tensor).iter().sum::<u64>();
    let warm = moved(|| {
        mixed
            .trace_pairs_into(&mut hx, &[(0, 2)], Dest::scaled(&mut destination, 2.0, 0.5))
            .unwrap();
    });
    assert_eq!(warm, (source_bytes, 0));
    assert!(destination.residency().devices().all(|d| d == G));
    assert_tensors_close!(cpu, destination.place(cpu).unwrap(), &expected);
}

/// A Mixed transform between warm all-device transforms evicts nothing:
/// the all-device call after it still uploads nothing.
#[test]
#[ignore = "needs CUDA"]
fn device_entry_survives_mixed_call() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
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
fn foreign_part_refused() {
    let cpu = &mut CpuEngine::serial();
    let mut owner = hetero();
    let mut other = hetero();
    let mixed = matrix(cpu).place(&mut owner.by(alternating)).unwrap();
    let mut result = None;
    let moved = moved(|| result = Some(mixed.permute(&mut other, &[1], &[0])));
    assert!(matches!(
        result.unwrap(),
        Err(symtn::typed::Error::PlacementMismatch)
    ));
    assert_eq!(moved, (0, 0));
}
