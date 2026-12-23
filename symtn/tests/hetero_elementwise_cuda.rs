//! The elementwise family on Host + CUDA payloads.
//!
//! - Each operation equals the Host operation on the gathered values.
//! - An operand on another residency is staged block by block: the transfer
//!   bytes are those of the blocks that change device, and a block that
//!   stays on its device is read in place, with no copy or allocation.
//! - `axpby_into` keeps the destination's residency.
//! - A lazy-adjoint operand is read through its parent's parts, its parent's
//!   blocks staged by coupled sector.
//! - A device part's counters reach the caller's thread from its scoped
//!   thread exactly as they count when it runs on the calling thread.
//! - A foreign part is refused before any transfer or write.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_elementwise_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::U1FusionRule;
use symtn::typed::{BlockShape, CpuEngine, Dest, Error, GradedSpace, Mixed, Runtime, TensorMap};

use crate::fixtures::{alternating as odd_on_device, block_bytes, device_parts, hetero, G, H};
use crate::legs::u1_leg;
use crate::numerics::assert_slices_close;

type Host = TensorMap<U1FusionRule, f64>;
type Split = TensorMap<U1FusionRule, f64, Mixed<f64>>;

fn fixture(cpu: &mut CpuEngine, runtime: &Runtime, seed: u64) -> Host {
    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 1), (2, 4)]);
    TensorMap::rand_with_seed(cpu, runtime, [&leg], [&leg], seed).unwrap()
}

/// Even blocks on device 0, odd blocks on the Host.
fn even_on_device(block: BlockShape) -> Device {
    if block.index.is_multiple_of(2) {
        G
    } else {
        H
    }
}

/// Blocks 0 and 1 on device 0, blocks 2 and 3 on the Host.
fn low_on_device(block: BlockShape) -> Device {
    if block.index < 2 {
        G
    } else {
        H
    }
}

/// Bytes of the even and of the odd blocks, from the block shapes.
fn even_odd_bytes(tensor: &Host) -> (u64, u64) {
    let (mut even, mut odd) = (0, 0);
    for (index, bytes) in block_bytes(tensor).into_iter().enumerate() {
        if index.is_multiple_of(2) {
            even += bytes;
        } else {
            odd += bytes;
        }
    }
    (even, odd)
}

/// The transfers that stage `source` to `destination`'s residency:
/// `(uploads, downloads, gathers)`. A device part receiving blocks takes
/// one upload; the Host part receiving blocks takes one download; a device
/// part sending blocks gathers them into one buffer first.
fn staging_parts(source: &Split, destination: &Split) -> (u64, u64, u64) {
    let crossing: Vec<(Device, Device)> = source
        .residency()
        .devices()
        .iter()
        .copied()
        .zip(destination.residency().devices().iter().copied())
        .filter(|(from, to)| from != to)
        .collect();
    let uploads = device_parts(crossing.iter().map(|&(_, to)| to));
    let downloads = u64::from(crossing.iter().any(|&(_, to)| to == H));
    let gathers = device_parts(
        crossing
            .iter()
            .filter(|&&(_, to)| to == H)
            .map(|&(from, _)| from),
    );
    (uploads, downloads, gathers)
}

fn gathered(tensor: &Split) -> Host {
    tensor.place(&mut CpuEngine::serial()).unwrap()
}

/// Floating terms reaching one entry of `scale` (one product) and of
/// `axpby`/`axpby_into` (two scaled terms).
const SCALE_TERMS: usize = 1;
const AXPBY_TERMS: usize = 2;

#[test]
#[ignore = "needs CUDA"]
fn split_elementwise() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let (x, y) = (fixture(cpu, &runtime, 1), fixture(cpu, &runtime, 2));
    let mx = x.place(&mut hx.by(odd_on_device)).unwrap();
    // On the other residency: every binary operation stages it.
    let my = y.place(&mut hx.by(even_on_device)).unwrap();

    let scaled = mx.scale(&mut hx, 3.0).unwrap();
    assert_eq!(scaled.residency(), mx.residency());
    assert_slices_close(
        "scale",
        gathered(&scaled).dense_data().unwrap(),
        x.scale(cpu, 3.0).unwrap().dense_data().unwrap(),
        SCALE_TERMS,
    );
    let sum = mx.axpby(&mut hx, 2.0, &my, -1.5).unwrap();
    assert_eq!(sum.residency(), mx.residency());
    assert_slices_close(
        "axpby",
        gathered(&sum).dense_data().unwrap(),
        x.axpby(cpu, 2.0, &y, -1.5).unwrap().dense_data().unwrap(),
        AXPBY_TERMS,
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
    let norm = mx.norm(&mut hx).unwrap();
    let want = x.norm(cpu).unwrap();
    assert!((norm - want).abs() <= 1e-12 * want);
}

/// A Mixed `f32` inner accumulates in `f32` on each part and across them.
/// Spin 0 (`dim` 1) holds `2^24, 1` and spin 1/2 (`dim` 2) holds `-2^23`, so
/// against ones the sum is `2^24 + 1 - 2 * 2^23`: exactly `0` in `f32`, `1` in
/// an `f64` accumulator, whichever part holds each block.
#[test]
#[ignore = "needs CUDA"]
fn split_single_precision_inner() {
    use crate::su2::{su2_irrep, su2_rule};
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let rule = std::sync::Arc::new(su2_rule());
    let leg = |n| GradedSpace::new(rule.clone(), [(su2_irrep(0), n), (su2_irrep(1), 1)]).unwrap();
    let (row, column) = (leg(2), leg(1));
    let mut vector = |value: &dyn Fn(bool, usize) -> f32| -> TensorMap<_, f32> {
        TensorMap::from_subblock_fn(cpu, &runtime, [&row], [&column], |trees, index| {
            value(*trees.coupled() == su2_irrep(0), index[0])
        })
        .unwrap()
    };
    let ones = vector(&|_, _| 1.0);
    let t = vector(&|scalar, row| match (scalar, row) {
        (true, 0) => 16_777_216.0,
        (true, _) => 1.0,
        (false, _) => -8_388_608.0,
    });
    for placement in [even_on_device, odd_on_device] {
        let mut place = |t: &TensorMap<_, f32>| {
            t.place(&mut hx.by(placement as fn(BlockShape) -> Device))
                .unwrap()
        };
        let (ones, t) = (place(&ones), place(&t));
        assert_eq!(ones.inner(&mut hx, &t).unwrap(), 0.0);
    }
}

/// A Mixed `f32` norm, computed in `f32` on each part, equals the Host norm
/// within the `f32` rule, and rescales a sum that leaves the `f32` range to
/// the hand value `|x| · sqrt(n)` of a constant tensor: entries of `1e20`
/// square past `f32::MAX`, entries of `1e-25` square to `0`.
#[test]
#[ignore = "needs CUDA"]
fn split_single_precision_norm() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let x = fixture(cpu, &runtime, 5).convert::<f32>(cpu).unwrap();
    let n = x.dense_data().unwrap().len();
    let mx = x.place(&mut hx.by(odd_on_device)).unwrap();
    crate::numerics::assert_close(
        "f32 norm",
        mx.norm(&mut hx).unwrap(),
        x.norm(cpu).unwrap(),
        n,
    );

    let leg = u1_leg(&[(-1, 2), (0, 3), (1, 1), (2, 4)]);
    for value in [1e20f32, 1e-25] {
        let constant: TensorMap<U1FusionRule, f32> =
            TensorMap::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, _| value).unwrap();
        let n = constant.dense_data().unwrap().len();
        let norm = constant
            .place(&mut hx.by(odd_on_device))
            .unwrap()
            .norm(&mut hx)
            .unwrap();
        let hand = f64::from(value) * (n as f64).sqrt();
        let bound = 32.0 * (n as f64).sqrt() * f64::from(f32::EPSILON) * hand;
        assert!(
            (f64::from(norm) - hand).abs() <= bound,
            "{value:e}: {norm:e} against {hand:e}"
        );
    }
}

#[test]
#[ignore = "needs CUDA"]
fn axpby_into_keeps_residency() {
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
    // call. The first call on a fresh engine also uploads, on each device,
    // the one-element `1` its region moves read, which the engine keeps.
    let (uploads, downloads, _) = staging_parts(&source, &destination);
    let devices = device_parts(destination.residency().devices().iter().copied());
    let one = std::mem::size_of::<f64>() as u64;
    assert_eq!(
        (first.h2d_calls, first.h2d_bytes),
        (uploads + devices, even_bytes + devices * one)
    );
    assert_eq!((warm.h2d_calls, warm.h2d_bytes), (uploads, even_bytes));
    for stats in [first, warm] {
        assert_eq!((stats.d2h_calls, stats.d2h_bytes), (downloads, odd_bytes));
    }
    assert_eq!(destination.residency().devices(), [G, H, G, H]);
    let mut expected = y.scale(cpu, 1.0).unwrap();
    for _ in 0..2 {
        x.axpby_into(cpu, Dest::scaled(&mut expected, 2.0, 0.5))
            .unwrap();
    }
    assert_slices_close(
        "axpby_into",
        gathered(&destination).dense_data().unwrap(),
        expected.dense_data().unwrap(),
        AXPBY_TERMS,
    );
}

#[test]
#[ignore = "needs CUDA"]
fn spawned_part_counts() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let x = fixture(cpu, &runtime, 5);
    // With a Host part, the device part runs on a scoped thread; alone, it
    // runs on the calling thread. `scale` counts the same calls on one
    // device part whatever its length: one zeroed output and one move.
    let split = x.place(&mut hx.by(odd_on_device)).unwrap();
    let all_device = x.place(&mut hx.by(|_| G)).unwrap();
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
fn foreign_destination_refused() {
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

/// From [Host, Cuda, Host, Cuda] to [Cuda, Cuda, Host, Host]: block 0
/// arrives on the device, block 3 leaves it, and blocks 1 and 2 are read
/// where they are. Each warm call moves blocks 0 and 3 only: one upload of
/// block 0 and one download of block 3 (gathered from its part first, one
/// copy and one allocation), and allocates nothing else.
#[test]
#[ignore = "needs CUDA"]
fn stages_remote_blocks_only() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let (x, y) = (fixture(cpu, &runtime, 8), fixture(cpu, &runtime, 9));
    let bytes = block_bytes(&x);
    let source = x.place(&mut hx.by(odd_on_device)).unwrap();
    let mut destination = y.place(&mut hx.by(low_on_device)).unwrap();
    let staged = |stats: symtn::expert::CudaTransferStats| {
        (
            (stats.h2d_calls, stats.h2d_bytes),
            (stats.d2h_calls, stats.d2h_bytes),
            stats.copy_calls,
        )
    };
    let (uploads, downloads, gathers) = staging_parts(&source, &destination);
    let remote = ((uploads, bytes[0]), (downloads, bytes[3]), gathers);

    // Warm the engine's scalar templates.
    source
        .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    reset_cuda_transfer_stats();
    source
        .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!(staged(stats), remote);
    // The upload and the gather.
    assert_eq!(stats.device_allocs, uploads + gathers);
    let mut expected = y.scale(cpu, 1.0).unwrap();
    for _ in 0..2 {
        x.axpby_into(cpu, Dest::scaled(&mut expected, 2.0, 0.5))
            .unwrap();
    }
    assert_slices_close(
        "axpby_into",
        gathered(&destination).dense_data().unwrap(),
        expected.dense_data().unwrap(),
        AXPBY_TERMS,
    );

    // `axpby` and `inner` stage the second operand to the receiver's
    // residency the same way; `axpby` also allocates its device output.
    let receiver = y.place(&mut hx.by(low_on_device)).unwrap();
    receiver.axpby(&mut hx, 2.0, &source, -1.5).unwrap();
    reset_cuda_transfer_stats();
    let sum = receiver.axpby(&mut hx, 2.0, &source, -1.5).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!(staged(stats), remote);
    let receiver_parts = device_parts(receiver.residency().devices().iter().copied());
    assert_eq!(stats.device_allocs, uploads + gathers + receiver_parts);
    assert_eq!(sum.residency(), receiver.residency());
    assert_slices_close(
        "axpby",
        gathered(&sum).dense_data().unwrap(),
        y.axpby(cpu, 2.0, &x, -1.5).unwrap().dense_data().unwrap(),
        AXPBY_TERMS,
    );
    receiver.inner(&mut hx, &source).unwrap();
    reset_cuda_transfer_stats();
    let inner = receiver.inner(&mut hx, &source).unwrap();
    let stats = cuda_transfer_stats();
    // The staging (upload of block 0, download of block 3), then the
    // device part's block products: one launch over its blocks, whichever
    // buffer holds each, on the table the warm-up call left on the engine,
    // and one download per device part.
    assert_eq!(
        (stats.h2d_calls, stats.h2d_bytes),
        remote.0,
        "inner uploads only block 0"
    );
    assert_eq!(stats.d2h_calls, downloads + receiver_parts);
    let want = y.inner(cpu, &x).unwrap();
    assert!((inner - want).abs() <= 1e-12 * want.abs().max(1.0));
}

/// One lazy-adjoint operand of `axpby` (either side) and of `axpby_into` on
/// split payloads equals the Host operation. The lazy `y` (its parent on
/// the even-on-device residency) is staged to `x`'s odd-on-device one: each
/// warm call uploads the parent's odd blocks and downloads its even ones,
/// and nothing else.
#[test]
#[ignore = "needs CUDA"]
fn split_lazy_operand() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hetero();
    let (x, y) = (fixture(cpu, &runtime, 10), fixture(cpu, &runtime, 11));
    let (even_bytes, odd_bytes) = even_odd_bytes(&y);
    let mx = x.place(&mut hx.by(odd_on_device)).unwrap();
    let my = y.place(&mut hx.by(even_on_device)).unwrap();
    let (lazy_x, lazy_mx) = (x.adjoint(cpu).unwrap(), mx.adjoint(&mut hx).unwrap());
    let (lazy_y, lazy_my) = (y.adjoint(cpu).unwrap(), my.adjoint(&mut hx).unwrap());

    mx.axpby(&mut hx, 2.0, &lazy_my, -1.5).unwrap();
    reset_cuda_transfer_stats();
    let sum = mx.axpby(&mut hx, 2.0, &lazy_my, -1.5).unwrap();
    let stats = cuda_transfer_stats();
    let (uploads, downloads, _) = staging_parts(&my, &mx);
    assert_eq!((stats.h2d_calls, stats.h2d_bytes), (uploads, odd_bytes));
    assert_eq!((stats.d2h_calls, stats.d2h_bytes), (downloads, even_bytes));
    assert_eq!(sum.residency(), mx.residency());
    assert_slices_close(
        "axpby with a lazy y",
        gathered(&sum).dense_data().unwrap(),
        x.axpby(cpu, 2.0, &lazy_y, -1.5)
            .unwrap()
            .dense_data()
            .unwrap(),
        AXPBY_TERMS,
    );

    // Block `c` of the result lives with block `c` of the lazy `x`'s parent.
    let sum = lazy_mx.axpby(&mut hx, 2.0, &my, -1.5).unwrap();
    assert_eq!(sum.residency().devices(), mx.residency().devices());
    assert_slices_close(
        "axpby with a lazy x",
        gathered(&sum).dense_data().unwrap(),
        lazy_x
            .axpby(cpu, 2.0, &y, -1.5)
            .unwrap()
            .materialize(cpu)
            .unwrap()
            .dense_data()
            .unwrap(),
        AXPBY_TERMS,
    );

    // A residency without a Host part reads the lazy operand on the device
    // alone.
    let device_only = x.place(&mut hx.by(|_| G)).unwrap();
    let lazy_device_only = device_only.adjoint(&mut hx).unwrap();
    assert_slices_close(
        "axpby of a device-only payload and its lazy adjoint",
        gathered(
            &device_only
                .axpby(&mut hx, 2.0, &lazy_device_only, -1.5)
                .unwrap(),
        )
        .dense_data()
        .unwrap(),
        x.axpby(cpu, 2.0, &lazy_x, -1.5)
            .unwrap()
            .dense_data()
            .unwrap(),
        AXPBY_TERMS,
    );

    let mut destination = my.scale(&mut hx, 1.0).unwrap();
    lazy_mx
        .axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let mut expected = y.scale(cpu, 1.0).unwrap();
    lazy_x
        .axpby_into(cpu, Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    assert_slices_close(
        "axpby_into with a lazy x",
        gathered(&destination).dense_data().unwrap(),
        expected.dense_data().unwrap(),
        AXPBY_TERMS,
    );
}
