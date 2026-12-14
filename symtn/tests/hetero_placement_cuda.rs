//! Placing by a per-block rule moves only the blocks whose device changes,
//! and a placement round trip returns the original values bit for bit.
//!
//! - `Vec -> Mixed -> Vec` and `CudaStorage -> Mixed -> CudaStorage` are
//!   bitwise exact, and each transfer direction carries exactly the bytes
//!   of the blocks that cross it.
//! - Placing a `Mixed` tensor again by the same rule moves nothing, and a
//!   re-placement shares each part whose blocks and offsets it keeps.
//! - A device part owned by another engine is `PlacementMismatch` before any
//!   transfer.
//! - A `HeteroEngine` without an engine for a tensor's ordinal refuses it
//!   where the operation admits the payload, after the operation's
//!   structural checks, with the error a CPU engine gives.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_placement_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{
    BlockShape, CpuEngine, CudaStorage, Error, GradedSpace, HeteroEngine, Runtime, TensorMap,
};

use crate::common::cuda_engine;

type Host = TensorMap<U1FusionRule, f64>;

fn hetero(cuda: Vec<symtn::typed::CudaEngine>) -> HeteroEngine {
    HeteroEngine::new(CpuEngine::serial(), cuda).unwrap()
}

fn fixture(cpu: &mut CpuEngine) -> Host {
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
    TensorMap::rand_with_seed(cpu, &Runtime::new(), [&leg], [&leg], 3).unwrap()
}

/// Odd blocks on device 0, even blocks on the Host.
fn alternating(block: BlockShape) -> Device {
    if block.index % 2 == 1 {
        Device::Cuda(0)
    } else {
        Device::Host
    }
}

/// Bytes of the fixture's blocks on device 0 and on the Host under
/// [`alternating`], read from the block shapes.
fn split_bytes(tensor: &Host) -> (u64, u64) {
    let (mut device, mut host) = (0, 0);
    for (index, (_, block)) in tensor.blocks().unwrap().enumerate() {
        let bytes = (block.rows() * block.cols() * std::mem::size_of::<f64>()) as u64;
        if index % 2 == 1 {
            device += bytes;
        } else {
            host += bytes;
        }
    }
    (device, host)
}

fn bits(tensor: &Host) -> Vec<u64> {
    tensor
        .dense_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
#[ignore = "needs CUDA"]
fn a_host_round_trip_moves_only_the_device_blocks() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero(vec![cuda_engine()]);
    let tensor = fixture(cpu);
    let (device_bytes, _) = split_bytes(&tensor);

    reset_cuda_transfer_stats();
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    let placed = cuda_transfer_stats();
    assert_eq!((placed.h2d_calls, placed.h2d_bytes), (1, device_bytes));
    assert_eq!(placed.d2h_bytes, 0);

    reset_cuda_transfer_stats();
    let back = mixed.place(cpu).unwrap();
    let returned = cuda_transfer_stats();
    assert_eq!((returned.d2h_calls, returned.d2h_bytes), (1, device_bytes));
    assert_eq!(returned.h2d_bytes, 0);
    assert_eq!(bits(&back), bits(&tensor));
}

#[test]
#[ignore = "needs CUDA"]
fn a_device_round_trip_moves_only_the_host_blocks() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero(vec![cuda_engine()]);
    let tensor = fixture(cpu);
    let (_, host_bytes) = split_bytes(&tensor);
    let device: TensorMap<U1FusionRule, f64, CudaStorage> =
        tensor.place(hx.cuda_mut(0).unwrap()).unwrap();

    reset_cuda_transfer_stats();
    let mixed = device.place(&mut hx.by(alternating)).unwrap();
    let placed = cuda_transfer_stats();
    assert_eq!((placed.d2h_calls, placed.d2h_bytes), (1, host_bytes));
    assert_eq!(placed.h2d_bytes, 0);

    reset_cuda_transfer_stats();
    let back = mixed.place(hx.cuda_mut(0).unwrap()).unwrap();
    let returned = cuda_transfer_stats();
    assert_eq!((returned.h2d_calls, returned.h2d_bytes), (1, host_bytes));
    assert_eq!(returned.d2h_bytes, 0);
    assert_eq!(bits(&back.place(cpu).unwrap()), bits(&tensor));
}

#[test]
#[ignore = "needs CUDA"]
fn placing_by_the_same_rule_again_moves_nothing() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero(vec![cuda_engine()]);
    let mixed = fixture(cpu).place(&mut hx.by(alternating)).unwrap();
    reset_cuda_transfer_stats();
    let again = mixed.place(&mut hx.by(alternating)).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!(
        (
            stats.h2d_bytes,
            stats.d2h_bytes,
            stats.copy_calls,
            stats.device_allocs
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(again.residency(), mixed.residency());
}

#[test]
#[ignore = "needs CUDA"]
fn a_device_part_of_another_engine_is_refused_before_any_transfer() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero(vec![cuda_engine()]);
    let mixed = fixture(cpu).place(&mut hx.by(alternating)).unwrap();
    let mut other = cuda_engine();
    reset_cuda_transfer_stats();
    assert_eq!(
        mixed.place(&mut other).unwrap_err(),
        Error::PlacementMismatch
    );
    let stats = cuda_transfer_stats();
    assert_eq!(
        (
            stats.h2d_bytes,
            stats.d2h_bytes,
            stats.copy_calls,
            stats.device_allocs
        ),
        (0, 0, 0, 0)
    );
}

#[test]
#[ignore = "needs CUDA"]
fn a_missing_cuda_slot_is_refused_after_structural_checks_as_a_cpu_engine_is() {
    let cpu = &mut CpuEngine::serial();
    let mut owner = cuda_engine();
    let device = fixture(cpu).place(&mut owner).unwrap();
    let mut hx = hetero(Vec::new());
    // A structural error comes first, whichever engine is missing.
    assert_eq!(
        device.permute(&mut hx, &[5], &[0]).unwrap_err(),
        device.permute(cpu, &[5], &[0]).unwrap_err()
    );
    // A valid call is refused at admission, as a CPU engine is.
    let refused = device.permute(&mut hx, &[1], &[0]).unwrap_err();
    assert_eq!(refused, device.permute(cpu, &[1], &[0]).unwrap_err());
}

#[test]
#[ignore = "needs CUDA"]
fn two_engines_on_one_ordinal_are_refused() {
    assert!(matches!(
        HeteroEngine::new(CpuEngine::serial(), [cuda_engine(), cuda_engine()]),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
#[ignore = "needs CUDA"]
fn a_changed_residency_moves_only_the_blocks_that_change_device() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero(vec![cuda_engine()]);
    let tensor = fixture(cpu);
    let bytes: Vec<u64> = tensor
        .blocks()
        .unwrap()
        .map(|(_, block)| (block.rows() * block.cols() * std::mem::size_of::<f64>()) as u64)
        .collect();
    assert_eq!(bytes.len(), 4);
    let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
    // From [Host, Cuda, Host, Cuda]: block 0 arrives on the device, block 1
    // leaves it, block 2 stays on the Host and block 3 on the device.
    let moved = |block: BlockShape| match block.index {
        0 | 3 => Device::Cuda(0),
        _ => Device::Host,
    };
    reset_cuda_transfer_stats();
    let replaced = mixed.place(&mut hx.by(moved)).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!((stats.h2d_calls, stats.h2d_bytes), (1, bytes[0]));
    assert_eq!((stats.d2h_calls, stats.d2h_bytes), (1, bytes[1]));
    let residency = replaced.residency();
    assert_eq!(
        residency.devices().collect::<Vec<_>>(),
        [Device::Cuda(0), Device::Host, Device::Host, Device::Cuda(0)]
    );
    let elements = |index: usize| (bytes[index] / 8) as usize;
    assert_eq!(residency.part_len(Device::Host), elements(1) + elements(2));
    assert_eq!(
        residency.part_len(Device::Cuda(0)),
        elements(0) + elements(3)
    );
    assert_eq!(bits(&replaced.place(cpu).unwrap()), bits(&tensor));
}

/// From [device 0, Host, device 1, Host] to [device 0, device 1, Host,
/// Host]: device 0 keeps block 0 at offset 0, so its part is shared with the
/// source, block 3 stays on the Host, and only blocks 1 and 2 move: one
/// upload of block 1 (which is device 1's whole new part) and one download
/// of block 2 (device 1's whole old part). Nothing is copied on a device,
/// and the upload is the only allocation. That the shared part is the
/// source's own buffer is asserted by the GPU-free unit test of `assemble`.
#[test]
#[ignore = "needs two CUDA devices"]
fn a_re_placement_shares_a_part_whose_blocks_and_offsets_are_unchanged() {
    let cpu = &mut CpuEngine::serial();
    let second = symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(1))
        .expect("CUDA device 1 must be available for the two-device suite");
    let mut hx = hetero(vec![cuda_engine(), second]);
    let tensor = fixture(cpu);
    let bytes: Vec<u64> = tensor
        .blocks()
        .unwrap()
        .map(|(_, block)| (block.rows() * block.cols() * std::mem::size_of::<f64>()) as u64)
        .collect();
    let rule = |devices: [Device; 4]| move |block: BlockShape| devices[block.index];
    let (g0, g1, host) = (Device::Cuda(0), Device::Cuda(1), Device::Host);
    let mixed = tensor
        .place(&mut hx.by(rule([g0, host, g1, host])))
        .unwrap();
    reset_cuda_transfer_stats();
    let replaced = mixed.place(&mut hx.by(rule([g0, g1, host, host]))).unwrap();
    let stats = cuda_transfer_stats();
    assert_eq!((stats.h2d_calls, stats.h2d_bytes), (1, bytes[1]));
    assert_eq!((stats.d2h_calls, stats.d2h_bytes), (1, bytes[2]));
    assert_eq!((stats.copy_calls, stats.device_allocs), (0, 1));
    assert_eq!(bits(&replaced.place(cpu).unwrap()), bits(&tensor));
}
