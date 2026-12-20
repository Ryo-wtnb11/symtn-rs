//! The on-site families on Host + CUDA payloads: each part works on its own
//! device, on its own blocks, and the result keeps the input's residency.
//!
//! Run with `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test integration hetero_families_cuda:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{
    BlockShape, CpuEngine, Direction, Eigh, Error, HermitianTol, Qr, Runtime, Svd, TensorMap,
    Truncation,
};

use crate::eigh_ranking::entry;
use crate::fixtures::{alternating, device_parts, hetero, G, H};
use crate::legs::{fz2_u1_legs, u1_leg, Fz2U1 as Rule};

/// The fixture at payload scalar `$scalar` (a macro: the constructor's
/// bounds name crate-private dispatch traits).
macro_rules! fermionic {
    ($cpu:expr, $scalar:ty) => {{
        let (v, w) = fz2_u1_legs();
        TensorMap::<Rule, $scalar>::rand_with_seed($cpu, &Runtime::new(), [&v, &w], [&v], 9)
            .unwrap()
    }};
}

fn fermionic(cpu: &mut CpuEngine) -> TensorMap<Rule, f64> {
    fermionic!(cpu, f64)
}

#[test]
#[ignore = "needs CUDA"]
fn split_twist() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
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
/// parent's block `c`, and nothing downloads. The device part uploads only
/// its move table and transposes all its blocks in one move-kernel launch,
/// real and complex alike.
macro_rules! split_adjoint_materialize {
    ($name:ident, $scalar:ty) => {
        #[test]
        #[ignore = "needs CUDA"]
        fn $name() {
            let cpu = &mut CpuEngine::serial();
            let mut hx = hetero();
            let tensor = fermionic!(cpu, $scalar);
            let expected = tensor.adjoint(cpu).unwrap().materialize(cpu).unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let adjoint = mixed.adjoint(&mut hx).unwrap();
            // The engine uploads the one-element `1` its region moves read on
            // its first one, and keeps it; that is not data movement.
            adjoint.materialize(&mut hx).unwrap();
            reset_cuda_transfer_stats();
            let materialized = adjoint.materialize(&mut hx).unwrap();
            let stats = cuda_transfer_stats();
            let parts = device_parts(mixed.residency().devices().iter().copied());
            assert_eq!(
                (stats.h2d_calls, stats.move_launches, stats.d2h_calls),
                (parts, parts, 0)
            );
            assert_eq!(
                materialized.residency().devices(),
                mixed.residency().devices()
            );
            let back = materialized.place(cpu).unwrap();
            // A transpose, and a conjugation for complex: exact on both
            // devices.
            assert_eq!(back.dense_data().unwrap(), expected.dense_data().unwrap());
        }
    };
}

split_adjoint_materialize!(split_real_adjoint_materialize, f64);
split_adjoint_materialize!(split_complex_adjoint_materialize, num_complex::Complex64);

/// `factor`, placed back on the Host, equals `expected` within the payload's
/// tolerance, on the same space; its blocks live where the input's blocks of
/// the same coupled sector do (`devices`, the input's per-sector devices).
macro_rules! assert_factor {
    ($scalar:ty, $cpu:expr, $factor:expr, $expected:expr, $devices:expr) => {{
        let (factor, expected) = ($factor, $expected);
        let by_sector: Vec<Device> = factor.residency().devices().to_vec();
        assert_eq!(by_sector, $devices);
        let back = factor.place($cpu).unwrap();
        let scale = expected.norm($cpu, 2.0).unwrap().max(1.0);
        let error = back
            .axpby($cpu, <$scalar>::from(1.0), &expected, <$scalar>::from(-1.0))
            .unwrap()
            .norm($cpu, 2.0)
            .unwrap();
        assert!(error <= 1e-12 * scale, "{error}");
    }};
}

/// Compact QR of a split payload factors each part on its own device: the
/// factors equal the Host QR (the positive-diagonal gauge on both devices),
/// block `c` of each lives with the input's block `c`, and on a warm engine
/// the only transfer is each device part's finite-input sum, one payload
/// scalar.
macro_rules! split_qr {
    ($name:ident, $scalar:ty) => {
        #[test]
        #[ignore = "needs CUDA"]
        fn $name() {
            let cpu = &mut CpuEngine::serial();
            let mut hx = hetero();
            let tensor = fermionic!(cpu, $scalar);
            let expected = tensor.qr_compact(cpu, &[0, 1], &[2]).unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().to_vec();
            mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
            reset_cuda_transfer_stats();
            let Qr { q, r } = mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
            let stats = cuda_transfer_stats();
            // Each device part's finite-input scan downloads its sum as one
            // payload scalar.
            assert_eq!(
                stats.d2h_bytes,
                device_parts(devices.iter().copied()) * std::mem::size_of::<$scalar>() as u64
            );
            assert_factor!($scalar, cpu, q, expected.q, devices);
            assert_factor!($scalar, cpu, r, expected.r, devices);
        }
    };
}

split_qr!(split_qr_real, f64);
split_qr!(split_qr_complex, num_complex::Complex64);

/// A Mixed payload held whole on one device runs the device body on the
/// whole plan, rebased by nothing: its transfers equal the CUDA storage's.
#[test]
#[ignore = "needs CUDA"]
fn one_device_qr_transfers() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let tensor = fermionic(cpu);
    let mixed = tensor.place(&mut hx.by(|_| G)).unwrap();
    let device = tensor.place(hx.cuda_mut(0).unwrap()).unwrap();
    let delta = |run: &mut dyn FnMut()| {
        run();
        reset_cuda_transfer_stats();
        run();
        let stats = cuda_transfer_stats();
        (stats.h2d_bytes, stats.d2h_bytes)
    };
    let on_cuda = delta(&mut || {
        device
            .qr_compact(hx.cuda_mut(0).unwrap(), &[0, 1], &[2])
            .unwrap();
    });
    let on_mixed = delta(&mut || {
        mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
    });
    assert_eq!(on_mixed, on_cuda);
}

/// A Hermitian endomorphism `a + a†` of the fermionic fixture's legs.
macro_rules! hermitian {
    ($cpu:expr, $scalar:ty) => {{
        let (v, w) = fz2_u1_legs();
        let a = TensorMap::<Rule, $scalar>::rand_with_seed(
            $cpu,
            &Runtime::new(),
            [&v, &w],
            [&v, &w],
            5,
        )
        .unwrap();
        let adjoint = a.adjoint($cpu).unwrap().materialize($cpu).unwrap();
        let one = <$scalar>::from(1.0);
        a.axpby($cpu, one, &adjoint, one).unwrap()
    }};
}

/// Compact SVD and EIGH of a split payload factor each part on its own
/// device: the factors equal the Host factorizations (the largest-pivot
/// gauge on both devices; `s` and `d` dense on their bond, as on CUDA) and
/// block `c` of each lives with the input's block `c`.
macro_rules! split_svd_eigh {
    ($name:ident, $scalar:ty) => {
        #[test]
        #[ignore = "needs CUDA"]
        fn $name() {
            let cpu = &mut CpuEngine::serial();
            let mut hx = hetero();

            let tensor = fermionic!(cpu, $scalar);
            let expected = tensor.svd_compact(cpu, &[0, 1], &[2]).unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().to_vec();
            let Svd { u, s, vh } = mixed.svd_compact(&mut hx, &[0, 1], &[2]).unwrap();
            let s_expected = expected.s.materialize(cpu).unwrap();
            assert_factor!($scalar, cpu, u, expected.u, devices);
            assert_factor!($scalar, cpu, s, s_expected, devices);
            assert_factor!($scalar, cpu, vh, expected.vh, devices);
            // The truncation decision needs every part's spectrum on one host.
            assert!(matches!(
                mixed.svd_trunc(&mut hx, &[0, 1], &[2], &Truncation::rank(1)),
                Err(Error::UnsupportedOnDevice(_))
            ));

            let tensor = hermitian!(cpu, $scalar);
            let expected = tensor
                .eigh_full(cpu, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
                .unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().to_vec();
            let Eigh { d, v } = mixed
                .eigh_full(&mut hx, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
                .unwrap();
            let d_expected = expected.d.materialize(cpu).unwrap();
            assert_factor!($scalar, cpu, d, d_expected, devices);
            assert_factor!($scalar, cpu, v, expected.v, devices);
        }
    };
}

split_svd_eigh!(split_svd_eigh_real, f64);
split_svd_eigh!(split_svd_eigh_complex, num_complex::Complex64);

/// A Mixed payload held whole on one device runs each device body on the
/// whole plan, rebased by nothing: on a warm engine its transfers equal the
/// CUDA storage's, for every factorization.
#[test]
#[ignore = "needs CUDA"]
fn one_device_factor_transfers() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let delta = |run: &mut dyn FnMut()| {
        run();
        reset_cuda_transfer_stats();
        run();
        let stats = cuda_transfer_stats();
        (stats.h2d_bytes, stats.d2h_bytes)
    };
    let tensor = fermionic(cpu);
    let mixed = tensor.place(&mut hx.by(|_| G)).unwrap();
    let device = tensor.place(hx.cuda_mut(0).unwrap()).unwrap();
    let on_cuda = delta(&mut || {
        let cuda = hx.cuda_mut(0).unwrap();
        device.qr_compact(&mut *cuda, &[0, 1], &[2]).unwrap();
        device.svd_compact(cuda, &[0, 1], &[2]).unwrap();
    });
    let on_mixed = delta(&mut || {
        mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
        mixed.svd_compact(&mut hx, &[0, 1], &[2]).unwrap();
    });
    assert_eq!(on_mixed, on_cuda);

    let tensor = hermitian!(cpu, f64);
    let mixed = tensor.place(&mut hx.by(|_| G)).unwrap();
    let device = tensor.place(hx.cuda_mut(0).unwrap()).unwrap();
    let tol = HermitianTol::DEFAULT;
    let on_cuda = delta(&mut || {
        device
            .eigh_full(hx.cuda_mut(0).unwrap(), &[0, 1], &[2, 3], tol)
            .unwrap();
    });
    let on_mixed = delta(&mut || {
        mixed.eigh_full(&mut hx, &[0, 1], &[2, 3], tol).unwrap();
    });
    assert_eq!(on_mixed, on_cuda);
}

/// EIGH of a split payload ranks its parts' faults as the Host op orders
/// its checks: the device part failing the Hermitian check at block 2 and
/// the Host part the finite-input scan at block 5 give the Host op's
/// finite-input error, the operation layer's finite-input refusal.
#[test]
#[ignore = "needs CUDA"]
fn split_eigh_fault_ranking() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hetero();
    let runtime = Runtime::new();
    let leg = u1_leg(&(-2..4).map(|q| (q, 2)).collect::<Vec<_>>());
    let probe =
        TensorMap::<U1FusionRule, f64>::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, _| 0.0)
            .unwrap();
    let sectors: Vec<U1Irrep> = probe.blocks().unwrap().map(|(sector, _)| sector).collect();
    assert_eq!(sectors.len(), 6);
    let block = |coupled: &U1Irrep| sectors.iter().position(|s| s == coupled).unwrap();
    let tensor = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
        cpu,
        &runtime,
        [&leg],
        [&leg],
        |trees, index| entry(block(trees.coupled()), index[0], index[1]),
    )
    .unwrap();
    let tol = HermitianTol::DEFAULT;
    let expected = tensor.eigh_full(cpu, &[0], &[1], tol).unwrap_err();
    let mixed = tensor
        .place(&mut hx.by(|block: BlockShape| {
            // The device holds the lower blocks, so a ranking by block
            // alone would pick its Hermitian fault.
            if block.index < 3 {
                G
            } else {
                H
            }
        }))
        .unwrap();
    // The payload is written in `blocks()` order and `residency()` lists
    // devices in block order: the Hermitian fault (block 2) is on the
    // device and the NaN (block 5) on the Host.
    let placed = mixed.residency().devices();
    assert_eq!((placed[2], placed[5]), (G, H));
    let error = mixed.eigh_full(&mut hx, &[0], &[1], tol).unwrap_err();
    assert_eq!(error, expected);
    assert_eq!(
        crate::nonfinite_factor_input::refusal(&error).0,
        Some("eigh input components must be finite")
    );
}
