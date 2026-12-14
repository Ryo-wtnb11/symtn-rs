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
    BlockShape, CpuEngine, Direction, Eigh, GradedSpace, HermitianTol, HeteroEngine, Qr, Runtime,
    Svd, TensorMap,
};

use crate::common::cuda_engine;

type Rule = symtn::sector::ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

/// The fixture at payload scalar `$scalar` (a macro: the constructor's
/// bounds name crate-private dispatch traits).
macro_rules! fermionic {
    ($cpu:expr, $scalar:ty) => {{
        let rule = Arc::new(Rule::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
        let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
        let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
        let v = GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)])
            .unwrap();
        let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
        TensorMap::<Rule, $scalar>::rand_with_seed($cpu, &Runtime::new(), [&v, &w], [&v], 9)
            .unwrap()
    }};
}

fn fermionic(cpu: &mut CpuEngine) -> TensorMap<Rule, f64> {
    fermionic!(cpu, f64)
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
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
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
/// parent's block `c`, and nothing downloads. The uploads are the device
/// part's own: for a real payload the 8-byte index of its payload-sized
/// gather; for a complex one its element table, one 8-byte coordinate per
/// element of the flat part, before the conjugation.
macro_rules! split_adjoint_materialize {
    ($name:ident, $scalar:ty, $uploads:expr) => {
        #[test]
        #[ignore = "needs CUDA"]
        fn $name() {
            let cpu = &mut CpuEngine::serial();
            let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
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
            let part_len = materialized.residency().part_len(Device::Cuda(0));
            let uploads: fn(usize) -> usize = $uploads;
            assert_eq!(
                (stats.h2d_bytes, stats.d2h_bytes),
                (uploads(part_len) as u64, 0)
            );
            assert_eq!(
                materialized.residency().devices().collect::<Vec<_>>(),
                mixed.residency().devices().collect::<Vec<_>>()
            );
            let back = materialized.place(cpu).unwrap();
            // A transpose, and a conjugation for complex: exact on both
            // devices.
            assert_eq!(back.dense_data().unwrap(), expected.dense_data().unwrap());
        }
    };
}

split_adjoint_materialize!(
    materializing_a_split_real_adjoint_equals_the_host_materialize_on_site,
    f64,
    |_| 8
);
split_adjoint_materialize!(
    materializing_a_split_complex_adjoint_equals_the_host_materialize_on_site,
    num_complex::Complex64,
    |part_len| 8 * part_len
);

/// `factor`, placed back on the Host, equals `expected` within the payload's
/// tolerance, on the same space; its blocks live where the input's blocks of
/// the same coupled sector do (`devices`, the input's per-sector devices).
macro_rules! assert_factor {
    ($scalar:ty, $cpu:expr, $factor:expr, $expected:expr, $devices:expr) => {{
        let (factor, expected) = ($factor, $expected);
        let by_sector: Vec<Device> = factor.residency().devices().collect();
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
/// the only transfer is the device part's finite-input sum, one payload
/// scalar.
macro_rules! split_qr {
    ($name:ident, $scalar:ty) => {
        #[test]
        #[ignore = "needs CUDA"]
        fn $name() {
            let cpu = &mut CpuEngine::serial();
            let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
            let tensor = fermionic!(cpu, $scalar);
            let expected = tensor.qr_compact(cpu, &[0, 1], &[2]).unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().collect();
            mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
            reset_cuda_transfer_stats();
            let Qr { q, r } = mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
            let stats = cuda_transfer_stats();
            // The finite-input scan downloads its sum as one payload scalar.
            assert_eq!(stats.d2h_bytes, std::mem::size_of::<$scalar>() as u64);
            assert_factor!($scalar, cpu, q, expected.q, devices);
            assert_factor!($scalar, cpu, r, expected.r, devices);
        }
    };
}

split_qr!(qr_of_a_split_real_payload_equals_the_host_qr_on_site, f64);
split_qr!(
    qr_of_a_split_complex_payload_equals_the_host_qr_on_site,
    num_complex::Complex64
);

/// A Mixed payload held whole on one device runs the device body on the
/// whole plan, rebased by nothing: its transfers equal the CUDA storage's.
#[test]
#[ignore = "needs CUDA"]
fn qr_of_a_mixed_payload_on_one_device_transfers_as_cuda_storage() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let tensor = fermionic(cpu);
    let mixed = tensor.place(&mut hx.by(|_| Device::Cuda(0))).unwrap();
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
        let rule = Arc::new(Rule::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap());
        let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
        let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
        let v = GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)])
            .unwrap();
        let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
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
            let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();

            let tensor = fermionic!(cpu, $scalar);
            let expected = tensor.svd_compact(cpu, &[0, 1], &[2]).unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().collect();
            let Svd { u, s, vh } = mixed.svd_compact(&mut hx, &[0, 1], &[2]).unwrap();
            let s_expected = expected.s.materialize(cpu).unwrap();
            assert_factor!($scalar, cpu, u, expected.u, devices);
            assert_factor!($scalar, cpu, s, s_expected, devices);
            assert_factor!($scalar, cpu, vh, expected.vh, devices);

            let tensor = hermitian!(cpu, $scalar);
            let expected = tensor
                .eigh_full(cpu, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
                .unwrap();
            let mixed = tensor.place(&mut hx.by(alternating)).unwrap();
            let devices: Vec<Device> = mixed.residency().devices().collect();
            let Eigh { d, v } = mixed
                .eigh_full(&mut hx, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
                .unwrap();
            let d_expected = expected.d.materialize(cpu).unwrap();
            assert_factor!($scalar, cpu, d, d_expected, devices);
            assert_factor!($scalar, cpu, v, expected.v, devices);
        }
    };
}

split_svd_eigh!(
    svd_and_eigh_of_a_split_real_payload_equal_the_host_factorizations_on_site,
    f64
);
split_svd_eigh!(
    svd_and_eigh_of_a_split_complex_payload_equal_the_host_factorizations_on_site,
    num_complex::Complex64
);

/// A Mixed payload held whole on one device runs each device body on the
/// whole plan, rebased by nothing: on a warm engine its transfers equal the
/// CUDA storage's, for every factorization.
#[test]
#[ignore = "needs CUDA"]
fn factorizations_of_a_mixed_payload_on_one_device_transfer_as_cuda_storage() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let delta = |run: &mut dyn FnMut()| {
        run();
        reset_cuda_transfer_stats();
        run();
        let stats = cuda_transfer_stats();
        (stats.h2d_bytes, stats.d2h_bytes)
    };
    let tensor = fermionic(cpu);
    let mixed = tensor.place(&mut hx.by(|_| Device::Cuda(0))).unwrap();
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
    let mixed = tensor.place(&mut hx.by(|_| Device::Cuda(0))).unwrap();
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
/// finite-input error.
#[test]
#[ignore = "needs CUDA"]
fn eigh_of_a_split_payload_reports_the_host_finite_input_error_before_a_device_hermitian_one() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = HeteroEngine::new(CpuEngine::serial(), [cuda_engine()]).unwrap();
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        (-2..4).map(|q| (U1Irrep::new(q).unwrap(), 2)),
    )
    .unwrap();
    let symmetric = |_: &_, index: &[usize]| (index[0] + index[1]) as f64 + 1.0;
    let probe =
        TensorMap::<U1FusionRule, f64>::from_subblock_fn(cpu, &runtime, [&leg], [&leg], symmetric)
            .unwrap();
    let sectors: Vec<U1Irrep> = probe.blocks().unwrap().map(|(sector, _)| sector).collect();
    assert_eq!(sectors.len(), 6);
    let tensor = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
        cpu,
        &runtime,
        [&leg],
        [&leg],
        |trees, index| {
            let coupled = trees.coupled();
            match (index[0], index[1]) {
                (0, 0) if *coupled == sectors[5] => f64::NAN,
                (1, 0) if *coupled == sectors[2] => 7.0,
                _ => symmetric(trees, index),
            }
        },
    )
    .unwrap();
    let tol = HermitianTol::DEFAULT;
    let expected = tensor.eigh_full(cpu, &[0], &[1], tol).unwrap_err();
    let mixed = tensor
        .place(&mut hx.by(|block: BlockShape| {
            // The device holds the lower blocks, so a ranking by block
            // alone would pick its Hermitian fault.
            if block.index < 3 {
                Device::Cuda(0)
            } else {
                Device::Host
            }
        }))
        .unwrap();
    let error = mixed.eigh_full(&mut hx, &[0], &[1], tol).unwrap_err();
    assert_eq!(error.to_string(), expected.to_string());
}
