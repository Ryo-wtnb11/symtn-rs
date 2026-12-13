//! Host/device traffic of the device diagonal factorizations, whatever the
//! number of coupled sectors.
//!
//! - Compact SVD writes each sector's singular values into `s` on the device:
//!   it downloads nothing, and its three factors are zeroed on the device, so
//!   `s` costs no upload; the gauge uploads nothing either.
//! - Full EIGH must read its eigenvalues on the host (non-finite check, ascending
//!   order, factor-space plan), all sectors' with one download, and
//!   uploads only those sorted values onto the diagonal of the zeroed `d`;
//!   with cuSOLVER's ascending order no selector is uploaded.
//!
//! [`cuda_transfer_stats`] snapshots count only the calling thread.
//!
//! Run with `cargo test -p symtn --features cuda,cpu-faer --test \
//! integration typed_cuda_spectrum_download:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use std::sync::Arc;
use symtn::typed::HermitianTol;

use symtn::expert::{cuda_transfer_stats, CudaTransferStats};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{Eigh, GradedSpace, Runtime, Svd, TensorMap};

use crate::fixtures;

use fixtures::{codomain_axes, domain_axes};

fn delta(before: CudaTransferStats) -> CudaTransferStats {
    let after = cuda_transfer_stats();
    CudaTransferStats {
        h2d_calls: after.h2d_calls - before.h2d_calls,
        h2d_bytes: after.h2d_bytes - before.h2d_bytes,
        d2h_calls: after.d2h_calls - before.d2h_calls,
        d2h_bytes: after.d2h_bytes - before.d2h_bytes,
        gauge_ops: after.gauge_ops - before.gauge_ops,
        move_launches: after.move_launches - before.move_launches,
        grouped_gemm_launches: after.grouped_gemm_launches - before.grouped_gemm_launches,
        small_factor_launches: after.small_factor_launches - before.small_factor_launches,
        ..CudaTransferStats::default()
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn device_diagonal_factors_transfer_only_what_the_host_decides_on() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    // EIGH's per-block route, whose spectrum round trip this pins.
    symtn_dense::set_cuda_small_factor_costs(
        cuda,
        Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK),
    );
    let runtime = Runtime::new();
    let bytes = |len: usize| (len * std::mem::size_of::<f64>()) as u64;
    for charges in [1_usize, 9] {
        let half = charges as i32 / 2;
        let leg = GradedSpace::try_new(
            Arc::new(U1FusionRule),
            (-half..=half).map(|charge| (U1Irrep::new(charge).unwrap(), 3)),
        )
        .unwrap();
        let host = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, index| {
            1.0 + ((index[0] * 3 + index[1] * 5) % 7) as f64
        })
        .unwrap();
        let device = host.place(cuda).unwrap();

        let before = cuda_transfer_stats();
        let Svd { s, .. } = device
            .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap();
        let svd = delta(before);
        let s = s.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
        // Only the finite-input scan's one real scalar comes back.
        assert_eq!(
            (svd.d2h_calls, svd.d2h_bytes),
            (1, bytes(1)),
            "{charges} sectors"
        );
        // No upload: the factors are zeroed on the device and the gauge
        // takes its operands by value.
        assert_eq!((svd.h2d_calls, svd.h2d_bytes), (0, 0), "{charges} sectors");
        // One gauge launch per route, `u` and `vh` together; the gauge never
        // downloads (checked above).
        assert_eq!(svd.gauge_ops, charges as u64, "{charges} sectors");
        let Svd { s: expected, .. } = host
            .svd_compact(engine, &codomain_axes(&host), &domain_axes(&host))
            .unwrap();
        for (device, host) in s
            .materialize(engine)
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .zip(expected.materialize(engine).unwrap().dense_data().unwrap())
        {
            assert!((device - host).abs() <= 1e-12 * host.abs().max(1.0));
        }

        let host_adjoint = host.adjoint(engine).unwrap();
        let hermitian = host.axpby(engine, 1.0, &host_adjoint, 1.0).unwrap();
        let device = hermitian.place(cuda).unwrap();
        let before = cuda_transfer_stats();
        let Eigh { d, .. } = device
            .eigh_full(
                cuda,
                &codomain_axes(&device),
                &domain_axes(&device),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        let eigh = delta(before);
        let d = d.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
        let eigenvalues = 3 * charges;
        // The eigenvalues must reach the host; the rest of the download is
        // the O(1)-per-sector Hermiticity verdicts.
        assert!(eigh.d2h_bytes >= bytes(eigenvalues), "{charges}: {eigh:?}");
        // Exactly the documented uploads: the sorted eigenvalues in one
        // upload for `d`, whose zero off-diagonal never crosses, and one
        // rank-0 Hermiticity
        // normalizer per sector entering stage 2 (every sector: its maximum
        // is nonzero and finite). `host + host†` is exactly symmetric, so
        // stage 2 decides every sector and no stage-3 normalizer is
        // uploaded; cuSOLVER's order is already the published ascending one,
        // so no selector is uploaded either.
        assert_eq!(
            (eigh.h2d_calls, eigh.h2d_bytes),
            (1 + charges as u64, bytes(eigenvalues + charges)),
            "{charges}: {eigh:?}"
        );
        // One gauge launch per route.
        assert_eq!(eigh.gauge_ops, charges as u64, "{charges} sectors");
        let Eigh { d: expected, .. } = hermitian
            .eigh_full(
                engine,
                &codomain_axes(&hermitian),
                &domain_axes(&hermitian),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        for (device, host) in d
            .materialize(engine)
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .zip(expected.materialize(engine).unwrap().dense_data().unwrap())
        {
            assert!((device - host).abs() <= 1e-10 * host.abs().max(1.0));
        }
    }
}
