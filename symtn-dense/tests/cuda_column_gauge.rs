//! The device column gauge phases against hand-computed phases: the
//! first largest-magnitude entry of each column decides, including exact
//! magnitude ties, a maximum in the last row, columns longer than a warp,
//! and a member-stacked `[n, n, members]` factor.
//!
//! Run with `cargo test -p symtn-dense --features cuda,cpu-faer --test
//! integration cuda_column_gauge:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use num_complex::Complex64;
use symtn_dense::{
    cuda_column_gauge_phases, cuda_eigh_region_batched, cuda_transfer_stats, CudaDenseContext,
    CudaDenseStorage, CudaGaugeWeights, CudaScalar,
};

/// The phases `cuda_column_gauge_phases` computes for the column-major
/// `rows x k` matrix `u`, read off the diagonal of `scale_right` applied
/// to the `k x k` identity (`diag(phase)`), and the `gauge_ops` the phases
/// alone cost.
fn device_phases<D: CudaScalar + Copy>(u: Vec<D>, rows: usize, k: usize) -> (Vec<D>, u64) {
    let mut engine =
        symtn_dense::CudaEngine::open(symtn_dense::CudaDeviceId::from_ordinal(0)).unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let storage = CudaDenseStorage::upload_members(&ctx, u, rows, k).unwrap();
    // More weights than rows: the prefix-view path of a shorter route.
    let weights = CudaGaugeWeights::upload(&ctx, rows + 3).unwrap();
    let before = cuda_transfer_stats().gauge_ops;
    let phases = cuda_column_gauge_phases::<D>(&mut ctx, &storage, &weights).unwrap();
    let ops = cuda_transfer_stats().gauge_ops - before;
    let identity = (0..k * k)
        .map(|index| {
            if index % (k + 1) == 0 {
                D::ONE
            } else {
                D::ZERO
            }
        })
        .collect();
    let identity = CudaDenseStorage::upload_members(&ctx, identity, k, k).unwrap();
    let diagonal = phases
        .scale_right::<D>(&mut ctx, &identity, k)
        .unwrap()
        .download::<D>(&ctx)
        .unwrap();
    ((0..k).map(|j| diagonal[j + k * j]).collect(), ops)
}

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

#[test]
#[ignore = "requires a real CUDA device"]
fn real_phases_take_the_first_of_tied_maxima() {
    // Columns: an exact tie whose first entry is negative; a maximum in the
    // last row; a positive pivot already.
    let u = vec![
        -0.5, 0.5, 0.3, //
        0.1, 0.2, -0.9, //
        0.3, -0.2, 0.1,
    ];
    let (phases, ops) = device_phases::<f64>(u, 3, 3);
    assert_eq!(phases, vec![-1.0, -1.0, 1.0]);
    assert_eq!(ops, 13);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn complex_phases_take_the_first_of_tied_maxima() {
    // An exact tie (|0.6i| == |-0.6|) with different phases: row 0 wins, so
    // the phase is i, not -1. Then a maximum in the last row.
    let u = vec![
        c(0.0, 0.6),
        c(-0.6, 0.0),
        c(0.1, 0.1), //
        c(0.1, 0.0),
        c(0.2, 0.0),
        c(0.0, -0.9),
    ];
    let (phases, ops) = device_phases::<Complex64>(u, 3, 2);
    for (actual, expected) in phases.iter().zip([c(0.0, 1.0), c(0.0, -1.0)]) {
        assert!(
            (actual - expected).norm() <= 1e-15,
            "{actual} vs {expected}"
        );
    }
    assert_eq!(ops, 13);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn phases_over_more_rows_than_a_warp() {
    // 40 rows: the column reductions take the multi-lane path. Column 0 ties
    // rows 5 and 37 (-0.7 first); column 1 peaks in the last row.
    let rows = 40;
    let column = |f: &dyn Fn(usize) -> f64| (0..rows).map(f).collect::<Vec<_>>();
    let tied = column(&|row| match row {
        5 => -0.7,
        37 => 0.7,
        _ => 0.01 * (row % 7) as f64,
    });
    let last = column(&|row| if row == rows - 1 { -0.8 } else { 0.05 });
    let real: Vec<f64> = tied.iter().chain(&last).copied().collect();
    let (phases, _) = device_phases::<f64>(real.clone(), rows, 2);
    assert_eq!(phases, vec![-1.0, -1.0]);

    // The same columns rotated by distinct phases: the pivot phase is the
    // first tied entry's (row 5), and the last row's.
    let (a, b) = (c(0.6, 0.8), c(0.0, 1.0));
    let complex: Vec<Complex64> = tied
        .iter()
        .map(|&x| a * x)
        .chain(last.iter().map(|&x| b * x))
        .collect();
    let (phases, _) = device_phases::<Complex64>(complex, rows, 2);
    for (actual, expected) in phases.iter().zip([-a, -b]) {
        assert!(
            (actual - expected).norm() <= 1e-15,
            "{actual} vs {expected}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn stacked_factor_gauges_every_member_column() {
    // The `[n, n, members]` eigenvectors of a batched solve, gauged as one
    // factor: each column of each member is scaled by the sign of its own
    // first largest-magnitude entry (exact for `f64`: a scale by +-1), by
    // the same 13 + 2 ops a single matrix takes.
    let mut engine =
        symtn_dense::CudaEngine::open(symtn_dense::CudaDeviceId::from_ordinal(0)).unwrap();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let (n, members) = (3, 2);
    let matrices = [
        [2.0, -1.0, 0.5, -1.0, 3.0, 0.25, 0.5, 0.25, -1.0],
        [-4.0, 0.5, 1.0, 0.5, 1.0, -2.0, 1.0, -2.0, 0.5],
    ];
    let src = CudaDenseStorage::upload_owned(&ctx, matrices.concat()).unwrap();
    let (_, raw) = cuda_eigh_region_batched::<f64>(&mut ctx, &src, 0, n, members, n * n).unwrap();
    let weights = CudaGaugeWeights::upload(&ctx, n).unwrap();
    let before = cuda_transfer_stats().gauge_ops;
    let gauged = cuda_column_gauge_phases::<f64>(&mut ctx, &raw, &weights)
        .and_then(|phases| phases.scale_left::<f64>(&mut ctx, &raw))
        .unwrap();
    assert_eq!(cuda_transfer_stats().gauge_ops - before, 15);
    let (raw, gauged) = (
        raw.download::<f64>(&ctx).unwrap(),
        gauged.download::<f64>(&ctx).unwrap(),
    );
    for (column, (raw, gauged)) in raw.chunks(n).zip(gauged.chunks(n)).enumerate() {
        let pivot = raw
            .iter()
            .copied()
            .reduce(|best, x| if best.abs() < x.abs() { x } else { best })
            .unwrap();
        let sign = if pivot < 0.0 { -1.0 } else { 1.0 };
        let expected: Vec<f64> = raw.iter().map(|x| sign * x).collect();
        assert_eq!(gauged, expected.as_slice(), "column {column}");
    }

    // Complex: the phase of each member's pivot is a unit complex number,
    // so each gauged column is `raw * conj(pivot / |pivot|)` to rounding and
    // its first largest entry becomes real and non-negative.
    let h = |a: f64, b: f64, e: f64, x: Complex64, y: Complex64, z: Complex64| {
        // Column-major Hermitian [[a, x, y], [x*, b, z], [y*, z*, e]].
        vec![
            c(a, 0.0),
            x.conj(),
            y.conj(),
            x,
            c(b, 0.0),
            z.conj(),
            y,
            z,
            c(e, 0.0),
        ]
    };
    let matrices = [
        h(2.0, 3.0, -1.0, c(-1.0, 0.5), c(0.5, -0.25), c(0.25, 1.0)),
        h(-4.0, 1.0, 0.5, c(0.5, 1.5), c(1.0, 0.0), c(-2.0, -0.5)),
    ]
    .concat();
    let src = CudaDenseStorage::upload_owned(&ctx, matrices).unwrap();
    let (_, raw) =
        cuda_eigh_region_batched::<Complex64>(&mut ctx, &src, 0, n, members, n * n).unwrap();
    let before = cuda_transfer_stats().gauge_ops;
    let gauged = cuda_column_gauge_phases::<Complex64>(&mut ctx, &raw, &weights)
        .and_then(|phases| phases.scale_left::<Complex64>(&mut ctx, &raw))
        .unwrap();
    assert_eq!(cuda_transfer_stats().gauge_ops - before, 16);
    let (raw, gauged) = (
        raw.download::<Complex64>(&ctx).unwrap(),
        gauged.download::<Complex64>(&ctx).unwrap(),
    );
    for (column, (raw, gauged)) in raw.chunks(n).zip(gauged.chunks(n)).enumerate() {
        let pivot = raw
            .iter()
            .copied()
            .reduce(|best, x| if best.norm() < x.norm() { x } else { best })
            .unwrap();
        let phase = pivot / pivot.norm();
        for (row, (raw, gauged)) in raw.iter().zip(gauged).enumerate() {
            let expected = raw * phase.conj();
            assert!(
                (gauged - expected).norm() <= 1e-14,
                "column {column} row {row}: {gauged} vs {expected}"
            );
        }
    }
}
