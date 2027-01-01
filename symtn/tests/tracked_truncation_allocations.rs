//! The payloads a tracked truncation allocates beyond the untracked one.

use symtn::sector::{charge, U1};
use symtn::{
    AdRuntime, DegeneracyPolicy, FactorizationAdTol, GradedSpace, HermitianTol, Tensor, Truncation,
};
use symtn_dense::CpuEngine;

use crate::counting_alloc;

const ORDER: usize = 96;

/// The full factors a tracked truncation keeps for its derivatives are the
/// ones it computed, not copies: beyond the untracked call it allocates the
/// spectrum as a dense payload, less than two full payloads in all.
#[test]
fn truncation_keeps_computed_factors() {
    let _serial = crate::counting_alloc::serial();
    let engine = &mut CpuEngine::serial();
    let leg = GradedSpace::new(U1, [(charge(0), ORDER)]).unwrap();
    let x: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&leg], [&leg], 7).unwrap();
    let adjoint = x.adjoint(engine).unwrap();
    let a = x.axpby(engine, 1.0, &adjoint, 1.0).unwrap();
    let cut = Truncation::rank(4);
    let tol = HermitianTol::DEFAULT;
    let payload = (ORDER * ORDER * size_of::<f64>()) as u64;

    let eigh = |engine: &mut CpuEngine| a.eigh_trunc(engine, &[0], &[1], tol, &cut).unwrap();
    let svd = |engine: &mut CpuEngine| a.svd_trunc(engine, &[0], &[1], &cut).unwrap();
    eigh(engine);
    svd(engine);
    let untracked = [
        counting_alloc::measure(|| eigh(engine)).1.bytes,
        counting_alloc::measure(|| svd(engine)).1.bytes,
    ];

    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(FactorizationAdTol {
        rank_atol: 1e-12,
        degeneracy_atol: 1e-12,
        gauge_atol: 1e-8,
        policy: DegeneracyPolicy::Strict,
    })
    .unwrap();
    let a = s.variable(&a).unwrap();
    a.eigh_trunc(s, &[0], &[1], tol, &cut).unwrap();
    a.svd_trunc(s, &[0], &[1], &cut).unwrap();
    let eigh = counting_alloc::measure(|| a.eigh_trunc(s, &[0], &[1], tol, &cut).unwrap());
    let svd = counting_alloc::measure(|| a.svd_trunc(s, &[0], &[1], &cut).unwrap());
    for (name, tracked, untracked) in [
        ("eigh_trunc", eigh.1.bytes, untracked[0]),
        ("svd_trunc", svd.1.bytes, untracked[1]),
    ] {
        assert!(tracked < untracked + 2 * payload, "{name}");
    }
}
