//! Standalone ops driven from many threads at once, each on its own engine:
//! the process-wide structure and plan stores are all the threads share, and
//! every result must be BIT-identical to the single-threaded reference.

use crate::su2::{su2_irrep, su2_rule, Su2Rule};
use std::sync::Arc;
use std::thread;
use symtn::typed::ContractSpec;

use symtn::typed::{GradedSpace, TensorMap};

fn space() -> GradedSpace<Su2Rule> {
    GradedSpace::new(
        su2_rule(),
        [(su2_irrep(0), 3), (su2_irrep(1), 2), (su2_irrep(2), 1)],
    )
    .unwrap()
}

/// A rank-4 contract, a permute, and a factorization on freshly seeded
/// operands; returns (contract norm, first singular value) as a deterministic
/// fingerprint of the results.
fn work(seed: u64) -> (f64, f64) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let v = space();
    let a: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v, &v], [&v, &v], seed).unwrap();
    let b: TensorMap<_, f64> =
        TensorMap::rand_with_seed(engine, [&v, &v], [&v, &v], seed + 1).unwrap();
    let c = a
        .contract(
            engine,
            &b,
            ContractSpec::new(&[2, 3], &[0, 1], &[0, 1], &[2, 3]),
        )
        .unwrap();
    let p = c.permute(engine, &[1, 0], &[3, 2]).unwrap();
    let s = p.svd_vals(engine, &[0, 1], &[2, 3]).unwrap();
    let first = s
        .first()
        .and_then(|spec| spec.values.first().copied())
        .unwrap();
    (c.norm(engine).unwrap(), first)
}

#[test]
fn concurrent_ops_match_serial_bit_for_bit() {
    let _serial = crate::counting_alloc::serial();

    // Single-threaded references, one per distinct seed.
    let seeds: Vec<u64> = (0..8).map(|t| 100 + t * 2).collect();
    let refs: Vec<(f64, f64)> = seeds.iter().map(|&s| work(s)).collect();

    // Same ops from 8 threads, each looping so the shared stores see contention.
    let refs = Arc::new(refs);
    let seeds = Arc::new(seeds);
    let handles: Vec<_> = (0..8usize)
        .map(|t| {
            let refs = Arc::clone(&refs);
            let seeds = Arc::clone(&seeds);
            thread::spawn(move || {
                for _ in 0..64 {
                    let got = work(seeds[t]);
                    assert_eq!(
                        got, refs[t],
                        "thread {t}: concurrent op result diverged from the serial reference"
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}
