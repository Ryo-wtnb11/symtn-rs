//! Timing harness for the Host stacked contraction (copyC, Core, SwappedCore,
//! signed direct and dynamic source-twist routes) against the eager
//! per-member loop. Run with `cargo bench -p symtn --bench
//! contract_batch_timing`.
//!
//! Timings and caller-thread allocation counts are evidence, never a CI
//! threshold.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::Dest;
use symtn_core as sector_types;
#[path = "../tests/common/mod.rs"]
mod common;
#[path = "../../tests/support"]
mod support {
    use num_complex::{Complex32, Complex64};
    pub mod numerics;
}
use support::numerics;
#[macro_use]
#[allow(unused_macros)]
#[path = "../tests/contract_cases/mod.rs"]
mod contract_cases;
#[path = "../../tests/support/counting_alloc.rs"]
mod counting_alloc;

use contract_cases::{
    candidate_core_probes, fermion_u1, fermionic_twist_roles, fill, su2, su2_reordered, u1, Case,
};
use std::hint::black_box;
use std::time::{Duration, Instant};
use symtn::{StackedTensorMap, TensorMap};

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

fn measure<T>(f: impl FnOnce() -> T) -> (T, Duration, usize, usize) {
    let ((value, elapsed), allocs) = counting_alloc::measure(|| {
        let start = Instant::now();
        let value = f();
        (value, start.elapsed())
    });
    (value, elapsed, allocs.calls as usize, allocs.bytes as usize)
}

/// The median of 31 warm calls.
fn warm(mut f: impl FnMut()) -> (Duration, usize, usize) {
    f();
    let mut samples: Vec<_> = (0..31)
        .map(|_| {
            let (_, elapsed, calls, bytes) = measure(&mut f);
            (elapsed, calls, bytes)
        })
        .collect();
    samples.sort_by_key(|sample| sample.0);
    samples[15]
}

fn measure_case<R>(name: &str, case: &Case<R, f64>)
where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::error::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + symtn::sector::MultiplicityFreeRigidSymbols<Scalar = f64>
        + symtn::sector::CheckedFusionAlgebra
        + symtn::sector::SectorCodec,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    let spec = case.spec();
    for count in [1, 2, 17] {
        let lhs = StackedTensorMap::pack(&vec![&case.lhs; count]).unwrap();
        let rhs = StackedTensorMap::pack(&vec![&case.rhs; count]).unwrap();
        symtn::scratch::trim(engine);
        let (mut dst, cold, cold_calls, cold_bytes) =
            measure(|| lhs.contract(engine, &rhs, spec).unwrap());
        let owned = warm(|| {
            black_box(lhs.contract(engine, &rhs, spec).unwrap());
        });
        let into = warm(|| {
            lhs.contract_into(engine, &rhs, spec, Dest::overwrite(&mut dst))
                .unwrap()
        });
        let retained = symtn::scratch::engine_stats(engine).retained_bytes;
        let eager = warm(|| {
            for _ in 0..count {
                black_box(case.lhs.contract(engine, &case.rhs, spec).unwrap());
            }
        });
        eprintln!(
            "{name} B={count}: cold ({cold:?}, {cold_calls}, {cold_bytes}); contract warm median {owned:?}; contract_into {into:?}; eager loop {eager:?}; engine retains {retained} bytes"
        );
    }
}

fn main() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let v = u1(&[(0, 2), (1, 2)]);
    measure_case(
        "CopyC",
        &Case {
            name: "copyC",
            lhs: TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 3).unwrap(),
            rhs: TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 4).unwrap(),
            lhs_axes: vec![2, 3],
            rhs_axes: vec![0, 1],
            output_axes: vec![1, 0, 2, 3],
            dense: false,
        },
    );
    measure_case("SU(2) reordered", &su2_reordered::<f64>(engine));
    let swapped = candidate_core_probes::<_, f64>(engine, &su2())
        .into_iter()
        .find(|(case, _)| case.name == "C2")
        .unwrap()
        .0;
    measure_case("SwappedCore", &swapped);
    let v = fermion_u1();
    let dual = v.dual().unwrap();
    measure_case(
        "SignedDirect",
        &Case {
            name: "signed direct fZ2xU1",
            lhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&v], [&dual], fill(201)).unwrap(),
            rhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&dual], [&v], fill(202)).unwrap(),
            lhs_axes: vec![1],
            rhs_axes: vec![0],
            output_axes: vec![0, 1],
            dense: false,
        },
    );
    let twisted = fermionic_twist_roles::<_, f64>(engine, &v, ["A", "canonical", "B", "both"], 71)
        .into_iter()
        .next()
        .unwrap();
    measure_case("DynamicSourceTwist", &twisted);
}
