//! Allocation contracts of the Host Core and CopyC routes, of one tensor
//! (`TensorMap::contract_into`) and of a stack
//! (`StackedTensorMap::{contract, compose, contract_into}` at B = 1, 17), on
//! one thread:
//!
//! - a warm stacked `contract_into` allocates nothing, at B = 1 and B = 17;
//! - a warm stacked `contract` or `compose` allocates its output payload and
//!   nothing else that grows with B;
//! - no warm call builds a GEMM plan (the geometry-plan cache's misses do not
//!   move);
//! - a warm owned call, eager or stacked, allocates the same calls and bytes
//!   besides its payload whatever the number of blocks: it stages nothing;
//! - a warm eager call, and a stacked call on an engine without scratch, cost
//!   per call, not per block: a larger structure of the same family (more
//!   sectors, so more blocks) adds fewer allocation calls than it adds blocks;
//! - an engine reports all of a stack's scratch, which grows with B by the
//!   CopyC temporary alone, and keeps no more than its limit;
//! - an eager complex CopyC call takes its output-sized scratch zeroed from
//!   the allocator, never from an element loop;
//!
//! Exact counts are printed, not pinned: they move with platform and
//! dependency internals. The blocks stay small enough that the dense
//! provider's GEMM needs no packing buffer of its own: on targets without
//! AVX2, tcontract's faer route allocates one per large GEMM, which no
//! scratch of symtn can own.

use std::sync::Arc;
use symtn::Dest;

use symtn::cache::StructureCacheKind;
use symtn::sector::{charge, U1FusionRule};
use symtn::{ContractSpec, GradedSpace, StackedTensorMap, TensorMap};

use crate::counting_alloc;
use crate::counting_alloc::calls;

fn plan_builds() -> u64 {
    symtn::cache::stats()
        .into_iter()
        .find(|info| info.kind() == StructureCacheKind::GemmPlans)
        .unwrap()
        .misses()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Row {
    /// Coupled-sector blocks of the output (one core GEMM each), the size
    /// the scaling check compares.
    blocks: usize,
    eager_warm: u64,
    /// Calls, and bytes besides the output payload, of a warm eager owned
    /// contraction and composition.
    eager_owned: [(u64, u64); 2],
    member1_cold: u64,
    member1_warm: u64,
    member17_cold: u64,
    member17_warm: u64,
    /// Calls, and bytes besides the output payload, of a warm owned
    /// contraction and composition at B = 1 and 17.
    owned: [[(u64, u64); 2]; 2],
    /// GEMM plans built by the warm eager and warm member calls.
    warm_plan_builds: u64,
    /// The engine's reported scratch and the bytes its release frees, at
    /// B = 1 and 17, less what an eager call's scratch frees unreported.
    retained: [usize; 2],
    freed: [u64; 2],
    /// How much more scratch the engine keeps at B = 170 than at B = 17, and
    /// one output payload.
    retained_growth: usize,
    payload: usize,
}

/// `v` has U(1) charges `-reach..=reach` (degeneracies 4, 3, 4 on the
/// charges up to one, 1 beyond) and the contracted `w` charges
/// `1 - reach..=reach` (degeneracy 4 on charge 0, 2 on 1, 1 beyond), so the
/// core's GEMM count grows with `reach`.
fn row(codomain: &[usize], reach: i32) -> Row {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::new(
        Arc::clone(&rule),
        (-reach..=reach).map(|q| {
            let degeneracy = match q.abs() {
                0 => 3,
                1 => 4,
                _ => 1,
            };
            (charge(q.into()), degeneracy)
        }),
    )
    .unwrap();
    let w = GradedSpace::new(
        rule,
        (1 - reach..=reach).map(|q| {
            let degeneracy = match q {
                0 => 4,
                1 => 2,
                _ => 1,
            };
            (charge(q.into()), degeneracy)
        }),
    )
    .unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&w], 5).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(engine, [&w], [&v], 6).unwrap();
    let spec = ContractSpec::new(&[2], &[0], codomain, &[2]);
    let mut out = a.contract(engine, &b, spec).unwrap();
    a.contract_into(engine, &b, spec, Dest::overwrite(&mut out))
        .unwrap();
    let mut builds = plan_builds();
    let eager_warm = calls(|| {
        a.contract_into(engine, &b, spec, Dest::overwrite(&mut out))
            .unwrap()
    });
    let mut warm_plan_builds = plan_builds() - builds;
    let eager_owned = [true, false].map(|contract| {
        let mut run = || {
            if contract {
                a.contract(engine, &b, spec)
            } else {
                a.compose(engine, &b)
            }
            .unwrap()
        };
        run();
        let (output, allocs) = counting_alloc::measure(run);
        let payload = std::mem::size_of_val(output.dense_data().unwrap());
        (allocs.calls, allocs.bytes - payload as u64)
    });
    // The engine's own bookkeeping, which it frees but does not report.
    let retained = symtn::scratch::engine_stats(engine).retained_bytes;
    let ((), trimmed) = counting_alloc::measure(|| symtn::scratch::trim(engine));
    let unreported = trimmed.freed_bytes - retained as u64;

    let mut member = |members: usize| {
        let lhs = StackedTensorMap::pack(&vec![&a; members]).unwrap();
        let rhs = StackedTensorMap::pack(&vec![&b; members]).unwrap();
        let mut dst = lhs.contract(engine, &rhs, spec).unwrap();
        // The same call first fills the process-wide caches, so the cold call
        // below measures only what an engine without scratch allocates. An
        // owned call does not plan the blocks without a source, and how many
        // plans they take follows the host's cache size.
        lhs.contract_into(engine, &rhs, spec, Dest::overwrite(&mut dst))
            .unwrap();
        symtn::scratch::trim(engine);
        let mut into = |engine: &mut symtn_dense::CpuEngine| {
            calls(|| {
                lhs.contract_into(engine, &rhs, spec, Dest::overwrite(&mut dst))
                    .unwrap()
            })
        };
        builds = plan_builds();
        let cold = into(engine);
        let warm = into(engine);
        let payload = std::mem::size_of_val(out.dense_data().unwrap()) * members;
        let owned = [true, false].map(|contract| {
            let run = |engine: &mut symtn_dense::CpuEngine| {
                if contract {
                    lhs.contract(engine, &rhs, spec)
                } else {
                    lhs.compose(engine, &rhs)
                }
                .unwrap()
            };
            run(engine);
            let builds = plan_builds();
            let (output, allocs) = counting_alloc::measure(|| run(engine));
            assert_eq!(plan_builds(), builds, "a warm owned call built a plan");
            assert_eq!(output.len(), members);
            (allocs.calls, allocs.bytes - payload as u64)
        });
        warm_plan_builds += plan_builds() - builds;
        let retained = symtn::scratch::engine_stats(engine).retained_bytes;
        let ((), dropped) = counting_alloc::measure(|| symtn::scratch::trim(engine));
        (
            cold,
            warm,
            owned,
            retained,
            dropped.freed_bytes - unreported,
        )
    };
    let (member1_cold, member1_warm, owned1, retained, freed) = member(1);
    let (member17_cold, member17_warm, owned17, retained17, freed17) = member(17);
    let (.., retained170, _) = member(170);
    Row {
        blocks: out.blocks().unwrap().len(),
        eager_warm,
        eager_owned,
        member1_cold,
        member1_warm,
        member17_cold,
        member17_warm,
        owned: [owned1, owned17],
        warm_plan_builds,
        retained: [retained, retained17],
        freed: [freed, freed17],
        retained_growth: retained170 - retained17,
        payload: std::mem::size_of_val(out.dense_data().unwrap()),
    }
}

#[test]
fn core_and_copy_c_route_allocations_follow_their_contracts() {
    let _serial = crate::counting_alloc::serial();
    for (name, codomain) in [("core", [0, 1]), ("copyC", [1, 0])] {
        let (small, large) = (row(&codomain, 1), row(&codomain, 6));
        eprintln!("{name}: small {small:?}\n{name}: large {large:?}");
        assert!(large.blocks > small.blocks, "{name}: premise");
        for row in [small, large] {
            // What: a warm stacked `contract_into` allocates nothing, and an
            // owned one the same besides its payload at every B; no warm call
            // builds a GEMM plan; the engine reports every byte of
            // the scratch.
            assert_eq!(
                (row.member1_warm, row.member17_warm),
                (0, 0),
                "{name}: {row:?}"
            );
            assert_eq!(row.owned[0], row.owned[1], "{name}: {row:?}");
            assert_eq!(row.warm_plan_builds, 0, "{name}: {row:?}");
            // What: the core writes the output in place, and CopyC keeps one
            // temporary of it per member; nothing else kept depends on B.
            let temporaries = if name == "core" { 0 } else { 170 - 17 };
            assert_eq!(
                row.retained_growth,
                temporaries * row.payload,
                "{name}: {row:?}"
            );
            for (freed, retained) in row.freed.into_iter().zip(row.retained) {
                assert!(freed as usize <= retained, "{name}: {row:?}");
            }
        }
        // What: a warm owned call allocates per call, not per block.
        assert_eq!(small.eager_owned, large.eager_owned, "{name}");
        assert_eq!(small.owned, large.owned, "{name}");
        // What: the warm eager call and the cold stacked calls cost per
        // call, not per block (amortized growth of reused buffers may add a
        // few calls).
        let added = large.blocks - small.blocks;
        for (what, small, large) in [
            ("eager warm", small.eager_warm, large.eager_warm),
            ("member1 cold", small.member1_cold, large.member1_cold),
            ("member17 cold", small.member17_cold, large.member17_cold),
        ] {
            assert!(
                large.saturating_sub(small) < added as u64,
                "{name}: {what} grows with the block count: {small} -> {large} calls for {added} added blocks"
            );
        }
    }
}

#[test]
fn stacked_scratch_over_the_limit_is_shed_and_the_call_stays_right() {
    use std::num::NonZeroUsize;
    use tenferro_runtime::ExecutionEngine;
    // What: the CopyC temporary of a stack grows with B; under a limit it
    // exceeds, the engine sheds it and keeps no more
    // than the limit, and every call returns the unlimited engine's values.
    let _serial = crate::counting_alloc::serial();
    let free = &mut symtn_dense::CpuEngine::serial();
    let v = GradedSpace::new(U1FusionRule, [(charge(-1), 4), (charge(0), 5)]).unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(free, [&v, &v], [&v], 5).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(free, [&v], [&v], 6).unwrap();
    let lhs = StackedTensorMap::pack(&vec![&a; 256]).unwrap();
    let rhs = StackedTensorMap::pack(&vec![&b; 256]).unwrap();
    let spec = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let expected = lhs.contract(free, &rhs, spec).unwrap();
    let limit = symtn::scratch::engine_stats(free).retained_bytes / 2;

    let engine = &mut symtn_dense::CpuEngine::serial();
    let mut store = engine.take_extension_caches();
    store.set_limits(
        store
            .limits()
            .with_max_retained_bytes(NonZeroUsize::new(limit).unwrap()),
    );
    engine.restore_extension_caches(store);
    for call in 0..3 {
        let output = lhs.contract(engine, &rhs, spec).unwrap();
        for member in [0, 255] {
            assert_eq!(
                output.member(free, member).unwrap().dense_data().unwrap(),
                expected.member(free, member).unwrap().dense_data().unwrap(),
                "call {call} member {member}"
            );
        }
        let stats = symtn::scratch::engine_stats(engine);
        assert!(stats.retained_bytes <= limit, "call {call}: {stats:?}");
        assert_eq!(stats.shed_checkins, call + 1, "{stats:?}");
        assert_eq!(stats.dropped_checkins, 0, "{stats:?}");
    }
}

#[test]
fn eager_complex_copy_c_scratch_is_allocator_zeroed() {
    // What: std's `vec![zero; len]` reaches `alloc_zeroed` only for real
    // scalars; a `Complex64` scratch filled element by element would show up
    // here as an output-sized allocation that is not zeroed.
    use num_complex::Complex64;
    let _serial = crate::counting_alloc::serial();
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::new(
        Arc::clone(&rule),
        [(charge(-1), 5), (charge(0), 7), (charge(1), 6)],
    )
    .unwrap();
    let w = GradedSpace::new(rule, [(charge(0), 4), (charge(1), 3)]).unwrap();
    let a = TensorMap::<_, Complex64>::rand_with_seed(engine, [&v, &v], [&w], 5).unwrap();
    let b = TensorMap::<_, Complex64>::rand_with_seed(engine, [&w], [&v], 6).unwrap();
    // The swapped codomain is a CopyC route: the core writes a default-layout
    // temporary of the output's size, then permutes it into `out`.
    let spec = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let mut out = a.contract(engine, &b, spec).unwrap();
    let out_bytes = std::mem::size_of_val(out.dense_data().unwrap());
    a.contract_into(engine, &b, spec, Dest::overwrite(&mut out))
        .unwrap();
    let into = |engine: &mut symtn_dense::CpuEngine, out: &mut TensorMap<_, Complex64>| {
        counting_alloc::measure_matching(out_bytes..=out_bytes, || {
            a.contract_into(engine, &b, spec, Dest::overwrite(out))
                .unwrap()
        })
        .1
    };
    // The engine keeps the temporary; released, the next call allocates it.
    symtn::scratch::trim(engine);
    let cold = into(engine, &mut out);
    assert!(cold.matched_calls >= 1, "premise: cold scratch {cold:?}");
    assert_eq!(cold.matched_zeroed_calls, cold.matched_calls, "{cold:?}");
    // What: warm, the kept temporary is reused.
    assert_eq!(into(engine, &mut out).matched_calls, 0);
}
