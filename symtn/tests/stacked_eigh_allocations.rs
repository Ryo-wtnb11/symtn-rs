//! Allocation contract of a stacked Host `eigh_full`, `eigh_vals`, `pinv` and
//! `diagview` on a warm serial engine: neither the member count nor members times
//! sectors adds an allocation, and the engine's limit bounds the scratch it keeps. The
//! allocation target shares one counting allocator; every dense kernel runs
//! on the caller thread, so the counter sees all of them.

use std::hint::black_box;
use std::num::NonZeroUsize;

use symtn::error::BatchError;
use symtn::sector::{charge, U1};
use symtn::{CpuEngine, Eigh, GradedSpace, HermitianTol, StackedTensor, Tensor};
use tenferro_runtime::ExecutionEngine;

use crate::counting_alloc;
use crate::prepared::eigh::hermitian_members;
use crate::prepared::u1_legs;

type Stack = StackedTensor<U1, f64>;

fn stack(count: usize) -> Stack {
    let (leg, _) = u1_legs();
    StackedTensor::pack(&hermitian_members(&[&leg, &leg], count, 5)).unwrap()
}

fn factors(engine: &mut CpuEngine, stack: &Stack) -> Eigh<Stack, Stack> {
    stack
        .eigh_full(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap()
}

/// `(calls, bytes beyond the output payloads)` of one warm `eigh_full` over
/// `count` members, and the calls of `diagview` of its `d` and of `eigh_vals`.
fn warm(count: usize) -> (u64, u64, [u64; 2]) {
    let engine = &mut CpuEngine::serial();
    let stack = stack(count);
    let Eigh { d, v } = factors(engine, &stack);
    let payload = |stack: &Stack| {
        let member = stack.member(&mut CpuEngine::serial(), 0).unwrap();
        (count * std::mem::size_of_val(member.dense_data().unwrap())) as u64
    };
    let output = payload(&d) + payload(&v);
    let (_, eigh) = counting_alloc::measure(|| black_box(factors(engine, &stack)));
    let (_, view) = counting_alloc::measure(|| black_box(d.diagview(engine).unwrap()));
    let mut values = || {
        stack
            .eigh_vals(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
            .unwrap()
    };
    let (_, values) = counting_alloc::measure(|| black_box(values()));
    (eigh.calls, eigh.bytes - output, [view.calls, values.calls])
}

#[test]
fn warm_allocations_do_not_grow_with_members() {
    let _serial = counting_alloc::serial();
    assert_eq!(
        warm(2),
        warm(8),
        "(calls, bytes beyond the outputs, diagview and eigh_vals calls) at B = 2 and B = 8"
    );
}

/// The factors that `pinv` keeps until its products grow with the members;
/// the number of allocations does not.
#[test]
fn warm_pinv_calls_do_not_grow_with_members() {
    let _serial = counting_alloc::serial();
    let calls = [2, 8, 64].map(|count| {
        let engine = &mut CpuEngine::serial();
        let stack = stack(count);
        let mut pinv = || stack.pinv(engine, &[0, 1], &[2, 3], 1e-12).unwrap();
        pinv();
        counting_alloc::measure(|| black_box(pinv())).1.calls
    });
    assert_eq!(calls, [calls[0]; 3], "calls at B = 2, 8 and 64");
}

#[test]
fn an_engine_limit_below_the_scratch_sheds_it() {
    let _serial = crate::counting_alloc::serial();
    let free = &mut CpuEngine::serial();
    let stack = stack(8);
    let expected = factors(free, &stack);
    let limit = symtn::scratch::engine_stats(free).retained_bytes / 2;

    let engine = &mut CpuEngine::serial();
    let mut store = engine.take_extension_caches();
    store.set_limits(
        store
            .limits()
            .with_max_retained_bytes(NonZeroUsize::new(limit).unwrap()),
    );
    engine.restore_extension_caches(store);
    for call in 0..2 {
        let output = factors(engine, &stack);
        for member in 0..8 {
            for (got, want) in [(&output.d, &expected.d), (&output.v, &expected.v)] {
                assert_eq!(
                    got.member(free, member).unwrap().dense_data().unwrap(),
                    want.member(free, member).unwrap().dense_data().unwrap()
                );
            }
        }
        let stats = symtn::scratch::engine_stats(engine);
        assert!(stats.retained_bytes <= limit, "call {call}: {stats:?}");
        assert_eq!(stats.shed_checkins, call + 1, "{stats:?}");
    }
}

/// Both members `x [[1, 1], [1, 1]]`; at `x = f64::MAX / 1.5` the eigenvalue
/// `2 x` overflows, which rejects the member after the solve, with the
/// scratch in use.
#[test]
fn a_rejected_call_keeps_the_scratch() {
    let _serial = crate::counting_alloc::serial();
    let engine = &mut CpuEngine::serial();
    let leg = GradedSpace::new(U1, [(charge(0), 2)]).unwrap();
    let mut stack = |x: f64| {
        let member = Tensor::<_, f64>::from_subblock_fn(engine, [&leg], [&leg], |_, _| x).unwrap();
        StackedTensor::pack(&[member.clone(), member]).unwrap()
    };
    let (good, bad) = (stack(1.0), stack(f64::MAX / 1.5));
    let solve = |engine: &mut CpuEngine, stack: &Stack| {
        stack.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)
    };
    let kept = |engine: &mut CpuEngine| {
        let stats = symtn::scratch::engine_stats(engine);
        (stats.retained_bytes, stats.cold_checkouts)
    };
    solve(engine, &good).unwrap();
    let before = kept(engine);
    assert!(matches!(
        solve(engine, &bad),
        Err(BatchError::MemberRejected { .. })
    ));
    assert_eq!(kept(engine), before, "(retained bytes, cold checkouts)");
}
