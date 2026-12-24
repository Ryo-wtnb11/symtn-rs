//! Allocation contract of the Host `EighFullPlan`: a warm call allocates the
//! same whatever the member count. The allocation target shares one counting
//! allocator; every dense kernel runs on the caller thread, so the counter
//! sees all of them.

use crate::prepared;

use std::hint::black_box;
use symtn::{EighFullPlan, HermitianTol, StackedTensorMap};

use prepared::eigh::hermitian_members;
use prepared::u1_legs;

use crate::counting_alloc;

/// Allocation calls and bytes of one warm `execute` over `count` members.
fn warm(count: usize) -> (u64, u64) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (leg, _) = u1_legs();
    let stack = StackedTensorMap::pack(&hermitian_members(&[&leg, &leg], count, 5)).unwrap();
    let plan = EighFullPlan::new(engine, &stack, &[0, 1], &[2, 3], HermitianTol::DEFAULT).unwrap();
    let mut workspace = plan.workspace().unwrap();
    plan.execute(engine, &stack, &mut workspace).unwrap();
    plan.execute(engine, &stack, &mut workspace).unwrap();
    let ((), allocs) = counting_alloc::measure(|| {
        black_box(plan.execute(engine, &stack, &mut workspace).unwrap());
    });
    (allocs.calls, allocs.bytes)
}

#[test]
fn warm_allocations_do_not_grow_with_members() {
    let _serial = crate::counting_alloc::serial();
    assert_eq!(warm(2), warm(8), "(calls, bytes) at B = 2 and B = 8");
}
