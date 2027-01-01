use std::num::NonZeroUsize;

use num_complex::Complex64;
use tenferro_runtime::{ExecutionEngine, ExtensionCacheLimits};

use super::super::{clear, retained_bytes};
use super::*;
use crate::CpuEngine;

/// The bound and the cap of these tests, in bytes.
const ABOVE: usize = 800;
const MOST: usize = 8000;

fn take<D: Copy + Send + 'static>(engine: &mut CpuEngine, len: usize) -> Vec<D> {
    take_block_above(engine, len, ABOVE, MOST)
}

fn home<D>(engine: &mut CpuEngine, block: &Vec<D>) -> Option<BlockHome> {
    block_home_above::<D>(engine, block.capacity(), ABOVE)
}

/// What the drop of a result does.
fn give<D: Copy + Send + 'static>(engine: &mut CpuEngine, block: Vec<D>) {
    if let Some(home) = home(engine, &block) {
        home.give(block);
    }
}

fn kept_bytes(engine: &mut CpuEngine) -> usize {
    store::with_store(engine, |s, _| store::shelf(s))
        .flatten()
        .map_or(0, |shelf| shelf.bytes())
}

fn set_byte_limit(engine: &mut CpuEngine, bytes: usize) {
    let mut store = engine.take_extension_caches();
    let limit = NonZeroUsize::new(bytes).unwrap();
    store.set_limits(ExtensionCacheLimits::default().with_max_retained_bytes(limit));
    engine.restore_extension_caches(store);
}

#[test]
fn reused_above_the_bound_only() {
    let engine = &mut CpuEngine::serial();
    let small = take::<f64>(engine, 100);
    assert!(home(engine, &small).is_none());
    assert_eq!(retained_bytes(engine), 0);

    let mut large = take::<f64>(engine, 101);
    large.push(7.0);
    let address = large.as_ptr();
    give(engine, large);
    assert!(home(engine, &small).is_none());
    assert_eq!(kept_bytes(engine), 808);
    let again = take::<f64>(engine, 101);
    assert_eq!((again.as_ptr(), again.len()), (address, 0));
    assert_eq!(kept_bytes(engine), 0);
}

/// A kept block serves requests of its own element type that leave at most an
/// eighth of the request unused.
#[test]
fn unfit_block_not_served() {
    let engine = &mut CpuEngine::serial();
    let block = take::<f64>(engine, 180);
    give(engine, block);
    let _ = take::<f64>(engine, 181);
    let _ = take::<f64>(engine, 159);
    let _ = take::<i64>(engine, 180);
    assert_eq!(kept_bytes(engine), 1440);
    assert_eq!(take::<f64>(engine, 160).capacity(), 180);
}

#[test]
fn cap_holds_over_all_types() {
    let engine = &mut CpuEngine::serial();
    let (first, second) = (take::<f64>(engine, 500), take::<Complex64>(engine, 200));
    let third = take::<f32>(engine, 250);
    let oversized = take::<f64>(engine, 1001);
    give(engine, first);
    give(engine, second);
    assert_eq!(kept_bytes(engine), 7200);
    give(engine, oversized);
    assert_eq!(kept_bytes(engine), 7200);
    // The oldest block goes.
    give(engine, third);
    assert_eq!(kept_bytes(engine), 4200);
}

/// Under a caller's byte limit the blocks get what the kept scratch leaves, as
/// of the latest large result.
#[test]
fn caller_limit_wins() {
    let engine = &mut CpuEngine::serial();
    set_byte_limit(engine, 4000);
    for block in [take::<f64>(engine, 200), take::<f64>(engine, 200)] {
        give(engine, block);
    }
    assert_eq!(kept_bytes(engine), 3200);
    super::super::checkin(
        engine,
        vec![0_u8; 1500],
        Vec::capacity,
        Vec::capacity,
        |_, _| {},
    );
    let block = take::<f64>(engine, 200);
    give(engine, block);
    assert_eq!(kept_bytes(engine), 1600);
    assert!(retained_bytes(engine) <= 4000);
    assert!(super::super::checkout::<Vec<u8>>(engine).is_some());
}

/// Scratch that raises an automatic limit to exactly its own need takes no
/// room from the blocks.
#[test]
fn raised_limit_keeps_blocks() {
    let engine = &mut CpuEngine::serial();
    let block = take::<f64>(engine, 200);
    give(engine, block);
    super::super::checkin(engine, 0_u8, |_| 1 << 30, |_| 1 << 30, |_, _| {});
    assert!(super::super::checkout::<u8>(engine).is_some());
    let other = take::<f64>(engine, 300);
    give(engine, other);
    assert_eq!(kept_bytes(engine), 4000);
}

#[test]
fn clear_frees_blocks_and_cuts_homes() {
    let engine = &mut CpuEngine::serial();
    let (kept, alive) = (take::<f64>(engine, 200), take::<f64>(engine, 200));
    let old = home(engine, &alive).unwrap();
    give(engine, kept);
    clear(engine);
    assert_eq!(retained_bytes(engine), 0);
    assert!(old.0.upgrade().is_none());
    old.give(alive);
    assert_eq!(retained_bytes(engine), 0);
}

#[test]
fn block_outlives_engine() {
    let mut engine = CpuEngine::serial();
    let block = take::<f64>(&mut engine, 200);
    let home = home(&mut engine, &block).unwrap();
    drop(engine);
    assert!(home.0.upgrade().is_none());
    home.give(block);
}

/// Also through a lock that a panicking thread poisoned.
#[test]
fn returned_from_another_thread() {
    let engine = &mut CpuEngine::serial();
    let block = take::<f64>(engine, 200);
    let home = home(engine, &block).unwrap();
    let shelf = home.0.upgrade().unwrap();
    std::thread::spawn(move || {
        let _guard = shelf.lock();
        panic!("poisons the lock");
    })
    .join()
    .unwrap_err();
    std::thread::spawn(move || home.give(block)).join().unwrap();
    assert_eq!(kept_bytes(engine), 1600);
}
