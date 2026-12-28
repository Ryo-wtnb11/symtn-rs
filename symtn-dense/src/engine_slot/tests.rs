use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey, ExtensionCacheLimits};

use super::store::slot_charge;
use crate::CpuEngine;

thread_local! {
    static AFTER_ADMISSION: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Runs the hook a test installed, between check-in's admission and its
/// insertion.
pub(crate) fn after_admission() {
    if let Some(hook) = AFTER_ADMISSION.with(|cell| cell.borrow_mut().take()) {
        hook();
    }
}

type Value = Vec<u8>;

fn charge(value: &Value) -> usize {
    value.capacity()
}

fn value(bytes: usize) -> Value {
    Vec::with_capacity(bytes)
}

/// The store charge of a slot holding `value` (of an empty slot for `None`).
fn charged(value: Option<&Value>) -> usize {
    slot_charge(value, charge)
}

const FOREIGN: ExtensionCacheKey = ExtensionCacheKey::new("test.foreign.v1", "entry", 0);

fn set_limits(engine: &mut CpuEngine, limits: ExtensionCacheLimits) {
    let mut store = engine.take_extension_caches();
    store.set_limits(limits);
    engine.restore_extension_caches(store);
}

fn byte_limit(bytes: usize) -> ExtensionCacheLimits {
    ExtensionCacheLimits::default().with_max_retained_bytes(NonZeroUsize::new(bytes).unwrap())
}

fn put_foreign(engine: &mut CpuEngine, bytes: usize) {
    let mut store = engine.take_extension_caches();
    store.put(FOREIGN, (), bytes);
    engine.restore_extension_caches(store);
}

fn has_foreign(engine: &mut CpuEngine) -> bool {
    let mut store = engine.take_extension_caches();
    let present = store.get::<()>(&FOREIGN).is_some();
    engine.restore_extension_caches(store);
    present
}

fn kept_len(engine: &mut CpuEngine) -> Option<usize> {
    let kept = super::checkout::<Value>(engine);
    let len = kept.as_ref().map(Vec::capacity);
    if let Some(kept) = kept {
        super::checkin(engine, kept, charge, charge, |_, _| {});
    }
    len
}

#[test]
fn checkout_leaves_an_empty_slot_charged_its_fixed_allocation() {
    let engine = &mut CpuEngine::serial();
    assert_eq!(super::retained_bytes(engine), 0);
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    assert_eq!(super::retained_bytes(engine), charged(Some(&value(64))));
    assert_eq!(
        super::checkout::<Value>(engine).map(|v| v.capacity()),
        Some(64)
    );
    assert_eq!(super::retained_bytes(engine), charged(None));
    assert!(super::checkout::<Value>(engine).is_none());
    super::clear(engine);
    assert_eq!(super::retained_bytes(engine), 0);
}

#[test]
fn a_nested_checkin_is_replaced_by_the_outer_one() {
    let engine = &mut CpuEngine::serial();
    super::checkin(engine, value(8), charge, charge, |_, _| {});
    let outer = super::checkout::<Value>(engine).unwrap();
    // An inner call finds the slot empty, uses its own value, and checks in
    // first; the outer check-in replaces it.
    assert!(super::checkout::<Value>(engine).is_none());
    super::checkin(engine, value(32), charge, charge, |_, _| {});
    super::checkin(engine, outer, charge, charge, |_, _| {});
    assert_eq!(kept_len(engine), Some(8));
    assert_eq!(super::retained_bytes(engine), charged(Some(&value(8))));
}

/// Purpose: different payload types coexist without consuming each other's slot.
#[test]
fn distinct_payload_types_keep_independent_slots() {
    let engine = &mut CpuEngine::serial();
    let first = value(64);
    let second = 7u16;
    let expected = charged(Some(&first)) + slot_charge(Some(&second), |_| 0);
    super::checkin(engine, first, charge, charge, |_, _| {});
    assert!(super::checkout::<u16>(engine).is_none());
    super::checkin(engine, second, |_| 0, |_| 0, |_, _| {});
    assert_eq!(super::retained_bytes(engine), expected);
    assert_eq!(super::checkout::<u16>(engine), Some(second));
    assert_eq!(kept_len(engine), Some(64));
}

/// Purpose: clearing the family drops every payload type while preserving foreign entries.
#[test]
fn clear_removes_all_payload_types_and_keeps_foreign_entries() {
    let engine = &mut CpuEngine::serial();
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    super::checkin(engine, 7u16, |_| 0, |_| 0, |_, _| {});
    put_foreign(engine, 1);
    super::clear(engine);
    assert_eq!(super::retained_bytes(engine), 0);
    assert!(super::checkout::<Value>(engine).is_none());
    assert!(super::checkout::<u16>(engine).is_none());
    assert!(has_foreign(engine));
}

#[test]
fn foreign_reporter_panic_during_checkin_keeps_the_engine_store() {
    let engine = &mut CpuEngine::serial();
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let mut store = engine.take_extension_caches();
    // The store reads the report once while inserting it; the next read is
    // check-in's preflight.
    store.put_with_retained_bytes(FOREIGN, (), move |_: &()| {
        if seen.fetch_add(1, Ordering::SeqCst) == 1 {
            panic!("foreign reporter");
        }
        1
    });
    engine.restore_extension_caches(store);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::checkin(engine, value(16), charge, charge, |_, _| {});
    }));
    assert!(unwound.is_err());
    assert!(has_foreign(engine));
    super::checkin(engine, value(16), charge, charge, |_, _| {});
    assert_eq!(kept_len(engine), Some(16));
}

#[test]
fn checkin_admission_never_evicts_a_foreign_entry() {
    let candidate = charged(Some(&value(64)));

    // (a) A byte budget the foreign entry already fills.
    let engine = &mut CpuEngine::serial();
    set_limits(engine, byte_limit(candidate));
    put_foreign(engine, 1);
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    assert!(has_foreign(engine), "a: foreign entry kept");
    assert_eq!(kept_len(engine), None, "a: candidate dropped");

    // (b) Byte room, but no entry left.
    let engine = &mut CpuEngine::serial();
    set_limits(
        engine,
        ExtensionCacheLimits::new(NonZeroUsize::MIN)
            .with_max_retained_bytes(NonZeroUsize::new(candidate * 4).unwrap()),
    );
    put_foreign(engine, 1);
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    assert!(has_foreign(engine), "b: foreign entry kept");
    assert_eq!(kept_len(engine), None, "b: candidate dropped");

    // (c) No entry left at the automatic limit: nothing to raise it for.
    let engine = &mut CpuEngine::serial();
    set_limits(engine, ExtensionCacheLimits::new(NonZeroUsize::MIN));
    put_foreign(engine, 1);
    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    assert!(has_foreign(engine), "c: foreign entry kept");
    assert_eq!(limit(engine), DEFAULT, "c: limit kept");

    // (d) The automatic limit raised for a value next to a foreign entry.
    let engine = &mut CpuEngine::serial();
    put_foreign(engine, 1);
    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    assert!(has_foreign(engine), "d: foreign entry kept");
    assert_eq!(
        limit(engine),
        1 + slot_charge(Some(&Reported::<0>(HUGE)), needed)
    );

    // (e) A kept value that grows past the budget.
    let engine = &mut CpuEngine::serial();
    set_limits(engine, byte_limit(candidate + 1));
    put_foreign(engine, 1);
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    assert_eq!(kept_len(engine), Some(64), "e: fitting value kept");
    let mut grown = super::checkout::<Value>(engine).unwrap();
    grown.reserve_exact(128);
    super::checkin(engine, grown, charge, charge, |_, _| {});
    assert!(has_foreign(engine), "e: foreign entry kept");
    assert_eq!(kept_len(engine), None, "e: grown value dropped");
    assert_eq!(
        super::retained_bytes(engine),
        charged(None),
        "e: empty slot"
    );
}

/// The documented limit of the guarantee: a foreign report that grows
/// between the preflight and the insertion is evicted by the store's own
/// LRU rule, not protected.
#[test]
fn a_foreign_report_changed_after_admission_is_evicted_by_the_store() {
    let engine = &mut CpuEngine::serial();
    let candidate = charged(Some(&value(64)));
    let limit = candidate + 2;
    set_limits(
        engine,
        ExtensionCacheLimits::new(NonZeroUsize::new(4).unwrap())
            .with_max_retained_bytes(NonZeroUsize::new(limit).unwrap()),
    );
    let report = Arc::new(AtomicUsize::new(1));
    let reporter = Arc::clone(&report);
    let mut store = engine.take_extension_caches();
    store.put_with_retained_bytes(FOREIGN, (), move |_: &()| reporter.load(Ordering::SeqCst));
    engine.restore_extension_caches(store);
    let bump = Arc::clone(&report);
    AFTER_ADMISSION.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || bump.store(limit, Ordering::SeqCst)));
    });
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    assert!(!has_foreign(engine));
    assert_eq!(kept_len(engine), Some(64));
    let mut store = engine.take_extension_caches();
    let stats = store.stats(tenferro_runtime::ExtensionCacheSelector::All);
    assert!(stats.retained_bytes <= limit && stats.entries <= 4);
    let _ = store.get::<()>(&FOREIGN);
    engine.restore_extension_caches(store);
}

/// A value whose charge exceeds the free budget and that sheds nothing is
/// never kept, so it stays cold on every call until the limit is raised.
#[test]
fn unshedding_value_stays_cold() {
    let engine = &mut CpuEngine::serial();
    let (alone, both) = (value(64), value(128));
    set_limits(engine, byte_limit(charged(Some(&alone))));
    super::checkin(engine, alone, charge, charge, |_, _| {});
    assert_eq!(kept_len(engine), Some(64));
    for _ in 0..2 {
        let _warm = super::checkout::<Value>(engine);
        super::checkin(engine, value(128), charge, charge, |_, _| {});
        assert_eq!(kept_len(engine), None);
    }
    set_limits(engine, byte_limit(charged(Some(&both))));
    super::checkin(engine, both, charge, charge, |_, _| {});
    assert_eq!(kept_len(engine), Some(128));
}

/// Shedding: a value over the free budget is offered exactly the charge it
/// may keep next to the other entries and its slot, and is kept, and counted,
/// once it fits.
#[test]
fn shed_value_kept_at_budget() {
    let engine = &mut CpuEngine::serial();
    let limit = charged(Some(&value(64))) + 1;
    set_limits(engine, byte_limit(limit));
    put_foreign(engine, 1);
    super::checkin(engine, value(128), charge, charge, |value, budget| {
        *value = Value::with_capacity(budget);
    });
    assert_eq!(kept_len(engine), Some(64));
    assert!(has_foreign(engine));
    let (_, stats) = super::stats(engine);
    assert_eq!((stats.shed_checkins, stats.dropped_checkins), (1, 0));
}

/// A value of payload type `N` that only reports its bytes.
#[derive(Debug, PartialEq)]
struct Reported<const N: usize>(usize);

fn needed<const N: usize>(value: &Reported<N>) -> usize {
    value.0
}

/// tenferro's default byte limit, and a value that alone exceeds it.
const DEFAULT: usize = 64 << 20;
const HUGE: usize = 100 << 20;

fn limit(engine: &mut CpuEngine) -> usize {
    let store = engine.take_extension_caches();
    let limit = store.limits().max_retained_bytes().unwrap().get();
    engine.restore_extension_caches(store);
    limit
}

/// At the automatic limit every needed value is kept, whether its slot is new
/// or not, next to the smaller one kept before, and the limit bounds the
/// whole store.
#[test]
fn needed_values_kept_at_any_size() {
    let engine = &mut CpuEngine::serial();
    super::checkin(engine, value(64), charge, charge, |_, _| {});
    let small = charged(Some(&value(64)));
    let slot = |bytes| slot_charge(Some(&Reported::<0>(bytes)), needed);

    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    assert_eq!(limit(engine), small + slot(HUGE), "new slot");
    let _smaller = super::checkout::<Reported<0>>(engine);
    super::checkin(engine, Reported::<0>(2 * HUGE), needed, needed, |_, _| {});
    assert_eq!(limit(engine), small + slot(2 * HUGE), "existing slot");
    super::checkin(engine, Reported::<1>(HUGE), needed, needed, |_, _| {});
    let total = small + slot(2 * HUGE) + slot(HUGE);
    assert_eq!(limit(engine), total, "second new slot");

    let (retained, stats) = super::stats(engine);
    assert_eq!(retained, total);
    assert_eq!((stats.shed_checkins, stats.dropped_checkins), (0, 0));
    assert_eq!(kept_len(engine), Some(64));
    assert!(super::checkout::<Reported<0>>(engine).is_some());
    assert!(super::checkout::<Reported<1>>(engine).is_some());
}

/// A limit the caller sets is respected before and after symtn raised the
/// automatic one, also when it equals a value symtn raised it to earlier.
#[test]
fn caller_limit_never_raised() {
    let refused = |engine: &mut CpuEngine, bytes: usize, when: &str| {
        super::checkin(engine, Reported::<0>(4 * HUGE), needed, needed, |_, _| {});
        assert!(super::peek(engine, |kept: Option<&Reported<0>>| kept.is_none()));
        assert_eq!(limit(engine), bytes, "{when}");
    };
    let engine = &mut CpuEngine::serial();
    set_limits(engine, byte_limit(DEFAULT - 1));
    refused(engine, DEFAULT - 1, "before any raise");

    // Raised for one slot, then for another; the slots stay, checked out.
    let engine = &mut CpuEngine::serial();
    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    let _first = super::checkout::<Reported<0>>(engine);
    let earlier = limit(engine);
    super::checkin(engine, Reported::<1>(2 * HUGE), needed, needed, |_, _| {});
    let _second = super::checkout::<Reported<1>>(engine);
    let last = limit(engine);
    set_limits(engine, byte_limit(earlier));
    refused(engine, earlier, "an earlier raised value");
    set_limits(engine, byte_limit(last));
    refused(engine, last, "the last raised value, after another limit");
}

/// What a value holds beyond its need keeps the default budget: the limit
/// rises to the need plus the default, and the rest is shed.
#[test]
fn unneeded_part_keeps_the_default_budget() {
    let engine = &mut CpuEngine::serial();
    let need = |_: &Reported<0>| 1 << 20;
    super::checkin(
        engine,
        Reported::<0>(HUGE),
        needed,
        need,
        |value, budget| {
            value.0 = budget;
        },
    );
    let kept = Reported::<0>(DEFAULT + (1 << 20));
    assert_eq!(limit(engine), slot_charge(Some(&kept), needed));
    let (_, stats) = super::stats(engine);
    assert_eq!((stats.shed_checkins, stats.dropped_checkins), (1, 0));
    assert_eq!(super::checkout(engine), Some(kept));
}

/// Clearing gives a raised limit back and leaves the caller's.
#[test]
fn clear_restores_only_a_raised_limit() {
    let engine = &mut CpuEngine::serial();
    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    super::clear(engine);
    assert_eq!(limit(engine), DEFAULT);

    set_limits(engine, byte_limit(2 * HUGE));
    super::checkin(engine, Reported::<0>(HUGE), needed, needed, |_, _| {});
    super::clear(engine);
    assert_eq!(limit(engine), 2 * HUGE);
}
