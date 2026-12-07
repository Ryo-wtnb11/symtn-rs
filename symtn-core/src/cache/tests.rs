use super::*;
use crate::block_structure::core_reset_epoch;

/// Tests that publish at the live reset epoch must exclude every
/// clear-all (it opens an odd epoch that refuses their publications).
fn epoch_lock() -> std::sync::MutexGuard<'static, ()> {
    crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn cache(byte_budget: u64) -> StructureCache<u32, u32> {
    StructureCache::new(StructureCacheKind::SectorStructure, byte_budget)
}

#[test]
fn a_miss_builds_once_and_a_failed_build_is_not_cached() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let epoch = core_reset_epoch();
    let failed = cache.get_or_try_build(&1, epoch, || Err::<(Arc<u32>, u64), _>("no"));
    assert_eq!(failed, Err("no"));
    assert!(cache.get(&1).is_none());
    let built = cache
        .get_or_try_build(&1, epoch, || Ok::<_, ()>((Arc::new(7), 64)))
        .unwrap();
    let again = cache
        .get_or_try_build(&1, epoch, || -> Result<_, ()> { panic!("rebuilt") })
        .unwrap();
    // What: the second call hits the published Arc; the error left no trace.
    assert!(Arc::ptr_eq(&built, &again));
    let info = cache.info();
    assert_eq!((info.hits(), info.misses(), info.admissions()), (1, 1, 1));
}

#[test]
fn hits_counted_on_every_thread_sum_exactly_once_quiescent() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let epoch = core_reset_epoch();
    cache.publish(&1, Arc::new(1), 64, epoch);
    cache.publish(&2, Arc::new(2), 64, epoch);
    const THREADS: u32 = 24;
    const HITS: u32 = 1000;
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let cache = &cache;
            scope.spawn(move || {
                for i in 0..HITS {
                    assert!(cache.get(&(1 + (t + i) % 2)).is_some());
                }
                assert!(cache.get(&(100 + t)).is_none());
                cache.publish(&50, Arc::new(t), 64, epoch);
            });
        }
    });
    // What: more threads than counter stripes, so stripes are shared, and
    // still no hit is lost or double counted; a lookup miss counts nothing;
    // of the racing publishers of one key, one is admitted and every other
    // is a duplicate.
    let info = cache.info();
    assert_eq!((info.hits(), info.misses()), (u64::from(THREADS * HITS), 3));
    assert_eq!(
        (info.admissions(), info.duplicate_builds()),
        (3, u64::from(THREADS) - 1)
    );
    cache.clear();
    let info = cache.info();
    assert_eq!((info.hits(), info.duplicate_builds()), (0, 0));
}

#[test]
fn a_cleared_entry_is_not_served_to_any_thread_that_still_holds_it() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let epoch = core_reset_epoch();
    const THREADS: u32 = 8;
    let admitted = std::sync::Barrier::new(THREADS as usize + 1);
    let cleared = std::sync::Barrier::new(THREADS as usize + 1);
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let (cache, admitted, cleared) = (&cache, &admitted, &cleared);
            scope.spawn(move || {
                let held = cache.publish(&t, Arc::new(t), 64, epoch).0;
                assert!(Arc::ptr_eq(&cache.get(&t).unwrap(), &held));
                admitted.wait();
                cleared.wait();
                // What: the held Arc keeps the entry alive, yet the cleared cache
                // misses, and the next admission is what it serves.
                assert!(cache.get(&t).is_none());
                let fresh = cache.publish(&t, Arc::new(t + 100), 64, epoch).0;
                assert!(Arc::ptr_eq(&cache.get(&t).unwrap(), &fresh));
                assert_eq!(*held, t);
            });
        }
        admitted.wait();
        cache.clear();
        cleared.wait();
    });
}

/// Fills `cache` (budget 1 MiB) to 94% with entries in use, then repeats a
/// new entry of a fifth of the budget with no caller holding it.
fn assert_a_new_entry_in_a_full_cache_is_built_once(cache: &StructureCache<u32, u32>) {
    let epoch = core_reset_epoch();
    for key in 0..16 {
        cache.publish(&key, Arc::new(key), 60 << 10, epoch);
    }
    for _ in 0..3 {
        for key in 0..16 {
            assert!(cache.get(&key).is_some());
        }
    }
    let mut builds = 0;
    for _ in 0..4 {
        let value = cache
            .get_or_try_build(&100, epoch, || {
                builds += 1;
                Ok::<_, ()>((Arc::new(100), 200 << 10))
            })
            .unwrap();
        assert_eq!(*value, 100);
    }
    // What: built once and then hit; the budget evicted older entries
    // to fit it, and still bounds the charged bytes.
    assert_eq!(builds, 1);
    assert!(cache.get(&100).is_some());
    let info = cache.info();
    assert!(info.charged_bytes() <= info.byte_budget());
    assert!(info.evictions() > 0);
}

#[test]
fn an_entry_admitted_into_a_full_cache_is_served_on_its_next_repeat() {
    let _guard = epoch_lock();
    assert_a_new_entry_in_a_full_cache_is_built_once(&cache(1 << 20));
}

#[test]
fn a_cache_re_enabled_after_a_disabling_budget_keeps_new_entries() {
    let _guard = epoch_lock();
    // What: disabling a cache with a budget of 0 or 1 and enabling it
    // again keeps the half hot share, so the full-cache admission still
    // builds once (quick_cache's own `set_capacity` would restore a 97%
    // or 100% hot share here).
    for disabling in [0, 1] {
        let cache = cache(1 << 20);
        cache.set_byte_budget(disabling);
        cache.set_byte_budget(1 << 20);
        assert_a_new_entry_in_a_full_cache_is_built_once(&cache);
        let built_disabled = cache_with_budget_then(disabling, 1 << 20);
        assert_a_new_entry_in_a_full_cache_is_built_once(&built_disabled);
    }
}

fn cache_with_budget_then(first: u64, then: u64) -> StructureCache<u32, u32> {
    let cache = cache(first);
    cache.set_byte_budget(then);
    cache
}

#[test]
fn the_reported_largest_entry_is_what_the_cache_admits_after_any_budget_change() {
    let _guard = epoch_lock();
    let epoch = core_reset_epoch();
    let changes: [&[u64]; 7] = [
        &[1 << 20],
        &[0, 1 << 20],
        &[1, 1 << 20],
        &[(1 << 20) + 1],
        &[3],
        &[1 << 20, 4097, 1 << 16],
        &[0],
    ];
    for budgets in changes {
        let cache = cache(1 << 20);
        for &budget in budgets {
            cache.set_byte_budget(budget);
        }
        let info = cache.info();
        let max = info.max_entry_bytes();
        assert_eq!(info.byte_budget(), *budgets.last().unwrap());
        // What: an entry of exactly the reported size is admitted and
        // resident; one byte more is rejected and counted.
        if max > 0 {
            let (_, resident) = cache.publish(&1, Arc::new(1), max, epoch);
            assert!(resident, "{budgets:?}");
            assert!(cache.get(&1).is_some(), "{budgets:?}");
        }
        let (_, resident) = cache.publish(&2, Arc::new(2), max + 1, epoch);
        assert!(!resident, "{budgets:?}");
        assert!(cache.get(&2).is_none(), "{budgets:?}");
        assert_eq!(cache.info().rejections(), 1, "{budgets:?}");
        assert!(cache.info().charged_bytes() <= cache.info().byte_budget());
    }
}

#[test]
fn publish_keeps_the_first_value_of_a_key() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let epoch = core_reset_epoch();
    let (first, admitted) = cache.publish(&3, Arc::new(1), 64, epoch);
    let (second, resident) = cache.publish(&3, Arc::new(2), 64, epoch);
    assert!(Arc::ptr_eq(&first, &second));
    // What: both report residency; the second caller got the winner.
    assert!(admitted && resident);
    assert_eq!(*cache.get(&3).unwrap(), 1);
    // The second build was wasted: counted as a duplicate, not a miss.
    let info = cache.info();
    assert_eq!(
        (info.misses(), info.admissions(), info.duplicate_builds()),
        (1, 1, 1)
    );
    cache.clear();
    assert_eq!(cache.info().duplicate_builds(), 0);
}

#[test]
fn an_entry_over_one_shard_is_rejected_and_counted() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let max_entry = cache.info().max_entry_bytes();
    // The hot-queue share of the single shard, as quick_cache admits.
    assert_eq!(max_entry, ((1u64 << 20) as f64 * HOT_ALLOCATION) as u64);
    let (value, resident) = cache.publish(&5, Arc::new(9), max_entry + 1, core_reset_epoch());
    // What: the caller still gets its value; the cache keeps nothing and
    // says so (quick_cache alone would drop it silently).
    assert_eq!(*value, 9);
    assert!(!resident);
    assert!(cache.get(&5).is_none());
    // A rejected build is not a duplicate, nor is the next one of the
    // same key: nothing was resident.
    cache.publish(&5, Arc::new(9), max_entry + 1, core_reset_epoch());
    let info = cache.info();
    assert_eq!(
        (
            info.rejections(),
            info.admissions(),
            info.duplicate_builds()
        ),
        (2, 0, 0)
    );
}

#[test]
fn a_build_from_a_stale_epoch_is_not_published() {
    let _guard = epoch_lock();
    let cache = cache(1 << 20);
    let stale = core_reset_epoch().wrapping_add(2);
    let (value, resident) = cache.publish(&6, Arc::new(4), 64, stale);
    assert_eq!(*value, 4);
    assert!(!resident);
    assert!(cache.get(&6).is_none());
    cache.publish(&6, Arc::new(4), 64, stale);
    assert_eq!(cache.info().duplicate_builds(), 0);
}

#[test]
fn the_byte_budget_bounds_the_resident_entries() {
    let _guard = epoch_lock();
    let cache = cache(64 * 1024);
    let epoch = core_reset_epoch();
    for key in 0..1024 {
        cache.publish(&key, Arc::new(key), 1024, epoch);
    }
    let info = cache.info();
    // What: weight, not entry count, bounds retention, and the excess
    // was evicted.
    assert!(info.charged_bytes() <= info.byte_budget());
    assert!(info.evictions() > 0);
    cache.set_byte_budget(0);
    assert_eq!(cache.info().entries(), 0);
    cache.clear();
    assert_eq!(cache.info().evictions(), 0);
}

#[test]
fn every_kind_is_listed_once_and_the_externally_owned_kinds_have_their_own_slots() {
    assert_eq!(StructureCacheKind::ALL.len(), 6);
    for kind in StructureCacheKind::ALL {
        assert_eq!(
            StructureCacheKind::ALL
                .iter()
                .filter(|listed| **listed == kind)
                .count(),
            1
        );
    }
    // What: the two `symtn-tensors` caches and the two `symtn-dense`
    // caches register in distinct slots; the core-owned kinds refuse
    // registration.
    let completed = external_slot(StructureCacheKind::CompletedTreeTransformer).unwrap();
    let coefficients = external_slot(StructureCacheKind::TreeTransformCoefficients).unwrap();
    let gemm = external_slot(StructureCacheKind::GemmPlans).unwrap();
    assert!(!std::ptr::eq(completed, coefficients));
    let lanes = external_slot(StructureCacheKind::LaneAllocations).unwrap();
    let slots = [completed, coefficients, gemm, lanes];
    for (i, a) in slots.iter().enumerate() {
        assert!(slots[i + 1..].iter().all(|b| !std::ptr::eq(*a, *b)));
    }
    assert!(external_slot(StructureCacheKind::SectorStructure).is_none());
    assert!(external_slot(StructureCacheKind::DegeneracyStructure).is_none());
    let info = structure_cache_info(StructureCacheKind::TreeTransformCoefficients);
    assert_eq!(
        (info.kind(), info.entries()),
        (StructureCacheKind::TreeTransformCoefficients, 0)
    );
}

/// A stand-in for the externally owned completed-transformer cache: the
/// registry only sees its control.
struct FakeOwner;

static FAKE_CACHE: OnceLock<StructureCache<u32, dyn std::any::Any + Send + Sync>> = OnceLock::new();
static CLEARED_IN_ODD_EPOCH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn fake_cache() -> &'static StructureCache<u32, dyn std::any::Any + Send + Sync> {
    FAKE_CACHE.get_or_init(|| {
        let budget =
            register_structure_cache(StructureCacheKind::CompletedTreeTransformer, &FakeOwner)
                .unwrap();
        StructureCache::new(StructureCacheKind::CompletedTreeTransformer, budget)
    })
}

impl ErasedStructureCacheControl for FakeOwner {
    fn info(&self) -> StructureCacheInfo {
        fake_cache().info()
    }
    fn clear(&self) {
        CLEARED_IN_ODD_EPOCH.store(core_reset_epoch() % 2 == 1, Ordering::SeqCst);
        fake_cache().clear()
    }
    fn set_byte_budget(&self, bytes: u64) {
        fake_cache().set_byte_budget(bytes)
    }
}

#[test]
fn the_registry_holds_a_budget_until_its_owner_registers_and_clears_it_in_the_epoch_window() {
    // Isolated: the clear-all below would refuse the unlocked sibling
    // cache tests' publications, and registration is once per process.
    if crate::test_support::run_isolated_or_return(
        "SYMTN_CORE_REGISTRY_ISOLATED",
        "cache::tests::the_registry_holds_a_budget_until_its_owner_registers_and_clears_it_in_the_epoch_window",
    ) {
        return;
    }
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let kind = StructureCacheKind::CompletedTreeTransformer;
    // What: before its owner exists, the kind reports an empty cache
    // with the configured budget, and that budget reaches the owner.
    set_structure_cache_byte_budget(kind, 1 << 20);
    let pending = structure_cache_info(kind);
    assert_eq!((pending.entries(), pending.byte_budget()), (0, 1 << 20));
    assert_eq!(
        pending.max_entry_bytes(),
        ((1u64 << 20) as f64 * HOT_ALLOCATION) as u64
    );
    assert_eq!(fake_cache().info().byte_budget(), 1 << 20);
    assert_eq!(structure_cache_info(kind), fake_cache().info());
    assert_eq!(structure_cache_infos().len(), StructureCacheKind::ALL.len());
    // What: the slot cannot be claimed twice, nor a core-owned kind at
    // all; both refusals leave the registered owner in place.
    assert_eq!(
        register_structure_cache(kind, &FakeOwner),
        Err(StructureCacheRegistrationError::AlreadyRegistered)
    );
    assert_eq!(
        register_structure_cache(StructureCacheKind::DegeneracyStructure, &FakeOwner),
        Err(StructureCacheRegistrationError::OwnedByCore)
    );
    assert_eq!(structure_cache_info(kind), fake_cache().info());

    let value: Arc<dyn std::any::Any + Send + Sync> = Arc::new(5_u64);
    let (resident, admitted) = fake_cache().publish(&1, value, 64, core_reset_epoch());
    assert!(admitted);
    // The erased value downcasts back without allocating.
    assert_eq!(*resident.downcast::<u64>().unwrap(), 5);
    assert_eq!(structure_cache_info(kind).entries(), 1);

    // What: the one clear-all reaches the registered kind, inside the
    // odd reset epoch that refuses straddling publications.
    crate::clear_structure_caches();
    assert!(CLEARED_IN_ODD_EPOCH.load(Ordering::SeqCst));
    assert_eq!(structure_cache_info(kind).entries(), 0);

    // After registration a budget goes straight to the owner.
    set_structure_cache_byte_budget(kind, 0);
    assert_eq!(fake_cache().info().byte_budget(), 0);
    let (_, admitted) = fake_cache().publish(&2, Arc::new(1_u8), 1, core_reset_epoch());
    assert!(!admitted);
    set_structure_cache_byte_budget(kind, DEFAULT_STRUCTURE_CACHE_BYTE_BUDGET);
}
