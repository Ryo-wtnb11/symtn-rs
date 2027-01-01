//! One value per payload type kept in the caller's CPU or CUDA engine between
//! calls: entries of the engine's extension store
//! (`ExecutionEngine::take_extension_caches`), under the store's own entry and
//! retained-byte limits. On the CPU engine a byte limit the caller did not set
//! follows the need of the kept values ([`checkin`]).
//!
//! Internal and unstable despite being public for sibling crates, which keep
//! eager Host contraction scratch, movement calibration and (under `cuda`)
//! eager device state here.
//!
//! The store is reachable only by taking it out of the engine and restoring
//! it. Every access runs inside one transaction that restores the store on
//! return and on unwind, so a panicking foreign byte reporter or destructor
//! loses only the value being checked in, never the engine's store.
//!
//! The slot is charged `size_of` of its own fixed allocation whenever it
//! exists, plus the held value's reported charge. A check-in is admitted, or
//! the value shed to fit or dropped, before anything in the store is mutated: an admitted
//! insertion evicts no foreign entry as long as foreign byte reports do not
//! change between that preflight and the insertion. The store re-reads every
//! dynamic reporter while it inserts, and offers no insertion that skips its
//! own eviction.
//!
//! One slot holds the large blocks of dropped Host results ([`take_block`]),
//! at most 1 GiB. The store is not charged for them: its eviction could then
//! drop a kept value for a block that only saves page faults, and an automatic
//! byte limit would count them as needed. Under a byte limit the caller set,
//! they get the room the store's entries left at the engine's latest large
//! result ([`block_home`]), so values kept or a limit lowered afterwards count
//! from the next one or [`clear`]. [`stats`] and [`retained_bytes`] count the
//! blocks.
//!
//! Each slot counts its cold checkouts, shed and refused check-ins ([`SlotStats`])
//! next to its value, so a value dropped under the limits is never silent.
//!
//! On any other engine (a CUDA engine without the `cuda` feature, a custom
//! engine), nothing is kept:
//! [`checkout`] finds nothing, [`checkin`] drops the value, [`retained_bytes`]
//! is 0, [`stats`] all zero and [`clear`] does nothing.

use tenferro_tensor::Engine;

mod blocks;
pub use blocks::{block_home, take_block, BlockHome};

mod store {
    use std::any::{type_name, TypeId};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::num::NonZeroUsize;
    use std::sync::{Arc, Mutex, PoisonError};

    use tenferro_cpu::{with_cpu_engine, CpuEngine};
    use tenferro_runtime::{
        extension_cache::DEFAULT_EXTENSION_CACHE_RETAINED_BYTES, ExecutionEngine,
        ExtensionCacheKey, ExtensionCacheSelector, ExtensionCacheStore,
    };
    use tenferro_tensor::Engine;

    use super::blocks::Shelf;
    use super::SlotStats;

    #[cfg(feature = "cuda")]
    use tenferro_gpu::cuda::raw::with_cuda_engine;

    const FAMILY: &str = "symtn.host-scratch.v1";
    const SELECTOR: ExtensionCacheSelector = ExtensionCacheSelector::Family { family_id: FAMILY };

    fn key<T: 'static>() -> ExtensionCacheKey {
        let mut discriminator = DefaultHasher::new();
        TypeId::of::<T>().hash(&mut discriminator);
        // A key collision still fails the typed lookup; it cannot return another payload.
        ExtensionCacheKey::new(FAMILY, type_name::<T>(), discriminator.finish())
    }

    /// The entry's value. Why a `Mutex`: the store requires `Sync` values,
    /// and only the byte reporter, which gets `&Slot`, ever locks it; every
    /// other access goes through `&mut` (`Mutex::get_mut`).
    pub(super) struct Slot<T> {
        value: Mutex<Option<T>>,
        record: Record,
    }

    /// tenferro's default byte limit.
    const DEFAULT_LIMIT: NonZeroUsize =
        NonZeroUsize::new(DEFAULT_EXTENSION_CACHE_RETAINED_BYTES).unwrap();

    /// What a slot keeps beside its value, whatever the payload type.
    #[derive(Default)]
    struct Record {
        stats: SlotStats,
        /// The store's byte limit if this slot's check-in raised it last: at
        /// most one slot of a store holds it (see [`limit_is_automatic`]).
        raised: Option<NonZeroUsize>,
    }

    pub(super) fn slot_charge<T>(value: Option<&T>, charge: fn(&T) -> usize) -> usize {
        std::mem::size_of::<Slot<T>>().saturating_add(value.map_or(0, charge))
    }

    fn held<T>(slot: &mut Slot<T>) -> &mut Option<T> {
        slot.value.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    /// The engine's store, out of the engine until drop.
    struct StoreTxn<'e, E: ExecutionEngine> {
        engine: &'e mut E,
        store: Option<ExtensionCacheStore>,
    }

    impl<E: ExecutionEngine> Drop for StoreTxn<'_, E> {
        fn drop(&mut self) {
            if let Some(store) = self.store.take() {
                self.engine.restore_extension_caches(store);
            }
        }
    }

    fn lend<E: ExecutionEngine, R>(
        engine: &mut E,
        host: bool,
        f: Option<impl FnOnce(&mut ExtensionCacheStore, bool) -> R>,
    ) -> Option<R> {
        let f = f?;
        let store = engine.take_extension_caches();
        let mut txn = StoreTxn {
            engine,
            store: Some(store),
        };
        txn.store.as_mut().map(|store| f(store, host))
    }

    /// Runs `f` on the CPU or CUDA engine's extension store and whether that
    /// engine is the CPU engine; `None` on any other engine.
    pub(super) fn with_store<R>(
        engine: &mut dyn Engine,
        f: impl FnOnce(&mut ExtensionCacheStore, bool) -> R,
    ) -> Option<R> {
        let mut f = Some(f);
        if let Some(result) =
            with_cpu_engine(engine, |cpu: &mut CpuEngine| lend(cpu, true, f.take()))
        {
            return result;
        }
        #[cfg(feature = "cuda")]
        if let Some(result) = with_cuda_engine(engine, |cuda| lend(cuda, false, f.take())) {
            return result;
        }
        None
    }

    pub(super) fn checkout<T: Send + 'static>(store: &mut ExtensionCacheStore) -> Option<T> {
        let slot = store.get_mut::<Slot<T>>(&key::<T>())?;
        let value = held(slot).take();
        if value.is_none() {
            slot.record.stats.cold_checkouts += 1;
        }
        value
    }

    pub(super) fn peek<T: Send + 'static, R>(
        store: &mut ExtensionCacheStore,
        f: impl FnOnce(Option<&T>) -> R,
    ) -> R {
        let slot = store.get_mut::<Slot<T>>(&key::<T>());
        f(slot.and_then(|slot| held(slot).as_ref()))
    }

    fn record<T: Send + 'static>(store: &mut ExtensionCacheStore) -> Option<&mut Record> {
        store
            .get_mut::<Slot<T>>(&key::<T>())
            .map(|slot| &mut slot.record)
    }

    type Reader = fn(&mut ExtensionCacheStore) -> Option<&mut Record>;

    /// The record reader of every payload type that has created a slot in
    /// any engine, so a walk covers every slot of the family without a list
    /// of payload types that a new one could miss. Why process-global: it
    /// holds one function pointer per payload type, a finite set the program
    /// fixes; the store offers no walk over typed values.
    static READERS: Mutex<Vec<(TypeId, Reader)>> = Mutex::new(Vec::new());

    fn register<T: Send + 'static>() {
        let mut readers = READERS.lock().unwrap_or_else(PoisonError::into_inner);
        if !readers.iter().any(|&(id, _)| id == TypeId::of::<T>()) {
            readers.push((TypeId::of::<T>(), record::<T>));
        }
    }

    fn for_each_record(store: &mut ExtensionCacheStore, mut f: impl FnMut(&mut Record)) {
        let readers = READERS.lock().unwrap_or_else(PoisonError::into_inner);
        for (_, read) in readers.iter() {
            if let Some(record) = read(store) {
                f(record);
            }
        }
    }

    /// The family's retained bytes and its counts summed over every slot.
    pub(super) fn stats(store: &mut ExtensionCacheStore) -> (usize, SlotStats) {
        let mut sum = SlotStats::default();
        for_each_record(store, |Record { stats, .. }| {
            sum.cold_checkouts += stats.cold_checkouts;
            sum.shed_checkins += stats.shed_checkins;
            sum.dropped_checkins += stats.dropped_checkins;
        });
        (retained_bytes(store), sum)
    }

    /// Whether symtn may move the store's byte limit: it is tenferro's
    /// default, or the value a check-in last raised it to. Any other limit is
    /// the caller's, and the recorded value is forgotten, so that a limit the
    /// caller sets to it later is the caller's too.
    ///
    /// Ceiling: tenferro does not record who set a limit, so a caller's limit
    /// equal to one of the two reads as automatic.
    fn limit_is_automatic(store: &mut ExtensionCacheStore) -> bool {
        let limit = store.limits().max_retained_bytes();
        let mut automatic = limit == Some(DEFAULT_LIMIT);
        for_each_record(store, |record| {
            record.raised = record.raised.filter(|&raised| Some(raised) == limit);
            automatic |= record.raised.is_some();
        });
        automatic
    }

    /// Raises the store's byte limit to `limit`, which evicts nothing, and
    /// records it in the slot of `T`, created empty if absent. `limit` holds
    /// that slot, and the store has an entry for it.
    fn raise_limit<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        limit: NonZeroUsize,
        charge: fn(&T) -> usize,
    ) {
        store.set_limits(store.limits().with_max_retained_bytes(limit));
        for_each_record(store, |record| record.raised = None);
        let raised = Some(limit);
        match record::<T>(store) {
            Some(record) => record.raised = raised,
            None => {
                let record = Record {
                    raised,
                    ..Record::default()
                };
                insert(store, key::<T>(), None, record, charge);
            }
        }
    }

    fn insert<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        key: ExtensionCacheKey,
        value: Option<T>,
        record: Record,
        charge: fn(&T) -> usize,
    ) {
        register::<T>();
        store.put_with_retained_bytes(
            key,
            Slot {
                value: Mutex::new(value),
                record,
            },
            move |slot: &Slot<T>| {
                let value = slot.value.lock().unwrap_or_else(PoisonError::into_inner);
                slot_charge(value.as_ref(), charge)
            },
        );
    }

    pub(super) fn checkin<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        host: bool,
        mut value: T,
        charge: fn(&T) -> usize,
        need: fn(&T) -> usize,
        shed: fn(&mut T, usize),
    ) {
        let key = key::<T>();
        let ours_now = store
            .get_mut::<Slot<T>>(&key)
            .map(|slot| slot_charge(held(slot).as_ref(), charge));
        let foreign = store
            .stats(ExtensionCacheSelector::All)
            .retained_bytes
            .saturating_sub(ours_now.unwrap_or(0));
        let limits = store.limits();
        let mut limit = limits
            .max_retained_bytes()
            .map_or(usize::MAX, NonZeroUsize::get);
        let fits = |limit: usize, charge: usize| foreign.saturating_add(charge) <= limit;
        let entries_fit = ours_now.is_some() || store.len() < limits.max_entries().get();
        let mut shed_some = false;
        let full = slot_charge(Some(&value), charge);
        if entries_fit && !fits(limit, full) {
            if host && limit_is_automatic(store) {
                let keep =
                    full.min(slot_charge(Some(&value), need).saturating_add(DEFAULT_LIMIT.get()));
                if let Some(raised) = NonZeroUsize::new(foreign.saturating_add(keep))
                    .filter(|raised| raised.get() > limit)
                {
                    raise_limit(store, raised, charge);
                    limit = raised.get();
                }
            }
            if !fits(limit, full) {
                let budget = limit
                    .saturating_sub(foreign)
                    .saturating_sub(slot_charge(None, charge));
                shed(&mut value, budget);
                shed_some = true;
            }
        }
        if !(entries_fit && fits(limit, slot_charge(Some(&value), charge))) {
            // The refusal is counted in the slot. A first refusal creates the
            // empty slot when that alone fits, under the same admission rule.
            match record::<T>(store) {
                Some(record) => record.stats.dropped_checkins += 1,
                None if entries_fit && fits(limit, slot_charge(None, charge)) => {
                    let mut record = Record::default();
                    record.stats.dropped_checkins = 1;
                    insert(store, key, None, record, charge);
                }
                None => {}
            }
            return;
        }
        #[cfg(test)]
        super::tests::after_admission();
        let shed_checkins = u64::from(shed_some);
        match store.get_mut::<Slot<T>>(&key) {
            Some(slot) => {
                *held(slot) = Some(value);
                slot.record.stats.shed_checkins += shed_checkins;
            }
            None => {
                let mut record = Record::default();
                record.stats.shed_checkins = shed_checkins;
                insert(store, key, Some(value), record, charge);
            }
        }
    }

    pub(super) fn shelf(store: &mut ExtensionCacheStore) -> Option<Arc<Shelf>> {
        peek::<Arc<Shelf>, _>(store, |shelf| shelf.cloned())
    }

    /// The CPU engine's shelf, created if absent; `None` if the store's limits
    /// refuse the slot, or on a CUDA engine.
    pub(super) fn shelf_or_insert(
        store: &mut ExtensionCacheStore,
        host: bool,
        new: impl FnOnce() -> Shelf,
    ) -> Option<Arc<Shelf>> {
        if !host {
            return None;
        }
        if shelf(store).is_none() {
            checkin(store, host, Arc::new(new()), |_| 0, |_| 0, |_, _| {});
        }
        shelf(store)
    }

    /// The shelf, given the room that a byte limit the caller set leaves beside
    /// the store's entries, or all it may have under an automatic one.
    pub(super) fn fitted_shelf(store: &mut ExtensionCacheStore) -> Option<Arc<Shelf>> {
        let shelf = shelf(store)?;
        let mut room = usize::MAX;
        if !limit_is_automatic(store) {
            if let Some(limit) = store.limits().max_retained_bytes() {
                let entries = store.stats(ExtensionCacheSelector::All).retained_bytes;
                room = limit.get().saturating_sub(entries);
            }
        }
        shelf.set_room(room);
        Some(shelf)
    }

    /// Puts the lent `store` back into `engine` until drop, then takes it
    /// back out into the lender's slot, on unwind too.
    struct ReturnTxn<'e, E: ExecutionEngine> {
        engine: &'e mut E,
        store: &'e mut ExtensionCacheStore,
    }

    impl<E: ExecutionEngine> Drop for ReturnTxn<'_, E> {
        fn drop(&mut self) {
            *self.store = self.engine.take_extension_caches();
        }
    }

    fn give_back<E: ExecutionEngine + Engine, R>(
        engine: &mut E,
        store: &mut ExtensionCacheStore,
        f: impl FnOnce(&mut dyn Engine) -> R,
    ) -> R {
        engine.restore_extension_caches(std::mem::take(store));
        let txn = ReturnTxn { engine, store };
        f(&mut *txn.engine)
    }

    /// Runs `f` on `engine` with its lent `store` back in it; `f` runs
    /// directly on an engine that keeps no store.
    pub(super) fn with_store_returned<R>(
        engine: &mut dyn Engine,
        store: &mut ExtensionCacheStore,
        f: impl FnOnce(&mut dyn Engine) -> R,
    ) -> R {
        let mut f = Some(f);
        let mut out = None;
        with_cpu_engine(engine, |cpu: &mut CpuEngine| {
            out = f.take().map(|f| give_back(cpu, store, f));
        });
        #[cfg(feature = "cuda")]
        if out.is_none() {
            with_cuda_engine(engine, |cuda| {
                out = f.take().map(|f| give_back(cuda, store, f));
            });
        }
        match (out, f) {
            (Some(result), _) => result,
            (None, Some(f)) => f(engine),
            (None, None) => unreachable!("the callback that takes `f` sets the result"),
        }
    }

    pub(super) fn retained_bytes(store: &mut ExtensionCacheStore) -> usize {
        let blocks = shelf(store).map_or(0, |shelf| shelf.bytes());
        store.stats(SELECTOR).retained_bytes.saturating_add(blocks)
    }

    pub(super) fn clear(store: &mut ExtensionCacheStore, host: bool) {
        let automatic = host && limit_is_automatic(store);
        store.clear_selected(SELECTOR);
        if automatic {
            store.set_limits(store.limits().with_max_retained_bytes(DEFAULT_LIMIT));
        }
    }
}

/// Takes the kept value of type `T` out of the engine, leaving its slot empty;
/// `None` when no value of that type is kept.
pub fn checkout<T: Send + 'static>(engine: &mut dyn Engine) -> Option<T> {
    store::with_store(engine, |s, _| store::checkout::<T>(s)).flatten()
}

/// Runs `f` on the kept value of type `T` without taking it out, so unlike
/// [`checkout`] an empty slot counts no cold checkout; `f(None)` on an engine
/// that keeps no store.
pub fn peek<T: Send + 'static, R>(engine: &mut dyn Engine, f: impl FnOnce(Option<&T>) -> R) -> R {
    let mut f = Some(f);
    if let Some(result) = store::with_store(engine, |s, _| {
        store::peek(
            s,
            f.take().expect("with_store runs its callback at most once"),
        )
    }) {
        return result;
    }
    f.take().expect("the callback did not run")(None)
}

/// Keeps `value`, whose retained bytes are `charge(value)`, in the engine if
/// the store's limits admit it with every other entry; otherwise drops it.
///
/// When the entry count fits but the bytes do not, `shed(&mut value,
/// budget)` runs first, with `budget` the charge the value may still have,
/// and the value is admitted if it now fits. A payload type that cannot
/// release part of itself passes `|_, _| {}`.
///
/// On the CPU engine, a byte limit the caller did not set (tenferro's default,
/// or the value symtn last raised it to) is first raised to hold the value
/// next to the other entries: all of it when `need(value)`, the part of the
/// charge the next call needs, is the whole charge, and at most `need(value)`
/// plus tenferro's default otherwise. The limit thus grows to the largest total
/// needed, until [`clear`]. Why not on a CUDA engine: memory it keeps is taken
/// from other allocations on the card, which then fail.
///
/// Ceiling: while a value is checked out its bytes are room another owner of
/// store entries may fill, and the check-in then raises the limit by as much.
///
/// An admitted value replaces any value of type `T` kept before (the last
/// writer of that type wins); other payload types keep their own slots.
pub fn checkin<T: Send + 'static>(
    engine: &mut dyn Engine,
    value: T,
    charge: fn(&T) -> usize,
    need: fn(&T) -> usize,
    shed: fn(&mut T, usize),
) {
    store::with_store(engine, |s, host| {
        store::checkin(s, host, value, charge, need, shed)
    });
}

/// Runs `f` with `store`, which tenferro lent out of `engine` to an
/// extension executor, back in `engine`, and takes it out again into `store`
/// when `f` returns or unwinds: a symtn kernel an executor calls keeps its
/// scratch in the engine's store through the engine, which would otherwise
/// find the store already taken. On an engine that keeps no store, `f` runs
/// directly.
pub fn with_store_returned<R>(
    engine: &mut dyn Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    f: impl FnOnce(&mut dyn Engine) -> R,
) -> R {
    store::with_store_returned(engine, store, f)
}

/// What happened to one payload type's slot since it was created: by its
/// first check-in after the engine was built or [`clear`]ed, which therefore
/// resets these counts. A checkout before that finds no slot and counts
/// nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotStats {
    /// Checkouts that found the slot empty: its value was dropped at
    /// check-in, or an enclosing call holds it.
    pub cold_checkouts: u64,
    /// Check-ins admitted only after the value released part of itself to
    /// fit (see [`checkin`]).
    pub shed_checkins: u64,
    /// Check-ins refused under the store's limits, whose value was dropped.
    /// A refusal is counted whenever the slot exists or its empty slot fits.
    pub dropped_checkins: u64,
}

/// The engine's [`retained_bytes`] and the counts of every slot, summed:
/// the same slots the bytes cover. `(0, all zero)` on an engine that keeps
/// no store.
pub fn stats(engine: &mut dyn Engine) -> (usize, SlotStats) {
    store::with_store(engine, |s, _| store::stats(s)).unwrap_or_default()
}

/// The sum of the slots' charges in the engine's store: each slot's fixed
/// allocation, even while empty, plus its kept value's charge, and the blocks
/// of dropped results ([`take_block`]); 0 without slots.
pub fn retained_bytes(engine: &mut dyn Engine) -> usize {
    store::with_store(engine, |s, _| store::retained_bytes(s)).unwrap_or(0)
}

/// Removes every payload type's slot, drops the kept values, and returns a
/// byte limit that [`checkin`] raised to tenferro's default.
pub fn clear(engine: &mut dyn Engine) {
    store::with_store(engine, store::clear);
}

#[cfg(test)]
pub(crate) mod tests;
