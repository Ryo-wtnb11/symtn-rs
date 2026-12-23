//! One value per payload type kept in the caller's CPU or CUDA engine between
//! calls: entries of the engine's extension store
//! (`ExecutionEngine::take_extension_caches`), under the store's own entry and
//! retained-byte limits.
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
//! Each slot counts its cold checkouts, shed and refused check-ins ([`SlotStats`])
//! next to its value, so a value dropped under the limits is never silent.
//!
//! On any other engine (a CUDA engine without the `cuda` feature, a custom
//! engine), nothing is kept:
//! [`checkout`] finds nothing, [`checkin`] drops the value, [`retained_bytes`]
//! is 0, [`stats`] all zero and [`clear`] does nothing.

use tenferro_tensor::Engine;

mod store {
    use std::any::{type_name, TypeId};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::sync::{Mutex, PoisonError};

    use tenferro_cpu::{with_cpu_engine, CpuEngine};
    use tenferro_runtime::{
        ExecutionEngine, ExtensionCacheKey, ExtensionCacheSelector, ExtensionCacheStore,
    };
    use tenferro_tensor::Engine;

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
        stats: SlotStats,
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
        f: Option<impl FnOnce(&mut ExtensionCacheStore) -> R>,
    ) -> Option<R> {
        let f = f?;
        let store = engine.take_extension_caches();
        let mut txn = StoreTxn {
            engine,
            store: Some(store),
        };
        txn.store.as_mut().map(f)
    }

    /// Runs `f` on the CPU or CUDA engine's extension store; `None` on any
    /// other engine.
    pub(super) fn with_store<R>(
        engine: &mut dyn Engine,
        f: impl FnOnce(&mut ExtensionCacheStore) -> R,
    ) -> Option<R> {
        let mut f = Some(f);
        if let Some(result) = with_cpu_engine(engine, |cpu: &mut CpuEngine| lend(cpu, f.take())) {
            return result;
        }
        #[cfg(feature = "cuda")]
        if let Some(result) = with_cuda_engine(engine, |cuda| lend(cuda, f.take())) {
            return result;
        }
        None
    }

    pub(super) fn checkout<T: Send + 'static>(store: &mut ExtensionCacheStore) -> Option<T> {
        let slot = store.get_mut::<Slot<T>>(&key::<T>())?;
        let value = held(slot).take();
        if value.is_none() {
            slot.stats.cold_checkouts += 1;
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

    fn slot_stats<T: Send + 'static>(store: &mut ExtensionCacheStore) -> SlotStats {
        store
            .get::<Slot<T>>(&key::<T>())
            .map_or_else(SlotStats::default, |slot| slot.stats)
    }

    type Reader = fn(&mut ExtensionCacheStore) -> SlotStats;

    /// The counts reader of every payload type that has created a slot in
    /// any engine, so [`stats`] sums every slot of the family without a list
    /// of payload types that a new one could miss. Why process-global: it
    /// holds one function pointer per payload type, a finite set the program
    /// fixes; the store offers no walk over typed values.
    static READERS: Mutex<Vec<(TypeId, Reader)>> = Mutex::new(Vec::new());

    fn register<T: Send + 'static>() {
        let mut readers = READERS.lock().unwrap_or_else(PoisonError::into_inner);
        if !readers.iter().any(|&(id, _)| id == TypeId::of::<T>()) {
            readers.push((TypeId::of::<T>(), slot_stats::<T>));
        }
    }

    /// The family's retained bytes and its counts summed over every slot.
    pub(super) fn stats(store: &mut ExtensionCacheStore) -> (usize, SlotStats) {
        let readers = READERS.lock().unwrap_or_else(PoisonError::into_inner);
        let mut sum = SlotStats::default();
        for (_, read) in readers.iter() {
            let slot = read(store);
            sum.cold_checkouts += slot.cold_checkouts;
            sum.shed_checkins += slot.shed_checkins;
            sum.dropped_checkins += slot.dropped_checkins;
        }
        (retained_bytes(store), sum)
    }

    fn insert<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        key: ExtensionCacheKey,
        value: Option<T>,
        stats: SlotStats,
        charge: fn(&T) -> usize,
    ) {
        register::<T>();
        store.put_with_retained_bytes(
            key,
            Slot {
                value: Mutex::new(value),
                stats,
            },
            move |slot: &Slot<T>| {
                let value = slot.value.lock().unwrap_or_else(PoisonError::into_inner);
                slot_charge(value.as_ref(), charge)
            },
        );
    }

    pub(super) fn checkin<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        mut value: T,
        charge: fn(&T) -> usize,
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
        let fits = |charge: usize| {
            limits
                .max_retained_bytes()
                .is_none_or(|limit| foreign.saturating_add(charge) <= limit.get())
        };
        let entries_fit = ours_now.is_some() || store.len() < limits.max_entries().get();
        let mut shed_some = false;
        if let Some(limit) = limits.max_retained_bytes() {
            if entries_fit && !fits(slot_charge(Some(&value), charge)) {
                let budget = limit
                    .get()
                    .saturating_sub(foreign)
                    .saturating_sub(slot_charge(None, charge));
                shed(&mut value, budget);
                shed_some = true;
            }
        }
        if !(entries_fit && fits(slot_charge(Some(&value), charge))) {
            // The refusal is counted in the slot. A first refusal creates the
            // empty slot when that alone fits, under the same admission rule.
            match store.get_mut::<Slot<T>>(&key) {
                Some(slot) => slot.stats.dropped_checkins += 1,
                None if entries_fit && fits(slot_charge(None, charge)) => {
                    let stats = SlotStats {
                        dropped_checkins: 1,
                        ..SlotStats::default()
                    };
                    insert(store, key, None, stats, charge);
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
                slot.stats.shed_checkins += shed_checkins;
            }
            None => {
                let stats = SlotStats {
                    shed_checkins,
                    ..SlotStats::default()
                };
                insert(store, key, Some(value), stats, charge);
            }
        }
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

    pub(super) fn retained_bytes(store: &ExtensionCacheStore) -> usize {
        store.stats(SELECTOR).retained_bytes
    }

    pub(super) fn clear(store: &mut ExtensionCacheStore) {
        store.clear_selected(SELECTOR);
    }
}

/// Takes the kept value of type `T` out of the engine, leaving its slot empty;
/// `None` when no value of that type is kept.
pub fn checkout<T: Send + 'static>(engine: &mut dyn Engine) -> Option<T> {
    store::with_store(engine, store::checkout::<T>).flatten()
}

/// Runs `f` on the kept value of type `T` without taking it out, so unlike
/// [`checkout`] an empty slot counts no cold checkout; `f(None)` on an engine
/// that keeps no store.
pub fn peek<T: Send + 'static, R>(engine: &mut dyn Engine, f: impl FnOnce(Option<&T>) -> R) -> R {
    let mut f = Some(f);
    if let Some(result) = store::with_store(engine, |s| {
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
/// An admitted value replaces any value of type `T` kept before (the last
/// writer of that type wins); other payload types keep their own slots.
pub fn checkin<T: Send + 'static>(
    engine: &mut dyn Engine,
    value: T,
    charge: fn(&T) -> usize,
    shed: fn(&mut T, usize),
) {
    store::with_store(engine, |s| store::checkin(s, value, charge, shed));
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
    store::with_store(engine, store::stats).unwrap_or_default()
}

/// The sum of the slots' charges in the engine's store: each slot's fixed
/// allocation, even while empty, plus its kept value's charge; 0 without slots.
pub fn retained_bytes(engine: &mut dyn Engine) -> usize {
    store::with_store(engine, |s| store::retained_bytes(s)).unwrap_or(0)
}

/// Removes every payload type's slot and drops the kept values.
pub fn clear(engine: &mut dyn Engine) {
    store::with_store(engine, store::clear);
}

#[cfg(test)]
pub(crate) mod tests;
