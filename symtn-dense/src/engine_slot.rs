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
//! the value dropped, before anything in the store is mutated: an admitted
//! insertion evicts no foreign entry as long as foreign byte reports do not
//! change between that preflight and the insertion. The store re-reads every
//! dynamic reporter while it inserts, and offers no insertion that skips its
//! own eviction.
//!
//! On any other engine (a CUDA engine without the `cuda` feature, a custom
//! engine), nothing is kept:
//! [`checkout`] finds nothing, [`checkin`] drops the value, [`retained_bytes`]
//! is 0 and [`clear`] does nothing.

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
        store
            .get_mut::<Slot<T>>(&key::<T>())
            .and_then(|slot| held(slot).take())
    }

    pub(super) fn checkin<T: Send + 'static>(
        store: &mut ExtensionCacheStore,
        value: T,
        charge: fn(&T) -> usize,
    ) {
        let key = key::<T>();
        let ours_now = store
            .get_mut::<Slot<T>>(&key)
            .map(|slot| slot_charge(held(slot).as_ref(), charge));
        let foreign = store
            .stats(ExtensionCacheSelector::All)
            .retained_bytes
            .saturating_sub(ours_now.unwrap_or(0));
        let candidate = slot_charge(Some(&value), charge);
        let limits = store.limits();
        let bytes_fit = limits
            .max_retained_bytes()
            .is_none_or(|limit| foreign.saturating_add(candidate) <= limit.get());
        let entries_fit = ours_now.is_some() || store.len() < limits.max_entries().get();
        if !(bytes_fit && entries_fit) {
            return;
        }
        #[cfg(test)]
        super::tests::after_admission();
        match store.get_mut::<Slot<T>>(&key) {
            Some(slot) => *held(slot) = Some(value),
            None => store.put_with_retained_bytes(
                key,
                Slot {
                    value: Mutex::new(Some(value)),
                },
                move |slot: &Slot<T>| {
                    let value = slot.value.lock().unwrap_or_else(PoisonError::into_inner);
                    slot_charge(value.as_ref(), charge)
                },
            ),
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

/// Keeps `value`, whose retained bytes are `charge(value)`, in the engine if
/// the store's limits admit it with every other entry; otherwise drops it.
/// An admitted value replaces any value of type `T` kept before (the last
/// writer of that type wins); other payload types keep their own slots.
pub fn checkin<T: Send + 'static>(engine: &mut dyn Engine, value: T, charge: fn(&T) -> usize) {
    store::with_store(engine, |s| store::checkin(s, value, charge));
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
