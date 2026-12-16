//! symtn's structure caches: process-global, byte-bounded, one
//! wrapper over `quick_cache` for every one of them, and one registry of all
//! of them.
//!
//! They mirror TensorKit 0.17.0 (cfaa073) `@cached` functions
//! (`src/auxiliary/caches.jl`): each memoizes a pure function of its key, so a
//! hit is interchangeable with a rebuild, and only the application clears or
//! sizes them (as fusion-symbols does for its symbol caches). The registry is
//! TensorKit's `GLOBAL_CACHES` (`caches.jl:1-11`, `push!` at `:160-165`):
//! [`structure_cache_infos`], [`set_structure_cache_byte_budget`] and
//! [`clear_structure_caches`](crate::clear_structure_caches) cover every kind, including the
//! completed-transformer and composed-coefficient caches that `symtn-tensors`
//! owns and the GEMM-plan and lane-allocation caches that `symtn-dense`
//! owns, each registered on first use ([`register_structure_cache`]).
//!
//! Why `quick_cache` and not one `RwLock<LruCache>` per cache: a warm hit is
//! one shard read with a borrowed key, eviction weighs entries by their
//! charged bytes, and [`StructureCache::get_or_try_build`] makes concurrent
//! misses of one key build once. ([`StructureCache::publish`] admits a value
//! built outside the cache, for transactions that stage a build before
//! publishing it; racing builders of one key there all build, the first
//! admission wins, and the others count in
//! [`StructureCacheInfo::duplicate_builds`].)

use std::hash::Hash;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use quick_cache::sync::{Cache, EntryAction, GuardResult};
use quick_cache::{Equivalent, Lifecycle, OptionsBuilder, Weighter};

use crate::block_structure::may_publish_since;

/// The structure caches.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum StructureCacheKind {
    /// Fusion-tree keys and sector structure per HomSpace sector signature,
    /// degeneracies excluded (TensorKit `sectorstructure`).
    SectorStructure,
    /// Complete block structure per HomSpace, degeneracies included
    /// (TensorKit `degeneracystructure`).
    DegeneracyStructure,
    /// Completed tree transformers (TensorKit `treetransposer` /
    /// `treebraider`), compiled fusion-aware traces and per-device
    /// restrictions of resident transformers, shared by every Runtime of the
    /// process.
    CompletedTreeTransformer,
    /// Composed fusion-tree transformation coefficients per source
    /// fusion-tree group, degeneracies excluded (TensorKit `fsbraid` /
    /// `fstranspose`), shared by every Runtime of the process.
    TreeTransformCoefficients,
    /// Prepared dense GEMM plans per block geometry (scalar type, extents,
    /// strides, conjugation), shared by every Runtime and engine of the
    /// process. No TensorKit analogue: TensorKit calls BLAS `mul!` per block.
    GemmPlans,
    /// Searched lane allocations of block batches per schedule input (kernel
    /// kind, budget, batch policy, mean work, team, dispatch costs, per-block
    /// serial times and grant inputs), shared by every Runtime and engine of the process.
    /// No TensorKit or QSpace analogue: neither has a model-based lane search
    /// or a cache of its result.
    LaneAllocations,
}

impl StructureCacheKind {
    /// Every structure cache, in a fixed order.
    pub const ALL: [Self; 6] = [
        Self::SectorStructure,
        Self::DegeneracyStructure,
        Self::CompletedTreeTransformer,
        Self::TreeTransformCoefficients,
        Self::GemmPlans,
        Self::LaneAllocations,
    ];
}

/// A snapshot of one structure cache.
///
/// The counters are summed over per-thread stripes without stopping the
/// threads that count: exact once they are quiescent, eventually consistent
/// while they run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StructureCacheInfo {
    kind: StructureCacheKind,
    entries: usize,
    charged_bytes: u64,
    byte_budget: u64,
    max_entry_bytes: u64,
    hits: u64,
    misses: u64,
    admissions: u64,
    evictions: u64,
    rejections: u64,
    duplicate_builds: u64,
}

impl StructureCacheInfo {
    pub fn kind(self) -> StructureCacheKind {
        self.kind
    }
    pub fn entries(self) -> usize {
        self.entries
    }
    /// Bytes charged for the resident entries: a conservative accounting of
    /// what each entry retains, not allocator-observed memory.
    pub fn charged_bytes(self) -> u64 {
        self.charged_bytes
    }
    pub fn byte_budget(self) -> u64 {
        self.byte_budget
    }
    /// The largest entry the cache admits: quick_cache's hot-queue share of
    /// one shard's budget.
    pub fn max_entry_bytes(self) -> u64 {
        self.max_entry_bytes
    }
    pub fn hits(self) -> u64 {
        self.hits
    }
    /// Completed builds offered for admission: admitted, rejected as
    /// oversize, or refused because a reset ran during the build. A build
    /// that loses a publication race to an equal key is not counted here but
    /// in [`Self::duplicate_builds`].
    pub fn misses(self) -> u64 {
        self.misses
    }
    pub fn admissions(self) -> u64 {
        self.admissions
    }
    pub fn evictions(self) -> u64 {
        self.evictions
    }
    /// Builds larger than [`Self::max_entry_bytes`], returned uncached.
    pub fn rejections(self) -> u64 {
        self.rejections
    }
    /// Completed builds not retained because a value for the same key was
    /// already resident when they were published; the resident value was
    /// returned instead. The waste of concurrent misses of one key on a
    /// cache without single-flight. Rejections and builds that straddled a
    /// reset are not counted here. Concurrent misses that the cache resolves
    /// with single-flight (one builds, the others wait for its entry) never
    /// add to it, so a cache admitted only that way reports 0.
    pub fn duplicate_builds(self) -> u64 {
        self.duplicate_builds
    }
}

struct Charged<V: ?Sized> {
    value: Arc<V>,
    bytes: u64,
}

// Why manual: a derive would bound `V: Clone`.
impl<V: ?Sized> Clone for Charged<V> {
    fn clone(&self) -> Self {
        Self {
            value: Arc::clone(&self.value),
            bytes: self.bytes,
        }
    }
}

/// The hot-queue share of each cache: half, so every admissible entry also
/// fits the cold queue.
///
/// quick_cache admits an entry only up to the hot target
/// (`StructureCache::max_entry_bytes`). Once the hot queue is full, a new key
/// enters the cold queue unreferenced, and the over-budget sweep
/// (`shard.rs:advance_cold`) evicts unreferenced cold entries oldest first.
/// The new entry is the youngest. It survives the sweep when its weight fits
/// the cold share and the hot queue is within its target, because the sweep
/// stops at the latest when cold holds only the new entry. (A re-admitted
/// ghost key enters hot past its target; until the next promotion trims hot,
/// a new cold entry can still be swept.)
///
/// Why not quick_cache's default 0.97: an entry larger than the 3% cold share
/// was evicted by its own admission, so every repeat rebuilt it. The price is
/// a largest admissible entry of half the budget instead of 97%, so the
/// default budget is 128 MiB (64 MiB per entry); a larger entry is rejected
/// and counted in [`StructureCacheInfo::rejections`].
///
/// The share must survive budget changes, and quick_cache 0.7.0's
/// `set_capacity` does not keep it on its own (`shard.rs:set_capacity`): from
/// capacity 0 it resets the hot target to its default 0.97, and otherwise it
/// carries over the old target/capacity ratio, which truncation has moved
/// off one half. [`quick_cache_capacity`] therefore hands quick_cache only
/// even capacities, whose half is exact, and never 0.
const HOT_ALLOCATION: f64 = 0.5;

/// The capacity quick_cache gets for byte budget `budget`: the largest even
/// number not above it, so the hot target is exactly half and an exact half
/// carries over to the next capacity; `None` below 2, where nothing is
/// admitted. Exact for budgets up to 2^53 bytes.
///
/// Why not rebuild the quick_cache instance on a budget change instead: the
/// instance would then sit behind a lock or a swappable pointer that every
/// hit reads, and std has no lock-free swap.
fn quick_cache_capacity(budget: u64) -> Option<u64> {
    (budget >= 2).then_some(budget & !1)
}

/// The largest entry a cache with byte budget `budget` admits: the hot
/// target of [`quick_cache_capacity`], which quick_cache enforces
/// (`shard.rs:replace_placeholder`).
fn max_entry_bytes_for(budget: u64) -> u64 {
    quick_cache_capacity(budget).map_or(0, |capacity| capacity / 2)
}

#[derive(Clone)]
struct ChargeWeighter;

impl<K, V: ?Sized> Weighter<K, Charged<V>> for ChargeWeighter {
    fn weight(&self, _: &K, charged: &Charged<V>) -> u64 {
        charged.bytes
    }
}

/// Counter stripes per cache, as fusion-symbols stripes its hit counters
/// (0.9.1 `src/cache.rs:HIT_STRIPES`): twice quick_cache's eight
/// `sharded-lock` reader stripes, so up to 16 concurrent threads count on
/// distinct cache lines while a snapshot sums only 16 lines.
const COUNTER_STRIPES: usize = 16;

/// One thread's counters, alone on its cache line pair.
#[repr(align(128))]
#[derive(Default)]
struct CounterStripe {
    hits: AtomicU64,
    misses: AtomicU64,
    admissions: AtomicU64,
    evictions: AtomicU64,
    rejections: AtomicU64,
    duplicate_builds: AtomicU64,
}

type Counters = [CounterStripe; COUNTER_STRIPES];

/// This thread's counter stripe, assigned round-robin on first use.
fn counter_stripe(counters: &Counters) -> &CounterStripe {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static STRIPE: usize = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    &counters[STRIPE.try_with(|stripe| *stripe).unwrap_or(0) % COUNTER_STRIPES]
}

/// The sum of one counter over every stripe. Relaxed and unsynchronized
/// with the counting threads: exact once they are quiescent, eventually
/// consistent while they run.
fn counter_sum(counters: &Counters, counter: impl Fn(&CounterStripe) -> &AtomicU64) -> u64 {
    counters
        .iter()
        .map(|stripe| counter(stripe).load(Ordering::Relaxed))
        .sum()
}

#[derive(Clone)]
struct CountEvictions(Arc<Counters>);

impl<K, V> Lifecycle<K, V> for CountEvictions {
    /// Evicted items, dropped when the request ends, outside the shard lock
    /// (as quick_cache's default lifecycle does).
    type RequestState = Vec<(K, V)>;

    fn on_evict(&self, evicted: &mut Self::RequestState, key: K, value: V) {
        counter_stripe(&self.0)
            .evictions
            .fetch_add(1, Ordering::Relaxed);
        evicted.push((key, value));
    }
}

/// One structure cache: values are `Arc<V>`, weighed by the bytes the caller
/// charges for them. Cross-crate only for the completed-transformer and
/// composed-coefficient caches, whose owners live in `symtn-tensors`, and the
/// GEMM-plan and lane-allocation caches, whose owner lives in `symtn-dense`.
#[doc(hidden)]
pub struct StructureCache<K, V: ?Sized> {
    kind: StructureCacheKind,
    entries: Cache<K, Charged<V>, ChargeWeighter, rustc_hash::FxBuildHasher, CountEvictions>,
    /// Read-held while an admission checks the reset epoch and inserts;
    /// write-held by [`Self::clear`]. A build that straddles a reset is
    /// therefore either wiped by the clear or refused by the epoch check.
    publication: RwLock<()>,
    /// The byte budget, which bounds the charged bytes. quick_cache holds
    /// [`quick_cache_capacity`] of it; written under the publication write
    /// lock.
    budget: AtomicU64,
    /// Striped so that a warm hit writes no cache line every thread writes;
    /// shared with the eviction lifecycle.
    counters: Arc<Counters>,
}

impl<K, V> StructureCache<K, V>
where
    K: Eq + Hash + Clone,
    V: ?Sized,
{
    /// One shard: entries are heavy-tailed, and the largest must fit the
    /// hot share of the one shard (the U(1) `V^6 <- V^6` structures charge
    /// 30-46 MB, within the 64 MiB hot share of the default budget; more
    /// shards would force a larger budget). A hit takes only the shard's read lock, so one
    /// shard adds no contention.
    pub fn new(kind: StructureCacheKind, byte_budget: u64) -> Self {
        let counters: Arc<Counters> = Arc::default();
        // A budget below 2 admits nothing; quick_cache still gets a real
        // capacity so its ghost records keep a size for a later budget.
        let capacity =
            quick_cache_capacity(byte_budget).unwrap_or(DEFAULT_STRUCTURE_CACHE_BYTE_BUDGET);
        let options = OptionsBuilder::new()
            .shards(1)
            .hot_allocation(HOT_ALLOCATION)
            .weight_capacity(capacity)
            .estimated_items_capacity(1024)
            .build()
            .expect("structure cache options are valid");
        Self {
            kind,
            entries: Cache::with_options(
                options,
                ChargeWeighter,
                rustc_hash::FxBuildHasher,
                CountEvictions(Arc::clone(&counters)),
            ),
            publication: RwLock::new(()),
            budget: AtomicU64::new(byte_budget),
            counters,
        }
    }

    /// A warm hit: one shard read, no allocation.
    ///
    /// Why no front holding the last admitted entry: a shared front's lock
    /// is a word every hit writes, so hits stopped scaling past one thread.
    pub fn get<Q>(&self, key: &Q) -> Option<Arc<V>>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        self.probe_lookup();
        let found = self.entries.get(key)?;
        self.stripe().hits.fetch_add(1, Ordering::Relaxed);
        Some(found.value)
    }

    fn stripe(&self) -> &CounterStripe {
        counter_stripe(&self.counters)
    }

    #[inline]
    fn probe_lookup(&self) {
        #[cfg(test)]
        if self.kind == StructureCacheKind::SectorStructure {
            crate::probe::hit(crate::probe::Event::SectorStructureLookup);
        }
    }

    /// Publishes a value built since reset epoch `epoch`, or returns the
    /// entry another caller published first. Returned uncached when it is
    /// larger than one shard or its build straddled a reset. The flag says
    /// whether the returned value is resident: admitted now, or the earlier
    /// winner.
    ///
    /// The placeholder guard is held only across the epoch check and one
    /// insert: no caller code runs under it, so a concurrent caller of the
    /// same key never waits on a build.
    pub fn publish(&self, key: &K, value: Arc<V>, bytes: u64, epoch: usize) -> (Arc<V>, bool) {
        self.probe_lookup();
        match self.entries.get_value_or_guard(key, None) {
            GuardResult::Value(existing) => {
                self.stripe()
                    .duplicate_builds
                    .fetch_add(1, Ordering::Relaxed);
                (existing.value, true)
            }
            GuardResult::Guard(guard) => self.admit(value, bytes, epoch, |charged| {
                let _ = guard.insert(charged);
            }),
            GuardResult::Timeout => unreachable!("a lookup without a timeout never times out"),
        }
    }

    /// Counts a build its caller found heavier than
    /// [`StructureCacheInfo::max_entry_bytes`] and returned uncached without
    /// staging its owned key: one miss and one rejection, as [`Self::publish`]
    /// counts such a build.
    pub fn reject(&self) {
        let stripe = self.stripe();
        stripe.misses.fetch_add(1, Ordering::Relaxed);
        stripe.rejections.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds `bytes` to the charge of `key` while `value` is its resident
    /// entry: a lazily derived part of an entry joins the budget when it
    /// materializes. Never waits; a key being admitted is left alone, and an
    /// absent key is skipped, since no resident entry retains the part.
    ///
    /// Side effects of quick_cache's `entry`, all accepted:
    /// - the touch counts as a use of the entry for eviction order;
    /// - a weight increase does not evict by itself, so the cache may sit
    ///   above its budget by `bytes` until the next insert evicts;
    /// - between the residency check and `entry` the key may be evicted, and
    ///   then a placeholder is created and dropped, which forgets that key's
    ///   ghost (recently evicted) record. Rare and harmless: no value is
    ///   charged or retained.
    ///
    /// Returns whether it charged: `value` was the resident entry of `key`.
    pub(crate) fn add_charge(&self, key: &K, value: &Arc<V>, bytes: u64) -> bool {
        if !self.entries.contains_key(key) {
            return false;
        }
        matches!(
            self.entries
                .entry(key, Some(std::time::Duration::ZERO), |_, charged| {
                    let resident = Arc::ptr_eq(&charged.value, value);
                    if resident {
                        charged.bytes = charged.bytes.saturating_add(bytes);
                    }
                    EntryAction::Retain(resident)
                }),
            quick_cache::sync::EntryResult::Retained(true)
        )
    }

    /// The entry for `key`, built by `build` on a miss. Concurrent misses of
    /// one key build once; a failed build is not cached. A waiter blocks its
    /// thread until the build ends, so `build` must not wait on work that a
    /// waiting thread would run.
    pub fn get_or_try_build<E>(
        &self,
        key: &K,
        epoch: usize,
        build: impl FnOnce() -> Result<(Arc<V>, u64), E>,
    ) -> Result<Arc<V>, E> {
        self.probe_lookup();
        match self.entries.get_value_or_guard(key, None) {
            GuardResult::Value(existing) => {
                self.stripe().hits.fetch_add(1, Ordering::Relaxed);
                Ok(existing.value)
            }
            GuardResult::Guard(guard) => {
                let (value, bytes) = build()?;
                Ok(self
                    .admit(value, bytes, epoch, |charged| {
                        let _ = guard.insert(charged);
                    })
                    .0)
            }
            GuardResult::Timeout => unreachable!("a lookup without a timeout never times out"),
        }
    }

    fn admit(
        &self,
        value: Arc<V>,
        bytes: u64,
        epoch: usize,
        insert: impl FnOnce(Charged<V>),
    ) -> (Arc<V>, bool) {
        let stripe = self.stripe();
        stripe.misses.fetch_add(1, Ordering::Relaxed);
        let _publication = self
            .publication
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // quick_cache drops an item heavier than its hot target without a
        // trace; the rejection is counted here instead. Checked under the
        // lock, so a budget change cannot slip between check and insert.
        let max_entry_bytes = self.max_entry_bytes();
        if max_entry_bytes == 0 || bytes > max_entry_bytes {
            stripe.rejections.fetch_add(1, Ordering::Relaxed);
            return (value, false);
        }
        if !may_publish_since(epoch) {
            return (value, false);
        }
        insert(Charged {
            value: Arc::clone(&value),
            bytes,
        });
        stripe.admissions.fetch_add(1, Ordering::Relaxed);
        (value, true)
    }

    pub(crate) fn clear(&self) {
        let _publication = self
            .publication
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.entries.clear();
        for stripe in self.counters.iter() {
            for counter in [
                &stripe.hits,
                &stripe.misses,
                &stripe.admissions,
                &stripe.evictions,
                &stripe.rejections,
                &stripe.duplicate_builds,
            ] {
                counter.store(0, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn set_byte_budget(&self, bytes: u64) {
        let _publication = self
            .publication
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.budget.store(bytes, Ordering::Relaxed);
        match quick_cache_capacity(bytes) {
            Some(capacity) => self.entries.set_capacity(capacity),
            None => {
                // Every resident entry is over this budget: evicted, and
                // counted as quick_cache's lifecycle counts evictions.
                // quick_cache keeps its last capacity, so its hot share is
                // still exact when a later budget re-enables the cache.
                let evicted = self.entries.len() as u64;
                self.entries.clear();
                self.stripe()
                    .evictions
                    .fetch_add(evicted, Ordering::Relaxed);
            }
        }
    }

    fn max_entry_bytes(&self) -> u64 {
        max_entry_bytes_for(self.budget.load(Ordering::Relaxed))
    }

    pub fn info(&self) -> StructureCacheInfo {
        StructureCacheInfo {
            kind: self.kind,
            entries: self.entries.len(),
            charged_bytes: self.entries.weight(),
            byte_budget: self.budget.load(Ordering::Relaxed),
            max_entry_bytes: self.max_entry_bytes(),
            hits: counter_sum(&self.counters, |stripe| &stripe.hits),
            misses: counter_sum(&self.counters, |stripe| &stripe.misses),
            admissions: counter_sum(&self.counters, |stripe| &stripe.admissions),
            evictions: counter_sum(&self.counters, |stripe| &stripe.evictions),
            rejections: counter_sum(&self.counters, |stripe| &stripe.rejections),
            duplicate_builds: counter_sum(&self.counters, |stripe| &stripe.duplicate_builds),
        }
    }
}

/// The control surface of one registered cache, for a kind whose owner
/// lives outside `symtn-core`.
#[doc(hidden)]
pub trait ErasedStructureCacheControl: Sync {
    fn info(&self) -> StructureCacheInfo;
    fn clear(&self);
    fn set_byte_budget(&self, bytes: u64);
}

/// Process default of every structure cache's byte budget.
pub(crate) const DEFAULT_STRUCTURE_CACHE_BYTE_BUDGET: u64 = 128 * 1024 * 1024;

/// The slot of an externally owned kind: its owner registers on first use.
/// A budget configured earlier is held here and handed to the owner at
/// registration.
struct ExternalSlot {
    control: OnceLock<&'static dyn ErasedStructureCacheControl>,
    pending_budget: Mutex<Option<u64>>,
}

impl ExternalSlot {
    const fn new() -> Self {
        Self {
            control: OnceLock::new(),
            pending_budget: Mutex::new(None),
        }
    }
}

static COMPLETED_TREE_TRANSFORMER: ExternalSlot = ExternalSlot::new();
static TREE_TRANSFORM_COEFFICIENTS: ExternalSlot = ExternalSlot::new();
static GEMM_PLANS: ExternalSlot = ExternalSlot::new();
static LANE_ALLOCATIONS: ExternalSlot = ExternalSlot::new();

fn external_slot(kind: StructureCacheKind) -> Option<&'static ExternalSlot> {
    match kind {
        StructureCacheKind::CompletedTreeTransformer => Some(&COMPLETED_TREE_TRANSFORMER),
        StructureCacheKind::TreeTransformCoefficients => Some(&TREE_TRANSFORM_COEFFICIENTS),
        StructureCacheKind::GemmPlans => Some(&GEMM_PLANS),
        StructureCacheKind::LaneAllocations => Some(&LANE_ALLOCATIONS),
        StructureCacheKind::SectorStructure | StructureCacheKind::DegeneracyStructure => None,
    }
}

/// Why a registration was refused.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureCacheRegistrationError {
    /// `symtn-core` owns this kind itself.
    OwnedByCore,
    /// Another owner registered this kind first.
    AlreadyRegistered,
}

/// Registers the owner of an externally owned kind and returns the byte
/// budget it must start with. Called once, from the owner's lazy
/// initializer; the control may not call back into the owner's initializer.
///
/// Refusal is an error, not a panic. Why not a sealed token instead: any
/// token constructor this crate exposes to `symtn-tensors` is public to
/// every crate, so the slot cannot be reserved by type. A refused owner
/// must run without admitting anything, since the registry cannot clear
/// it.
#[doc(hidden)]
pub fn register_structure_cache(
    kind: StructureCacheKind,
    control: &'static dyn ErasedStructureCacheControl,
) -> Result<u64, StructureCacheRegistrationError> {
    let slot = external_slot(kind).ok_or(StructureCacheRegistrationError::OwnedByCore)?;
    let pending = slot
        .pending_budget
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot.control
        .set(control)
        .map_err(|_| StructureCacheRegistrationError::AlreadyRegistered)?;
    Ok(pending.unwrap_or(DEFAULT_STRUCTURE_CACHE_BYTE_BUDGET))
}

/// A snapshot of one structure cache. A registered kind not yet in use
/// reports an empty cache with its pending budget.
#[doc(hidden)]
pub fn structure_cache_info(kind: StructureCacheKind) -> StructureCacheInfo {
    let slot = match kind {
        StructureCacheKind::SectorStructure => {
            return crate::fusion_space::sector_structure_cache().info()
        }
        StructureCacheKind::DegeneracyStructure => {
            return crate::fusion_space::degeneracy_structure_cache().info()
        }
        StructureCacheKind::CompletedTreeTransformer => &COMPLETED_TREE_TRANSFORMER,
        StructureCacheKind::TreeTransformCoefficients => &TREE_TRANSFORM_COEFFICIENTS,
        StructureCacheKind::GemmPlans => &GEMM_PLANS,
        StructureCacheKind::LaneAllocations => &LANE_ALLOCATIONS,
    };
    if let Some(control) = slot.control.get() {
        return control.info();
    }
    let budget = slot
        .pending_budget
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .unwrap_or(DEFAULT_STRUCTURE_CACHE_BYTE_BUDGET);
    StructureCacheInfo {
        kind,
        entries: 0,
        charged_bytes: 0,
        byte_budget: budget,
        max_entry_bytes: max_entry_bytes_for(budget),
        hits: 0,
        misses: 0,
        admissions: 0,
        evictions: 0,
        rejections: 0,
        duplicate_builds: 0,
    }
}

/// Snapshots of every structure cache, in [`StructureCacheKind::ALL`] order.
#[doc(hidden)]
pub fn structure_cache_infos() -> Vec<StructureCacheInfo> {
    StructureCacheKind::ALL
        .into_iter()
        .map(structure_cache_info)
        .collect()
}

/// Sets one cache's byte budget; entries beyond it are evicted. Owned by the
/// application: library code never calls it. A registered kind not yet in
/// use starts with this budget.
#[doc(hidden)]
pub fn set_structure_cache_byte_budget(kind: StructureCacheKind, bytes: u64) {
    let slot = match kind {
        StructureCacheKind::SectorStructure => {
            return crate::fusion_space::sector_structure_cache().set_byte_budget(bytes)
        }
        StructureCacheKind::DegeneracyStructure => {
            return crate::fusion_space::degeneracy_structure_cache().set_byte_budget(bytes)
        }
        StructureCacheKind::CompletedTreeTransformer => &COMPLETED_TREE_TRANSFORMER,
        StructureCacheKind::TreeTransformCoefficients => &TREE_TRANSFORM_COEFFICIENTS,
        StructureCacheKind::GemmPlans => &GEMM_PLANS,
        StructureCacheKind::LaneAllocations => &LANE_ALLOCATIONS,
    };
    let control = {
        let mut pending = slot
            .pending_budget
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot.control.get() {
            Some(control) => *control,
            None => {
                *pending = Some(bytes);
                return;
            }
        }
    };
    // Outside the slot lock: the owner's initializer takes it.
    control.set_byte_budget(bytes);
}

/// Clears the registered kinds; the caller holds the reset lock and has
/// opened the odd epoch.
pub(crate) fn clear_registered_structure_caches() {
    for slot in [
        &COMPLETED_TREE_TRANSFORMER,
        &TREE_TRANSFORM_COEFFICIENTS,
        &GEMM_PLANS,
        &LANE_ALLOCATIONS,
    ] {
        if let Some(control) = slot.control.get() {
            control.clear();
        }
    }
}

impl<K, V> ErasedStructureCacheControl for StructureCache<K, V>
where
    K: Eq + Hash + Clone + Send + Sync,
    V: ?Sized + Send + Sync,
{
    fn info(&self) -> StructureCacheInfo {
        StructureCache::info(self)
    }

    fn clear(&self) {
        StructureCache::clear(self)
    }

    fn set_byte_budget(&self, bytes: u64) {
        StructureCache::set_byte_budget(self, bytes)
    }
}

#[cfg(test)]
mod tests;
