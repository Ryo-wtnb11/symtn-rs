//! Topology-keyed contraction-plan cache behind [`Network::contract`].
//!
//! The cache key is the network *topology*: per-operand label lists, conj
//! flags, codomain ranks and written `;` splits, plus the output labels and
//! the [`Optimizer`] choice. Leg dimensions are deliberately NOT part of the
//! key: a pairwise contraction order is correct for any dimensions, and
//! truncation drifts bond dimensions every sweep — an exact-dims key would
//! miss every iteration. Each entry stores the dimensions it was planned
//! under; the [`ReplanPolicy`] decides whether a dimension change forces a
//! re-plan. The default ([`ReplanPolicy::BakeOnce`]) finds the order once at
//! real dims and reuses it for any later dims — the standard "search once,
//! reuse the path regardless of rank" design (cotengra's reusable
//! `ContractionTree`, `@tensoropt`'s compile-time bake) — so the
//! (χ-dependent) order search is paid at most once per topology, not per χ.
//! Eviction is LRU; ordinary pairwise contraction routes in `symtn-tensors`
//! are resolved eagerly instead.
//!
//! Ownership is split by what is kept. The plans, their configuration and
//! their counters are one process-wide store, like the structure caches of
//! `symtn::cache`: a plan is metadata over a bounded key set, so every
//! thread and engine shares it. The idle execution workspaces, which hold
//! step-result payloads (device buffers on a CUDA engine), are execution
//! scratch and live in the engine the call ran on, next to its eager
//! scratch ([`symtn::scratch`]): two engines never share one, and dropping
//! an engine frees them. A CUDA-payload call keeps its workspace in the CUDA
//! engine of its device; Host, `Mixed` and tracked calls in the engine that
//! runs Host payloads.
//!
//! The bounds on what an engine keeps are the public contract of
//! [`plan_cache`](crate::plan_cache).

use std::any::{Any, TypeId};
use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use lru::LruCache;
use symtn::bounds::TensorScalar;
use symtn::expert::TensorStorage;
use symtn::sector::TypedSectorAdmission;
use symtn::{Error, ExecContext, Tensor};

mod config;

pub use config::{
    Optimizer, PlanCacheConfig, PlanCacheStats, ReplanPolicy, WorkspaceStats,
    DEFAULT_PLAN_CACHE_CAPACITY, DEFAULT_REPLAN_DRIFT_FACTOR,
};

use crate::labels::TemporaryLabel;
use crate::network::{Network, NetworkExecutionWorkspace, NetworkModeDispatch, PlannedNetwork};
use crate::optimizer::GreedyDenseOptimizer;
use crate::plan::push_label;
use symtn::__network;

#[derive(Clone, PartialEq, Eq, Hash)]
struct OperandTopology {
    labels: Vec<TemporaryLabel>,
    conj: bool,
    /// Codomain rank of the operand tensor: it fixes the conj label
    /// rotation, so it is structural even though it is not a label.
    codomain_rank: usize,
    written_split: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct NetworkTopology {
    operands: Vec<OperandTopology>,
    output: Vec<TemporaryLabel>,
    output_codomain_rank: Option<usize>,
    optimizer: Optimizer,
}

struct CacheEntry {
    planned: Arc<PlannedNetwork>,
    /// Flat leg dims per operand at plan time (written leg order).
    dims_snapshot: Vec<Vec<usize>>,
}

/// The idle network workspaces one engine keeps between
/// [`Network::contract`] calls: one value in the engine's extension store
/// (the `symtn::scratch` family), checked out for a call and checked in
/// after it.
///
/// The store's byte limit is the only byte bound: a check-in that does not
/// fit sheds idle workspaces of any plan and payload type until it does:
/// first those that would not fit even alone, so that one of them does not
/// evict the others for nothing, then the least recently parked. Why not
/// first come, first kept: a workspace that parked first would then hold the
/// bytes for as long as it is not leased, every other plan would reallocate
/// its intermediates on every call, and a call's cost would depend on which
/// caller happened to park first. The tradeoff: two workspaces that do not fit together and
/// alternate call by call evict each other on every return; such a workload
/// needs a larger store limit, set by the caller: an automatic one follows
/// [`Self::need`].
#[derive(Default)]
struct EngineWorkspaces {
    /// Least recently parked first. At most one per plan and payload type:
    /// the engine is `&mut` for a call, so its calls never overlap.
    // ponytail: linear scans over this engine's idle workspaces (at most
    // `PlanCacheConfig::capacity`); index by plan if an engine runs hundreds.
    idle: Vec<IdleWorkspace>,
    /// Sum of `idle[..].bytes`.
    retained: usize,
    /// Sum of `idle[..].shell`.
    shells: usize,
    stats: WorkspaceStats,
}

struct IdleWorkspace {
    /// The plan this workspace replays. Why a `Weak` and not the plan's
    /// address or token: it keeps the address from being reused while the
    /// entry lives, and it tells a dead plan's entry apart, which a cold
    /// create drops.
    plan: Weak<PlannedNetwork>,
    /// [`NetworkExecutionWorkspace::retained_idle_bytes`].
    bytes: usize,
    /// The box's own allocation.
    shell: usize,
    /// Whether every payload is a Host `Vec`.
    host: bool,
    workspace: Box<dyn Any + Send>,
}

impl EngineWorkspaces {
    /// What the engine's store is charged.
    fn charge(&self) -> usize {
        self.retained
            .saturating_add(self.shells)
            .saturating_add(self.list_bytes())
    }

    /// The part of [`Self::charge`] the store's automatic limit follows: the
    /// workspace parked last, which the call that just ran needs again.
    ///
    /// Why not one with device parts: a Host engine keeps the workspaces of
    /// `Mixed` calls too, and their device buffers are not Host scratch.
    fn need(&self) -> usize {
        self.idle
            .last()
            .filter(|idle| idle.host)
            .map_or(0, |idle| idle.bytes.saturating_add(idle.shell))
            .saturating_add(self.list_bytes())
    }

    fn list_bytes(&self) -> usize {
        self.idle.capacity() * std::mem::size_of::<IdleWorkspace>()
    }

    /// The store-limit shed: evicts every workspace that would not fit
    /// `budget` even alone, then the least recently parked ones until the
    /// charge fits.
    fn shed(&mut self, budget: usize) {
        // An entry alone is still charged next to the list's own storage.
        let entries = budget.saturating_sub(self.list_bytes());
        self.stats.workspace_byte_evictions +=
            self.drop_where(|idle| idle.bytes.saturating_add(idle.shell) > entries);
        while self.charge() > budget && !self.idle.is_empty() {
            self.evict_oldest();
        }
    }

    fn evict_oldest(&mut self) {
        let idle = self.idle.remove(0);
        self.release(&idle);
        self.stats.workspace_byte_evictions += 1;
    }

    fn release(&mut self, idle: &IdleWorkspace) {
        self.retained -= idle.bytes;
        self.shells -= idle.shell;
    }

    /// The idle workspace of `plan` and type `W`, if this engine keeps one,
    /// with the plan handle it was parked under.
    fn take<W: Any + Send>(
        &mut self,
        plan: &Arc<PlannedNetwork>,
    ) -> Option<(Weak<PlannedNetwork>, Box<W>)> {
        let index = self.idle.iter().rposition(|idle| {
            std::ptr::eq(idle.plan.as_ptr(), Arc::as_ptr(plan)) && idle.workspace.is::<W>()
        })?;
        let idle = self.idle.remove(index);
        self.release(&idle);
        let workspace = idle.workspace.downcast().ok()?;
        Some((idle.plan, workspace))
    }

    /// Drops the idle workspaces of plans no cache entry or running call
    /// holds any more. O(idle), paid only when a call creates a workspace.
    fn drop_dead_plans(&mut self) {
        self.drop_where(|idle| idle.plan.strong_count() == 0);
    }

    /// Drops the idle workspaces `matches` selects; how many it dropped.
    fn drop_where(&mut self, matches: impl Fn(&IdleWorkspace) -> bool) -> u64 {
        let dropped: Vec<_> = self.idle.extract_if(.., |idle| matches(idle)).collect();
        for idle in &dropped {
            self.release(idle);
        }
        dropped.len() as u64
    }

    /// Evicts least recently parked workspaces until at most `max_idle` are
    /// left.
    fn bound(&mut self, max_idle: NonZeroUsize) {
        while self.idle.len() > max_idle.get() {
            self.evict_oldest();
        }
    }

    fn park(&mut self, idle: IdleWorkspace) {
        self.retained += idle.bytes;
        self.shells += idle.shell;
        self.idle.push(idle);
    }

    fn stats(&self) -> WorkspaceStats {
        WorkspaceStats {
            idle_workspaces: self.idle.len(),
            retained_workspace_bytes: self.retained,
            ..self.stats
        }
    }
}

/// The idle-workspace statistics of the engine `cx` runs its Host payloads
/// on, for the [`Network::contract`] calls it kept state for since it was
/// built or [`symtn::scratch::trim`]med: pass a CPU or CUDA engine itself.
/// A `HeteroEngine` reports its CPU engine, which keeps its Host and `Mixed`
/// calls' workspaces; its CUDA-payload calls keep theirs in the CUDA engine
/// of their device. All zero on an engine that keeps no extension store.
pub fn workspace_stats(cx: &mut (impl ExecContext + ?Sized)) -> WorkspaceStats {
    __network::peek_engine_value(cx, |kept: Option<&EngineWorkspaces>| {
        kept.map_or_else(WorkspaceStats::default, EngineWorkspaces::stats)
    })
}

#[derive(Clone)]
pub(crate) struct CachedPlan {
    planned: Arc<PlannedNetwork>,
    /// How many idle workspaces an engine keeps (`PlanCacheConfig::capacity`);
    /// `None` while the cache is disabled: the call keeps nothing.
    max_idle: Option<NonZeroUsize>,
}

impl CachedPlan {
    /// The plan [`Self::execute`] runs.
    #[cfg(all(test, feature = "autodiff"))]
    pub(crate) fn planned(&self) -> &PlannedNetwork {
        &self.planned
    }

    /// Runs the plan for [`Network::contract`](crate::Network::contract),
    /// which decided the operand count and admission and ran the network
    /// operand preflight (`network_operand_preflight`) on these same tensors
    /// before the lookup; execution relies on that and does not repeat the
    /// identity, rank/split or contracted-leg checks.
    pub(crate) fn execute<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        destination: Option<symtn::Dest<'_, Tensor<R, D, S>, D>>,
    ) -> Result<Option<Tensor<R, D, S>>, Error>
    where
        R: TypedSectorAdmission + Send + Sync + 'static,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar + Send + Sync + 'static,
        S: crate::network::NetworkOperandStorage<R, D> + 'static,
    {
        self.execute_leased(engines, tensors, |planned, engines, tensors, workspace| {
            planned.execute_admitted(engines, tensors, workspace, destination)
        })
    }

    /// One lease lifecycle for every placement: take the engine's workspace
    /// for this plan and `(R, D, S)` from its [`EngineWorkspaces`], run
    /// `execute`, and park the workspace back only on success, so a failed
    /// step quarantines the buffers it may have touched. The engine's value
    /// is out of its store for the call: a panic drops it, freeing that
    /// engine's idle workspaces.
    fn execute_leased<R, D, S>(
        &self,
        engines: &mut symtn::Engines<'_>,
        tensors: &[&Tensor<R, D, S>],
        execute: impl FnOnce(
            &PlannedNetwork,
            &mut symtn::Engines<'_>,
            &[&Tensor<R, D, S>],
            &mut NetworkExecutionWorkspace<R, D, S>,
        ) -> Result<Option<Tensor<R, D, S>>, Error>,
    ) -> Result<Option<Tensor<R, D, S>>, Error>
    where
        R: TypedSectorAdmission + Send + Sync + 'static,
        R::Mode: NetworkModeDispatch<R, D>,
        D: TensorScalar + Send + Sync + 'static,
        S: __network::NetworkPayloadStorage<D> + Send + Sync + 'static,
    {
        let Some(max_idle) = self.max_idle else {
            let mut workspace = NetworkExecutionWorkspace::default();
            return execute(&self.planned, engines, tensors, &mut workspace);
        };
        let mut kept: EngineWorkspaces =
            __network::checkout_engine_value(engines, tensors).unwrap_or_default();
        let (plan, mut workspace) =
            match kept.take::<NetworkExecutionWorkspace<R, D, S>>(&self.planned) {
                Some(kept_workspace) => {
                    kept.stats.workspace_reuses += 1;
                    kept_workspace
                }
                None => {
                    kept.stats.workspaces_created += 1;
                    kept.drop_dead_plans();
                    (Arc::downgrade(&self.planned), Box::default())
                }
            };
        let previous_capacity = workspace.slot_capacity();
        let result = execute(&self.planned, engines, tensors, &mut workspace);
        if workspace.slot_capacity() > previous_capacity {
            kept.stats.workspace_slot_grows += 1;
        }
        if result.is_ok() {
            workspace.clear_slots();
            workspace.park_provider_owners();
            let idle = IdleWorkspace {
                plan,
                bytes: workspace.retained_idle_bytes(),
                shell: std::mem::size_of::<NetworkExecutionWorkspace<R, D, S>>(),
                host: TypeId::of::<S>() == TypeId::of::<Vec<D>>(),
                workspace,
            };
            kept.park(idle);
        }
        // Outside the success branch: a failed call also applies a capacity
        // lowered since the engine's last one.
        kept.bound(max_idle);
        __network::checkin_engine_value(
            engines,
            tensors,
            kept,
            EngineWorkspaces::charge,
            EngineWorkspaces::need,
            EngineWorkspaces::shed,
        );
        result
    }
}

struct PlanCache {
    hits: u64,
    misses: u64,
    replans: u64,
    topology_materializations: u64,
    /// O(1) LRU (HashMap + intrusive linked list): touch-on-hit, evict-LRU-on-
    /// insert, all O(1) — the Rust analog of TensorKit's `LRUCache.jl`-backed
    /// `GlobalLRUCache`. Capacity tracks `PlanCacheConfig::capacity`, resized on
    /// insert if the configured capacity changed.
    map: LruCache<Arc<NetworkTopology>, CacheEntry>,
    /// [`Network::contract`]'s aliases, keyed by the network's precomputed
    /// topology hash combined with the optimizer's. Each alias holds its full
    /// [`NetworkTopology`], which a lookup compares against the network, the
    /// operands' codomain ranks and the optimizer before it hits: a hash
    /// collision is a miss, never another network's plan.
    network_aliases: LruCache<u64, Vec<NetworkAlias>>,
    /// Persisted contraction orders keyed by stable topology text (see
    /// [`topology_text`]), populated by [`load`] and grown on
    /// every fresh search. A disk hit skips the (cold) optimal-order search
    /// entirely — the plancache analog of `@tensoropt`'s compile-time bake.
    /// LRU-bounded by `PlanCacheConfig::capacity`, like `map`.
    disk: LruCache<String, crate::plan::ContractionPlan>,
    /// Whether cross-process persistence is in use. Set by [`load`]
    /// (the application's opt-in) and only then is `disk` consulted/grown.
    /// Off by default so the in-memory replan behavior is byte-identical when
    /// persistence is not used: a persisted order recorded from an early
    /// non-degenerate search must not silently replace a later drift-replan's
    /// fresh search, which the truncation basis (hence energy) depends on.
    persist: bool,
}

struct NetworkAlias {
    topology: Arc<NetworkTopology>,
    dims_snapshot: Vec<Vec<usize>>,
    planned: Weak<PlannedNetwork>,
}

/// Whether `topology` is the topology [`topology_for`] would build for
/// `network`, `tensors` and the (already topology-normalized) `optimizer`,
/// compared field by field without building it.
fn topology_matches<R, D, S>(
    topology: &NetworkTopology,
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
    optimizer: &Optimizer,
) -> bool
where
    R: TypedSectorAdmission,
    S: TensorStorage<D>,
{
    topology.optimizer == *optimizer
        && topology.output == network.output
        && topology.output_codomain_rank == network.output_codomain_rank
        && topology.operands.len() == network.inputs.len()
        && topology.operands.len() == tensors.len()
        && topology
            .operands
            .iter()
            .zip(&network.inputs)
            .zip(&network.conj)
            .zip(&network.codomain_splits)
            .zip(tensors)
            .all(|((((operand, labels), &conj), &split), tensor)| {
                operand.labels == *labels
                    && operand.conj == conj
                    && operand.written_split == split
                    && operand.codomain_rank == tensor.codomain_rank()
            })
}

fn network_alias_hash(network: &Network, optimizer: &Optimizer) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    network.topology_hash.hash(&mut hasher);
    optimizer.hash(&mut hasher);
    hasher.finish()
}

/// [`Network::contract`]'s plan lookup: the network's alias, else the
/// shared topology entry, else a persisted or fresh plan. The optimizer is
/// the configured one, read in the lookup's lock acquisition.
///
/// Hits, misses, promotions and aliases record the lookup, not the
/// execution, so the caller decides every metadata rejection of its operands
/// first. A later execution failure is then a fault in running a plan
/// that stays valid for these operands: the lookup stays counted, and only
/// the workspace leased for that call is quarantined. Why not count a hit
/// only after a successful execution: a miss publishes the fresh plan before
/// it runs, and withdrawing a valid plan (or its hit) on a provider or device
/// fault would only cost the next call a search.
pub(crate) fn get_or_plan_network<R, D, S>(
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
) -> Result<CachedPlan, Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    if tensors.is_empty() {
        return Err(Error::InvalidArgument(
            "network execution requires at least one operand".to_string(),
        ));
    }
    let lookup = with_plan_cache(|config, cache| -> Result<Lookup, Error> {
        let optimizer = &config.optimizer;
        if !config.enabled {
            return Ok(Lookup::Disabled(optimizer.clone()));
        }
        let key = network_alias_hash(network, optimizer);
        let miss = || Ok(Lookup::Miss(key, optimizer.clone()));
        let Some(aliases) = cache.network_aliases.peek(&key) else {
            return miss();
        };
        let Some(alias) = aliases
            .iter()
            .find(|alias| topology_matches(&alias.topology, network, tensors, optimizer))
        else {
            return miss();
        };
        if needs_replan_tensors(config.replan, &alias.dims_snapshot, tensors)? {
            return miss();
        }
        let Some(planned) = alias.planned.upgrade() else {
            return miss();
        };
        let topology = alias.topology.clone();
        cache.network_aliases.promote(&key);
        match promote_if_resident(cache, &topology, planned) {
            Some(planned) => Ok(Lookup::Hit(CachedPlan {
                planned,
                max_idle: Some(lru_capacity(config.capacity)),
            })),
            None => miss(),
        }
    })?;
    let (key, optimizer) = match lookup {
        Lookup::Hit(cached) => return Ok(cached),
        Lookup::Disabled(optimizer) => return plan_uncached(network, tensors, &optimizer),
        Lookup::Miss(key, optimizer) => (key, optimizer),
    };
    plan_through_topology(
        network,
        tensors,
        &optimizer,
        |cache, dims_snapshot, topology, cached, capacity| {
            if cache.network_aliases.cap() != capacity {
                cache.network_aliases.resize(capacity);
            }
            let alias = NetworkAlias {
                topology,
                dims_snapshot,
                planned: Arc::downgrade(&cached.planned),
            };
            let aliases = cache.network_aliases.get_or_insert_mut(key, Vec::new);
            match aliases
                .iter_mut()
                .find(|existing| *existing.topology == *alias.topology)
            {
                Some(existing) => *existing = alias,
                None => aliases.push(alias),
            }
        },
    )
}

/// Clamp a configured capacity to a non-zero LRU capacity (0 would disable
/// caching, which the search-once design never wants — treat it as 1).
fn lru_capacity(capacity: usize) -> NonZeroUsize {
    NonZeroUsize::new(capacity.max(1)).expect("capacity.max(1) is non-zero")
}

impl Default for PlanCache {
    fn default() -> Self {
        Self {
            hits: 0,
            misses: 0,
            replans: 0,
            topology_materializations: 0,
            map: LruCache::new(lru_capacity(DEFAULT_PLAN_CACHE_CAPACITY)),
            network_aliases: LruCache::new(lru_capacity(DEFAULT_PLAN_CACHE_CAPACITY)),
            disk: LruCache::new(lru_capacity(DEFAULT_PLAN_CACHE_CAPACITY)),
            persist: false,
        }
    }
}

/// Serialized-plan-cache format version. Bumped whenever the cost model or an
/// optimizer's order search changes so that a stale on-disk file (which would
/// otherwise replay a now-suboptimal order and silently drift truncation) is
/// rejected on load rather than trusted, and whenever the entry or plan text
/// format changes (4: plan text writes labels escaped, plan header v2).
const PLAN_CACHE_FILE_VERSION: &str = "SYMTN_PLANCACHE 4";

/// Stable one-line text key for a network topology: optimizer, output split
/// and labels, then each operand's conj / codomain rank / written split /
/// labels. Each label is written as a quoted, escaped string (`push_label`,
/// shared with the plan text), so a label holding a separator or a line break
/// cannot make two topologies share one key: `Network` labels are arbitrary
/// strings, not identifiers.
fn topology_text(topology: &NetworkTopology) -> String {
    let mut text = format!("{:?}|", topology.optimizer);
    match topology.output_codomain_rank {
        Some(rank) => text.push_str(&rank.to_string()),
        None => text.push('-'),
    }
    text.push('|');
    for (i, label) in topology.output.iter().enumerate() {
        if i > 0 {
            text.push(',');
        }
        push_label(&mut text, label.as_str());
    }
    for operand in &topology.operands {
        text.push('|');
        text.push(if operand.conj { '1' } else { '0' });
        text.push(':');
        text.push_str(&operand.codomain_rank.to_string());
        text.push(':');
        text.push_str(&operand.written_split.to_string());
        text.push(':');
        for (i, label) in operand.labels.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            push_label(&mut text, label.as_str());
        }
    }
    text
}

/// The process's one plan cache: the configuration and the cache under one
/// lock, so the network hot path resolves enable/replan policy, the
/// optimizer and the lookup together.
#[derive(Default)]
struct PlanCacheHome {
    config: PlanCacheConfig,
    cache: PlanCache,
}

static PLAN_CACHE: LazyLock<Mutex<PlanCacheHome>> = LazyLock::new(Default::default);

/// Runs `f` on the configuration and cache under the process-wide lock. Do
/// not run tensor operations inside `f`. A panic inside it poisons the cache
/// for the process; none of the closures runs user code or a tensor
/// operation.
fn with_plan_cache<T>(f: impl FnOnce(&PlanCacheConfig, &mut PlanCache) -> T) -> T {
    let mut home = PLAN_CACHE.lock().expect("network plan cache poisoned");
    let PlanCacheHome { config, cache } = &mut *home;
    f(config, cache)
}

/// Snapshot of the process's contraction-plan-cache configuration.
pub fn config() -> PlanCacheConfig {
    with_plan_cache(|config, _| config.clone())
}

/// Replaces the process's plan-cache configuration; the one setter (the
/// getter is [`config()`]).
///
/// Retention: compiled plans survive every transition that keeps the cache
/// enabled, so re-tuning never forces a re-plan. Disabling drops all plans
/// and later calls keep nothing, but no engine is reached: what an engine
/// already keeps stays until [`symtn::scratch::trim`] or its drop;
/// lowering `capacity` evicts least-recently-used plans to fit, and each
/// engine keeps at most `capacity` idle workspaces from its next call on.
/// The idle workspaces' bytes are bounded by each engine's extension store
/// (see [`plan_cache`](crate::plan_cache)).
pub fn configure(config: PlanCacheConfig) {
    let mut home = PLAN_CACHE.lock().expect("network plan cache poisoned");
    let PlanCacheHome {
        config: previous,
        cache,
    } = &mut *home;
    if previous.enabled && !config.enabled {
        cache.map.clear();
        cache.network_aliases.clear();
    } else if config.capacity < previous.capacity {
        let capacity = lru_capacity(config.capacity);
        cache.map.resize(capacity);
        cache.network_aliases.resize(capacity);
        cache.disk.resize(capacity);
    }
    *previous = config;
}

/// The process's hit/miss/re-plan counters and current entry counts. The
/// idle workspaces are counted per engine by [`workspace_stats`].
pub fn stats() -> PlanCacheStats {
    with_plan_cache(|_, cache| PlanCacheStats {
        hits: cache.hits,
        misses: cache.misses,
        replans: cache.replans,
        entries: cache.map.len(),
        persisted_orders: cache.disk.len(),
        topology_materializations: cache.topology_materializations,
    })
}

/// Drops every cached plan and resets the counters (not the configuration).
///
/// This includes the persisted orders loaded by [`load`] or recorded since,
/// and it turns persistence off until the next [`load`], so the next miss
/// searches afresh. Files the application wrote from [`save`] are not
/// touched. No engine is reached: an engine drops the idle workspaces of dead
/// plans when a later call creates a workspace on it; before that,
/// [`symtn::scratch::trim`] or dropping the engine frees them.
pub fn clear() {
    with_plan_cache(|_, cache| {
        cache.map.clear();
        cache.network_aliases.clear();
        cache.disk.clear();
        cache.persist = false;
        cache.hits = 0;
        cache.misses = 0;
        cache.replans = 0;
        cache.topology_materializations = 0;
    });
}

/// Serialize the persisted contraction orders (topology text + plan) to a
/// versioned text blob for the application to write to a cache file. Restore
/// it in a later process with [`load`] before the first contraction
/// to skip the cold optimal-order search. The order is topology-only and thus
/// dimension-independent, so one saved file serves every χ.
pub fn save() -> String {
    with_plan_cache(|_, cache| {
        let mut text = String::from(PLAN_CACHE_FILE_VERSION);
        text.push('\n');
        // Sort at save rather than switching `disk` to an ordered map: saving
        // is cold (once per process, at shutdown/checkpoint) while `disk` is
        // read on every cache miss, so paying the sort here keeps the hot
        // lookup path's hash lookup unchanged. Without this, the iteration
        // order (recency order) would make the saved bytes vary run to run
        // for identical content, breaking reproducible builds and
        // content-addressed/git-diffed cache blobs.
        let mut entries: Vec<(&String, &crate::plan::ContractionPlan)> =
            cache.disk.iter().collect();
        entries.sort_by_key(|(topo, _)| topo.as_str());
        for (topo, plan) in entries {
            let plan_text = plan.to_text();
            text.push_str("TOPO ");
            text.push_str(topo);
            text.push('\n');
            text.push_str(&format!("PLAN {}\n", plan_text.lines().count()));
            text.push_str(&plan_text);
            if !plan_text.ends_with('\n') {
                text.push('\n');
            }
        }
        text
    })
}

/// Restore orders saved by [`save`]. A blob whose version header
/// does not match this build is ignored (returns 0): a stale file would
/// replay now-suboptimal orders and silently drift truncation, so it is
/// dropped rather than trusted. Returns the number of orders parsed.
///
/// A corrupt entry is skipped, not fatal: an entry whose `PLAN` line is
/// missing or has no numeric count, whose plan has fewer lines than that
/// count before the next `TOPO ` line, or whose plan text does not parse is
/// dropped, and loading resumes at the next line starting with `TOPO `, so
/// later valid entries still load. No plan line starts with `TOPO `, whatever
/// the labels: plan text writes every label quoted and escaped.
///
/// The persisted store is bounded by `PlanCacheConfig::capacity` entries
/// with least-recently-used eviction, the same bound as the compiled plans;
/// a larger file keeps its last `capacity` orders. [`clear`]
/// empties it and turns persistence off.
///
/// Loading any blob with a matching header, even an empty one, turns
/// persistence on for the process. From then on a topology that has a
/// persisted order replays it instead of searching, on a cold miss *and* on a
/// [`ReplanPolicy::DriftFactor`] drift-replan: drift still rebuilds the plan
/// for the current dimensions, but it does not re-search the order.
pub fn load(text: &str) -> usize {
    let mut lines = text.lines();
    // An empty blob is a fresh persistence file (first run): activate
    // persistence and load nothing. A non-empty blob with a mismatched version
    // header is stale/foreign and is ignored WITHOUT activating persistence, so
    // it neither replays bad orders nor perturbs in-memory replan numerics.
    let header = lines.next();
    if header.is_some() && header != Some(PLAN_CACHE_FILE_VERSION) {
        return 0;
    }
    with_plan_cache(|config, cache| {
        // The application opted into persistence: from now on record and reuse
        // orders through the disk map (even if this file was empty).
        cache.persist = true;
        let capacity = lru_capacity(config.capacity);
        if cache.disk.cap() != capacity {
            cache.disk.resize(capacity);
        }
        // Plan lines start with the plan header, `tensor_count`, `output` or
        // `step` (escaped labels hold no line break), so the next "TOPO " line
        // is a resynchronisation point after a corrupt entry.
        let mut lines = lines.peekable();
        let mut loaded = 0;
        while let Some(topo_line) = lines.next() {
            let Some(topo) = topo_line.strip_prefix("TOPO ") else {
                continue;
            };
            let Some(count) = lines
                .peek()
                .and_then(|l| l.strip_prefix("PLAN "))
                .and_then(|n| n.trim().parse::<usize>().ok())
            else {
                continue;
            };
            lines.next();
            let mut plan_text = String::new();
            let mut framed = 0;
            while framed < count {
                let Some(l) = lines.next_if(|l| !l.starts_with("TOPO ")) else {
                    break;
                };
                plan_text.push_str(l);
                plan_text.push('\n');
                framed += 1;
            }
            if framed != count {
                continue;
            }
            if let Ok(plan) = crate::plan::ContractionPlan::from_text(&plan_text) {
                cache.disk.put(topo.to_string(), plan);
                loaded += 1;
            }
        }
        loaded
    })
}

/// A plan made while some leg was trivial (dim ≤ 1) can encode a degenerate,
/// outer-product-heavy order that fits the real state poorly (reusing it is
/// catastrophically slow — that is what [`ReplanPolicy::BakeOnce`] guards
/// against). Once planned at non-degenerate dims the order is frozen.
fn snapshot_is_degenerate(snapshot: &[Vec<usize>]) -> bool {
    snapshot.iter().flatten().any(|&d| d <= 1)
}

/// Whether a topology-matched cache entry must be re-planned given how its
/// leg dims have drifted, per the [`ReplanPolicy`].
fn needs_replan(policy: ReplanPolicy, snapshot: &[Vec<usize>], current: &[Vec<usize>]) -> bool {
    match policy {
        ReplanPolicy::AlwaysReuse => false,
        // Reuse the once-found path for any real dims (cotengra/@tensoropt
        // style); only replace a plan seeded at degenerate dims, and only
        // once the dims have actually moved off that seed.
        ReplanPolicy::BakeOnce => {
            snapshot_is_degenerate(snapshot)
                && snapshot.iter().flatten().ne(current.iter().flatten())
        }
        ReplanPolicy::DriftFactor(factor) => snapshot
            .iter()
            .flatten()
            .zip(current.iter().flatten())
            .any(|(&snap, &cur)| {
                if snap == cur {
                    return false;
                }
                if snap == 0 || cur == 0 {
                    return true;
                }
                let ratio = snap.max(cur) as f64 / snap.min(cur) as f64;
                ratio > factor
            }),
    }
}

fn needs_replan_tensors<R, D, S>(
    policy: ReplanPolicy,
    snapshot: &[Vec<usize>],
    tensors: &[&Tensor<R, D, S>],
) -> Result<bool, Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    // The per-operand rank guard runs for every policy: the snapshot is only
    // comparable leg by leg when the ranks agree, and a tensor of another rank
    // must force a replan rather than reuse a plan built for a different rank.
    for (operand, dims) in snapshot.iter().enumerate() {
        if tensors[operand].rank() != dims.len() {
            return Ok(true);
        }
    }

    // Past the rank guard the per-axis leg-dimension scan is dead work for the
    // policies whose result never depends on it: `AlwaysReuse` never replans on
    // drift, and a non-degenerate `BakeOnce` snapshot is frozen for any real
    // dims. Skipping the scan loses no error side effect: an axis lookup could
    // only fail on `axis >= rank`, which the guard above already precludes. `DriftFactor` (and a
    // degenerate `BakeOnce` seed) still need the full comparison.
    match policy {
        ReplanPolicy::AlwaysReuse => return Ok(false),
        ReplanPolicy::BakeOnce if !snapshot_is_degenerate(snapshot) => return Ok(false),
        _ => {}
    }

    let mut changed = false;
    let mut exceeds_factor = false;
    for (operand, dims) in snapshot.iter().enumerate() {
        let current_dims = <R::Mode as NetworkModeDispatch<R, D>>::leg_dims(tensors[operand])?;
        for (&snap, current) in dims.iter().zip(current_dims) {
            changed |= snap != current;
            if snap != current {
                exceeds_factor |= match policy {
                    ReplanPolicy::DriftFactor(factor) if snap != 0 && current != 0 => {
                        snap.max(current) as f64 / snap.min(current) as f64 > factor
                    }
                    ReplanPolicy::DriftFactor(_) => true,
                    _ => false,
                };
            }
        }
    }
    Ok(match policy {
        ReplanPolicy::AlwaysReuse => false,
        ReplanPolicy::BakeOnce => snapshot_is_degenerate(snapshot) && changed,
        ReplanPolicy::DriftFactor(_) => exceeds_factor,
    })
}

enum Lookup {
    /// Caching is off; execute uncached with the configured optimizer.
    Disabled(Optimizer),
    Hit(CachedPlan),
    /// The alias key and the configured optimizer.
    Miss(u64, Optimizer),
}

/// Confirms the alias still points at the resident cache entry AND promotes it
/// to most-recently-used in ONE `LruCache::get`: `get` moves the entry to
/// MRU and hands it back, so the residency check (Arc identity) and the LRU
/// touch share a single `NetworkTopology` hash instead of a `peek` (residency)
/// followed by a `promote`. Counts the hit only on a confirmed match. A miss
/// here (evicted, or the topology now maps to a different plan) is harmless: the
/// caller replans, and promoting whatever currently holds the key — or nothing —
/// changes only LRU order.
fn promote_if_resident(
    cache: &mut PlanCache,
    topology: &Arc<NetworkTopology>,
    planned: Arc<PlannedNetwork>,
) -> Option<Arc<PlannedNetwork>> {
    let resident = cache
        .map
        .get(topology)
        .is_some_and(|entry| Arc::ptr_eq(&entry.planned, &planned));
    if resident {
        cache.hits += 1;
        Some(planned)
    } else {
        None
    }
}

fn plan_fresh<R, D, S>(
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
    optimizer: &Optimizer,
) -> Result<PlannedNetwork, Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    match optimizer {
        Optimizer::Greedy => network.plan_admitted(tensors, &GreedyDenseOptimizer),
    }
}

fn topology_for<R, D, S>(
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
    optimizer: &Optimizer,
) -> Arc<NetworkTopology>
where
    R: TypedSectorAdmission,
    S: TensorStorage<D>,
{
    Arc::new(NetworkTopology {
        operands: network
            .inputs
            .iter()
            .zip(&network.conj)
            .zip(&network.codomain_splits)
            .zip(tensors)
            .map(
                |(((labels, &conj), &written_split), tensor)| OperandTopology {
                    labels: labels.clone(),
                    conj,
                    codomain_rank: tensor.codomain_rank(),
                    written_split,
                },
            )
            .collect(),
        output: network.output.clone(),
        output_codomain_rank: network.output_codomain_rank,
        optimizer: optimizer.clone(),
    })
}

/// One uncached plan, for a process whose plan cache is disabled.
fn plan_uncached<R, D, S>(
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
    optimizer: &Optimizer,
) -> Result<CachedPlan, Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    Ok(CachedPlan {
        planned: Arc::new(plan_fresh(network, tensors, optimizer)?),
        max_idle: None,
    })
}

/// The topology-keyed half of a lookup that missed its caller's alias: a
/// topology hit, else a persisted or fresh plan published under the
/// topology. `install_alias` records the caller's alias to the plan it
/// returns, with the planning-time dims that alias measures drift from.
fn plan_through_topology<R, D, S>(
    network: &Network,
    tensors: &[&Tensor<R, D, S>],
    optimizer: &Optimizer,
    mut install_alias: impl FnMut(
        &mut PlanCache,
        Vec<Vec<usize>>,
        Arc<NetworkTopology>,
        &CachedPlan,
        NonZeroUsize,
    ),
) -> Result<CachedPlan, Error>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
    S: TensorStorage<D>,
{
    let dims: Vec<Vec<usize>> = tensors
        .iter()
        .map(|tensor| <R::Mode as NetworkModeDispatch<R, D>>::leg_dims(tensor))
        .collect::<Result<_, _>>()?;
    let topology = topology_for(network, tensors, optimizer);

    // A hit carries the entry's planning-time dims: the alias must measure
    // drift from them, not from this caller's dims, or each network that
    // reaches the entry through a topology hit would re-base the snapshot and
    // let drift compound to factor² across networks.
    enum Outcome {
        Hit(CachedPlan, Vec<Vec<usize>>),
        Replan,
        Miss,
    }
    let outcome = with_plan_cache(|config, cache| -> Result<Outcome, Error> {
        // `peek` inspects without touching LRU order, so a stale entry that will
        // be replanned does not count as a use; a genuine hit is promoted to
        // most-recently-used with an O(1) `promote`.
        match cache.map.peek(&topology) {
            Some(entry) if !needs_replan(config.replan, &entry.dims_snapshot, &dims) => {
                let planned = CachedPlan {
                    planned: Arc::clone(&entry.planned),
                    max_idle: Some(lru_capacity(config.capacity)),
                };
                let snapshot = entry.dims_snapshot.clone();
                cache.hits += 1;
                cache.map.promote(&topology);
                Ok(Outcome::Hit(planned, snapshot))
            }
            Some(_) => Ok(Outcome::Replan),
            None => Ok(Outcome::Miss),
        }
    })?;
    if let Outcome::Hit(planned, snapshot) = outcome {
        with_plan_cache(|config, cache| {
            install_alias(
                cache,
                snapshot,
                topology,
                &planned,
                lru_capacity(config.capacity),
            )
        });
        return Ok(planned);
    }

    // With persistence in use, consult the persisted orders before paying for
    // a fresh search — on a miss AND on a drift-replan (a degenerate seed
    // reused at real dims still pays the full search otherwise). Disk plans are
    // only ever recorded from non-degenerate searches, so a disk hit wraps that
    // good order via `plan_with`, skipping the cold optimal-order search. When
    // persistence is off the disk map is never touched, keeping in-memory
    // replan numerics byte-identical.
    let topo_key = topology_text(&topology);
    let disk_plan = with_plan_cache(|_, cache| {
        cache
            .persist
            .then(|| cache.disk.get(&topo_key).cloned())
            .flatten()
    });
    let (planned, fresh_plan_copy) = match disk_plan {
        Some(plan) => (Arc::new(network.plan_with(tensors, plan)?), None),
        None => {
            let fresh = Arc::new(plan_fresh(network, tensors, optimizer)?);
            // Record the freshly searched order so a later process reusing
            // this cache file skips the search — but only under persistence and
            // only when searched at non-degenerate dims. A degenerate seed
            // (dim ≤ 1) yields the outer-product-heavy order `BakeOnce` exists
            // to reject; persisting it would replay that bad order on reuse.
            let plan_copy = (!snapshot_is_degenerate(&dims)).then(|| fresh.plan().clone());
            (fresh, plan_copy)
        }
    };
    let winner = with_plan_cache(|config, cache| -> Result<CachedPlan, Error> {
        if !config.enabled {
            return Ok(CachedPlan {
                planned,
                max_idle: None,
            });
        }
        let capacity = lru_capacity(config.capacity);
        if cache.map.cap() != capacity {
            cache.map.resize(capacity);
        }
        let (cached, snapshot) = match cache.map.peek(&topology) {
            Some(entry) if !needs_replan(config.replan, &entry.dims_snapshot, &dims) => {
                cache.hits += 1;
                let cached = CachedPlan {
                    planned: Arc::clone(&entry.planned),
                    max_idle: Some(lru_capacity(config.capacity)),
                };
                (cached, entry.dims_snapshot.clone())
            }
            _ => {
                cache.topology_materializations += 1;
                if cache.persist {
                    if let Some(plan_copy) = &fresh_plan_copy {
                        if cache.disk.cap() != capacity {
                            cache.disk.resize(capacity);
                        }
                        cache.disk.put(topo_key.clone(), plan_copy.clone());
                    }
                }
                match outcome {
                    Outcome::Replan => cache.replans += 1,
                    _ => cache.misses += 1,
                }
                let cached = CachedPlan {
                    planned: Arc::clone(&planned),
                    max_idle: Some(lru_capacity(config.capacity)),
                };
                cache.map.put(
                    topology.clone(),
                    CacheEntry {
                        planned: Arc::clone(&cached.planned),
                        dims_snapshot: dims.clone(),
                    },
                );
                (cached, dims.clone())
            }
        };
        cache.map.promote(&topology);
        install_alias(cache, snapshot, topology.clone(), &cached, capacity);
        Ok(cached)
    })?;
    Ok(winner)
}

#[cfg(test)]
mod tests;
