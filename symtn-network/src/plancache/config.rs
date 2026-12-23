//! Configuration value types of the topology-keyed contraction-plan cache
//! (see the parent module): search choice, replan policy, capacity and
//! per-engine workspace budget, and the diagnostic counters.
//!
//! Set the process's configuration with
//! [`plan_cache::configure`](crate::plan_cache::configure); read it with
//! [`plan_cache::config`](crate::plan_cache::config).

/// Which contraction-order search to run: a hashable value type (usable as
/// a cache-key component and as a process-wide default) rather than a trait
/// object. `#[non_exhaustive]` so future external searches (e.g. another
/// external-planner adapter carrying its config) slot in without a
/// breaking change.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Optimizer {
    /// Greedy pairwise search ([`GreedyDenseOptimizer`](crate::GreedyDenseOptimizer));
    /// the default.
    #[default]
    Greedy,
}

/// When to re-plan a topology-matched cache entry whose leg dimensions have
/// drifted from the snapshot it was planned under. Reusing is always
/// *correct* (a pairwise order is dimension-independent); re-planning only
/// restores *optimality*.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ReplanPolicy {
    /// Always reuse the cached order, whatever the current dimensions.
    AlwaysReuse,
    /// Find the order once at real (non-degenerate) dims, then freeze and
    /// reuse it for any later dimensions — the standard "search once, reuse
    /// the path regardless of rank" design (cotengra's reusable
    /// `ContractionTree`, `@tensoropt`'s compile-time bake). Unlike
    /// [`AlwaysReuse`](Self::AlwaysReuse) it *does* replace a plan that was
    /// seeded at degenerate dims (some leg trivial, dim ≤ 1), whose order can
    /// be a poor outer-product-heavy fit for the real state. This is the
    /// default because every re-search costs time and a different order
    /// changes the rounding of the result. The frozen order is not always
    /// the fastest one: on some networks (e.g. a U(1) effective-Hamiltonian
    /// application) the order searched at small dimensions is measurably
    /// slower at large dimensions, so a workload that grows its dimensions
    /// may prefer [`DriftFactor`](Self::DriftFactor).
    #[default]
    BakeOnce,
    /// Re-plan when any leg dimension differs from the snapshot by more
    /// than this factor (as a ratio, in either direction). Chases the
    /// per-shape-optimal order; only worth it when a network's winning order
    /// genuinely flips between dimension regimes.
    ///
    /// The drift is measured from the dimensions the cached order was
    /// searched at, whichever call site reaches it. With plan
    /// persistence enabled ([`plan_cache::load`](crate::plan_cache::load)), a
    /// drift-replan of a topology that has a persisted order replays that
    /// order rather than searching a new one.
    DriftFactor(f64),
}

/// Drift ratio for [`ReplanPolicy::DriftFactor`] when that (non-default)
/// policy is selected: re-plan once a leg has grown or shrunk past 2x its
/// planning-time value, on the theory that the cost balance has changed
/// qualitatively. Not the default — see [`ReplanPolicy::BakeOnce`].
pub const DEFAULT_REPLAN_DRIFT_FACTOR: f64 = 2.0;

/// Default maximum number of cached plans, and of idle workspaces one engine
/// keeps.
///
/// Rationale: an entry's compiled plan is metadata only (label lists, a step
/// list and a dims snapshot — well under a kilobyte for realistic networks),
/// so 256 covers drivers that cycle through many distinct expressions (e.g.
/// every bond of a large unit cell) without plan-eviction thrash. Idle
/// numerical workspace storage is bounded separately by
/// [`DEFAULT_WORKSPACE_BUDGET_BYTES`].
pub const DEFAULT_PLAN_CACHE_CAPACITY: usize = 256;

/// Default per-engine ceiling for idle network-execution workspace storage.
///
/// The budget covers the reusable dense payload capacity (Host or device) and
/// workspace-owned dynamic metadata of the idle workspaces one engine keeps.
/// The workspace of a running call is not charged. A value of zero disables
/// idle workspace retention; it never means unlimited.
///
/// A returning workspace that does not fit evicts that engine's idle
/// workspaces of any plan and storage, least recently parked first, until it
/// fits; only a workspace larger than the whole budget is not retained. A
/// call's reuse therefore does not depend on which plan parked its workspace
/// first. Two workspaces that do not fit together and alternate call by call
/// evict each other on every return, so each call reallocates; raise
/// `workspace_budget_bytes` for such a workload.
///
/// The idle workspaces are also an entry of the engine's extension store, so
/// they also fit that store's limits next to the engine's eager scratch
/// (64 MiB in all by default; [`symtn::scratch`] shows how to raise them).
pub const DEFAULT_WORKSPACE_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Plan-cache behavior; set with [`plan_cache::configure`](crate::plan_cache::configure).
#[derive(Clone, Debug)]
pub struct PlanCacheConfig {
    /// Master switch; `false` makes every network contraction plan fresh.
    pub enabled: bool,
    /// Maximum cached plans before LRU eviction, and maximum idle workspaces
    /// one engine keeps.
    pub capacity: usize,
    /// Per-engine byte ceiling for idle network execution workspaces.
    ///
    /// Zero disables idle workspace pooling while preserving compiled-plan
    /// caching.
    pub workspace_budget_bytes: usize,
    /// When to re-plan on dimension drift.
    pub replan: ReplanPolicy,
    /// Default optimizer for network contraction (`Network::contract`).
    pub optimizer: Optimizer,
}

impl Default for PlanCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            capacity: DEFAULT_PLAN_CACHE_CAPACITY,
            workspace_budget_bytes: DEFAULT_WORKSPACE_BUDGET_BYTES,
            replan: ReplanPolicy::default(),
            optimizer: Optimizer::default(),
        }
    }
}

/// Process-wide plan counters for tests and diagnostics; see
/// [`plan_cache::stats`](crate::plan_cache::stats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanCacheStats {
    /// Topology hits that reused the cached order.
    pub hits: u64,
    /// Topology misses (planned and inserted fresh).
    pub misses: u64,
    /// Topology hits re-planned because dimension drift exceeded the
    /// [`ReplanPolicy`].
    pub replans: u64,
    /// Current number of cached plans.
    pub entries: usize,
    /// Current number of persisted contraction orders (see
    /// [`plan_cache::load`](crate::plan_cache::load)), bounded by [`PlanCacheConfig::capacity`].
    pub persisted_orders: usize,
    /// Owned topology entries materialized by [`Network::contract`](crate::Network::contract)
    /// lookups that did not hit (misses and replans).
    pub topology_materializations: u64,
}

/// One engine's idle-workspace counters; see
/// [`plan_cache::workspace_stats`](crate::plan_cache::workspace_stats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceStats {
    /// Execution workspaces allocated because the engine kept none for the
    /// plan and payload type.
    pub workspaces_created: u64,
    /// Execution workspaces the engine kept and handed back.
    pub workspace_reuses: u64,
    /// Slot-table capacity growth events across those workspaces.
    pub workspace_slot_grows: u64,
    /// Idle execution workspaces the engine keeps.
    pub idle_workspaces: usize,
    /// Current idle workspace storage the engine keeps.
    pub retained_workspace_bytes: usize,
    /// Maximum admitted idle workspace storage.
    pub peak_retained_workspace_bytes: usize,
    /// Whole workspaces admitted to idle pooling by the byte budget.
    pub workspace_byte_admissions: u64,
    /// Returning workspaces not retained because each alone exceeds the byte
    /// budget.
    pub workspace_byte_rejections: u64,
    /// Idle workspaces evicted, least recently parked first, to admit a
    /// returning workspace or to fit the entry bound or the engine store's
    /// limits.
    pub workspace_byte_evictions: u64,
}
