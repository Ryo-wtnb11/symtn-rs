//! What symtn's width and time decisions share: the [`Place`] work is priced
//! on, the [`CostModel`] each site's model implements, a provider's
//! nanosecond estimate as a [`Duration`], the engine work model's serial
//! time, a job's modeled time at a granted width, and the stage widths
//! ([`Grant`]) a job's model reports.
//!
//! Each site keeps its own model and its own decision procedure (the lane
//! placement, the movement width, the copy gate); this module holds only
//! what more than one of them reads, so the copies cannot drift apart.

use std::num::NonZeroUsize;
use std::time::Duration;

use tcontract_exec::{BatchQuery, BatchStrategy, Exec, WorkModel};
use tenferro_cpu::threadteam::{self, DispatchCosts, DispatchKind};
use tenferro_cpu::CpuEngine;

/// Where work runs: the budget, team authority, batch policy and dispatch
/// row a width or time decision reads. `Copy`; built once per call or
/// region.
///
/// Why one description for three contexts: a team engine mints tokens of its
/// whole team (`budget = num_threads`, team authority) under its own batch
/// policy, priced by the row `CpuEngine::dispatch_costs` copies, so a
/// decision taken from the engine before any token exists equals its
/// token's on a default row. Two cases price the token higher: a pool with
/// a multi-node term, and a pool calibrated through a token after the
/// engine was built, whose row may also be lower. Width never changes
/// values, so a view that misses a fork the token would take loses
/// parallelism only.
// Why the engine's row inline: a place lives on the stack for one call, and
// boxing it would allocate on every call.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
pub enum Place<'a> {
    /// A lane or region context: its token's budget, team and row, and its
    /// batch policy.
    Exec(&'a Exec<'a>),
    /// A bare threadteam token (a strided leaf kernel's): no batch policy.
    Token(&'a threadteam::Exec<'a>),
    /// A CPU engine before any token exists: what a token of its whole team
    /// would price with.
    Engine {
        budget: usize,
        team: bool,
        strategy: BatchStrategy,
        row: DispatchCosts,
    },
}

impl<'a> Place<'a> {
    /// The place a token of `cpu`'s team would have.
    pub fn engine(cpu: &CpuEngine) -> Place<'static> {
        Place::Engine {
            budget: cpu.num_threads(),
            team: cpu.has_team(),
            strategy: cpu.batch_policy().strategy,
            row: *cpu.dispatch_costs(),
        }
    }

    /// The lane or region context, for a model whose width is a provider's
    /// own query on it (a GEMM plan's, a factorization's); `None` on a bare
    /// token or an engine view.
    pub fn exec(&self) -> Option<&'a Exec<'a>> {
        match *self {
            Place::Exec(exec) => Some(exec),
            Place::Token(_) | Place::Engine { .. } => None,
        }
    }

    /// Whether this is an engine's view rather than a minted token.
    pub fn is_engine(&self) -> bool {
        matches!(self, Place::Engine { .. })
    }

    /// The slots work here may take.
    pub fn budget(&self) -> usize {
        match *self {
            Place::Exec(exec) => exec.budget(),
            Place::Token(token) => token.budget().get(),
            Place::Engine { budget, .. } => budget,
        }
    }

    /// Whether the place carries team authority (can fork a section).
    pub fn carries_team(&self) -> bool {
        match *self {
            Place::Exec(exec) => exec.token_ref().carries_team(),
            Place::Token(token) => token.carries_team(),
            Place::Engine { team, .. } => team,
        }
    }

    /// The batch policy's strategy; a bare token has none and leaves its
    /// width to the model, as `Auto` does.
    pub fn strategy(&self) -> BatchStrategy {
        match *self {
            Place::Exec(exec) => exec.batch_policy().strategy,
            Place::Token(_) => BatchStrategy::Auto,
            Place::Engine { strategy, .. } => strategy,
        }
    }

    /// The dispatch cost of a section of `width` participants: the token's
    /// own row, or the engine's team row.
    pub fn dispatch(&self, width: NonZeroUsize) -> Duration {
        match *self {
            Place::Exec(exec) => exec.token_ref().dispatch_cost(width),
            Place::Token(token) => token.dispatch_cost(width),
            Place::Engine { row, .. } => row.cost(DispatchKind::Team, width),
        }
    }

    /// The forced policy's executed-job leaves for `jobs` jobs, capped by the
    /// budget and the jobs; `None` under `Auto`, and wherever no batch
    /// policy is in force (an engine view only exists under `Auto`).
    pub fn forced_width(&self, jobs: usize) -> Option<usize> {
        let Place::Exec(exec) = *self else {
            return None;
        };
        (exec.batch_policy().strategy != BatchStrategy::Auto).then(|| {
            // Inner threads remain inside each job's token; they are not more leaves.
            exec.batch_decision(&BatchQuery::new(jobs, 0.0))
                .lanes
                .clamp(1, exec.budget().max(1))
                .min(jobs.max(1))
        })
    }
}

/// The most sequential stages one job's model prices: a factorization and
/// its two products (a polar decomposition).
pub const STAGES: usize = 3;

/// The widths a job's sequential stages take on one lane, in stage order: a
/// single-stage job's provider width first, the unused stages at one slot.
pub type Grant = [usize; STAGES];

/// `width` as the grant of a single-stage job.
pub fn single(width: usize) -> Grant {
    let mut grant = [1; STAGES];
    grant[0] = width;
    grant
}

/// One unit of work's model on a [`Place`]: the widths its stages take there
/// and its time at those widths. Each implementation is one owner's model (a
/// block kernel's provider); the decision that reads it (the lane
/// placement's search) stays with its caller. Implementations are small views built per query, dispatched
/// statically.
pub trait CostModel {
    /// The model's own time unit. Why per model rather than one unit: the
    /// lane placement scores integer [`Duration`]s and the movement width
    /// `f64` nanoseconds, and converting either changes its decisions.
    type Time: Copy + PartialOrd;

    /// The widths the work's stages take when offered `budget` slots of
    /// `place`: the owning provider's own decision, or a composition of its
    /// public ones.
    fn grant(&self, place: Place<'_>, budget: usize) -> Grant;

    /// [`grant`](Self::grant) at every budget: `row[b - 1]` is the grant at
    /// `b` slots, for each `b` in `1..=row.len()`; `scratch` is the caller's
    /// reusable buffer. One query per budget unless the model fills the row
    /// from width profiles (see `factor::grant_row`).
    fn grant_row(&self, place: Place<'_>, row: &mut [Grant], _scratch: &mut Vec<NonZeroUsize>) {
        for (budget, cell) in (1..).zip(row) {
            *cell = self.grant(place, budget);
        }
    }

    /// The time on `place` when the stages take `grant`, dispatch included;
    /// at one slot per stage it is the serial time.
    fn time(&self, place: Place<'_>, grant: Grant) -> Self::Time;
}

/// A nanosecond estimate as the dependency normalizes it (`tcontract-exec`
/// `exec.rs: ns_duration`): NaN and nonpositive are zero, huge saturates.
pub fn estimate(ns: f64) -> Duration {
    if ns.is_nan() || ns <= 0.0 {
        Duration::ZERO
    } else if ns >= 1e18 {
        Duration::from_secs(u64::MAX / 4)
    } else {
        Duration::from_secs_f64(ns * 1e-9)
    }
}

/// Serial time of `work` weighted multiply-adds under the engine's work model,
/// mirroring `tcontract-exec` `batch.rs: item_ns` (a rate that is not `> 0`,
/// NaN included, counts as 1).
pub fn work_model_ns(model: &WorkModel, work: f64) -> f64 {
    let rate = if model.muladds_per_ns > 0.0 {
        model.muladds_per_ns
    } else {
        1.0
    };
    model.item_overhead_ns + work / rate
}

/// A job's modeled time in a lane where its provider grants it `width`
/// slots: its serial time `serial` when the grant is one slot, otherwise
/// `serial / width` plus the place's dispatch cost at that width, in integer
/// nanoseconds.
pub fn item_time(place: Place<'_>, serial: Duration, width: usize) -> Duration {
    match NonZeroUsize::new(width).filter(|w| w.get() > 1) {
        None => serial,
        Some(w) => {
            (serial / u32::try_from(w.get()).unwrap_or(u32::MAX)).saturating_add(place.dispatch(w))
        }
    }
}

/// The device time model that decides whether one recoupling (Multi) block of
/// a CUDA tree transform is recoupled inside the move kernel (direct) or
/// packed, multiplied by a vendor GEMM and scattered (buffered). It has
/// TensorKit's `use_buffered_transform` form, with device terms in place of
/// its CPU element-move units.
///
/// For a block of `rows` destination trees, `cols` source trees and `n`
/// elements per tree, in nanoseconds:
///
/// ```text
/// direct   = rows·cols·n · τ_d(W),           W = cols·n·element_bytes
/// buffered = t_job + (cols + 2·rows)·n · τ_m + rows·cols·n · τ_g
/// ```
///
/// `τ_d` is the kernel's cost per element and source tree: a source load and
/// a multiply-add, at `tau_direct_cached` while one block's sources (`W`) fit
/// in `cache_bytes` and at `tau_direct_streamed` beyond, where every
/// destination tree streams them again. `τ_m` is the cost per element of the
/// buffered route's packs, scatter and column traffic; `τ_g` the vendor
/// GEMM's per multiply-add; `t_job` the serial cost of one GEMM submission
/// with its staging, the rule's only latency term. Zero recoupling entries
/// are multiplied, not skipped, so the work is `rows·cols`, not `nnz(U)`.
///
/// The decision changes only speed and the rounding of the recoupled sum,
/// never which values are computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaRecoupleCosts {
    pub t_job_ns: f64,
    pub tau_direct_cached_ns: f64,
    pub tau_direct_streamed_ns: f64,
    pub cache_bytes: f64,
    pub tau_move_ns: f64,
    pub tau_gemm_ns: f64,
}

impl CudaRecoupleCosts {
    /// Constants for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB from the warm
    /// wall time of single-block permutes forced onto each route (SU(2) and
    /// SU(3) blocks of 2 to 33 trees per side and 1 to 331,776 elements per
    /// tree). On those fixtures the rule's route is within 1.01× of the faster
    /// one. `t_job_ns` (about 33 µs) is a whole GEMM submission as the
    /// caller sees it, staging and the second move launch included. The
    /// direct prices are throughput prices: a launch whose blocks are too
    /// small to fill the device is bound by one thread's source loop, which
    /// the blocks of one launch overlap, so it is not priced per block.
    ///
    /// Other device classes use these constants until they are measured: the
    /// choice affects only speed and the order of the recoupled sum.
    pub const SM80: [Self; 4] = [
        Self::sm80(33_750.0, 4.777e-3, 7.846e-3, 20.0, 1.059e-2, 7.519e-4),
        Self::sm80(33_310.0, 6.056e-3, 1.039e-2, 20.0, 1.686e-2, 9.749e-4),
        Self::sm80(33_920.0, 7.579e-3, 1.158e-2, 20.0, 1.452e-2, 2.009e-3),
        Self::sm80(34_220.0, 1.007e-2, 1.751e-2, 16.0, 3.651e-2, 1.300e-3),
    ];

    const fn sm80(
        t_job_ns: f64,
        cached: f64,
        streamed: f64,
        cache_mib: f64,
        moved: f64,
        gemm: f64,
    ) -> Self {
        Self {
            t_job_ns,
            tau_direct_cached_ns: cached,
            tau_direct_streamed_ns: streamed,
            cache_bytes: cache_mib * 1024.0 * 1024.0,
            tau_move_ns: moved,
            tau_gemm_ns: gemm,
        }
    }

    /// Whether the block is cheaper buffered. A block with one tree on each
    /// side is a scaled copy and always direct.
    pub fn buffered(&self, rows: usize, cols: usize, n: usize, element_bytes: usize) -> bool {
        if rows.saturating_mul(cols) <= 1 {
            return false;
        }
        let (rows, cols, n) = (rows as f64, cols as f64, n as f64);
        let work = rows * cols * n;
        let tau = if cols * n * element_bytes as f64 <= self.cache_bytes {
            self.tau_direct_cached_ns
        } else {
            self.tau_direct_streamed_ns
        };
        let buffered =
            self.t_job_ns + (cols + 2.0 * rows) * n * self.tau_move_ns + work * self.tau_gemm_ns;
        buffered < work * tau
    }
}

/// The device route of one core-step GEMM job: inside the step's one
/// grouped launch, or as its own vendor GEMM. A job goes to the vendor GEMM
/// when either term holds:
///
/// - **work**: its multiply-add count `m·n·k` reaches `individual_mnk`, where
///   tensor-core kernels beat the grouped kernel's SIMT tiles by more than
///   the extra launch costs. This is TensorKit's grouped-GEMM split (`isdirect`
///   in TensorKit#611's `GroupedGemmPlan`);
/// - **span**: its sum length `k` exceeds `k_per_tile` times its 32×32 output
///   tile count. The grouped kernel parallelizes only over output tiles, so
///   one tile's `k` panels run in sequence. A job with few tiles and a long
///   sum (a scalar-output step, `m = n = 1`) would hold the launch for `O(k)`,
///   far longer than a vendor GEMM that splits `k`.
///
/// Every other job shares the launch. The decision changes only speed and
/// the rounding order of a job's sum, never which values are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGroupedGemmCosts {
    pub individual_mnk: u128,
    pub k_per_tile: u128,
}

impl CudaGroupedGemmCosts {
    /// Thresholds for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64. Provisional priors until the qg1 A100 fit
    /// (`reviews/symtn-2599/s2b/qg1-fit.sh`). The work term weighs a 5 µs
    /// launch against SIMT throughput of about a quarter of the vendor
    /// GEMM's, with a complex multiply-add worth four real ones. The span term
    /// allows 32 panels of 16 per tile, about one vendor launch of serial
    /// panels. Other device classes use these thresholds until they are
    /// measured.
    pub const SM80: [Self; 4] = [
        Self::new(192 * 192 * 192, 512),
        Self::new(192 * 192 * 192, 512),
        Self::new(128 * 128 * 128, 512),
        Self::new(128 * 128 * 128, 512),
    ];

    /// No job goes to the vendor GEMM.
    pub const ALL_GROUPED: Self = Self::new(u128::MAX, u128::MAX);
    /// Every job goes to the vendor GEMM.
    pub const ALL_INDIVIDUAL: Self = Self::new(0, 0);

    pub const fn new(individual_mnk: u128, k_per_tile: u128) -> Self {
        Self {
            individual_mnk,
            k_per_tile,
        }
    }

    /// Whether the `m×k · k×n` job runs as its own vendor GEMM.
    pub fn individual(&self, m: usize, k: usize, n: usize) -> bool {
        let (m, k, n) = (m as u128, k as u128, n as u128);
        let tiles = m.div_ceil(32).saturating_mul(n.div_ceil(32));
        m.saturating_mul(k).saturating_mul(n) >= self.individual_mnk
            || k > self.k_per_tile.saturating_mul(tiles)
    }
}

#[cfg(test)]
mod grouped_gemm_tests {
    use super::CudaGroupedGemmCosts;

    #[test]
    fn a_job_leaves_the_grouped_launch_at_the_work_threshold() {
        let costs = CudaGroupedGemmCosts::new(64, u128::MAX);
        assert!(!costs.individual(4, 4, 3));
        assert!(costs.individual(4, 4, 4));
        assert!(costs.individual(64, 1, 1));
        assert!(!costs.individual(63, 1, 1));
        // The product saturates instead of wrapping.
        assert!(costs.individual(usize::MAX, usize::MAX, 2));
        let all = CudaGroupedGemmCosts::ALL_GROUPED;
        assert!(!all.individual(1 << 20, 1 << 20, 1 << 20));
        assert!(!all.individual(1, usize::MAX, 1));
        assert!(CudaGroupedGemmCosts::ALL_INDIVIDUAL.individual(1, 0, 1));
    }

    #[test]
    fn a_long_sum_over_few_tiles_leaves_the_grouped_launch() {
        // What: the span term counts 32×32 output tiles, so the same k is
        // grouped over more tiles and individual over fewer.
        let costs = CudaGroupedGemmCosts::new(u128::MAX, 100);
        assert!(!costs.individual(1, 100, 1));
        assert!(costs.individual(1, 101, 1));
        // 32×32 is one tile; 33×64 is four.
        assert!(costs.individual(32, 101, 32));
        assert!(!costs.individual(33, 400, 64));
        assert!(costs.individual(33, 401, 64));
        // The SM80 priors send a scalar-output step with a long sum to the
        // vendor GEMM, while a many-small step stays grouped.
        for costs in CudaGroupedGemmCosts::SM80 {
            assert!(costs.individual(1, 1_000_000, 1));
            assert!(!costs.individual(11, 11, 11));
        }
    }
}

#[cfg(test)]
mod recouple_tests {
    use super::CudaRecoupleCosts;

    /// One nanosecond per direct multiply-add, a 10 ns GEMM submission and
    /// free buffered traffic: buffered exactly when `rows·cols·n > 10`.
    const PRICED: CudaRecoupleCosts = CudaRecoupleCosts {
        t_job_ns: 10.0,
        tau_direct_cached_ns: 1.0,
        tau_direct_streamed_ns: 1.0,
        cache_bytes: f64::INFINITY,
        tau_move_ns: 0.0,
        tau_gemm_ns: 0.0,
    };

    #[test]
    fn a_block_is_buffered_exactly_when_the_gemm_route_is_cheaper() {
        assert!(!PRICED.buffered(2, 2, 2, 8), "8 ns direct < 10 ns");
        assert!(PRICED.buffered(2, 2, 3, 8), "12 ns direct > 10 ns");
        // One tree per side is a scaled copy, never a GEMM.
        assert!(!PRICED.buffered(1, 1, 1 << 30, 8));
    }

    #[test]
    fn sources_beyond_the_cache_price_the_direct_route_as_streamed() {
        // What: past `cache_bytes` of one block's sources every destination
        // tree streams them again, so a few-tree block of huge trees turns
        // buffered although its cached price is direct.
        let costs = CudaRecoupleCosts {
            t_job_ns: 1.0e3,
            tau_direct_cached_ns: 1.0e-3,
            tau_direct_streamed_ns: 1.0,
            cache_bytes: 1.0e6,
            tau_move_ns: 1.0e-3,
            tau_gemm_ns: 0.0,
        };
        // 2 trees of 1e4 f64: 160 kB of sources, 40 ns direct.
        assert!(!costs.buffered(2, 2, 10_000, 8));
        // 2 trees of 1e6 f64: 16 MB, streamed: 4e6 ns direct, 1e3 + 6e3 buffered.
        assert!(costs.buffered(2, 2, 1_000_000, 8));
    }

    #[test]
    fn small_trees_stay_direct_on_the_sm80_constants() {
        // What: the regime the in-kernel route exists for — up to 33 trees
        // per side of up to 32 elements each, the many-small SU(2) and SU(3)
        // blocks — is priced below one GEMM submission in every dtype.
        for (costs, bytes) in CudaRecoupleCosts::SM80.iter().zip([4, 8, 8, 16]) {
            assert!(!costs.buffered(33, 33, 32, bytes));
        }
    }
}
