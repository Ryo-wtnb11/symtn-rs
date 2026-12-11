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

/// The device time model that decides which recoupling (Multi) blocks of a
/// CUDA tree transform are recoupled inside the move kernel (direct) and
/// which are packed, multiplied by a GEMM and scattered (buffered). It has
/// TensorKit's `use_buffered_transform` form, with device terms in place of
/// its CPU element-move units, decided once per transform (one stage).
///
/// For a block of `rows` destination trees, `cols` source trees and `n`
/// elements per tree, in nanoseconds:
///
/// ```text
/// direct(b) = rows·cols·n · τ_d(W),           W = cols·n·element_bytes
/// moved(b)  = block_ns + (cols + 2·rows)·n · τ_m
/// vendor(b) = the GEMM model's vendor price of the job [n, cols, rows]
/// ```
///
/// `τ_d` is the kernel's cost per element and source tree: a source load and
/// a multiply-add, at `tau_direct_cached` while one block's sources (`W`) fit
/// in `cache_bytes` and at `tau_direct_streamed` beyond, where every
/// destination tree streams them again. `τ_m` is the cost per element of the
/// buffered route's packs, scatter and column traffic and `block_ns` the
/// rest of a buffered block's own cost; `stage_ns` is what a stage pays once
/// when it buffers anything (its scatter launch). The GEMMs are priced by the
/// same grouped/vendor split model that runs them
/// ([`CudaGroupedGemmCosts`]), because the GEMMs of one stage share its
/// grouped launch: a block's buffered price depends on what else its stage
/// buffers. Zero recoupling entries are multiplied, not skipped, so the work
/// is `rows·cols`, not `nnz(U)`.
///
/// The decision ([`Self::buffered_blocks`]) is exact over the split model's
/// own family: the grouped jobs are a prefix of the candidates in launch
/// order (`(panels, tiles)` ascending, as `individual_jobs` takes them), each
/// grouped block is buffered, and every other block takes the cheaper of
/// direct and a vendor GEMM:
///
/// ```text
/// cost(0) = min(Σ direct, stage_ns + Σ min(direct, moved + vendor))
/// cost(g) = stage_ns + grouped(waves(first g)) + Σ_{<g} moved
///           + Σ_{≥g} min(direct, moved + vendor)
/// ```
///
/// The decision changes only speed and the rounding of the recoupled sum,
/// never which values are computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaRecoupleCosts {
    pub tau_direct_cached_ns: f64,
    pub tau_direct_streamed_ns: f64,
    pub cache_bytes: f64,
    pub tau_move_ns: f64,
    pub block_ns: f64,
    pub stage_ns: f64,
}

impl CudaRecoupleCosts {
    /// Constants for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB from the warm
    /// wall time of single-block permutes forced onto each route (SU(2) and
    /// SU(3) blocks of 2 to 33 trees per side and 1 to 331,776 elements per
    /// tree), when each buffered block cost one GEMM submission of about
    /// 33 µs with its staging and second move launch. On those fixtures the
    /// rule's route was within 1.01× of the faster one.
    ///
    /// Until they are refitted in this form, `block_ns` carries that
    /// submission less the GEMM model's own vendor launch
    /// ([`CudaGroupedGemmCosts::SM80`]), and `stage_ns` is zero, so a single
    /// block's crossover stays where it was up to the GEMM's own price.
    ///
    /// Other device classes use these constants until they are measured: the
    /// choice affects only speed and the order of the recoupled sum.
    pub const SM80: [Self; 4] = [
        Self::sm80(33_750.0 - 5_270.0, 4.777e-3, 7.846e-3, 20.0, 1.059e-2),
        Self::sm80(33_310.0 - 4_442.0, 6.056e-3, 1.039e-2, 20.0, 1.686e-2),
        Self::sm80(33_920.0 - 10_209.0, 7.579e-3, 1.158e-2, 20.0, 1.452e-2),
        Self::sm80(34_220.0 - 4_224.0, 1.007e-2, 1.751e-2, 16.0, 3.651e-2),
    ];

    const fn sm80(block_ns: f64, cached: f64, streamed: f64, cache_mib: f64, moved: f64) -> Self {
        Self {
            tau_direct_cached_ns: cached,
            tau_direct_streamed_ns: streamed,
            cache_bytes: cache_mib * 1024.0 * 1024.0,
            tau_move_ns: moved,
            block_ns,
            stage_ns: 0.0,
        }
    }

    fn direct_ns(&self, [rows, cols, n]: [usize; 3], element_bytes: usize) -> f64 {
        let (rows, cols, n) = (rows as f64, cols as f64, n as f64);
        let tau = if cols * n * element_bytes as f64 <= self.cache_bytes {
            self.tau_direct_cached_ns
        } else {
            self.tau_direct_streamed_ns
        };
        rows * cols * n * tau
    }

    fn moved_ns(&self, [rows, cols, n]: [usize; 3]) -> f64 {
        self.block_ns + (cols as f64 + 2.0 * rows as f64) * n as f64 * self.tau_move_ns
    }

    /// For the `[rows, cols, n]` Multi blocks of one transform, whether each
    /// is buffered, with the GEMMs priced by `gemm` (the split that will run
    /// them). A block with one tree on each side is a scaled copy and always
    /// direct.
    ///
    /// One sort, one pass of the split's prefix waves and suffix sums from
    /// the back: `O(K log K + K log C)` for `K` candidate blocks and `C`
    /// resident tiles, once per prepared structure. On a tie the fewer
    /// submissions win: direct over buffered, a vendor GEMM over none
    /// grouped.
    pub fn buffered_blocks(
        &self,
        gemm: &CudaGroupedGemmCosts,
        blocks: &[[usize; 3]],
        element_bytes: usize,
    ) -> Vec<bool> {
        let job = |[rows, cols, n]: [usize; 3]| [n, cols, rows];
        let mut candidates: Vec<usize> = (0..blocks.len())
            .filter(|&index| blocks[index][0].saturating_mul(blocks[index][1]) > 1)
            .collect();
        candidates.sort_by_key(|&index| CudaGroupedGemmCosts::shape(job(blocks[index])));
        let sorted: Vec<(u128, u128)> = candidates
            .iter()
            .map(|&index| CudaGroupedGemmCosts::shape(job(blocks[index])))
            .collect();
        let waves = gemm.prefix_waves(&sorted);
        // A block outside the launch: direct, or buffered by a vendor GEMM.
        let alone = |index: usize| {
            let block = blocks[index];
            let direct = self.direct_ns(block, element_bytes);
            let vendor = self.moved_ns(block) + gemm.individual_ns(job(block));
            (vendor < direct, direct.min(vendor), direct)
        };
        // Suffix sums from the back, so an infinite price never meets a
        // subtraction.
        let (mut best_rest, mut direct_rest) = (0.0, 0.0);
        let mut suffix = vec![(0.0, 0.0); candidates.len() + 1];
        for (i, &index) in candidates.iter().enumerate().rev() {
            let (_, cheaper, direct) = alone(index);
            best_rest += cheaper;
            direct_rest += direct;
            suffix[i] = (best_rest, direct_rest);
        }
        // `None`: every block direct; `Some(g)`: the first `g` grouped and
        // the rest each the cheaper alone.
        let (mut best, mut choice) = (suffix[0].1, None);
        let vendor_only = self.stage_ns + suffix[0].0;
        if vendor_only < best {
            (best, choice) = (vendor_only, Some(0));
        }
        let mut moved = 0.0;
        for (g, &index) in candidates.iter().enumerate() {
            moved += self.moved_ns(blocks[index]);
            let cost = self.stage_ns + gemm.grouped_ns(waves[g + 1]) + moved + suffix[g + 1].0;
            if cost < best {
                (best, choice) = (cost, Some(g + 1));
            }
        }
        let mut buffered = vec![false; blocks.len()];
        let Some(grouped) = choice else {
            return buffered;
        };
        for (position, &index) in candidates.iter().enumerate() {
            buffered[index] = position < grouped || alone(index).0;
        }
        buffered
    }
}

/// The device route of every GEMM job of one core step, decided for the
/// step as a whole: which jobs share the step's one grouped launch and which
/// run as their own vendor GEMM.
///
/// Why per step and not per job: the grouped launch runs its jobs' tiles
/// concurrently across the device, so jobs that each lose to a vendor GEMM on
/// their own can win together, while each vendor GEMM is a launch of its own
/// in sequence. The model prices both, in nanoseconds:
///
/// ```text
/// grouped(G)    = grouped_launch + panel · waves(G)
/// waves(G)      = Σ over waves of the longest panel chain in that wave:
///                 G's 32×32 tiles, longest first, `concurrent_tiles` at a time
/// individual(j) = individual_launch + per_k · k_j + mac · m_j·n_j·k_j
/// panels_j = ⌈max(k_j, 1)/16⌉,   tiles_j = ⌈m_j/32⌉·⌈n_j/32⌉
/// ```
///
/// The grouped kernel gives each output tile one block, which walks its
/// 16-wide `k` panels in sequence. `concurrent_tiles` is the device's resident
/// blocks: blocks per SM at the kernel's register and shared-memory use times
/// the SM count. A launch's time steps once per further wave, as the measured
/// sweeps show. A small vendor GEMM's time grows with its `k` (one block per
/// output tile, serial in `k`) and a large one's with its multiply-adds.
///
/// The jobs are ordered by `(panels, tiles)`, and the step takes the prefix
/// `G` that minimizes `grouped(G) + Σ_{j∉G} individual(j)`. Every prefix's
/// waves come exactly from one pass in `O(J log C)` after the `O(J log J)`
/// sort, once per prepared step (a cache miss), never per call. A long sum over few tiles (a scalar-output step) and large
/// work both leave the launch, as TensorKit#611's direct split intends.
///
/// The decision changes only speed and the rounding order of a job's sum,
/// never which values are computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaGroupedGemmCosts {
    pub grouped_launch_ns: f64,
    pub panel_ns: f64,
    pub concurrent_tiles: usize,
    pub individual_launch_ns: f64,
    pub per_k_ns: f64,
    pub mac_ns: f64,
}

impl CudaGroupedGemmCosts {
    /// Constants for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB (qg1,
    /// 2026-12-11) from the launch-level sweeps of
    /// `reviews/symtn-2599/s2b/qg1-r3` with the f64 and c64 step sets
    /// re-measured warm and shuffled in `qg1-r4` (`fit.py`).
    ///
    /// - `concurrent_tiles`: the occupancy of the kernel's entries, from the
    ///   driver. f32, f64 and c32 use 127–128 registers, so 2 blocks of 256
    ///   threads per SM; c64 uses 176 registers and a 16.8 KiB shared panel,
    ///   so 1. On 108 SMs that is 216 and 108. The sweeps of 64 × 192³ step
    ///   every 6 and every 3 jobs to match.
    /// - The vendor terms: non-negative least squares on per-call times of
    ///   32³–1152³.
    /// - The grouped terms: non-negative least squares on whole launches,
    ///   given the vendor floor.
    ///
    /// On every swept step (single jobs beside a many-small step, the span
    /// rows, N × s³ for N up to 64 and s up to 192, and the U(1) mult-1,
    /// mult-4 and 12-24-12 fixtures), the chosen split is within 1.1× of the
    /// fastest measured one: worst 1.04 for f32, 1.04 for f64, 1.03 for c32,
    /// 1.00 for c64. Two cuBLAS kernel-choice outliers are excepted, because
    /// no term in the job's shape follows them:
    ///
    /// - c32 4×256×4 beside a many-small step (1.23): 48 µs against 19 µs
    ///   for its structural twin 1×256×1;
    /// - f64 64³ beside a many-small step (1.15): 11.2 µs a call against
    ///   6.4 µs at 48³ and 6.8 µs at 96³.
    ///
    /// Other device classes use these constants until they are measured.
    pub const SM80: [Self; 4] = [
        Self::new(3_859.0, 2_079.0, 216, 5_270.0, 39.1, 1.229e-4),
        Self::new(2_262.0, 2_297.0, 216, 4_442.0, 15.3, 1.880e-4),
        Self::new(3_279.0, 2_747.0, 216, 10_209.0, 38.5, 5.609e-4),
        Self::new(1_742.0, 4_356.0, 108, 4_224.0, 40.7, 5.652e-4),
    ];

    /// No job goes to the vendor GEMM.
    pub const ALL_GROUPED: Self = Self::new(0.0, 0.0, 1, f64::INFINITY, 0.0, 0.0);
    /// Every job goes to the vendor GEMM.
    pub const ALL_INDIVIDUAL: Self = Self::new(0.0, f64::INFINITY, 1, 0.0, 0.0, 0.0);

    pub const fn new(
        grouped_launch_ns: f64,
        panel_ns: f64,
        concurrent_tiles: usize,
        individual_launch_ns: f64,
        per_k_ns: f64,
        mac_ns: f64,
    ) -> Self {
        Self {
            grouped_launch_ns,
            panel_ns,
            concurrent_tiles,
            individual_launch_ns,
            per_k_ns,
            mac_ns,
        }
    }

    /// `waves(first i jobs)` for every prefix `i = 0..=J` of `sorted`
    /// (`(panels, tiles)`, panels ascending), exactly and in `O(J log C)`.
    ///
    /// The launch places the prefix's tiles longest chain first, so job `j`
    /// covers the tile positions `[T − P_{j+1}, T − P_j)`. Here `P_j` is the
    /// tile count of the jobs before it and `T = P_i`, and the job adds its
    /// panels once per wave (a multiple of `C`) starting in that range.
    /// With `f(x) = ⌈x / C⌉`, Abel summation gives
    ///
    /// ```text
    /// waves(i) = Σ_{j<i} Δp_j · f(T − P_j),   Δp_j = p_j − p_{j−1} ≥ 0,
    /// f(T − P_j) = ⌊T/C⌋ − ⌊P_j/C⌋ + [P_j mod C < T mod C].
    /// ```
    ///
    /// Two running sums and a Fenwick tree over the residues `P_j mod C`
    /// evaluate it per prefix in `O(log C)`.
    fn prefix_waves(&self, sorted: &[(u128, u128)]) -> Vec<u128> {
        let concurrent = self.concurrent_tiles.max(1);
        let c = concurrent as u128;
        // Fenwick tree over residues 0..C, 1-based.
        let mut tree = vec![0u128; concurrent + 1];
        let (mut delta_sum, mut quotient_sum) = (0u128, 0u128);
        let (mut placed, mut previous) = (0u128, 0u128);
        let mut waves = Vec::with_capacity(sorted.len() + 1);
        waves.push(0);
        for &(panels, tiles) in sorted {
            let delta = panels - previous;
            previous = panels;
            delta_sum = delta_sum.saturating_add(delta);
            quotient_sum = quotient_sum.saturating_add(delta.saturating_mul(placed / c));
            let mut slot = (placed % c) as usize + 1;
            while slot <= concurrent {
                tree[slot] = tree[slot].saturating_add(delta);
                slot += slot.isolate_lowest_one();
            }
            placed = placed.saturating_add(tiles);
            // Σ Δp over residues below `placed mod C`.
            let (mut below, mut slot) = (0u128, (placed % c) as usize);
            while slot > 0 {
                below = below.saturating_add(tree[slot]);
                slot -= slot.isolate_lowest_one();
            }
            waves.push(
                (placed / c)
                    .saturating_mul(delta_sum)
                    .saturating_sub(quotient_sum)
                    .saturating_add(below),
            );
        }
        waves
    }

    /// A job's place in the launch order: its `k` panels and output tiles.
    fn shape([m, k, n]: [usize; 3]) -> (u128, u128) {
        let panels = k.max(1).div_ceil(16) as u128;
        let tiles = (m.div_ceil(32) as u128).saturating_mul(n.div_ceil(32) as u128);
        (panels, tiles)
    }

    /// A job's modelled time as its own vendor GEMM.
    fn individual_ns(&self, [m, k, n]: [usize; 3]) -> f64 {
        let (m, k, n) = (m as f64, k as f64, n as f64);
        self.individual_launch_ns + self.per_k_ns * k + self.mac_ns * m * n * k
    }

    /// The launch's modelled time for `waves` waves.
    fn grouped_ns(&self, waves: u128) -> f64 {
        self.grouped_launch_ns + self.panel_ns * waves as f64
    }

    /// For the `[m, k, n]` jobs of one step, whether each runs as its own
    /// vendor GEMM (`true`) or in the step's grouped launch.
    pub fn individual_jobs(&self, jobs: &[[usize; 3]]) -> Vec<bool> {
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&job| Self::shape(jobs[job]));
        let sorted: Vec<(u128, u128)> = order.iter().map(|&job| Self::shape(jobs[job])).collect();
        let waves = self.prefix_waves(&sorted);
        // suffix[i]: the vendor GEMMs of order[i..], summed from the back so
        // an infinite launch price never meets a subtraction.
        let mut suffix = vec![0.0; order.len() + 1];
        for i in (0..order.len()).rev() {
            suffix[i] = suffix[i + 1] + self.individual_ns(jobs[order[i]]);
        }
        let (mut best, mut grouped) = (suffix[0], 0);
        for i in 1..=order.len() {
            let cost = self.grouped_ns(waves[i]) + suffix[i];
            // On a tie the larger launch wins: fewer submissions.
            if cost <= best {
                (best, grouped) = (cost, i);
            }
        }
        let mut individual = vec![true; jobs.len()];
        for &job in &order[..grouped] {
            individual[job] = false;
        }
        individual
    }
}

#[cfg(test)]
mod grouped_gemm_tests {
    use super::CudaGroupedGemmCosts;

    /// The waves of one grouped launch by direct placement: tiles longest
    /// chain first, `concurrent` at a time, each wave priced by its longest
    /// chain. The definition the fast prefix evaluation must equal.
    fn naive_waves(sorted: &[(u128, u128)], concurrent: usize) -> u128 {
        let mut tiles: Vec<u128> = sorted
            .iter()
            .flat_map(|&(panels, tiles)| std::iter::repeat_n(panels, tiles as usize))
            .collect();
        tiles.sort_unstable_by(|a, b| b.cmp(a));
        tiles.chunks(concurrent).map(|wave| wave[0]).sum()
    }

    /// The split by brute force over every prefix with the naive waves.
    fn naive_split(costs: &CudaGroupedGemmCosts, jobs: &[[usize; 3]]) -> Vec<bool> {
        let shape = |&[m, k, n]: &[usize; 3]| {
            (
                k.max(1).div_ceil(16) as u128,
                (m.div_ceil(32) * n.div_ceil(32)) as u128,
            )
        };
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&job| shape(&jobs[job]));
        let sorted: Vec<_> = order.iter().map(|&job| shape(&jobs[job])).collect();
        let vendor = |job: usize| {
            let [m, k, n] = jobs[job];
            costs.individual_launch_ns
                + costs.per_k_ns * k as f64
                + costs.mac_ns * (m * n * k) as f64
        };
        let (mut best, mut grouped) = (order.iter().map(|&job| vendor(job)).sum::<f64>(), 0);
        for i in 1..=order.len() {
            let rest: f64 = order[i..].iter().map(|&job| vendor(job)).sum();
            let cost = costs.grouped_launch_ns
                + costs.panel_ns * naive_waves(&sorted[..i], costs.concurrent_tiles) as f64
                + rest;
            if cost <= best {
                (best, grouped) = (cost, i);
            }
        }
        let mut individual = vec![true; jobs.len()];
        for &job in &order[..grouped] {
            individual[job] = false;
        }
        individual
    }

    #[test]
    fn the_prefix_waves_equal_direct_placement() {
        // What: on random steps the O(J log C) evaluation of every prefix's
        // waves equals placing the tiles one by one.
        let mut seed = 0x2599_u64;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        for _ in 0..400 {
            let concurrent = [1, 2, 3, 7, 108, 216][next(6) as usize];
            let jobs = next(40) as usize;
            let mut sorted: Vec<(u128, u128)> = (0..jobs)
                .map(|_| (1 + next(20) as u128, next(60) as u128))
                .collect();
            sorted.sort_unstable();
            let costs = CudaGroupedGemmCosts::new(0.0, 1.0, concurrent, 0.0, 0.0, 0.0);
            let fast = costs.prefix_waves(&sorted);
            for i in 0..=jobs {
                assert_eq!(
                    fast[i],
                    naive_waves(&sorted[..i], concurrent),
                    "{sorted:?} C={concurrent} i={i}"
                );
            }
        }
    }

    #[test]
    fn the_split_equals_the_brute_force_split() {
        // What: on random steps and constants, the split equals choosing the
        // best prefix by direct placement.
        let mut seed = 0x5b53_u64;
        let mut next = |bound: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % bound
        };
        for _ in 0..300 {
            let costs = CudaGroupedGemmCosts::new(
                next(5000) as f64,
                1.0 + next(5000) as f64,
                [1, 4, 108, 216][next(4) as usize],
                next(10_000) as f64,
                next(100) as f64,
                next(1000) as f64 * 1e-6,
            );
            let jobs: Vec<[usize; 3]> = (0..next(30))
                .map(|_| {
                    [
                        1 + next(300) as usize,
                        next(600) as usize,
                        1 + next(300) as usize,
                    ]
                })
                .collect();
            assert_eq!(
                costs.individual_jobs(&jobs),
                naive_split(&costs, &jobs),
                "{costs:?} {jobs:?}"
            );
        }
    }

    /// A 1 ns panel, one tile at a time, a free grouped launch, and a 10 ns
    /// vendor GEMM.
    const PRICED: CudaGroupedGemmCosts = CudaGroupedGemmCosts::new(0.0, 1.0, 1, 10.0, 0.0, 0.0);

    #[test]
    fn a_long_sum_leaves_the_launch_and_many_small_jobs_share_it() {
        // What: five one-panel jobs and one 100-panel job, one tile at a
        // time: grouping the five costs 5 waves, the long one alone 10 more
        // (15), against 105 for all grouped and 60 for all individual.
        let mut jobs = vec![[1, 16, 1]; 5];
        jobs.push([1, 1600, 1]);
        assert_eq!(
            PRICED.individual_jobs(&jobs),
            [false, false, false, false, false, true]
        );
    }

    #[test]
    fn jobs_that_lose_alone_can_win_together() {
        // What: one 4-panel job costs 4 grouped against 3 as a vendor GEMM,
        // so alone it goes individual; sixteen of them on 16 concurrent tiles
        // are still one wave of 4 against 48 individually.
        let costs = CudaGroupedGemmCosts::new(0.0, 1.0, 16, 3.0, 0.0, 0.0);
        assert_eq!(costs.individual_jobs(&[[32, 64, 32]]), [true]);
        assert!(costs
            .individual_jobs(&[[32, 64, 32]; 16])
            .iter()
            .all(|&individual| !individual));
    }

    #[test]
    fn the_forced_routes_and_the_empty_step() {
        let jobs = [[1, 0, 1], [64, 4096, 64], [8, 8, 8]];
        assert!(CudaGroupedGemmCosts::ALL_GROUPED
            .individual_jobs(&jobs)
            .iter()
            .all(|&individual| !individual));
        assert!(CudaGroupedGemmCosts::ALL_INDIVIDUAL
            .individual_jobs(&jobs)
            .iter()
            .all(|&individual| individual));
        assert!(PRICED.individual_jobs(&[]).is_empty());
    }

    #[test]
    fn the_sm80_constants_route_the_measured_steps() {
        // What, on the qg1 fixtures: a U(1) mult-4 compose step (square
        // blocks 16c, c = 1..11..1) stays mostly grouped, which measured
        // fastest there; the large U(1) 12-24-12 blocks (576, 864, 576) go to
        // the vendor GEMM (its 144³ pair is within noise either way); a long
        // scalar sum leaves a many-small launch.
        let mult4: Vec<_> = (1..=11)
            .chain((1..=10).rev())
            .map(|c| [16 * c; 3])
            .collect();
        let few_large = [[144; 3], [576; 3], [864; 3], [576; 3], [144; 3]];
        let mut many_small: Vec<_> = (1..=11).chain((1..=10).rev()).map(|s| [s; 3]).collect();
        many_small.push([1, 1_000_000, 1]);
        for costs in CudaGroupedGemmCosts::SM80 {
            let split = costs.individual_jobs(&mult4);
            assert!(split.iter().filter(|&&i| i).count() <= 5, "{split:?}");
            assert!(costs.individual_jobs(&few_large)[1..4].iter().all(|&i| i));
            let split = costs.individual_jobs(&many_small);
            assert!(split[..21].iter().all(|&i| !i) && split[21], "{split:?}");
        }
    }
}

#[cfg(test)]
mod recouple_tests {
    use super::{CudaGroupedGemmCosts, CudaRecoupleCosts};

    /// One nanosecond per direct multiply-add and free buffered traffic.
    const PRICED: CudaRecoupleCosts = CudaRecoupleCosts {
        tau_direct_cached_ns: 1.0,
        tau_direct_streamed_ns: 1.0,
        cache_bytes: f64::INFINITY,
        tau_move_ns: 0.0,
        block_ns: 0.0,
        stage_ns: 0.0,
    };
    /// A 10 ns vendor GEMM that never groups.
    const VENDOR_10: CudaGroupedGemmCosts =
        CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 10.0, 0.0, 0.0);

    fn alone(costs: &CudaRecoupleCosts, gemm: &CudaGroupedGemmCosts, block: [usize; 3]) -> bool {
        costs.buffered_blocks(gemm, &[block], 8)[0]
    }

    #[test]
    fn a_block_is_buffered_exactly_when_the_gemm_route_is_cheaper() {
        assert!(
            !alone(&PRICED, &VENDOR_10, [2, 2, 2]),
            "8 ns direct < 10 ns"
        );
        assert!(
            alone(&PRICED, &VENDOR_10, [2, 2, 3]),
            "12 ns direct > 10 ns"
        );
        // One tree per side is a scaled copy, never a GEMM.
        assert!(!alone(&PRICED, &VENDOR_10, [1, 1, 1 << 30]));
    }

    #[test]
    fn without_a_stage_term_or_a_launch_each_block_decides_alone() {
        // What: with no stage term and a split that never groups, a stage's
        // decision is every block's own, whatever else the stage holds.
        let blocks = [[2, 2, 2], [2, 2, 3], [1, 1, 100], [3, 3, 1], [2, 2, 100]];
        let together = PRICED.buffered_blocks(&VENDOR_10, &blocks, 8);
        let apart: Vec<bool> = blocks
            .iter()
            .map(|&b| alone(&PRICED, &VENDOR_10, b))
            .collect();
        assert_eq!(together, apart);
        assert_eq!(together, [false, true, false, false, true]);
    }

    #[test]
    fn a_stage_term_and_a_shared_launch_price_blocks_together() {
        // What: a fixed stage cost keeps one marginal block direct, but two
        // such blocks pay it once and win together; a grouped launch makes
        // blocks that lose to a vendor GEMM alone win as a group.
        let free = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 0.0, 0.0, 0.0);
        let staged = CudaRecoupleCosts {
            stage_ns: 15.0,
            ..PRICED
        };
        // 12 ns direct each, free GEMMs, 15 ns once.
        assert_eq!(staged.buffered_blocks(&free, &[[2, 2, 3]], 8), [false]);
        assert_eq!(
            staged.buffered_blocks(&free, &[[2, 2, 3]; 2], 8),
            [true, true]
        );
        // 12 ns direct each against a 20 ns vendor GEMM, or 15 ns for one
        // launch of all: one stays direct, three go buffered together.
        let launch = CudaGroupedGemmCosts::new(15.0, 0.0, 1, 20.0, 0.0, 0.0);
        assert_eq!(PRICED.buffered_blocks(&launch, &[[2, 2, 3]], 8), [false]);
        assert_eq!(
            PRICED.buffered_blocks(&launch, &[[2, 2, 3]; 3], 8),
            [true; 3]
        );
    }

    #[test]
    fn sources_beyond_the_cache_price_the_direct_route_as_streamed() {
        // What: past `cache_bytes` of one block's sources every destination
        // tree streams them again, so a few-tree block of huge trees turns
        // buffered although its cached price is direct.
        let costs = CudaRecoupleCosts {
            tau_direct_cached_ns: 1.0e-3,
            tau_direct_streamed_ns: 1.0,
            cache_bytes: 1.0e6,
            tau_move_ns: 1.0e-3,
            ..PRICED
        };
        let gemm = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 1.0e3, 0.0, 0.0);
        // 2 trees of 1e4 f64: 160 kB of sources, 40 ns direct.
        assert!(!alone(&costs, &gemm, [2, 2, 10_000]));
        // 2 trees of 1e6 f64: 16 MB, streamed: 4e6 ns direct, 1e3 + 6e3 buffered.
        assert!(alone(&costs, &gemm, [2, 2, 1_000_000]));
    }

    #[test]
    fn small_trees_stay_direct_on_the_sm80_constants() {
        // What: the regime the in-kernel route exists for — up to 33 trees
        // per side of up to 32 elements each, the many-small SU(2) and SU(3)
        // blocks — is priced below one GEMM submission in every dtype, alone
        // and as a stage of many.
        for ((costs, gemm), bytes) in CudaRecoupleCosts::SM80
            .iter()
            .zip(&CudaGroupedGemmCosts::SM80)
            .zip([4, 8, 8, 16])
        {
            assert!(!costs
                .buffered_blocks(gemm, &[[33, 33, 32]; 64], bytes)
                .contains(&true));
        }
    }

    /// The rule by its definition: every launch prefix priced with directly
    /// placed waves, O(K²).
    fn naive(
        costs: &CudaRecoupleCosts,
        gemm: &CudaGroupedGemmCosts,
        blocks: &[[usize; 3]],
    ) -> Vec<bool> {
        let job = |[rows, cols, n]: [usize; 3]| [n, cols, rows];
        let mut candidates: Vec<usize> = (0..blocks.len())
            .filter(|&i| blocks[i][0] * blocks[i][1] > 1)
            .collect();
        candidates.sort_by_key(|&i| CudaGroupedGemmCosts::shape(job(blocks[i])));
        let direct = |i: usize| costs.direct_ns(blocks[i], 8);
        let vendor = |i: usize| costs.moved_ns(blocks[i]) + gemm.individual_ns(job(blocks[i]));
        let waves = |prefix: &[usize]| -> u128 {
            let mut tiles: Vec<u128> = prefix
                .iter()
                .flat_map(|&i| {
                    let (panels, tiles) = CudaGroupedGemmCosts::shape(job(blocks[i]));
                    std::iter::repeat_n(panels, tiles as usize)
                })
                .collect();
            tiles.sort_unstable_by(|a, b| b.cmp(a));
            tiles
                .chunks(gemm.concurrent_tiles.max(1))
                .map(|wave| wave[0])
                .sum()
        };
        let rest = |from: usize| -> f64 {
            candidates[from..]
                .iter()
                .map(|&i| direct(i).min(vendor(i)))
                .sum()
        };
        let all_direct: f64 = candidates.iter().map(|&i| direct(i)).sum();
        let mut best = (all_direct, None);
        if costs.stage_ns + rest(0) < best.0 {
            best = (costs.stage_ns + rest(0), Some(0));
        }
        for g in 1..=candidates.len() {
            let prefix = &candidates[..g];
            let cost = costs.stage_ns
                + gemm.grouped_ns(waves(prefix))
                + prefix
                    .iter()
                    .map(|&i| costs.moved_ns(blocks[i]))
                    .sum::<f64>()
                + rest(g);
            if cost < best.0 {
                best = (cost, Some(g));
            }
        }
        let mut buffered = vec![false; blocks.len()];
        if let Some(g) = best.1 {
            for (position, &i) in candidates.iter().enumerate() {
                buffered[i] = position < g || vendor(i) < direct(i);
            }
        }
        buffered
    }

    #[test]
    fn the_one_pass_decision_equals_its_definition_on_random_stages() {
        // What: the sorted single pass (prefix waves, suffix sums) decides
        // exactly what pricing every launch prefix directly decides. Dyadic
        // prices keep the sums exact, so the two orders of addition agree.
        let mut state = 0x2599_5eed_u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for case in 0..400 {
            let costs = CudaRecoupleCosts {
                tau_direct_cached_ns: 0.25 * (1 + next(8)) as f64,
                tau_direct_streamed_ns: 0.5 * (1 + next(8)) as f64,
                cache_bytes: (256 * (1 + next(64))) as f64,
                tau_move_ns: 0.125 * next(4) as f64,
                block_ns: 4.0 * next(16) as f64,
                stage_ns: 8.0 * next(16) as f64,
            };
            let gemm = CudaGroupedGemmCosts::new(
                16.0 * next(32) as f64,
                2.0 * next(16) as f64,
                1 + next(6) as usize,
                16.0 * next(32) as f64,
                0.5 * next(4) as f64,
                0.015625 * next(8) as f64,
            );
            let count = next(24) as usize;
            let blocks: Vec<[usize; 3]> = (0..count)
                .map(|_| {
                    [
                        1 + next(40) as usize,
                        1 + next(40) as usize,
                        1 + next(90) as usize,
                    ]
                })
                .collect();
            assert_eq!(
                costs.buffered_blocks(&gemm, &blocks, 8),
                naive(&costs, &gemm, &blocks),
                "case {case}: {costs:?} {gemm:?} {blocks:?}"
            );
        }
    }
}
