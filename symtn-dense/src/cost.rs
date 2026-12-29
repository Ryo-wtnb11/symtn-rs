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
/// which are packed, multiplied by a vendor GEMM and scattered (buffered).
/// It has TensorKit's `use_buffered_transform` form, with device terms in
/// place of its CPU element-move units, decided once per transform (one
/// stage).
///
/// For a block of `rows` destination trees, `cols` source trees and `n`
/// elements per tree, in nanoseconds:
///
/// ```text
/// direct(b)   = (rows + cols)·n · τ_t + rows·cols·n · (contiguous ? τ_w : τ_ws)
/// buffered(b) = block_ns + (cols + 2·rows)·n · τ_m + n · τ_row + vendor([n, cols, rows])
/// stage(B)    = Σ_{b∉B} direct(b) + [B ≠ ∅]·stage_ns + Σ_{b∈B} buffered(b)
/// ```
///
/// The kernel's time follows its traffic, every source and destination
/// element once (`τ_t`, `tau_direct_traffic_ns`), plus its multiply-adds
/// (`τ_w`, `tau_direct_mac_ns`): measured per element it stays flat as the
/// tree counts grow while its time per multiply-add falls, so one price per
/// multiply-add cannot cover small and large blocks together. A warp walks
/// the first destination tree's fastest axis; a source tree strided on that
/// axis (a transform that moves the fastest axis, as a contraction's source
/// and output transforms do) is read a sector per element and per
/// destination tree, which `τ_ws` (`tau_direct_strided_mac_ns`) prices. `τ_m` is the
/// cost per element of the buffered route's packs, scatter and column
/// traffic, `τ_row` (`tau_row_ns`) a cost per element row of a buffered
/// block whatever its tree counts (the vendor GEMM of a tall-skinny job runs
/// at a rate per row its multiply-add term does not carry), `block_ns` the
/// rest of a buffered block's own cost, and `stage_ns` what a stage pays once
/// when it buffers anything (its scatter launch). `block_ns` may be negative:
/// a stage submits its GEMMs back to back on one stream, each overlapping
/// the previous one, which the GEMM model's launch term (measured on
/// isolated calls) does not see. It is a credit on that launch, so the
/// per-block price is `max(block_ns + launch, 0)`. `vendor` is the vendor-GEMM price
/// of the engine's GEMM model ([`CudaGroupedGemmCosts`]: launch, `k` and
/// multiply-add terms), the one the core step's split uses. Zero recoupling
/// entries are multiplied, not skipped, so the work is `rows·cols`, not
/// `nnz(U)`.
///
/// `stage(B)` is minimized by buffering every block cheaper buffered than
/// direct, unless the stage term outweighs their total saving and no block
/// the kernel cannot recouple has paid it already ([`Self::buffered_blocks`]).
///
/// The decision changes only speed and the rounding of the recoupled sum,
/// never which values are computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaRecoupleCosts {
    pub tau_direct_traffic_ns: f64,
    pub tau_direct_mac_ns: f64,
    pub tau_direct_strided_mac_ns: f64,
    pub tau_move_ns: f64,
    pub tau_row_ns: f64,
    pub block_ns: f64,
    pub stage_ns: f64,
}

impl CudaRecoupleCosts {
    /// Constants for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB (qg1,
    /// 2026-12-14, `reviews/symtn-2683/qg1-r4`, `symtn-2683/fit.py`) from the
    /// warm wall time of transforms forced onto each route, with the vendor
    /// GEMMs priced by [`CudaGroupedGemmCosts::SM80`], each run timed by its
    /// fastest warm call (the device's SM clock switches between two modes
    /// within a run):
    ///
    /// - one-transform permutes with one Multi block per stage (SU(2) one
    ///   spin 2j ∈ {1, 2, 3, 4, 7, 13}, SU(3) 8 or 10, degeneracy 2–10, and
    ///   10⁵–10⁶ elements per tree at degeneracy 18–32) and with 2 to 24
    ///   buffered blocks per stage;
    /// - the source and output stages of contractions, whose transforms move
    ///   the fastest axis (single irreps at degeneracy 6, 10 and 24, and
    ///   multi-irrep legs).
    ///
    /// The direct prices: non-negative least squares on the one-block
    /// permutes and the contraction stages. The buffered prices: least
    /// squares on vendor minus direct of every row (the call's other work
    /// cancels), with `block_ns` bounded below by minus the vendor launch.
    /// The rule's route, measured under these constants
    /// (`reviews/symtn-2683/qg1-confirm/judge.txt`), is within 1.03× of the
    /// fastest forced route on every fit call, 1.04× on every contraction
    /// output stage and 1.08× on every source stage (the worst SU(3)
    /// 0-0-0-24 in c64), and within 1.02× on every hold-out (SU(2)
    /// 4-4-4-4-4-4-4-4, 8-8-8-8, 24-24 and 0-12-0-12, SU(3) 2-2-2-2,
    /// 3-3-3-3-3-3-3, 24-0-0-24 and 0-12-12, permute and contract). The
    /// SU(3) 24-0-0-24 contraction on the rule's route takes 0.88–0.95 of
    /// its time with every block buffered.
    ///
    /// Other device classes use these constants until they are measured: the
    /// choice affects only speed and the order of the recoupled sum.
    pub const SM80: [Self; 4] = [
        Self::sm80(
            [2.0015e-2, 5.4208e-3, 8.2301e-3],
            2.0803e-2,
            1.7227e-2,
            952.8,
            9_340.6,
        ),
        Self::sm80(
            [2.3771e-2, 4.4427e-3, 9.2651e-3],
            2.9919e-2,
            3.5521e-2,
            4_071.8,
            4_144.2,
        ),
        Self::sm80(
            [2.4662e-2, 4.9438e-3, 1.4527e-2],
            2.0955e-2,
            2.2215e-1,
            -3_946.8,
            13_813.7,
        ),
        Self::sm80(
            [2.5802e-2, 9.4813e-3, 2.0935e-2],
            3.2586e-2,
            2.2004e-1,
            -2_572.7,
            18_532.6,
        ),
    ];

    /// `direct` = (traffic, contiguous multiply-add, strided multiply-add).
    const fn sm80(direct: [f64; 3], moved: f64, row: f64, block_ns: f64, stage_ns: f64) -> Self {
        Self {
            tau_direct_traffic_ns: direct[0],
            tau_direct_mac_ns: direct[1],
            tau_direct_strided_mac_ns: direct[2],
            tau_move_ns: moved,
            tau_row_ns: row,
            block_ns,
            stage_ns,
        }
    }

    fn direct_ns(&self, [rows, cols, n]: [usize; 3], contiguous: bool) -> f64 {
        let (rows, cols, n) = (rows as f64, cols as f64, n as f64);
        let mac = if contiguous {
            self.tau_direct_mac_ns
        } else {
            self.tau_direct_strided_mac_ns
        };
        (rows + cols) * n * self.tau_direct_traffic_ns + rows * cols * n * mac
    }

    /// `block_ns` adjusts the vendor launch (it credits the overlap of back
    /// to back submissions), so the two are added and floored at zero
    /// together: a GEMM model whose launch is cheaper than the credit, such
    /// as a test's free vendor GEMMs, must not make buffering cheaper than
    /// its traffic.
    fn buffered_ns(&self, gemm: &CudaGroupedGemmCosts, [rows, cols, n]: [usize; 3]) -> f64 {
        let launch = gemm.individual_launch_ns;
        if !launch.is_finite() {
            // A model that never runs a job alone: buffering is not an option.
            return f64::INFINITY;
        }
        let vendor = gemm.individual_ns([n, cols, rows]) - launch;
        let (rows, cols, n) = (rows as f64, cols as f64, n as f64);
        (self.block_ns + launch).max(0.0)
            + (cols + 2.0 * rows) * n * self.tau_move_ns
            + n * self.tau_row_ns
            + vendor
    }

    /// For the `[rows, cols, n]` Multi blocks of one transform, whether each
    /// is buffered, with the GEMMs priced by `gemm`'s vendor terms.
    /// `contiguous` tells, per block, whether every source tree reads the
    /// kernel's leading axis contiguously (a missing entry counts as
    /// contiguous). `forced` marks the blocks the kernel cannot recouple
    /// (buffered whatever the price): when there is one, the stage term is
    /// paid already and every block cheaper buffered joins it. A block with
    /// one tree on each side is otherwise a scaled copy and direct. One pass,
    /// `O(K)` for `K` blocks; on a tie the kernel wins (fewer submissions).
    pub fn buffered_blocks(
        &self,
        gemm: &CudaGroupedGemmCosts,
        blocks: &[[usize; 3]],
        forced: &[bool],
        contiguous: &[bool],
    ) -> Vec<bool> {
        let forced = |index: usize| forced.get(index).copied().unwrap_or(false);
        let direct = |index: usize| {
            self.direct_ns(
                blocks[index],
                contiguous.get(index).copied().unwrap_or(true),
            )
        };
        let cheaper: Vec<bool> = (0..blocks.len())
            .map(|index| {
                forced(index)
                    || (blocks[index][0].saturating_mul(blocks[index][1]) > 1
                        && self.buffered_ns(gemm, blocks[index]) < direct(index))
            })
            .collect();
        if (0..blocks.len()).any(forced) {
            return cheaper;
        }
        let saving: f64 = (0..blocks.len())
            .filter(|&index| cheaper[index])
            .map(|index| direct(index) - self.buffered_ns(gemm, blocks[index]))
            .sum();
        if saving > self.stage_ns {
            cheaper
        } else {
            vec![false; blocks.len()]
        }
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

/// The split of one device factorization call between the small-factor
/// kernel (one launch for every block it takes, one CTA per block, the
/// working set in shared memory) and the per-block cuSOLVER path, for an
/// sm_80-class device.
///
/// ```text
/// kernel(G)    = launch_ns + |G|·job_ns + Σ_waves cta(first job of the wave)
/// cta(j)       = step_ns·k + task_ns·tasks(j) + chunk_ns·chunks(j)
/// per_block(j) = block_ns + column_ns·k + flop_ns·flops(j)
/// ```
///
/// A CTA's time follows the kernel's schedule: `k` reflector steps, each
/// with its barriers and reductions; per step, warp tasks (one trailing
/// column each, 8 warps at a time); per task, 32-row chunks. For QR, step
/// `j` of `geqr2` has `⌈(n-j-1)/8⌉` task rounds of `⌈(m-j)/32⌉` chunks,
/// and `ung2r` the same over the returned columns of `Q`. The Jacobi kernels
/// (EIGH, SVD) price their expected sweeps of `k'−1` steps instead
/// (`cta_ns`'s arms). Counting tasks apart
/// from chunks is what separates a wide block (many columns of few rows)
/// from its tall transpose. `job_ns` is each routed block's own host and
/// launch share. The per-block path pays a submission floor, a term per
/// column (cuSOLVER's unblocked panel) and the LAPACK flops (`geqrf` plus
/// `ungqr`).
///
/// A wave is the CTAs the device runs at full speed at once: its SM count
/// times the CTAs per SM, `⌊shared memory per SM / footprint⌋` capped at the
/// fitted `ctas_per_sm`, at the largest footprint of the launch. The SM
/// count, the shared memory per SM and the per-block opt-in limit are the
/// device's own ([`CudaSmallFactorDevice`], read per call); only the prices
/// and `ctas_per_sm` are fitted. The fitting jobs (footprint within the
/// opt-in limit) are ordered by `(footprint, cta)`, and
/// the call takes the prefix `G` that minimizes
/// `kernel(G) + Σ_{j∉G} per_block(j)`. A stack of `B` members has `B` jobs of
/// each block in `|G|` and in the waves; a QR or SVD the kernel does not take
/// costs `B` per-block solves, one per member, on either provider call. A
/// block goes to one route with all its members. An EIGH stack is routed as
/// one member: from cuSOLVER 11.7.1 on the provider solves it in one batched
/// launch; the member-by-member solves of an older library are not priced.
/// The launch runs the largest footprints first, so wave `t` of a `g`-job prefix starts at job
/// `g-1-t·C` of that order and is priced by it, which is exact when `cta`
/// grows with the footprint. After the `O(J log J)` sort and `O(Σ k)`
/// counting of `J` blocks, a prefix of `g` places at most `g·min(B, C)/C + 1`
/// waves, so the choice is `O(J²)` at worst and does not grow with `B`. That is
/// 0.3 ms at a thousand blocks, below the cost of their table and launch. A job
/// over the limit always takes the per-block path, and so does a values form
/// where the form with vectors is over it: its own footprint is smaller, but
/// no price is fitted on those blocks.
///
/// The decision changes only speed and rounding-level values (factor
/// columns past a block's rank are rounding-determined on either route),
/// never the gauge convention, the order of the factors or the error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaSmallFactorCosts {
    /// May be negative: with `job_ns` it prices the first block of a launch
    /// (`launch_ns + job_ns`), a fitted offset rather than a physical time.
    pub launch_ns: f64,
    pub job_ns: f64,
    pub step_ns: f64,
    pub task_ns: f64,
    pub chunk_ns: f64,
    pub ctas_per_sm: usize,
    pub block_ns: f64,
    pub column_ns: f64,
    pub flop_ns: f64,
    /// EIGH and SVD: the expected Jacobi sweeps `sweeps +
    /// sweeps_per_doubling · log2(k)` (the final check sweep included) and
    /// the output's price per column (EIGH) or per column and 32-row chunk
    /// (SVD: σ, normalization, completion and gauge).
    pub sweeps: f64,
    pub sweeps_per_doubling: f64,
    pub tail_ns: f64,
    /// SVD only: the per-block path's price per column of a block that is
    /// not square (cuSOLVER `gesvdj`'s extra stage for `m ≠ n`, about one
    /// QR panel per column; tenferro passes the block untransposed).
    pub rect_column_ns: f64,
}

/// What the small-factor split reads from the device: the dynamic shared
/// memory one CTA may opt in to (`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`), the
/// SM count and the shared memory per SM
/// (`MAX_SHARED_MEMORY_PER_MULTIPROCESSOR`). An A100 has 166 912 B, 108
/// SMs and 167 936 B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaSmallFactorDevice {
    pub shared_limit: usize,
    pub sms: usize,
    pub shared_per_sm: usize,
}

impl CudaSmallFactorCosts {
    /// QR prices for an sm_80 device, one entry per payload dtype in the order f32, f64,
    /// c32, c64, fitted on an A100-SXM4-40GB (qg1, 2026-12-13,
    /// `reviews/small-batched-factor/q1/fit.py`) from warm calls of `J`
    /// equal blocks forced onto each route: square 2–64 and the cap, 4:1
    /// tall and wide 2–48, `J` ∈ {1, 8, 64, 512}.
    ///
    /// - The kernel terms and a call floor shared by both routes:
    ///   non-negative least squares in relative error over every kernel row.
    ///   The best `ctas_per_sm` is 3 for every dtype.
    /// - The per-block terms: the same fit over the `J ≤ 8` rows. At larger
    ///   `J` tenferro's per-block submissions overlap the device work of the
    ///   blocks before them, which a per-block price cannot express; there
    ///   the kernel is faster by one to three orders of magnitude.
    ///
    /// On every swept row the chosen route is within 1.04× of the faster
    /// measured one (f32 1.034, f64 1.000, c32 1.020, c64 1.000). Other
    /// device classes use these constants until they are measured.
    pub const SM80_QR: [Self; 4] = [
        Self::sm80([
            2_156.5, 182.9, 3_159.2, 229.2, 106.16, 139_528.3, 4_876.2, 5.5899e-3,
        ]),
        Self::sm80([
            0.0, 225.5, 4_071.9, 248.2, 134.45, 141_495.8, 5_448.9, 1.3419e-2,
        ]),
        Self::sm80([
            0.0, 201.0, 3_246.4, 267.9, 147.41, 150_409.5, 5_521.1, 2.0567e-2,
        ]),
        Self::sm80([
            0.0, 224.4, 4_966.4, 306.1, 186.54, 138_736.8, 7_107.2, 4.4682e-2,
        ]),
    ];

    /// Every block that fits goes to the kernel.
    pub const ALL_KERNEL: Self = Self {
        block_ns: f64::INFINITY,
        ..Self::FREE
    };
    /// Every block takes the per-block path.
    pub const ALL_PER_BLOCK: Self = Self {
        launch_ns: f64::INFINITY,
        ..Self::FREE
    };
    /// Both routes free: the base of the forced routes.
    pub(crate) const FREE: Self = Self {
        launch_ns: 0.0,
        job_ns: 0.0,
        step_ns: 0.0,
        task_ns: 0.0,
        chunk_ns: 0.0,
        ctas_per_sm: 1,
        block_ns: 0.0,
        column_ns: 0.0,
        flop_ns: 0.0,
        sweeps: 0.0,
        sweeps_per_doubling: 0.0,
        tail_ns: 0.0,
        rect_column_ns: 0.0,
    };

    /// `[launch, job, step, task, chunk, block, column, flop]`, at most 3
    /// CTAs per SM.
    const fn sm80(
        [launch_ns, job_ns, step_ns, task_ns, chunk_ns, block_ns, column_ns, flop_ns]: [f64; 8],
    ) -> Self {
        Self {
            launch_ns,
            job_ns,
            step_ns,
            task_ns,
            chunk_ns,
            ctas_per_sm: 3,
            block_ns,
            column_ns,
            flop_ns,
            sweeps: 0.0,
            sweeps_per_doubling: 0.0,
            tail_ns: 0.0,
            rect_column_ns: 0.0,
        }
    }

    /// EIGH prices for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB (qg1,
    /// 2026-12-13, `reviews/small-batched-factor/e1/fit_eigh.py`, run
    /// `qg1-r2`) from warm calls of `J` equal Hermitian blocks forced onto
    /// each route: `n` from 2 to the cap, `J` ∈ {1, 8, 64, 512}, random and
    /// graded spectra. In stages: the CTA prices against each `J = 1` kernel
    /// row's own measured sweep count (one CTA, no wave confound); the
    /// per-block prices from the `J ≤ 8` per-block rows; `job_ns` and
    /// `ctas_per_sm` from the `J > 1` kernel rows; the expected sweeps from
    /// every kernel row's reported count. `launch_ns` is the signed offset
    /// that makes `launch_ns + job_ns` the first block's price over the
    /// call's floor, which is below a further block's (`job_ns`, about
    /// 0.11 ms when fitted).
    ///
    /// The fit predates the one-launch Hermitian admission, whose per-sector
    /// submissions were most of that `job_ns` on both routes. The admission
    /// is now a fixed per-call cost, the same on both routes, so it no
    /// longer separates them. The constants are kept unrefitted because the
    /// table still passes the route gate (the chosen route's loss against
    /// the better one, geometric mean over the input classes, within 1.05)
    /// with the one-launch admission: qg1
    /// A100-SXM4-40GB, 2026-12-15, 688 rows (`reviews/gpu-op-scheduling/g1/
    /// eigh-gate`), worst shape 1.0008 (f64), every dtype `KeptBuiltIn`.
    /// Other device classes use these constants until they are measured.
    pub const SM80_EIGH: [Self; 4] = [
        Self::sm80_eigh(
            [-25_734.6, 108_092.0, 0.0, 1_102.4, 0.0, 5_119.3],
            2,
            [220_996.0, 12_034.2, 0.0],
            [0.0, 1.667],
        ),
        Self::sm80_eigh(
            [-60_445.4, 113_465.5, 334.5, 815.0, 120.24, 12_025.5],
            1,
            [212_568.1, 14_663.1, 5.4053e-1],
            [0.0, 1.898],
        ),
        Self::sm80_eigh(
            [-35_175.2, 119_471.9, 0.0, 893.5, 218.33, 6_516.4],
            1,
            [222_456.0, 12_864.2, 5.4979e-1],
            [0.0, 1.686],
        ),
        Self::sm80_eigh(
            [-51_209.7, 129_148.6, 589.1, 965.7, 337.27, 7_808.6],
            1,
            [228_253.9, 16_314.2, 7.9303e-1],
            [0.104, 1.864],
        ),
    ];

    /// `[launch, job, step, task, chunk, tail]`, the CTAs per SM, the
    /// per-block `[block, column, flop]` and the sweeps `[intercept, per
    /// doubling]`.
    const fn sm80_eigh(
        [launch_ns, job_ns, step_ns, task_ns, chunk_ns, tail_ns]: [f64; 6],
        ctas_per_sm: usize,
        [block_ns, column_ns, flop_ns]: [f64; 3],
        [sweeps, sweeps_per_doubling]: [f64; 2],
    ) -> Self {
        Self {
            launch_ns,
            job_ns,
            step_ns,
            task_ns,
            chunk_ns,
            ctas_per_sm,
            block_ns,
            column_ns,
            flop_ns,
            sweeps,
            sweeps_per_doubling,
            tail_ns,
            rect_column_ns: 0.0,
        }
    }

    /// SVD prices for an sm_80 device, one entry per payload dtype in the
    /// order f32, f64, c32, c64, fitted on an A100-SXM4-40GB (qg1,
    /// `reviews/small-batched-factor/s1/fit_svd.py`) from warm calls of `J`
    /// equal blocks forced onto each route: square `k` from 2 to the cap,
    /// 2:1 and 4:1 tall and wide, `k ∈ {4, 8}` with the long side up to the
    /// cap, `J ∈ {1, 8, 64, 512}`, random, graded and rank-deficient
    /// inputs. All rows are at the GPU's boosted clock (1410 MHz): the rows
    /// near the crossover were measured for both routes back to back after
    /// a GEMM spin, with the clock logged; the rest were scaled from the
    /// low clock state by each route's median ratio on the shared rows
    /// (`s1/normalize_clock.py`). Staged as [`Self::SM80_EIGH`]; the
    /// expected sweeps in relative error, and the per-block route with its
    /// non-square stage (`rect_column_ns`).
    ///
    /// The route rule cannot see the input, and both routes are Jacobi
    /// solvers whose cost depends on it (cuSOLVER `gesvdj` spreads
    /// 1.1–1.8× per shape across the input classes), so the fit is gated on
    /// what the rule controls: for every swept `(J, shape)`, the chosen
    /// route's geometric-mean time over the random, graded and
    /// rank-deficient inputs is within 1.05 of the better route's (worst
    /// 1.000 in every dtype, on minimum and median times).
    ///
    /// For a single input the kernel can be the slower route where it is
    /// chosen: one-sided Jacobi needs 1.5–1.8× the sweeps on a graded
    /// spectrum (the same in every dtype), and f32's crossover lies
    /// nearest. The worst measured case is f32, a lone graded 48×192
    /// block at 1.142× cuSOLVER's time (1.138× on medians); f64, c32 and
    /// c64 none. Other device classes use these constants until they are
    /// measured.
    pub const SM80_SVD: [Self; 4] = [
        Self::sm80_svd(
            [10_134.2, 288.4, 420.4, 930.5, 31.98, 97.4],
            3,
            [262_302.5, 20_020.3, 2.6211e-1, 9_046.2],
            [0.435, 1.472],
        ),
        Self::sm80_svd(
            [2_042.0, 239.6, 495.3, 1_078.9, 62.61, 88.3],
            2,
            [241_791.6, 33_406.7, 4.6460e-1, 7_480.9],
            [0.187, 1.821],
        ),
        Self::sm80_svd(
            [1_112.8, 290.8, 497.2, 811.0, 84.35, 208.4],
            3,
            [295_499.9, 33_883.5, 4.7518e-1, 9_193.7],
            [0.360, 1.591],
        ),
        Self::sm80_svd(
            [-13_866.4, 316.3, 480.3, 1_543.3, 170.69, 267.9],
            2,
            [317_490.6, 89_784.9, 0.0, 10_681.0],
            [0.191, 1.858],
        ),
    ];

    /// `[launch, job, step, task, chunk, tail]`, the CTAs per SM, the
    /// per-block `[block, column, flop, rect_column]` and the sweeps
    /// `[intercept, per doubling]`.
    const fn sm80_svd(
        [launch_ns, job_ns, step_ns, task_ns, chunk_ns, tail_ns]: [f64; 6],
        ctas_per_sm: usize,
        [block_ns, column_ns, flop_ns, rect_column_ns]: [f64; 4],
        [sweeps, sweeps_per_doubling]: [f64; 2],
    ) -> Self {
        Self {
            launch_ns,
            job_ns,
            step_ns,
            task_ns,
            chunk_ns,
            ctas_per_sm,
            block_ns,
            column_ns,
            flop_ns,
            sweeps,
            sweeps_per_doubling,
            tail_ns,
            rect_column_ns,
        }
    }

    /// The sm_80 constants of `op` for payload slot `slot` (f32, f64, c32,
    /// c64).
    pub fn sm80_for(op: crate::CudaSmallFactorOp, slot: usize) -> Self {
        match op {
            crate::CudaSmallFactorOp::Qr(_) => Self::SM80_QR[slot],
            crate::CudaSmallFactorOp::Eigh(_) => Self::SM80_EIGH[slot],
            crate::CudaSmallFactorOp::Svd(_) => Self::SM80_SVD[slot],
        }
    }

    /// CTAs of `footprint` bytes one SM of `device` runs at once: at least 1,
    /// at most `ctas_per_sm`.
    pub(crate) fn resident(&self, device: CudaSmallFactorDevice, footprint: usize) -> usize {
        (device.shared_per_sm / footprint.max(1)).clamp(1, self.ctas_per_sm.max(1))
    }

    /// The modelled time of one CTA on an `m×n` block.
    pub(crate) fn cta_ns(&self, op: crate::CudaSmallFactorOp, m: usize, n: usize) -> f64 {
        match op {
            crate::CudaSmallFactorOp::Qr(form) => {
                let (k, q) = (m.min(n), form.q_columns(m, n));
                let (mut tasks, mut chunks) = (0usize, 0usize);
                // geqr2 step j: the n-j-1 trailing columns over rows j..m;
                // ung2r step i: the returned columns of Q after i over rows
                // i..m.
                let later = |j: usize| q.end - q.start.max(j + 1);
                for (j, columns) in (0..k).flat_map(|j| [(j, n - j - 1), (j, later(j))]) {
                    let rounds = columns.div_ceil(8);
                    tasks += rounds;
                    chunks += rounds * (m - j).div_ceil(32);
                }
                self.step_ns * k as f64
                    + self.task_ns * tasks as f64
                    + self.chunk_ns * chunks as f64
            }
            crate::CudaSmallFactorOp::Eigh(_) => {
                // Per sweep n'-1 steps; per step ⌈n'/16⌉ rounds of 8 warp
                // pair tasks, each over ⌈n/32⌉ chunks of rows or columns.
                let padded = n + n % 2;
                let steps = padded.saturating_sub(1) as f64;
                let rounds = padded.div_ceil(16) as f64;
                let chunks = n.div_ceil(32) as f64;
                let sweeps = self.sweeps + self.sweeps_per_doubling * (n.max(1) as f64).log2();
                sweeps
                    * steps
                    * (self.step_ns + self.task_ns * rounds + self.chunk_ns * rounds * chunks)
                    + self.tail_ns * n as f64
            }
            crate::CudaSmallFactorOp::Svd(form) => {
                // Per sweep k'-1 steps of one barrier; per step ⌈k'/16⌉
                // rounds of 8 warp pair tasks, each over the 32-row chunks
                // of W (L rows) and of V (k rows); the output per column
                // over W's chunks.
                let (long, k) = (m.max(n), m.min(n));
                let padded = k + k % 2;
                let steps = padded.saturating_sub(1) as f64;
                let rounds = padded.div_ceil(16) as f64;
                let chunks = (long.div_ceil(32) + k.div_ceil(32)) as f64;
                let sweeps = self.sweeps + self.sweeps_per_doubling * (k.max(1) as f64).log2();
                // A full form's columns past k: each reads W's columns before
                // it once over the CTA's 8 warps. Not fitted, and priced on
                // the kernel's side only, so the rule errs to the provider.
                let [u, vh] = form.bonds(m, n);
                let columns = u.max(vh);
                let read = (k..columns).sum::<usize>() * long.div_ceil(32);
                sweeps * steps * (self.step_ns + rounds * (self.task_ns + self.chunk_ns * chunks))
                    + self.tail_ns * (columns * long.div_ceil(32)) as f64
                    + self.step_ns * (columns - k) as f64
                    + self.chunk_ns * read as f64 / 8.0
            }
        }
    }

    /// The modelled time of an `m×n` block on the per-block path.
    pub(crate) fn per_block_ns(&self, op: crate::CudaSmallFactorOp, m: usize, n: usize) -> f64 {
        match op {
            crate::CudaSmallFactorOp::Qr(form) => {
                // geqrf of m×n, then ungqr of m×q columns of Q from k
                // reflectors: 4(m-i) flops on each column a reflector i
                // reaches, which for a null basis is every one of its q.
                let q = form.q_columns(m, n);
                let (whole, q) = (q.start == 0, q.len() as f64);
                let (m, n) = (m as f64, n as f64);
                let (long, k) = (m.max(n), m.min(n));
                let geqrf = 2.0 * long * k * k - 2.0 * k * k * k / 3.0;
                let ungqr = if whole {
                    4.0 * m * q * k - 2.0 * (m + q) * k * k + 4.0 * k * k * k / 3.0
                } else {
                    4.0 * m * q * k - 2.0 * q * k * k
                };
                self.block_ns + self.column_ns * k + self.flop_ns * (geqrf + ungqr)
            }
            crate::CudaSmallFactorOp::Eigh(_) => {
                let n = n as f64;
                self.block_ns + self.column_ns * n + self.flop_ns * n * n * n
            }
            crate::CudaSmallFactorOp::Svd(_) => {
                // gesvdj's own sweeps are in flop_ns: its work per sweep is
                // O(L·k²). A values form has the prices of the vectors on
                // both routes: it is not fitted apart.
                let (long, k) = (m.max(n) as f64, m.min(n) as f64);
                let rect = if m == n { 0.0 } else { self.rect_column_ns * k };
                self.block_ns + self.column_ns * k + self.flop_ns * long * k * k + rect
            }
        }
    }

    /// For the `[m, n]` blocks of one call of `op` on a stack of `members`,
    /// whether each goes to the kernel (`true`), every member of it, or takes
    /// the per-block path. A block fits when its footprint at `payload_bytes`
    /// per element (real lane `real_bytes`) is at most the device's
    /// `shared_limit`; a values form fits where the form with vectors does,
    /// because the prices are not measured on larger blocks. The work does not grow with `members`.
    pub fn kernel_jobs(
        &self,
        op: crate::CudaSmallFactorOp,
        shapes: &[[usize; 2]],
        members: usize,
        payload_bytes: usize,
        real_bytes: usize,
        device: CudaSmallFactorDevice,
    ) -> Vec<bool> {
        let members = match op {
            // Why not the stack's jobs: from cuSOLVER 11.7.1 on the provider
            // takes a stack in one batched launch too, whose price per member
            // has no fit, and on an A100 the faster route of one member stays
            // the faster one.
            crate::CudaSmallFactorOp::Eigh(_) => 1,
            // Why the stack's jobs for an SVD, although tenferro solves a
            // stack of square blocks of order up to 32 in one batched call:
            // that call's price has no fit either, and the kernel solves the
            // members of such blocks side by side.
            _ => members,
        };
        // (footprint, cta, block) of every fitting block.
        let mut fitting: Vec<(usize, f64, usize)> = shapes
            .iter()
            .enumerate()
            .filter_map(|(block, &[m, n])| {
                let fits = |op: crate::CudaSmallFactorOp| {
                    op.footprint(m, n, payload_bytes, real_bytes, device.shared_limit)
                };
                fits(op.with_vectors())?;
                Some((fits(op)?, self.cta_ns(op, m, n), block))
            })
            .collect();
        fitting.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        // suffix[i]: the per-block solves of fitting[i..], summed from the
        // back so an infinite price never meets a subtraction.
        let mut suffix = vec![0.0; fitting.len() + 1];
        for i in (0..fitting.len()).rev() {
            let [m, n] = shapes[fitting[i].2];
            suffix[i] = suffix[i + 1] + members as f64 * self.per_block_ns(op, m, n);
        }
        let (mut best, mut kernel) = (suffix[0], 0);
        // The CTAs of fitting[..g], one member of each.
        let mut ctas = 0.0;
        for g in 1..=fitting.len() {
            let (footprint, cta, _) = fitting[g - 1];
            ctas += cta;
            let wave = device
                .sms
                .max(1)
                .saturating_mul(self.resident(device, footprint));
            // The first jobs of the waves of `C` CTAs. `C` consecutive members
            // of a block hold one of them wherever they start, so each block
            // counts once per `C` members, and only the members left over
            // are placed: job `i` of theirs is block `i / rest`.
            let (whole, rest) = (members / wave, members % wave);
            let placed: f64 = (0..(g * rest).div_ceil(wave))
                .rev()
                .map(|t| fitting[(g * rest - 1 - t * wave) / rest].1)
                .sum();
            let cost = self.launch_ns
                + self.job_ns * (g * members) as f64
                + (whole as f64 * ctas + placed)
                + suffix[g];
            // On a tie the larger launch wins: fewer submissions.
            if cost <= best {
                (best, kernel) = (cost, g);
            }
        }
        let mut routed = vec![false; shapes.len()];
        for &(_, _, block) in &fitting[..kernel] {
            routed[block] = true;
        }
        routed
    }
}

/// How much longer one batched cuBLAS call over all jobs (blocks times members)
/// of an order takes than cuSOLVER's `getrf` and `getrs` job by job.
///
/// The batched call eliminates column by column with little parallelism inside
/// one matrix, so it has a latency, a cubic in the order `n`, whatever the
/// number of jobs. A job of its own costs `job + job_column n`. The rest is the
/// difference in what both routes do: `rhs n` per right-hand side, and `flop`
/// for each of the `2 n² (n / 3 + columns)` operations of a job, which are those
/// of an LU and its two triangular solves; an inverse has `n` right-hand sides.
///
/// Only the difference decides, so only it is stored, and its terms have either
/// sign: a negative one is a cost of the jobs on their own. The constant term
/// holds what those pay once per call, the scan of the divisor, the wait for the
/// statuses and, for an inverse, the identity. A call with several orders pays
/// that once and is charged for it at each of them.
///
/// The constants are the difference of two least-squares fits of relative errors
/// to warm calls on an A100-SXM4-40GB
/// (`reviews/gpu-op-scheduling/lu-large/refit.py`): the batched route at
/// aee1fde5b, and 9308749ac with every block on its own. Both routes were
/// measured on one square block with 1, 2 and 16 members, with orders 4 to 1024
/// for f64 (1024 with 1 and 2 members), 4 to 512 for c64 and 64 to 512 for f32
/// and c32, and with `n` right-hand sides, for f64 at 128 and 512 also with one.
/// Other orders, numbers of right-hand sides and more jobs are extrapolated. The
/// choice changes only speed and rounding.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaLuCosts {
    /// The coefficients of `1`, `n`, `n²` and `n³`.
    latency_ns: [f64; 4],
    rhs_ns: f64,
    flop_ns: f64,
    job_ns: f64,
    job_column_ns: f64,
}

#[cfg(any(feature = "cuda", test))]
impl CudaLuCosts {
    /// f32, f64, c32, c64.
    const SM80_INVERSE: [Self; 4] = [
        Self::new(
            [-8_591.0, 608.3, 24.09, 0.2267],
            [-2.707, 2.221e-4],
            [27_520.0, 1_920.0],
        ),
        Self::new(
            [-70_940.0, 1_884.0, 40.28, 0.07896],
            [-2.248, 0.0],
            [35_780.0, 2_374.0],
        ),
        Self::new(
            [-15_230.0, 613.5, 27.41, 0.3567],
            [-3.244, 1.42e-3],
            [19_970.0, 2_228.0],
        ),
        Self::new(
            [-69_120.0, 1_757.0, 31.59, 0.4897],
            [-4.955, 8.61e-4],
            [35_290.0, 2_336.0],
        ),
    ];
    /// f32, f64, c32, c64.
    const SM80_SOLVE: [Self; 4] = [
        Self::new(
            [5_013.0, 928.5, 22.17, 0.07444],
            [0.968, 0.0],
            [29_200.0, 1_908.0],
        ),
        Self::new(
            [-38_830.0, 3_395.0, 19.36, 0.0179],
            [-2.467, 3.348e-3],
            [34_870.0, 2_419.0],
        ),
        Self::new(
            [-13_740.0, 1_595.0, 29.6, 0.0729],
            [0.07473, 7.546e-4],
            [20_630.0, 2_219.0],
        ),
        Self::new(
            [-32_970.0, 2_601.0, 41.69, 0.1002],
            [-5.09, 4.256e-3],
            [35_680.0, 2_324.0],
        ),
    ];

    const fn new(
        latency_ns: [f64; 4],
        [rhs_ns, flop_ns]: [f64; 2],
        [job_ns, job_column_ns]: [f64; 2],
    ) -> Self {
        Self {
            latency_ns,
            rhs_ns,
            flop_ns,
            job_ns,
            job_column_ns,
        }
    }

    /// The sm_80 constants for payload slot `slot` (f32, f64, c32, c64).
    pub(crate) fn sm80_for(slot: usize, inverse: bool) -> Self {
        match inverse {
            true => Self::SM80_INVERSE[slot],
            false => Self::SM80_SOLVE[slot],
        }
    }

    /// Whether `jobs` matrices of `order` with `columns` right-hand sides in
    /// all go to the batched call.
    pub(crate) fn batches(&self, order: usize, jobs: usize, columns: usize) -> bool {
        let [n, jobs, columns] = [order, jobs, columns].map(|x| x as f64);
        let work = 2.0 * n * n * (jobs * n / 3.0 + columns);
        let [once, column, entry, depth] = self.latency_ns;
        let latency = once + n * (column + n * (entry + n * depth));
        let shared = latency + self.rhs_ns * n * columns + self.flop_ns * work;
        shared <= jobs * (self.job_ns + self.job_column_ns * n)
    }
}

#[cfg(test)]
mod lu_tests {
    use super::CudaLuCosts;

    #[test]
    fn a_batch_pays_once_its_jobs_outweigh_its_latency() {
        // Order 2: a latency of 1 + 2·2 + 3·4 + 4·8 = 49, 5·2 + 3·8 = 34 per
        // right-hand side, and per job 3·16/3 = 16 against 40 + 10·2 = 60.
        let costs = CudaLuCosts::new([1.0, 2.0, 3.0, 4.0], [5.0, 3.0], [40.0, 10.0]);
        for (jobs, columns, batched) in [
            (1, 1, false), // 49 + 34 - 44
            (2, 1, true),  // 49 + 34 - 88
            (2, 2, false), // 49 + 68 - 88
            (3, 2, true),  // 49 + 68 - 132
        ] {
            assert_eq!(costs.batches(2, jobs, columns), batched, "{jobs} {columns}");
        }
    }

    /// The faster route in measured rows, on both sides of the crossing.
    #[test]
    fn the_sm80_constants_take_the_measured_winners() {
        const F32: usize = 0;
        const F64: usize = 1;
        const C32: usize = 2;
        const C64: usize = 3;
        // The columns are those of one job.
        for (slot, inverse, order, jobs, columns, batched) in [
            (F64, true, 32, 1, 32, true),
            (F64, true, 64, 1, 64, false),
            (F64, true, 64, 2, 64, true),
            (F64, true, 512, 2, 512, false),
            (F64, true, 512, 16, 512, true),
            (F64, true, 1024, 2, 1024, false),
            (F64, false, 32, 1, 32, true),
            (F64, false, 64, 1, 64, false),
            (F64, false, 128, 2, 128, false),
            (F64, false, 128, 2, 1, false),
            (F64, false, 512, 2, 1, false),
            (F64, false, 512, 16, 1, true),
            (F64, false, 512, 16, 512, true),
            (F64, false, 1024, 2, 1024, false),
            (C64, true, 128, 2, 128, false),
            (C64, true, 128, 16, 128, true),
            (C64, true, 512, 16, 512, false),
            (C64, false, 32, 1, 32, true),
            (C64, false, 128, 16, 128, true),
            (C64, false, 512, 16, 512, false),
            (F32, true, 128, 2, 128, false),
            (F32, true, 128, 16, 128, true),
            (F32, false, 64, 2, 64, true),
            (F32, false, 512, 16, 512, false),
            (C32, true, 64, 2, 64, true),
            (C32, true, 512, 16, 512, false),
            (C32, false, 128, 2, 128, false),
            (C32, false, 128, 16, 128, true),
        ] {
            let costs = CudaLuCosts::sm80_for(slot, inverse);
            let chosen = costs.batches(order, jobs, columns * jobs);
            let row = (slot, inverse, order, jobs, columns);
            assert_eq!(chosen, batched, "{row:?}");
        }
    }
}

#[cfg(test)]
mod small_factor_tests {
    use super::{CudaSmallFactorCosts, CudaSmallFactorDevice};
    const QR: crate::CudaSmallFactorOp = crate::CudaSmallFactorOp::Qr(crate::CudaQrForm::COMPACT);

    /// The modelled call time of `routed` by direct placement: the jobs
    /// largest footprint first, `C` at a time, each wave priced by its
    /// first job. The definition the residue sums must equal.
    fn naive_total(
        costs: &CudaSmallFactorCosts,
        device: CudaSmallFactorDevice,
        shapes: &[[usize; 2]],
        routed: &[bool],
    ) -> f64 {
        let mut kernel: Vec<(usize, f64)> = Vec::new();
        let mut total = 0.0;
        for (&[m, n], &routed) in shapes.iter().zip(routed) {
            if routed {
                kernel.push((
                    QR.footprint(m, n, 8, 8, usize::MAX).unwrap(),
                    costs.cta_ns(QR, m, n),
                ));
            } else {
                total += costs.per_block_ns(QR, m, n);
            }
        }
        if kernel.is_empty() {
            return total;
        }
        kernel.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
        let wave = device.sms * costs.resident(device, kernel[0].0);
        total
            + costs.launch_ns
            + costs.job_ns * kernel.len() as f64
            + kernel.iter().step_by(wave).map(|job| job.1).sum::<f64>()
    }

    /// An A100's device terms.
    const A100: CudaSmallFactorDevice = CudaSmallFactorDevice {
        shared_limit: 166_912,
        sms: 108,
        shared_per_sm: 167_936,
    };

    /// Unit prices, at most 2 CTAs per SM.
    fn priced() -> CudaSmallFactorCosts {
        CudaSmallFactorCosts {
            launch_ns: 50.0,
            job_ns: 1.0,
            step_ns: 3.0,
            task_ns: 0.5,
            chunk_ns: 0.01,
            ctas_per_sm: 2,
            block_ns: 40.0,
            column_ns: 1.0,
            flop_ns: 0.001,
            ..CudaSmallFactorCosts::FREE
        }
    }

    #[test]
    fn the_split_is_the_cheapest_prefix_by_direct_placement() {
        // Square blocks (the CTA time grows with the footprint), two CTAs
        // per SM up to 7×7 and one above, on one SM: waves of 2 or 1 CTAs.
        let costs = priced();
        let device = CudaSmallFactorDevice {
            shared_limit: usize::MAX,
            sms: 1,
            shared_per_sm: 2 * (256 + 8 * 72),
        };
        for count in 0..9 {
            let shapes: Vec<[usize; 2]> = (0..count).map(|i| [1 + (i * 5) % 9; 2]).collect();
            let routed = costs.kernel_jobs(QR, &shapes, 1, 8, 8, device);
            // Every prefix of the (footprint, cta) order, by direct placement.
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_by_key(|&job| (shapes[job][0], job));
            let best = (0..=count)
                .map(|g| {
                    let mut prefix = vec![false; count];
                    order[..g].iter().for_each(|&job| prefix[job] = true);
                    naive_total(&costs, device, &shapes, &prefix)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                (naive_total(&costs, device, &shapes, &routed) - best).abs()
                    <= 1e-9 * best.max(1.0),
                "{shapes:?}: {routed:?}"
            );
        }
    }

    /// The cheapest prefix of blocks with every member's job placed, for member
    /// counts below, at and above the wave widths (3 and 6 CTAs).
    #[test]
    fn a_stack_prices_every_members_job_in_the_waves() {
        let device = CudaSmallFactorDevice {
            shared_limit: usize::MAX,
            sms: 3,
            shared_per_sm: 2 * (256 + 8 * 72),
        };
        let shapes = [[9, 9], [2, 2], [7, 7], [4, 4]];
        let mut order: Vec<usize> = (0..shapes.len()).collect();
        order.sort_by_key(|&block| shapes[block][0]);
        for members in [1, 2, 3, 5, 6, 7, 12, 13] {
            let all: Vec<[usize; 2]> = shapes
                .iter()
                .flat_map(|&shape| std::iter::repeat_n(shape, members))
                .collect();
            for block_ns in [1.0, 4.0, 8.0, 12.0, 16.0, 24.0, 40.0] {
                let costs = CudaSmallFactorCosts {
                    block_ns,
                    ..priced()
                };
                let total = |routed: &[bool]| {
                    let all_routed: Vec<bool> = routed
                        .iter()
                        .flat_map(|&kernel| std::iter::repeat_n(kernel, members))
                        .collect();
                    naive_total(&costs, device, &all, &all_routed)
                };
                let best = (0..=shapes.len())
                    .map(|g| {
                        let mut prefix = [false; 4];
                        order[..g].iter().for_each(|&block| prefix[block] = true);
                        total(&prefix)
                    })
                    .fold(f64::INFINITY, f64::min);
                let routed = costs.kernel_jobs(QR, &shapes, members, 8, 8, device);
                assert!(
                    (total(&routed) - best).abs() <= 1e-9 * best,
                    "{members} members at {block_ns}: {routed:?}"
                );
            }
        }
    }

    /// What the A100 sweep of stacks measured for `f64` and `Complex64`: from
    /// two orders on, a block whose lone solve is faster on the provider is
    /// faster in the kernel for a stack of 16 and more QRs or SVDs, which the
    /// provider solves one after the other; an EIGH, which it solves in one
    /// batched launch (cuSOLVER 11.7.1 or newer), is not. The single-precision
    /// rows and those of the values forms follow from the fitted prices alone.
    #[test]
    fn a_stack_moves_qr_and_svd_blocks_to_the_kernel_and_no_eigh() {
        use crate::CudaSmallFactorOp as Op;
        use CudaSmallFactorCosts as Costs;
        let svd = Op::Svd(crate::CudaSvdForm::Compact);
        let values = Op::Svd(crate::CudaSvdForm::Values);
        for (slot, (bytes, real)) in [(4, 4), (8, 8), (8, 4), (16, 8)].into_iter().enumerate() {
            let route = |costs: &[Costs; 4], op, n, members| {
                costs[slot].kernel_jobs(op, &[[n, n]], members, bytes, real, A100)[0]
            };
            for members in [16, 128, 1024] {
                for (costs, op, n) in [
                    (Costs::SM80_QR, QR, 96),
                    (Costs::SM80_SVD, svd, 64),
                    (Costs::SM80_SVD, values, 64),
                ] {
                    assert!(!route(&costs, op, n, 1), "{op:?} {slot}");
                    assert!(route(&costs, op, n, members), "{op:?} {slot} {members}");
                }
                for (n, kernel) in [(16, true), (32, false), (64, false)] {
                    for form in [crate::CudaEighForm::Full, crate::CudaEighForm::Values] {
                        assert_eq!(
                            route(&Costs::SM80_EIGH, Op::Eigh(form), n, members),
                            kernel,
                            "{form:?} {n} {slot} {members}"
                        );
                    }
                }
            }
        }
        // No member count makes a block fit. For f64 the limit is 143 for a QR
        // and 101 for an SVD, with vectors or without.
        for (costs, op, largest) in [
            (Costs::SM80_QR[1], QR, 143),
            (Costs::SM80_SVD[1], svd, 101),
            (Costs::SM80_SVD[1], values, 101),
        ] {
            let route = |n| costs.kernel_jobs(op, &[[n, n]], 1024, 8, 8, A100)[0];
            assert_eq!(
                (route(largest), route(largest + 1)),
                (true, false),
                "{op:?}"
            );
        }
    }

    #[test]
    fn a_wide_block_costs_more_warp_tasks_than_its_tall_transpose() {
        // 48×192 has 4× the trailing columns per step of 192×48 at a quarter
        // of the rows: more task rounds, so a higher CTA time on task_ns.
        let costs = CudaSmallFactorCosts {
            task_ns: 1.0,
            ..CudaSmallFactorCosts::ALL_KERNEL
        };
        assert!(costs.cta_ns(QR, 48, 192) > costs.cta_ns(QR, 192, 48));
    }

    #[test]
    fn the_sm80_constants_route_the_measured_crossovers() {
        // What the A100 sweep measured: many small blocks and a single
        // 16×16 go to the kernel, a single wide 48×192 stays per block (its
        // CTA is slower than cuSOLVER's).
        let limit = A100;
        for (slot, costs) in CudaSmallFactorCosts::SM80_QR.iter().enumerate() {
            let bytes = [4, 8, 8, 16][slot];
            assert!(costs
                .kernel_jobs(QR, &[[8, 8]; 64], 1, bytes, bytes, limit)
                .iter()
                .all(|&kernel| kernel));
            assert_eq!(
                costs.kernel_jobs(QR, &[[16, 16]], 1, bytes, bytes, limit),
                [true]
            );
            assert_eq!(
                costs.kernel_jobs(QR, &[[48, 192]], 1, bytes, bytes, limit),
                [false],
                "{slot}"
            );
        }
    }

    #[test]
    fn an_eigh_cta_costs_its_expected_sweeps_of_padded_steps() {
        // n = 3 pads to 4: 3 steps a sweep; 2 + 1·log2(4) = 4 expected sweeps.
        let costs = CudaSmallFactorCosts {
            step_ns: 1.0,
            sweeps: 2.0,
            sweeps_per_doubling: 1.0,
            ..CudaSmallFactorCosts::FREE
        };
        let at = |n| {
            costs.cta_ns(
                crate::CudaSmallFactorOp::Eigh(crate::CudaEighForm::Full),
                n,
                n,
            )
        };
        assert_eq!(at(4), 4.0 * 3.0);
        assert_eq!(at(3), (2.0 + 3f64.log2()) * 3.0);
    }

    #[test]
    fn an_svd_cta_costs_its_sweeps_over_the_shorter_side() {
        // 4×9 (wide) and 9×4 (tall): k = 4, 3 steps a sweep, 1 round,
        // 1 + 1 chunks; 2 + 1·log2(4) = 4 expected sweeps. A tail per
        // column and chunk of the long side.
        let svd = crate::CudaSmallFactorOp::Svd(crate::CudaSvdForm::Compact);
        let costs = CudaSmallFactorCosts {
            step_ns: 1.0,
            task_ns: 10.0,
            chunk_ns: 100.0,
            tail_ns: 1000.0,
            sweeps: 2.0,
            sweeps_per_doubling: 1.0,
            ..CudaSmallFactorCosts::FREE
        };
        let expected = 4.0 * 3.0 * (1.0 + 10.0 + 100.0 * 2.0) + 1000.0 * 4.0;
        assert_eq!(costs.cta_ns(svd, 4, 9), expected);
        assert_eq!(costs.cta_ns(svd, 9, 4), expected);
        // 40 rows: two chunks of W.
        assert_eq!(
            costs.cta_ns(svd, 40, 4),
            4.0 * 3.0 * (1.0 + 10.0 + 100.0 * 3.0) + 1000.0 * 8.0
        );
    }

    #[test]
    fn a_rectangular_per_block_svd_pays_its_extra_stage_per_column() {
        let svd = crate::CudaSmallFactorOp::Svd(crate::CudaSvdForm::Compact);
        let costs = CudaSmallFactorCosts {
            rect_column_ns: 10.0,
            ..CudaSmallFactorCosts::FREE
        };
        assert_eq!(costs.per_block_ns(svd, 48, 48), 0.0);
        assert_eq!(costs.per_block_ns(svd, 96, 48), 480.0);
        assert_eq!(costs.per_block_ns(svd, 48, 96), 480.0);
        // Only SVD's per-block path has the stage.
        assert_eq!(costs.per_block_ns(QR, 96, 48), 0.0);
    }

    #[test]
    fn the_sm80_svd_constants_route_the_measured_crossovers() {
        // What the A100 sweep measured for random inputs: a lone 16×16 and
        // 64 blocks of 32×32 are faster in the kernel, a lone 96×96 per
        // block.
        let svd = crate::CudaSmallFactorOp::Svd(crate::CudaSvdForm::Compact);
        for (slot, costs) in CudaSmallFactorCosts::SM80_SVD.iter().enumerate() {
            let (bytes, real) = [(4, 4), (8, 8), (8, 4), (16, 8)][slot];
            let route =
                |shapes: &[[usize; 2]]| costs.kernel_jobs(svd, shapes, 1, bytes, real, A100);
            assert_eq!(route(&[[16, 16]]), [true], "{slot}");
            assert_eq!(route(&[[96, 96]]), [false], "{slot}");
            assert!(
                route(&[[32, 32]; 64]).iter().all(|&kernel| kernel),
                "{slot}"
            );
        }
    }

    #[test]
    fn the_sm80_eigh_constants_route_the_measured_crossovers() {
        // What the A100 sweep measured, for random and graded spectra alike:
        // a lone 8×8 block is faster in the kernel, a lone 48×48 per block,
        // and 64 blocks of 32×32 in one launch.
        let eigh = crate::CudaSmallFactorOp::Eigh(crate::CudaEighForm::Full);
        for (slot, costs) in CudaSmallFactorCosts::SM80_EIGH.iter().enumerate() {
            let (bytes, real) = [(4, 4), (8, 8), (8, 4), (16, 8)][slot];
            let route =
                |shapes: &[[usize; 2]]| costs.kernel_jobs(eigh, shapes, 1, bytes, real, A100);
            assert_eq!(route(&[[8, 8]]), [true], "{slot}");
            assert_eq!(route(&[[48, 48]]), [false], "{slot}");
            assert!(
                route(&[[32, 32]; 64]).iter().all(|&kernel| kernel),
                "{slot}"
            );
        }
    }

    #[test]
    fn the_wave_width_is_the_devices_sms_times_its_ctas_per_sm() {
        // 216 blocks of 8×8, a CTA 8 ns, a per-block solve 0.05 ns (10.8 ns
        // for all): one wave (108 SMs of 3 CTAs) beats them, two waves do
        // not. One SM makes 72 waves; shared memory per SM for only one
        // CTA makes two on 108 SMs.
        let costs = CudaSmallFactorCosts {
            step_ns: 1.0,
            ctas_per_sm: 3,
            block_ns: 0.05,
            ..CudaSmallFactorCosts::FREE
        };
        let shapes = [[8, 8]; 216];
        let wide = A100;
        let narrow = CudaSmallFactorDevice { sms: 1, ..A100 };
        let tight = CudaSmallFactorDevice {
            shared_per_sm: QR.footprint(8, 8, 8, 8, usize::MAX).unwrap(),
            ..A100
        };
        assert!(costs
            .kernel_jobs(QR, &shapes, 1, 8, 8, wide)
            .iter()
            .all(|&k| k));
        assert!(costs
            .kernel_jobs(QR, &shapes, 1, 8, 8, narrow)
            .iter()
            .all(|&k| !k));
        assert!(costs
            .kernel_jobs(QR, &shapes, 1, 8, 8, tight)
            .iter()
            .all(|&k| !k));
    }

    #[test]
    fn the_forced_routes_keep_a_block_over_the_limit_per_block() {
        let shapes = [[4, 4], [150, 150], [1, 1], [3, 9]];
        let limit = CudaSmallFactorDevice {
            shared_limit: QR.footprint(144, 144, 8, 8, usize::MAX).unwrap(),
            ..A100
        };
        assert_eq!(
            CudaSmallFactorCosts::ALL_KERNEL.kernel_jobs(QR, &shapes, 1, 8, 8, limit),
            [true, false, true, true]
        );
        assert_eq!(
            CudaSmallFactorCosts::ALL_PER_BLOCK.kernel_jobs(QR, &shapes, 1, 8, 8, limit),
            [false; 4]
        );
        assert!(CudaSmallFactorCosts::ALL_KERNEL
            .kernel_jobs(QR, &[], 1, 8, 8, limit)
            .is_empty());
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
        tau_direct_traffic_ns: 0.0,
        tau_direct_mac_ns: 1.0,
        tau_direct_strided_mac_ns: 1.0,
        tau_move_ns: 0.0,
        tau_row_ns: 0.0,
        block_ns: 0.0,
        stage_ns: 0.0,
    };
    /// A 10 ns vendor GEMM.
    const VENDOR_10: CudaGroupedGemmCosts =
        CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 10.0, 0.0, 0.0);

    fn alone(costs: &CudaRecoupleCosts, gemm: &CudaGroupedGemmCosts, block: [usize; 3]) -> bool {
        costs.buffered_blocks(gemm, &[block], &[], &[])[0]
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
    fn without_a_stage_term_each_block_decides_alone() {
        // What: with no stage term a stage's decision is every block's own,
        // whatever else the stage holds.
        let blocks = [[2, 2, 2], [2, 2, 3], [1, 1, 100], [3, 3, 1], [2, 2, 100]];
        let together = PRICED.buffered_blocks(&VENDOR_10, &blocks, &[], &[]);
        let apart: Vec<bool> = blocks
            .iter()
            .map(|&b| alone(&PRICED, &VENDOR_10, b))
            .collect();
        assert_eq!(together, apart);
        assert_eq!(together, [false, true, false, false, true]);
    }

    #[test]
    fn a_stage_term_is_paid_once_for_every_buffered_block() {
        // What: a fixed stage cost keeps one marginal block direct, but two
        // such blocks pay it once and win together.
        let free = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 0.0, 0.0, 0.0);
        let staged = CudaRecoupleCosts {
            stage_ns: 15.0,
            ..PRICED
        };
        // 12 ns direct each, free GEMMs, 15 ns once.
        assert_eq!(
            staged.buffered_blocks(&free, &[[2, 2, 3]], &[], &[]),
            [false]
        );
        assert_eq!(
            staged.buffered_blocks(&free, &[[2, 2, 3]; 2], &[], &[]),
            [true, true]
        );
    }

    #[test]
    fn a_forced_block_pays_the_stage_term_for_the_others() {
        // What: a block the kernel cannot recouple is buffered whatever its
        // price, so the stage term is paid already and a block whose saving
        // alone is below it joins the buffered route; without the forced
        // block it stays direct.
        let free = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 0.0, 0.0, 0.0);
        let staged = CudaRecoupleCosts {
            stage_ns: 25.0,
            ..PRICED
        };
        let blocks = [[2, 2, 3], [2, 2, 1], [1, 1, 50]];
        assert_eq!(
            staged.buffered_blocks(&free, &blocks, &[false; 3], &[]),
            [false; 3]
        );
        // The forced block is buffered, and the 12 ns and 4 ns blocks join
        // it on their own savings; a scaled copy beside a forced block stays
        // direct.
        assert_eq!(
            staged.buffered_blocks(&free, &blocks, &[false, false, true], &[]),
            [true, true, true]
        );
        assert_eq!(
            staged.buffered_blocks(&free, &[[2, 2, 3], [1, 1, 50]], &[true, false], &[]),
            [true, false]
        );
    }

    #[test]
    fn the_kernel_pays_its_traffic_and_a_buffered_block_its_rows() {
        // What: the direct price counts every source and destination
        // element (traffic) beside the multiply-adds, so a few-tree block of
        // many elements is dear in the kernel; a per-row buffered price
        // sends it back.
        let costs = CudaRecoupleCosts {
            tau_direct_traffic_ns: 1.0,
            tau_direct_mac_ns: 0.0,
            tau_direct_strided_mac_ns: 0.0,
            ..PRICED
        };
        let free = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 0.0, 0.0, 0.0);
        // 2 x 2 trees of 1e4 elements: 4e4 ns of traffic against a free GEMM.
        assert!(alone(&costs, &free, [2, 2, 10_000]));
        // At 5 ns per buffered row (5e4 ns) the kernel is cheaper again.
        let rows = CudaRecoupleCosts {
            tau_row_ns: 5.0,
            ..costs
        };
        assert!(!alone(&rows, &free, [2, 2, 10_000]));
    }

    #[test]
    fn a_strided_source_prices_the_kernel_at_the_strided_rate() {
        // What: the same block is cheaper in the kernel when its sources are
        // contiguous on the leading axis and cheaper buffered when they are
        // strided there.
        let costs = CudaRecoupleCosts {
            tau_direct_strided_mac_ns: 4.0,
            ..PRICED
        };
        let gemm = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 20.0, 0.0, 0.0);
        // 2 x 2 x 3: 12 ns contiguous, 48 ns strided, against a 20 ns GEMM.
        let blocks = [[2, 2, 3]];
        assert_eq!(costs.buffered_blocks(&gemm, &blocks, &[], &[true]), [false]);
        assert_eq!(costs.buffered_blocks(&gemm, &blocks, &[], &[false]), [true]);
    }

    #[test]
    fn a_launch_credit_never_prices_buffering_below_its_traffic() {
        // What: the per-block term credits the vendor launch, so it is
        // floored with it: under free vendor GEMMs (a test's route override)
        // a negative credit leaves the block's traffic, never a negative
        // price that buffers every small block.
        let costs = CudaRecoupleCosts {
            block_ns: -4_000.0,
            ..PRICED
        };
        let free = CudaGroupedGemmCosts::ALL_INDIVIDUAL;
        // 2 x 2 x 3: 12 ns in the kernel, 0 ns buffered: buffered.
        assert!(alone(&costs, &free, [2, 2, 3]));
        // With a 1 ns per-element move the block costs 18 ns buffered, more
        // than the 12 ns kernel, whatever the credit.
        let moved = CudaRecoupleCosts {
            tau_move_ns: 1.0,
            ..costs
        };
        assert!(!alone(&moved, &free, [2, 2, 3]));
        // A real 10 us launch keeps the credit: 10000 - 4000 = 6000 ns.
        let launch = CudaGroupedGemmCosts::new(f64::INFINITY, 0.0, 1, 10_000.0, 0.0, 0.0);
        assert!(!alone(&costs, &launch, [2, 2, 3]), "6000 ns > 12 ns");
    }

    #[test]
    fn small_trees_stay_direct_on_the_sm80_constants() {
        // What: the regime the in-kernel route exists for — up to 33 trees
        // per side of up to 32 elements each, the many-small SU(2) and SU(3)
        // blocks — is priced below one GEMM submission in every dtype, alone
        // and as a stage of many.
        for (costs, gemm) in CudaRecoupleCosts::SM80
            .iter()
            .zip(&CudaGroupedGemmCosts::SM80)
        {
            assert!(!costs
                .buffered_blocks(gemm, &[[33, 33, 32]; 64], &[], &[])
                .contains(&true));
        }
    }
}
