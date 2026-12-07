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
/// block kernel's provider, the gauge sweep's width rule); the decision that
/// reads it (the lane placement's search, the sweep's split) stays with its
/// caller. Implementations are small views built per query, dispatched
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
