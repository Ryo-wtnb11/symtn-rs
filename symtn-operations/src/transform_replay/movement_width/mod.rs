//! One movement model, with engine-local measurements and structural summaries.

use super::*;
use crate::movement_counts::{job_range, planned_range, Counts, Job, Planned, Summary, CLASSES};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use symtn_dense::lanes;
use tenferro_cpu::threadteam::HostClass;

mod calibrate;
#[cfg(all(test, feature = "tenferro"))]
mod cost_decisions;
#[cfg(test)]
mod tests;

use calibrate::calibrate;
#[cfg(test)]
pub(super) use calibrate::install_test_constants;
#[cfg(any(test, feature = "testing"))]
pub use calibrate::settle_movement_calibration;

const ONLINE_WORKING_SETS: [usize; 3] = [64 << 10, 1 << 20, 4 << 20];
const BUFFER_ELEMENTS: usize = ONLINE_WORKING_SETS[2] / std::mem::size_of::<f64>();

#[derive(Clone, Copy, Debug, PartialEq)]
struct Curve<const N: usize> {
    points: [(usize, f64); N],
    online: Option<[(usize, f64); 3]>,
}

fn interpolate(points: &[(usize, f64)], at: f64) -> f64 {
    for pair in points.windows(2) {
        if at <= pair[1].0 as f64 {
            let t = ((at.max(pair[0].0 as f64) / pair[0].0 as f64).ln()
                / (pair[1].0 as f64 / pair[0].0 as f64).ln())
            .clamp(0.0, 1.0);
            return pair[0].1 + t * (pair[1].1 - pair[0].1);
        }
    }
    points[points.len() - 1].1
}

impl<const N: usize> Curve<N> {
    fn at(&self, bytes: f64) -> f64 {
        match self.online {
            Some(points) if bytes <= points[2].0 as f64 => interpolate(&points, bytes),
            Some(points) => {
                points[2].1 * interpolate(&self.points, bytes)
                    / interpolate(&self.points, points[2].0 as f64)
            }
            None => interpolate(&self.points, bytes),
        }
    }

    fn memory_knee(&self) -> f64 {
        let knots = || self.points.iter().chain(self.online.iter().flatten());
        let minimum = knots()
            .min_by(|a, b| self.at(a.0 as f64).total_cmp(&self.at(b.0 as f64)))
            .map_or(0, |point| point.0);
        let plateau = self.at(f64::INFINITY);
        knots()
            .filter(|&&(bytes, _)| bytes >= minimum && self.at(bytes as f64) >= plateau)
            .map(|point| point.0)
            .min()
            .map_or(f64::INFINITY, |bytes| bytes as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Row {
    a: f64,
    r: Curve<3>,
    e: Curve<12>,
}

// AMD EPYC 9V45, 2026-11-25, CI run 45550821471 (reused owned f64 replay).
// Rows come from that run's measured curves; its fit-acceptance flag was false.
// These fallback seeds do not establish validated phase predictions.
const CI_ROWS: [Row; 2] = [
    Row {
        a: 7.295822143356,
        r: Curve {
            online: None,
            points: [
                (65536, 1.960316249501),
                (4194304, 1.894785141212),
                (134217728, 0.8617609082357),
            ],
        },
        e: Curve {
            online: None,
            points: [
                (65536, 0.08914671031175),
                (131072, 0.08317755099417),
                (262144, 0.08159981907025),
                (524288, 0.06088424466089),
                (1048576, 0.1009711216944),
                (2097152, 0.1335119130773),
                (4194304, 0.1558782935818),
                (8388608, 0.1605964012099),
                (16777216, 0.2226114011787),
                (33554432, 0.3010221382176),
                (67108864, 0.4358547653704),
                (134217728, 0.3517858496209),
            ],
        },
    },
    Row {
        a: 7.295822143356,
        r: Curve {
            online: None,
            points: [
                (65536, 1.334474262286),
                (4194304, 1.230226508449),
                (134217728, 0.7420021698247),
            ],
        },
        e: Curve {
            online: None,
            points: [
                (65536, 0.2356881426186),
                (131072, 0.3327978436722),
                (262144, 0.2468692734975),
                (524288, 0.2339934921432),
                (1048576, 0.2468050807728),
                (2097152, 0.2466618085993),
                (4194304, 0.2645176847509),
                (8388608, 0.2622610504078),
                (16777216, 0.4279836838160),
                (33554432, 0.6088979324751),
                (67108864, 0.5667141949012),
                (134217728, 0.5945211305828),
            ],
        },
    },
];
const REFERENCES: [(HostClass, [Row; 2]); 1] = [(HostClass::X86_64Avx512, CI_ROWS)];

/// Structural table: unmeasured inactive rows use their same-stride real-map source.
pub(super) struct MovementConstants {
    generation: u64,
    rows: [Row; CLASSES],
    memory_knees: [f64; CLASSES],
    bandwidth: Vec<f64>,
    /// The working set the bandwidth ladder was measured at; infinite until then.
    bandwidth_bytes: f64,
    /// D_item(q) in ns at every candidate width q (NaN elsewhere): an empty
    /// tree split of q leaves over the whole token, the fork of the item
    /// phases (Singles, inactive fill, pack, scatter, member ranges).
    item_dispatch: Vec<f64>,
    /// D_plan(s) in ns at every leaf share s of a candidate split (NaN
    /// elsewhere): an empty flat section of s slots, the fork a planned role
    /// runs inside a leaf (Strided's `for_ranges`).
    plan_dispatch: Vec<f64>,
    /// Whether every row was measured; when not, every modeled phase runs
    /// serially.
    calibrated: bool,
    reserved_entries: usize,
    /// Calibrations this entry has run, at most [`CALIBRATION_ATTEMPTS`].
    attempts: usize,
}

pub(super) type Constants = MovementConstants;

impl MovementConstants {
    fn reference(host: HostClass) -> Self {
        let rows = REFERENCES
            .iter()
            .find(|(class, _)| *class == host)
            .map_or(CI_ROWS, |(_, rows)| *rows);
        Self {
            generation: next_generation(),
            rows: [rows[0], rows[1], rows[0], rows[1]],
            memory_knees: core::array::from_fn(|c| rows[c % 2].e.memory_knee()),
            bandwidth: Vec::new(),
            bandwidth_bytes: f64::INFINITY,
            item_dispatch: Vec::new(),
            plan_dispatch: Vec::new(),
            calibrated: false,
            reserved_entries: 0,
            attempts: 0,
        }
    }

    fn row(&self, class: usize) -> Row {
        // There is one measured class per inner stride, so it is also the
        // slowest available entry for every unmeasured class of that stride.
        self.rows[class]
    }

    fn retained_bytes(&self) -> usize {
        // The slot already charges its inline value, including the rows.
        (self.bandwidth.capacity().max(self.reserved_entries)
            + self.item_dispatch.capacity().max(self.reserved_entries)
            + self.plan_dispatch.capacity().max(self.reserved_entries))
            * std::mem::size_of::<f64>()
    }

    /// D_item(q); a width outside the measured set is never chosen.
    fn item_cost(&self, q: usize) -> f64 {
        measured(&self.item_dispatch, q)
    }

    /// D_plan(s); a share outside the measured set gets no fan-out credit.
    fn plan_cost(&self, s: usize) -> f64 {
        measured(&self.plan_dispatch, s)
    }
}

fn measured(row: &[f64], width: usize) -> f64 {
    row.get(width)
        .copied()
        .filter(|value| value.is_finite())
        .unwrap_or(f64::INFINITY)
}

// Entry creation and measurement both advance the revision, including after eviction.
fn next_generation() -> u64 {
    static GENERATION: AtomicU64 = AtomicU64::new(1);
    GENERATION.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DecisionKey {
    pub budget: usize,
    pub carries_team: bool,
    pub generation: u64,
    pub strategy: tenferro_cpu::CpuBatchStrategy,
    pub bytes: usize,
    pub reads_destination: bool,
    pub replays_plans: bool,
    pub destination_len: usize,
    pub destination_capacity: usize,
    pub members: usize,
}

/// At most sixteen structures, most recently used first; dead identities are
/// reused before live entries. Each replacement keeps its vector capacities.
#[derive(Clone, Debug, Default)]
pub(super) struct WidthMemo {
    entries: Vec<WidthDecision>,
}

const MAX_DECISIONS: usize = 16;

#[derive(Clone, Debug, Default)]
pub(super) struct WidthDecision {
    key: Option<DecisionKey>,
    identity: Weak<()>,
    dispatch: Vec<Duration>,
    pub widths: Vec<usize>,
    pub chunks: Vec<chunk::ChunkMovement>,
    /// Whether the decision [`fails_closed`]: then every modeled phase's
    /// movement runs on one slot.
    pub serial: bool,
    /// Whether a leaf gate of the call can widen a planned role
    /// ([`GateKeys::widens`](crate::kernel_adapter::sealed::GateKeys::widens)):
    /// a phase at width one still forks when it can.
    pub widens: bool,
    /// Whether a token's pricing built the decision.
    minted: bool,
}

impl WidthDecision {
    /// Whether the direct region forks: a Singles or inactive split, or a
    /// planned role its gate may widen. The chunk width (`widths[0]`) bounds
    /// plan-group chunks and forks nothing itself.
    pub fn direct_forks(&self) -> bool {
        !self.serial && (self.widths[1] > 1 || self.widths[2] > 1 || self.widens)
    }
}

impl WidthMemo {
    pub fn current(&self) -> &WidthDecision {
        &self.entries[0]
    }

    pub fn current_mut(&mut self) -> &mut WidthDecision {
        &mut self.entries[0]
    }

    /// Makes `identity`'s decision for `key` and `dispatch` current,
    /// building it when it is not; `minted` when a token prices it.
    ///
    /// An engine view (`!minted`) also takes the token-built decision of
    /// the same key under another dispatch row as current.
    ///
    /// Why: a pool with a multi-node term prices its team's tokens above
    /// the engine's construction-time row, so the view and the token would
    /// otherwise rebuild the structure in turn on every call. The token's
    /// row is the one its leaves price with, so its decision is the
    /// authority: when it forks, the forking body's token hits it, and when
    /// it does not, the view runs it without a token.
    pub fn update(
        &mut self,
        key: DecisionKey,
        identity: Weak<()>,
        dispatch: impl Iterator<Item = Duration> + Clone,
        minted: bool,
        build: impl FnOnce(
            &mut Vec<usize>,
            &mut Vec<chunk::ChunkMovement>,
        ) -> Result<(), OperationError>,
    ) -> Result<(), OperationError> {
        let index = if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.identity.ptr_eq(&identity))
        {
            index
        } else if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.identity.strong_count() == 0)
        {
            index
        } else if self.entries.len() < MAX_DECISIONS {
            if self.entries.is_empty() {
                self.entries.reserve_exact(MAX_DECISIONS);
            }
            self.entries.push(WidthDecision::default());
            self.entries.len() - 1
        } else {
            self.entries.len() - 1
        };
        self.entries[..=index].rotate_right(1);
        let entry = self.current_mut();
        if entry.key == Some(key)
            && entry.identity.ptr_eq(&identity)
            && ((entry.minted && !minted) || entry.dispatch.iter().copied().eq(dispatch.clone()))
        {
            return Ok(());
        }
        entry.key = None;
        entry.widths.clear();
        #[cfg(any(test, feature = "testing"))]
        crate::probe::add(crate::probe::Event::MovementDecisionBuild, 1);
        build(&mut entry.widths, &mut entry.chunks)?;
        entry.dispatch.clear();
        entry.dispatch.extend(dispatch);
        entry.identity = identity;
        entry.key = Some(key);
        entry.minted = minted;
        Ok(())
    }

    pub fn finish_destination(&mut self, len: usize, capacity: usize) {
        if let Some(key) = self.current_mut().key.as_mut() {
            key.destination_len = len;
            key.destination_capacity = capacity;
        }
    }

    pub fn retained_bytes(&self) -> usize {
        self.entries.capacity() * core::mem::size_of::<WidthDecision>()
            + self
                .entries
                .iter()
                .map(|entry| {
                    // A dead Weak can be the last owner of its marker's Arc control block.
                    2 * core::mem::size_of::<usize>()
                        + entry.widths.capacity() * core::mem::size_of::<usize>()
                        + entry.dispatch.capacity() * core::mem::size_of::<Duration>()
                        + entry.chunks.capacity() * core::mem::size_of::<chunk::ChunkMovement>()
                        + entry
                            .chunks
                            .iter()
                            .map(chunk::ChunkMovement::retained_bytes)
                            .sum::<usize>()
                })
                .sum::<usize>()
    }
}

/// What a width decision reads from its execution context: a minted
/// token's budget, team authority, policy and dispatch row, or, before any
/// token exists, the same values from the engine.
///
/// Why both describe one decision: a team engine mints tokens of its whole
/// team (`budget = num_threads`, team authority) under its own batch policy,
/// priced by the row `CpuEngine::dispatch_costs` copies, so the engine's
/// [`DecisionKey`] and dispatch key equal its token's and the two share one
/// retained decision. Two cases price the token higher: a pool with a
/// multi-node term (see [`WidthMemo::update`]), and a pool calibrated
/// through a token after the engine was built, whose row may also be lower.
/// Width never changes values, so a view that misses a fork the token would
/// take loses parallelism only.
#[derive(Clone, Copy)]
pub(super) struct Pricing<'a> {
    budget: usize,
    carries_team: bool,
    strategy: tenferro_cpu::CpuBatchStrategy,
    row: CostRow<'a>,
}

// Why the engine's row inline: a pricing lives on the stack for one call,
// and boxing it would allocate on every call.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
enum CostRow<'a> {
    Token(&'a lanes::Exec<'a>),
    Engine(tenferro_cpu::threadteam::DispatchCosts),
}

impl<'a> Pricing<'a> {
    /// A minted token's pricing.
    pub fn token(exec: &'a lanes::Exec<'a>) -> Self {
        Self {
            budget: exec.budget(),
            carries_team: exec.token_ref().carries_team(),
            strategy: exec.batch_policy().strategy,
            row: CostRow::Token(exec),
        }
    }

    /// The pricing a token of `cpu`'s team would have.
    fn engine(cpu: &tenferro_cpu::CpuEngine) -> Pricing<'static> {
        Pricing {
            budget: cpu.num_threads(),
            carries_team: cpu.has_team(),
            strategy: cpu.batch_policy().strategy,
            row: CostRow::Engine(*cpu.dispatch_costs()),
        }
    }

    pub fn is_token(&self) -> bool {
        matches!(self.row, CostRow::Token(_))
    }

    fn dispatch_cost(&self, width: NonZeroUsize) -> Duration {
        match self.row {
            CostRow::Token(exec) => exec.token_ref().dispatch_cost(width),
            CostRow::Engine(costs) => {
                costs.cost(tenferro_cpu::threadteam::DispatchKind::Team, width)
            }
        }
    }

    /// A forced policy's width; an engine view only exists under `Auto`.
    pub fn forced_width(&self, jobs: usize) -> Option<usize> {
        match self.row {
            CostRow::Token(exec) => lanes::forced_width(exec, jobs),
            CostRow::Engine(_) => None,
        }
    }

    /// The call's gate keys for planned roles of at most `bound` elements.
    pub fn prepare_keys(&self, keys: &mut crate::kernel_adapter::sealed::GateKeys, bound: usize) {
        keys.prepare(
            self.budget,
            self.carries_team,
            |width| self.dispatch_cost(width),
            bound,
        );
    }

    /// Whether a gate of these keys can widen a planned role. A token
    /// without team authority prepares no keys, so it is assumed to.
    pub fn widens(
        &self,
        keys: &crate::kernel_adapter::sealed::GateKeys,
        replays_plans: bool,
        bound: usize,
    ) -> bool {
        let widens =
            replays_plans && bound > 0 && self.budget > 1 && (!self.carries_team || keys.widens());
        #[cfg(test)]
        crate::probe::decision(|| {
            format!(
                "pricing_widens budget={} team={} replays_plans={replays_plans} bound={bound} \
                 widens={widens}",
                self.budget, self.carries_team
            )
        });
        widens
    }
}

pub(super) fn decision_key<D>(
    pricing: &Pricing<'_>,
    constants: Option<&Constants>,
    reads_destination: bool,
    replays_plans: bool,
    destination_len: usize,
    destination_capacity: usize,
    members: usize,
) -> DecisionKey {
    DecisionKey {
        budget: pricing.budget,
        carries_team: pricing.carries_team,
        generation: constants.map_or(0, |constants| constants.generation),
        strategy: pricing.strategy,
        bytes: core::mem::size_of::<D>(),
        reads_destination,
        replays_plans,
        destination_len,
        destination_capacity,
        members,
    }
}

pub(super) fn dispatch_key<'a>(
    pricing: &'a Pricing<'_>,
) -> impl Iterator<Item = Duration> + Clone + 'a {
    let budget = if pricing.strategy == tenferro_cpu::CpuBatchStrategy::Auto {
        pricing.budget
    } else {
        1
    };
    (2..=budget).map(|q| pricing.dispatch_cost(NonZeroUsize::new(q).unwrap()))
}

/// Calibrations one retained entry runs before it stays uncalibrated.
///
/// Why retry: a calibration fails on one unusable point, and on a host with
/// noisy timing (preemption, a parked worker's wake-up quantum) that is a
/// property of the moment, not of the host, so a later region measures
/// again. Why bounded: each attempt costs one calibration inside a user
/// operation, so after this many failures the entry keeps every modeled
/// phase serial until it is evicted or trimmed, or the engine is dropped.
const CALIBRATION_ATTEMPTS: usize = 3;

/// A movement region before its token: `op` decides from [`Entry::view`]
/// whether it forks, then runs through [`Entry::enter`], which mints the
/// engine's token only for a region that forks or must calibrate.
///
/// The retained value itself records its attempts, failed ones included (see
/// [`CALIBRATION_ATTEMPTS`]).
pub(super) fn region<R>(
    engine: &mut dyn Engine,
    op: impl FnOnce(Entry<'_>) -> Result<R, OperationError>,
) -> Result<R, OperationError> {
    region_with(engine, calibrate, op)
}

fn region_with<R>(
    engine: &mut dyn Engine,
    mut measure: impl FnMut(&mut lanes::Exec<'_>, &mut Constants) -> bool,
    op: impl FnOnce(Entry<'_>) -> Result<R, OperationError>,
) -> Result<R, OperationError> {
    let modeled = tenferro_cpu::with_cpu_engine(engine, |cpu| {
        (!cpu.is_broken()
            && cpu.num_threads() > 1
            && cpu.batch_policy().strategy == tenferro_cpu::CpuBatchStrategy::Auto)
            .then(|| {
                (
                    cpu.num_threads(),
                    cpu.has_team().then(|| Pricing::engine(cpu)),
                )
            })
    })
    .flatten();
    let Some((budget, view)) = modeled else {
        return op(Entry {
            engine,
            model: None,
        });
    };
    let mut retained = symtn_dense::engine_slot::checkout::<Constants>(engine);
    if retained.is_none() {
        let mut candidate = Constants::reference(HostClass::detect());
        candidate.reserved_entries = budget + 1;
        symtn_dense::engine_slot::checkin(engine, candidate, Constants::retained_bytes);
        retained = symtn_dense::engine_slot::checkout::<Constants>(engine);
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let pending = retained.as_ref().is_none_or(|constants| {
            !constants.calibrated && constants.attempts < CALIBRATION_ATTEMPTS
        });
        op(Entry {
            engine: &mut *engine,
            model: Some(Model {
                view,
                constants: retained.as_mut(),
                pending,
                measure: &mut measure,
            }),
        })
    }));
    if let Some(constants) = retained {
        symtn_dense::engine_slot::checkin(engine, constants, Constants::retained_bytes);
    }
    match result {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// A movement region's engine before any token: see [`region`].
pub(super) struct Entry<'a> {
    engine: &'a mut dyn Engine,
    /// `None` for a region the model does not price: a one-worker, broken
    /// or forced-policy engine, or not a CPU engine.
    model: Option<Model<'a>>,
}

struct Model<'a> {
    /// The engine's pricing; `None` without a team.
    view: Option<Pricing<'static>>,
    constants: Option<&'a mut Constants>,
    /// Whether the constants are absent or still calibrate: only a token
    /// measures them.
    pending: bool,
    measure: &'a mut dyn FnMut(&mut lanes::Exec<'_>, &mut Constants) -> bool,
}

impl Entry<'_> {
    /// The engine's pricing and settled constants, or `None` when only a
    /// token can decide.
    pub fn view(&self) -> Option<(Pricing<'static>, Option<&Constants>)> {
        let model = self.model.as_ref().filter(|model| !model.pending)?;
        Some((model.view?, model.constants.as_deref()))
    }

    /// Runs `body` on the engine's token, calibrating a pending entry
    /// first. A region whose [`view`](Self::view) decided not to `fork`
    /// runs instead on the guarded entry's serial context, which reserves
    /// no worker: its panic still breaks the engine, and the engine still
    /// bounds its retained scratch.
    pub fn enter<R>(
        self,
        fork: bool,
        body: impl FnOnce(lanes::Exec<'_>, Option<&Constants>) -> Result<R, OperationError>,
    ) -> Result<R, OperationError> {
        let site = crate::host_pool::HostPoolSite::Replay;
        let Some(model) = self.model else {
            return crate::host_pool::lane_region(self.engine, site, |exec| body(exec, None))?;
        };
        let Model {
            view,
            mut constants,
            pending,
            measure,
        } = model;
        if !pending && view.is_some() && !fork {
            return crate::host_pool::serial_lane_region(self.engine, |exec| {
                body(exec, constants.as_deref())
            })?;
        }
        crate::host_pool::lane_region(self.engine, site, |mut exec| {
            if let Some(constants) = constants.as_deref_mut().filter(|_| pending) {
                constants.attempts += 1;
                constants.bandwidth = vec![f64::INFINITY; constants.reserved_entries];
                constants.item_dispatch = vec![f64::NAN; constants.reserved_entries];
                constants.plan_dispatch = vec![f64::NAN; constants.reserved_entries];
                constants.calibrated = measure(&mut exec, constants);
                constants.memory_knees =
                    core::array::from_fn(|c| constants.rows[c].e.memory_knee());
                validate_bandwidth(
                    &mut constants.bandwidth,
                    (2 * std::mem::size_of::<f64>()) as f64 / constants.rows[0].e.at(f64::INFINITY),
                );
                interpolate_bandwidth(&mut constants.bandwidth);
                constants.generation = next_generation();
            }
            body(exec, constants.as_deref())
        })?
    }
}

/// The candidate widths below the budget; the budget itself is the last.
const CANDIDATES: [usize; 12] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];

/// One candidate ladder and one expression, including inline execution.
fn choose(
    p: usize,
    jobs: usize,
    traffic: f64,
    phase: impl Fn(usize) -> f64,
    dispatch: impl Fn(usize) -> f64,
    bandwidth: impl Fn(usize) -> f64,
) -> usize {
    if p.min(jobs) <= 1 {
        return 1;
    }
    let mut best = 1;
    let mut time = f64::INFINITY;
    let roof = traffic / bandwidth(p);
    for q in CANDIDATES
        .into_iter()
        .chain((!CANDIDATES.contains(&p)).then_some(p))
    {
        if q > p.min(jobs) {
            continue;
        }
        let candidate = if q > 1 { dispatch(q) } else { 0.0 } + phase(q).max(roof);
        if candidate < time {
            best = q;
            time = candidate;
        }
    }
    best
}

pub(super) type Costs = [(f64, f64, f64); CLASSES];

pub(super) fn components(counts: &[Counts; CLASSES], costs: &Costs) -> (f64, f64) {
    counts
        .iter()
        .zip(costs)
        .fold((0.0, 0.0), |(setup, work), (count, &(a, r, e))| {
            (
                setup + a * count.items as f64,
                work + r * count.runs as f64 + e * count.elements as f64,
            )
        })
}

pub(super) struct Prices<'a> {
    bytes: f64,
    /// D_plan: the fork of one planned role's fan-out on a leaf's slots.
    dispatch: &'a dyn Fn(usize) -> f64,
    bandwidth: &'a dyn Fn(usize) -> f64,
    admits: &'a dyn Fn(usize, usize) -> bool,
}

impl Prices<'_> {
    /// A leaf of `slots` slots running `job`, whose planned roles have the
    /// extremes `roles`. The gate's admission is monotone in a role's
    /// elements, so the leaf runs every planned role with inner fan-out when
    /// it admits the smallest; otherwise, when it admits the largest, that
    /// role is credited alone, and the admitted roles between the two are
    /// priced serially (an upper bound).
    fn leaf(&self, job: Job, roles: Planned, costs: &Costs, slots: usize) -> f64 {
        let (setup, work) = components(&job.counts, costs);
        let total = setup + work;
        if slots == 1 || roles.min == usize::MAX {
            return total;
        }
        let admitted = if (self.admits)(slots, roles.min) {
            job.planned
        } else if (self.admits)(slots, roles.largest.1.elements) {
            let (class, point) = roles.largest;
            let mut largest = [Counts::default(); CLASSES];
            largest[class] = Counts {
                items: 1,
                runs: u64::try_from(point.runs).unwrap_or(u64::MAX),
                elements: u64::try_from(point.elements).unwrap_or(u64::MAX),
            };
            largest
        } else {
            return total;
        };
        let (setup, work) = components(&admitted, costs);
        let planned = setup + work;
        let (count, traffic) = admitted.iter().zip([2, 2, 1, 1]).fold(
            (0.0, 0.0),
            |(count, traffic), (item, reads)| {
                (
                    count + item.items as f64,
                    traffic + item.elements as f64 * reads as f64 * self.bytes,
                )
            },
        );
        total - planned
            + planned.min(
                count * (self.dispatch)(slots)
                    + (planned / slots as f64).max(traffic / (self.bandwidth)(slots)),
            )
    }
}

/// The slowest leaf of `lanes::Split` over jobs `first..first + jobs` of
/// `prefix` on `q` threads and `slots` slots: the runner's own
/// [`lanes::split_leaves`] over the jobs' elements, with the pack fill its
/// left-to-right cuts give each leaf (the remainder's floor share over the
/// leaves left, the rest to the last).
fn leaf_max(
    prefix: &[Job],
    first: usize,
    jobs: usize,
    slots: usize,
    q: usize,
    fill: usize,
    leaf: &impl Fn(core::ops::Range<usize>, usize, usize) -> f64,
) -> f64 {
    let weight = |end| crate::movement_counts::prefix_elements(prefix, first, end);
    let mut rest = (fill, q.min(jobs).max(1));
    let mut max = f64::NEG_INFINITY;
    lanes::split_leaves(jobs, q, slots, &weight, &mut |range, share| {
        let fill = rest.0 / rest.1.max(1);
        rest = (rest.0 - fill, rest.1.saturating_sub(1));
        max = max.max(leaf(first + range.start..first + range.end, share, fill));
    });
    max
}

pub(super) fn fixed<'a>(
    phase: &'a Summary,
    costs: &Costs,
) -> impl Fn(usize, usize, &Prices<'_>) -> f64 + 'a {
    prefix_phase(
        &phase.prefix,
        0,
        phase.prefix.len(),
        &phase.planned_jobs,
        costs,
        None,
    )
}

/// `planned` is the [`planned_tree`](crate::movement_counts::planned_tree) over
/// `prefix`'s jobs, or empty for a phase that plans no role.
pub(super) fn prefix_phase<'a>(
    prefix: &'a [Job],
    first: usize,
    jobs: usize,
    planned: &'a [Planned],
    costs: &Costs,
    fill: Option<usize>,
) -> impl Fn(usize, usize, &Prices<'_>) -> f64 + 'a {
    let costs = *costs;
    move |q, p, prices| {
        leaf_max(
            prefix,
            first,
            jobs,
            p,
            q,
            fill.unwrap_or(0),
            &|range, slots, fill_elements| {
                let roles = planned_range(prefix, planned, range.clone());
                let movement = prices.leaf(job_range(prefix, range), roles, &costs, slots);
                let (a, r, e) = costs[2];
                movement
                    + fill.map_or(0.0, |_| {
                        a + if fill_elements == 0 {
                            0.0
                        } else {
                            r + e * fill_elements as f64
                        }
                    })
            },
        )
    }
}

/// Member ranges fuse each role into one serial walk; no retained plan executes.
pub(super) fn member_phase(
    phase: &Summary,
    costs: &Costs,
    members: usize,
) -> impl Fn(usize, usize, &Prices<'_>) -> f64 {
    let (setup, work) = components(&phase.counts, costs);
    move |q, _, _| setup + members.div_ceil(q) as f64 * work
}

/// Whether the model is unavailable to an `Auto` region of more than one
/// slot (no calibrated constants). Such a region fails closed: every modeled
/// phase takes width one, and its movement runs on one slot, so
/// no planned role fans out inside it either. Forced policies keep their
/// widths and whole tokens.
pub(super) fn fails_closed(pricing: &Pricing<'_>, constants: Option<&Constants>) -> bool {
    pricing.strategy == tenferro_cpu::CpuBatchStrategy::Auto
        && pricing.budget > 1
        && !constants.is_some_and(|constants| constants.calibrated)
}

/// Each phase supplies its actual critical path; class remains table data.
/// A split's fork is priced by D_item and a leaf's planned-role fan-out by
/// D_plan. Without calibrated constants every modeled phase runs serially.
#[allow(clippy::too_many_arguments)]
pub(super) fn decide<D: DenseRecouplingScalar, F: Fn(usize, usize, &Prices<'_>) -> f64>(
    pricing: &Pricing<'_>,
    constants: Option<&Constants>,
    jobs: usize,
    working_set: u128,
    traffic: u128,
    elements: impl FnOnce() -> [f64; CLASSES],
    admits: impl Fn(usize, usize) -> bool,
    prepare: impl Fn(&Costs) -> F,
) -> usize {
    let budget = pricing.budget;
    if budget.min(jobs) <= 1 {
        return 1;
    }
    if let Some(width) = pricing.forced_width(jobs) {
        return width;
    }
    let Some(constants) = constants.filter(|_| !fails_closed(pricing, constants)) else {
        return 1;
    };
    width_with(
        budget,
        constants,
        std::mem::size_of::<D>(),
        jobs,
        working_set,
        traffic,
        elements,
        admits,
        prepare,
        |q| constants.item_cost(q),
        |s| constants.plan_cost(s),
    )
}

#[cfg(not(test))]
pub(super) use decide as width;

/// [`decide`], its decision logged (`probe::decisions`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn width<D: DenseRecouplingScalar, F: Fn(usize, usize, &Prices<'_>) -> f64>(
    pricing: &Pricing<'_>,
    constants: Option<&Constants>,
    jobs: usize,
    working_set: u128,
    traffic: u128,
    elements: impl FnOnce() -> [f64; CLASSES],
    admits: impl Fn(usize, usize) -> bool,
    prepare: impl Fn(&Costs) -> F,
) -> usize {
    let width = decide::<D, F>(
        pricing,
        constants,
        jobs,
        working_set,
        traffic,
        elements,
        admits,
        prepare,
    );
    crate::probe::decision(|| {
        format!(
            "movement budget={} team={} strategy={:?} bytes={} calibrated={:?} jobs={jobs} \
             working_set={working_set} traffic={traffic} width={width}",
            pricing.budget,
            pricing.carries_team,
            pricing.strategy,
            std::mem::size_of::<D>(),
            constants.map(|constants| constants.calibrated),
        )
    });
    width
}

#[allow(clippy::too_many_arguments)]
fn width_with<F: Fn(usize, usize, &Prices<'_>) -> f64>(
    budget: usize,
    constants: &Constants,
    bytes: usize,
    jobs: usize,
    working_set: u128,
    traffic: u128,
    elements: impl FnOnce() -> [f64; CLASSES],
    admits: impl Fn(usize, usize) -> bool,
    prepare: impl Fn(&Costs) -> F,
    dispatch: impl Fn(usize) -> f64,
    plan_dispatch: impl Fn(usize) -> f64,
) -> usize {
    if budget.min(jobs) <= 1 {
        return 1;
    }
    let bytes = bytes as f64;
    let working_set = working_set as f64 * bytes;
    let costs = core::array::from_fn(|c| {
        let row = constants.row(c);
        (row.a, row.r.at(working_set), row.e.at(working_set))
    });
    let traffic = traffic as f64 * bytes;
    let phase = prepare(&costs);
    let bandwidth = phase_bandwidth(working_set, traffic, elements(), constants);
    let prices = Prices {
        bytes,
        dispatch: &plan_dispatch,
        bandwidth: &bandwidth,
        admits: &admits,
    };
    choose(
        budget,
        jobs,
        traffic,
        |q| phase(q, budget, &prices),
        &dispatch,
        &bandwidth,
    )
}

fn phase_bandwidth<'a>(
    working_set: f64,
    traffic: f64,
    elements: [f64; CLASSES],
    constants: &'a Constants,
) -> impl Fn(usize) -> f64 + 'a {
    let rows = &constants.rows;
    let measured = &constants.bandwidth;
    let element_time = |bytes| {
        elements
            .iter()
            .zip(rows)
            .map(|(n, row)| n * row.e.at(bytes))
            .sum::<f64>()
    };
    let rate = |time: f64| {
        if time > 0.0 {
            traffic / time
        } else {
            f64::INFINITY
        }
    };
    let single = rate(element_time(working_set));
    let memory = rate(element_time(f64::INFINITY));
    // A mixed phase uses the memory roof only after every active curve reaches its plateau.
    let knee = elements
        .iter()
        .zip(constants.memory_knees)
        .filter(|(n, _)| **n > 0.0)
        .map(|(_, knee)| knee)
        .fold(0.0, f64::max);
    let first = measured
        .iter()
        .copied()
        .find(|value| value.is_finite() && *value >= memory.max(single))
        .unwrap_or(f64::INFINITY);
    // A cap measured at a working set bounds the bandwidth of every larger one.
    let knee = knee.min(constants.bandwidth_bytes);
    move |q| {
        let saturated = if working_set >= knee {
            measured.get(q).copied().unwrap_or(f64::INFINITY).max(first)
        } else {
            f64::INFINITY
        };
        (q as f64 * single).min(saturated)
    }
}

/// A slower-than-serial or descending sample is not a saturated bandwidth estimate.
fn validate_bandwidth(values: &mut [f64], minimum: f64) {
    let mut previous = minimum;
    for value in values {
        if value.is_finite() && *value > 0.0 && *value >= previous {
            previous = *value;
        } else {
            *value = f64::INFINITY;
        }
    }
}

/// Fill missing widths between accepted q knots, flat outside them.
fn interpolate_bandwidth(values: &mut [f64]) {
    let Some(mut left) = values.iter().position(|x| x.is_finite() && *x > 0.0) else {
        return;
    };
    let first = values[left];
    values[..left].fill(first);
    for right in left + 1..values.len() {
        if !values[right].is_finite() || values[right] <= 0.0 {
            continue;
        }
        for q in left + 1..right {
            let t = (q - left) as f64 / (right - left) as f64;
            values[q] = values[left] + t * (values[right] - values[left]);
        }
        left = right;
    }
    let last = values[left];
    values[left + 1..].fill(last);
}
