//! One movement model, with engine-local measurements and structural summaries.

use super::*;
use crate::movement::{job_range, planned_range, Counts, Job, Planned, Summary, CLASSES};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use symtn_dense::lanes;
use tenferro_cpu::threadteam::HostClass;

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
        replays_plans && bound > 0 && self.budget > 1 && (!self.carries_team || keys.widens())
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
    let weight = |end| crate::movement::prefix_elements(prefix, first, end);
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

/// `planned` is the [`planned_tree`](crate::movement::planned_tree) over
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

struct Fixture {
    transform: TreeTransformStructure<f64>,
    source_len: usize,
    destination_len: usize,
}

impl Fixture {
    fn new(elements: usize, runs: usize, inner: usize) -> Result<Self, OperationError> {
        use symtn_core::BlockSpec;
        let shape = vec![elements / runs, runs];
        let step = inner + 1;
        let dst = BlockStructure::from_blocks_with_rank(
            2,
            vec![BlockSpec::new(
                shape.clone(),
                vec![1, shape[0] + usize::from(runs > 1)],
                0,
            )?],
        )?;
        let src = BlockStructure::from_blocks_with_rank(
            2,
            vec![BlockSpec::new(
                shape.clone(),
                vec![step, step * shape[0] + usize::from(runs > 1)],
                0,
            )?],
        )?;
        let transform = TreeTransformStructure::compile_structures(
            &dst,
            &src,
            &[crate::TreeTransformBlockSpec::single(0, 0, -0.75)],
        )?;
        Ok(Self {
            transform,
            source_len: src.required_len()?,
            destination_len: dst.required_len()?,
        })
    }

    fn run(
        &self,
        exec: lanes::Exec<'_>,
        source: &[f64],
        destination: &mut [MaybeUninit<f64>],
    ) -> Result<(), OperationError> {
        let destination = destination
            .get_mut(..self.destination_len)
            .ok_or(OperationError::ElementCountOverflow)?;
        let source = source
            .get(..self.source_len)
            .ok_or(OperationError::ElementCountOverflow)?;
        let task = self.transform.task_view()?;
        let writer = OwnedWriter {
            task: ReplayParts::new(task),
            alpha: 1.0,
        };
        inline_direct(
            exec.into_token(),
            self.transform.parallel_schedule(),
            true,
            InlineSingles::Schedule,
            destination,
            source,
            &writer,
            &mut (),
            &mut Vec::new(),
            &mut [0; 2],
            &mut LeafGate::new(task.layouts().max_planned_elements()),
        )
    }
}

fn sample(
    exec: &mut lanes::Exec<'_>,
    elements: usize,
    runs: usize,
    inner: usize,
    source: &[f64],
    destination: &mut [MaybeUninit<f64>],
) -> Option<f64> {
    let fixture = Fixture::new(elements, runs, inner).ok()?;
    let repetitions = if elements <= 16 {
        64
    } else if elements <= 4096 {
        4
    } else {
        1
    };
    let mut samples = [0.0; 3];
    for time in &mut samples {
        let start = Instant::now();
        for _ in 0..repetitions {
            fixture
                .run(
                    exec.reborrow().limit(NonZeroUsize::MIN),
                    source,
                    destination,
                )
                .ok()?;
            std::hint::black_box(&*destination);
        }
        *time = start.elapsed().as_secs_f64() * 1e9 / repetitions as f64;
    }
    samples.sort_by(f64::total_cmp);
    Some(samples[1])
}

fn measure_row(
    exec: &mut lanes::Exec<'_>,
    inner: usize,
    source: &[f64],
    destination: &mut [MaybeUninit<f64>],
) -> Option<Row> {
    let mut measure = |elements, runs| sample(exec, elements, runs, inner, source, destination);
    let empty = measure(0, 1)?;
    let low = measure(2, 1)?;
    let high = measure(16, 1)?;
    let mut one = [0.0; 3];
    let mut slope = [0.0; 3];
    let working_sets = [ONLINE_WORKING_SETS, [1024, 8192, 65536]][inner];
    for (i, w) in working_sets.into_iter().enumerate() {
        let n = w / (2 * std::mem::size_of::<f64>());
        one[i] = measure(n, 1)?;
        let many_runs = (n / 2).min(128);
        let many = measure(n, many_runs)?;
        slope[i] = (many - one[i]) / (many_runs - 1) as f64;
    }
    fit_row(inner, empty, low, high, one, slope)
}

/// The row of one class from its samples: `empty`, `low` and `high` are
/// one-run walks of 0, 2 and 16 elements, `one[i]` a one-run walk of the
/// class's `i`-th working set and `slope[i]` its measured time per extra run.
///
/// The physical row has `a >= 0`, `r >= 0` and `e > 0`. A negative setup or
/// per-run term means that term is below the measurement's resolution (a
/// contiguous run costs no measurable time per run), not that the host
/// differs from the samples: it is fixed at zero, and each one-run total is
/// kept and attributed to the remaining terms, which is the least-squares
/// fit of those terms on the same samples. Only a row that is still
/// non-physical (`e <= 0`) or whose samples are not finite is rejected, and
/// the calibration then fails closed.
fn fit_row(
    inner: usize,
    empty: f64,
    low: f64,
    high: f64,
    one: [f64; 3],
    slope: [f64; 3],
) -> Option<Row> {
    let working_sets = [ONLINE_WORKING_SETS, [1024, 8192, 65536]][inner];
    let finite = |value: f64| value.is_finite().then_some(value);
    let run: [(usize, f64); 3] = core::array::from_fn(|i| {
        (
            working_sets[i],
            finite(slope[i]).map_or(f64::NAN, |r| r.max(0.0)),
        )
    });
    let a = finite(low - empty - (high - low) * (2.0 / 14.0) - run[0].1)?.max(0.0);
    let element: [(usize, f64); 3] = core::array::from_fn(|i| {
        let w = working_sets[i];
        (w, (one[i] - empty - a - run[i].1) / (w / 16) as f64)
    });
    if !run.iter().all(|p| p.1.is_finite()) || !element.iter().all(|p| p.1.is_finite() && p.1 > 0.0)
    {
        return None;
    }
    Some(Row {
        a,
        r: Curve {
            points: CI_ROWS[inner].r.points,
            online: Some(run),
        },
        e: Curve {
            points: CI_ROWS[inner].e.points,
            online: Some(element),
        },
    })
}

/// The widths whose D_item is measured: the chooser's candidates below the
/// budget, then the budget.
fn dispatch_ladder(budget: usize) -> impl Iterator<Item = usize> {
    CANDIDATES
        .into_iter()
        .filter(move |&q| (2..budget).contains(&q))
        .chain([budget])
}

/// The widths whose B(q) is measured: the powers of two of
/// [`dispatch_ladder`], then the budget, so each point's D_item(q) is
/// measured by construction. The model reads widths between them by linear
/// interpolation in q.
fn bandwidth_ladder(budget: usize) -> impl Iterator<Item = usize> {
    dispatch_ladder(budget).filter(move |&q| q.is_power_of_two() || q == budget)
}

/// Whether some candidate split of a `budget`-slot token gives a leaf `share`
/// slots: a balanced split's shares are `floor(budget / q)` and
/// `ceil(budget / q)`, and the inline candidate (q = 1) keeps the budget.
fn leaf_share(budget: usize, share: usize) -> bool {
    share == budget
        || dispatch_ladder(budget).any(|q| budget / q == share || budget.div_ceil(q) == share)
}

/// Samples per dispatch point; the point is their median, after one warm-up.
const DISPATCH_SAMPLES: usize = 31;

/// The median duration in ns of [`DISPATCH_SAMPLES`] calls of `once`, after
/// one warm-up call; `None` when a call fails.
fn median_ns(mut once: impl FnMut() -> bool) -> Option<f64> {
    if !once() {
        return None;
    }
    let mut samples = [0.0; DISPATCH_SAMPLES];
    for sample in &mut samples {
        let start = Instant::now();
        if !once() {
            return None;
        }
        *sample = start.elapsed().as_secs_f64() * 1e9;
    }
    samples.sort_by(f64::total_cmp);
    Some(samples[DISPATCH_SAMPLES / 2])
}

/// The item phases' split with nothing to do: one job per leaf, no work.
struct EmptyLeaves(usize);

impl lanes::Work for EmptyLeaves {
    type Job = ();
    type Lane = ();
    type Error = ();

    fn count(&self) -> usize {
        self.0
    }

    fn run(&self, _: usize, _: &mut (), _: &mut (), _: lanes::Exec<'_>) -> Result<(), ()> {
        Ok(())
    }
}

/// D_item at every candidate width: the production `run_native` with a
/// `Split` of q leaves over the whole token (as `run_moves`, `pack_chunk`
/// and the member phase run it), with empty leaves.
fn measure_item_dispatch(exec: &mut lanes::Exec<'_>, constants: &mut Constants) -> bool {
    let mut tables = lanes::SplitTables::default();
    for q in dispatch_ladder(exec.budget()) {
        let mut states = vec![(); q];
        let measured = median_ns(|| {
            let split = super::chunk::split(q, |_: &mut (), _| Ok::<(), ()>(()), &mut tables);
            matches!(
                lanes::run_native(
                    exec.reborrow(),
                    &EmptyLeaves(q),
                    split,
                    &mut states,
                    &mut [()]
                ),
                Ok(Ok(()))
            )
        });
        let (Some(measured), Some(slot)) = (measured, constants.item_dispatch.get_mut(q)) else {
            return false;
        };
        *slot = measured;
    }
    true
}

/// D_plan at every leaf share: an empty `for_ranges` section of `s` slots on
/// a token limited to `s`, the primitive Strided's planned update runs
/// (`copy_plan.rs`: `for_len` limits the token, `parallel_for_each` calls
/// `for_ranges`).
///
/// Why not time a real planned role: Strided widens a role to all `s` slots
/// only once its copy outweighs the extra sections, which on a 96-slot pool
/// takes millions of elements; the section itself is the same call either way.
fn measure_plan_dispatch(exec: &mut lanes::Exec<'_>, constants: &mut Constants) -> bool {
    let budget = exec.budget();
    for share in 2..=budget {
        if !leaf_share(budget, share) {
            continue;
        }
        let Some(width) = NonZeroUsize::new(share) else {
            continue;
        };
        let measured = median_ns(|| {
            exec.reborrow()
                .limit(width)
                .into_token()
                .for_ranges(share, NonZeroUsize::MIN, |_| {});
            true
        });
        let (Some(measured), Some(slot)) = (measured, constants.plan_dispatch.get_mut(share))
        else {
            return false;
        };
        *slot = measured;
    }
    true
}

/// The bandwidth fixture's leaves: leaf `job` copies source part `job` into
/// its lane's destination part, serially.
struct CopyLeaves<'f> {
    fixture: &'f Fixture,
    source: &'f [f64],
    part: usize,
    parts: usize,
}

impl<'f> CopyLeaves<'f> {
    /// Cuts `lane`'s destination before job `cut.job`.
    fn cut(
        &self,
        lane: &mut (usize, &'f mut [MaybeUninit<f64>]),
        cut: lanes::Cut,
    ) -> Result<(usize, &'f mut [MaybeUninit<f64>]), ()> {
        let at = (cut.job - lane.0) * self.part;
        let (left, right) = core::mem::take(&mut lane.1).split_at_mut(at);
        lane.1 = left;
        Ok((cut.job, right))
    }
}

impl<'f> lanes::Work for CopyLeaves<'f> {
    type Job = ();
    type Lane = (usize, &'f mut [MaybeUninit<f64>]);
    type Error = ();

    fn count(&self) -> usize {
        self.parts
    }

    fn run(
        &self,
        job: usize,
        _: &mut (),
        lane: &mut Self::Lane,
        exec: lanes::Exec<'_>,
    ) -> Result<(), ()> {
        let at = (job - lane.0) * self.part;
        let destination = lane.1.get_mut(at..at + self.part).ok_or(())?;
        let source = self
            .source
            .get(job * self.part..(job + 1) * self.part)
            .ok_or(())?;
        self.fixture
            .run(exec.limit(NonZeroUsize::MIN), source, destination)
            .map_err(|_| ())
    }
}

/// B(q) on the doubling ladder: q serial copy leaves of the item phases'
/// split over the whole token, the median of three runs less D_item(q).
/// The fixture is the row buffers (an `elements`-element source and
/// destination, about 8 MiB of traffic), so the cap applies from that
/// working set on.
fn measure_bandwidth(
    exec: &mut lanes::Exec<'_>,
    constants: &mut Constants,
    source: &[f64],
    destination: &mut [MaybeUninit<f64>],
) -> bool {
    let p = exec.budget();
    let elements = source.len().min(destination.len()).saturating_sub(p);
    let pair = 2 * std::mem::size_of::<f64>();
    let mut tables = lanes::SplitTables::default();
    for q in bandwidth_ladder(p) {
        let part = elements / q;
        let Ok(fixture) = Fixture::new(part, 1, 0) else {
            return false;
        };
        let mut samples = [0.0; 3];
        for sample in &mut samples {
            let Some(parts) = destination.get_mut(..part * q) else {
                return false;
            };
            let work = CopyLeaves {
                fixture: &fixture,
                source,
                part,
                parts: q,
            };
            let mut lane = (0, parts);
            let mut states = vec![(); q];
            let split = super::chunk::split(q, |lane, cut| work.cut(lane, cut), &mut tables);
            let start = Instant::now();
            let ran = lanes::run_native(
                exec.reborrow(),
                &work,
                split,
                &mut states,
                core::slice::from_mut(&mut lane),
            );
            *sample = start.elapsed().as_secs_f64() * 1e9;
            if !matches!(ran, Ok(Ok(()))) {
                return false;
            }
        }
        samples.sort_by(f64::total_cmp);
        let elapsed = samples[1] - constants.item_cost(q);
        let bytes = (part * q * pair) as f64;
        let Some(slot) = constants.bandwidth.get_mut(q) else {
            return false;
        };
        if elapsed.is_finite() && elapsed > 0.0 {
            *slot = bytes / elapsed;
        } else {
            return false;
        }
        constants.bandwidth_bytes = if constants.bandwidth_bytes.is_finite() {
            constants.bandwidth_bytes.max(bytes)
        } else {
            bytes
        };
    }
    true
}

/// Test support: constants retained in `engine` in place of a calibration.
/// `Some(ns)` is calibrated with dispatch rows of `ns` at every width, so the
/// model prices its forks at the cost the test engine declares rather than at
/// measured ones; `None` is a failed calibration. A serial engine keeps none,
/// as it never calibrates.
#[cfg(test)]
pub(super) fn install_test_constants(engine: &mut dyn Engine, ns: Option<f64>) {
    let Some(threads) = tenferro_cpu::with_cpu_engine(engine, |cpu| cpu.num_threads()) else {
        return;
    };
    if threads <= 1 {
        return;
    }
    let mut constants = Constants::reference(HostClass::detect());
    constants.reserved_entries = threads + 1;
    constants.bandwidth = vec![f64::INFINITY; threads + 1];
    let ns = ns.unwrap_or(f64::NAN);
    constants.item_dispatch = vec![ns; threads + 1];
    constants.plan_dispatch = vec![ns; threads + 1];
    constants.calibrated = ns.is_finite();
    constants.attempts = CALIBRATION_ATTEMPTS;
    symtn_dense::engine_slot::checkin(engine, constants, Constants::retained_bytes);
}

/// Whether `engine`'s movement calibration has settled (calibrated, or out
/// of [`CALIBRATION_ATTEMPTS`]). An engine without a calibration entry (none
/// yet, or serial) has not settled.
#[cfg(any(test, feature = "testing"))]
fn movement_calibration_settled(engine: &mut dyn Engine) -> bool {
    let Some(constants) = symtn_dense::engine_slot::checkout::<Constants>(engine) else {
        return false;
    };
    let settled = constants.calibrated || constants.attempts >= CALIBRATION_ATTEMPTS;
    symtn_dense::engine_slot::checkin(engine, constants, Constants::retained_bytes);
    settled
}

/// Test support: runs `region`, an operation that opens an `Auto` movement
/// region on `engine`, until the engine's movement calibration has settled
/// (calibrated, or out of [`CALIBRATION_ATTEMPTS`]). A fresh engine has not
/// settled, so `region` runs at least once.
///
/// Why: a region whose calibration has not settled calibrates again. That
/// allocates, forks its dispatch probes on the region's root and gives the
/// constants a fresh generation, so retained decisions rebuild; a test that
/// observes a later call as warm settles first, since one earlier call is
/// warm only when its calibration happened to succeed.
///
/// # Panics
///
/// When `region` opens no calibrating movement region (a serial engine, a
/// forced policy), as the calibration then never settles.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn settle_movement_calibration(
    engine: &mut dyn Engine,
    mut region: impl FnMut(&mut dyn Engine),
) {
    for _ in 0..CALIBRATION_ATTEMPTS {
        if movement_calibration_settled(engine) {
            return;
        }
        region(engine);
    }
    assert!(
        movement_calibration_settled(engine),
        "a movement calibration settles within its attempts"
    );
}

/// Every row once, with fixed sample counts and no deadline; `false` (the
/// calibration fails closed) when any point fails.
fn calibrate(exec: &mut lanes::Exec<'_>, constants: &mut Constants) -> bool {
    if !measure_item_dispatch(exec, constants) || !measure_plan_dispatch(exec, constants) {
        return false;
    }
    let source = vec![1.0; BUFFER_ELEMENTS];
    let mut destination = Vec::<f64>::with_capacity(BUFFER_ELEMENTS);
    for inner in 0..2 {
        let Some(row) = measure_row(exec, inner, &source, destination.spare_capacity_mut()) else {
            return false;
        };
        constants.rows[inner] = row;
        constants.rows[inner + 2] = row;
    }
    measure_bandwidth(exec, constants, &source, destination.spare_capacity_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Purpose: tied candidates retain the smaller width; a strict improvement changes it.
    #[test]
    fn ties_choose_the_smaller_width() {
        for (last, expected) in [(6.0, 2), (5.0, 3)] {
            assert_eq!(
                choose(
                    3,
                    3,
                    0.0,
                    |q| [0.0, 12.0, 6.0, last][q],
                    |_| 0.0,
                    |_| f64::INFINITY
                ),
                expected
            );
        }
    }

    /// Purpose: serial or indivisible phases never prepare model data.
    #[test]
    fn serial_choice_reads_no_model_data() {
        for (slots, jobs) in [(1, 8), (8, 1)] {
            assert_eq!(
                choose(
                    slots,
                    jobs,
                    0.0,
                    |_| panic!("phase"),
                    |_| panic!("dispatch"),
                    |_| panic!("bandwidth")
                ),
                1
            );
        }
        assert_eq!(
            choose(2, 2, 0.0, |q| 12.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
            2
        );
    }

    fn memo_key(constants: &Constants) -> DecisionKey {
        DecisionKey {
            budget: 4,
            carries_team: true,
            generation: constants.generation,
            strategy: tenferro_cpu::CpuBatchStrategy::Auto,
            bytes: core::mem::size_of::<f64>(),
            reads_destination: false,
            replays_plans: true,
            destination_len: 0,
            destination_capacity: 0,
            members: 1,
        }
    }

    fn direct_phase_width(phase: &Summary, constants: &Constants, key: DecisionKey) -> usize {
        width_with(
            key.budget,
            constants,
            key.bytes,
            phase.prefix.len(),
            phase.working_set as u128,
            phase.logical_traffic(key.reads_destination) as u128,
            || phase.counts.map(|count| count.elements as f64),
            |slots, elements| key.carries_team && key.replays_plans && elements >= slots,
            |costs| fixed(phase, costs),
            |q| constants.item_cost(q),
            |s| constants.plan_cost(s),
        )
    }

    /// Purpose: memoized widths match direct model evaluation over varied
    /// structural plans and constants; both inline and split choices occur.
    #[test]
    fn memoized_widths_match_direct_random_plans_and_constants() {
        let mut seed = 31u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 32
        };
        let mut memo = WidthMemo::default();
        let mut split = false;
        let mut inline = false;
        for _ in 0..64 {
            let mut constants = Constants::reference(HostClass::Generic);
            for row in &mut constants.rows {
                row.a = next() as f64 % 100.0;
                for (_, value) in &mut row.r.points {
                    *value = next() as f64 % 30.0 + 0.1;
                }
                for (_, value) in &mut row.e.points {
                    *value = next() as f64 % 10.0 + 0.1;
                }
            }
            constants.memory_knees = core::array::from_fn(|c| constants.rows[c].e.memory_knee());
            constants.item_dispatch = (0..=8).map(|_| (next() % 10000) as f64).collect();
            constants.plan_dispatch = (0..=8).map(|_| (next() % 10000) as f64).collect();
            constants.calibrated = true;
            let mut key = memo_key(&constants);
            key.budget = next() as usize % 8 + 1;
            key.reads_destination = next() % 2 != 0;
            key.bytes = if next() % 2 == 0 { 4 } else { 16 };
            let phases: Vec<_> = (0..next() as usize % 5 + 1)
                .map(|_| {
                    let jobs: Vec<_> = (0..next() as usize % 16 + 1)
                        .map(|_| {
                            let counts = core::array::from_fn(|_| Counts {
                                items: next() % 3 + 1,
                                runs: next() % 50 + 1,
                                elements: next() % 1000 + 1,
                            });
                            Job {
                                planned: if next() % 2 == 0 {
                                    counts
                                } else {
                                    [Counts::default(); CLASSES]
                                },
                                counts,
                                ..Job::default()
                            }
                        })
                        .collect();
                    let mut phase = compiled_jobs(&jobs);
                    phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
                    phase.working_set = phase.traffic;
                    phase.destination_reads = phase.traffic / 2;
                    phase
                })
                .collect();
            let expected: Vec<_> = phases
                .iter()
                .map(|phase| direct_phase_width(phase, &constants, key))
                .collect();
            split |= expected.iter().any(|&width| width > 1);
            inline |= expected.contains(&1);
            let identity = Arc::new(());
            for _ in 0..2 {
                memo.update(
                    key,
                    Arc::downgrade(&identity),
                    core::iter::once(Duration::ZERO),
                    false,
                    |widths, _| {
                        widths.extend(
                            phases
                                .iter()
                                .map(|phase| direct_phase_width(phase, &constants, key)),
                        );
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(memo.current().widths, expected);
            }
        }
        assert!(split && inline);
    }

    /// Purpose: budget and constants revisions rebuild every phase once;
    /// an identical key evaluates no model, and both changes alter a choice.
    #[test]
    fn memo_recomputes_only_when_budget_or_constants_change() {
        use std::cell::Cell;
        let phase = compiled_jobs(&vec![
            Job {
                counts: [Counts {
                    items: 1,
                    runs: 1,
                    elements: 1000000
                }; CLASSES],
                ..Job::default()
            };
            8
        ]);
        let phases = [phase];
        let identity = Arc::new(());
        let mut constants = Constants::reference(HostClass::Generic);
        constants.item_dispatch = vec![0.0; 5];
        constants.plan_dispatch = vec![0.0; 5];
        constants.calibrated = true;
        let mut key = memo_key(&constants);
        key.budget = 2;
        let mut memo = WidthMemo::default();
        let evaluations = Cell::new(0);
        let mut previous = None;
        for change in 0..3 {
            if change == 1 {
                key.budget = 4;
            }
            if change == 2 {
                constants.item_dispatch.fill(1e9);
                constants.plan_dispatch.fill(1e9);
                constants.generation = next_generation();
                key.generation = constants.generation;
            }
            evaluations.set(0);
            for replay in 0..2 {
                memo.update(
                    key,
                    Arc::downgrade(&identity),
                    core::iter::once(Duration::ZERO),
                    false,
                    |widths, _| {
                        for phase in &phases {
                            evaluations.set(evaluations.get() + 1);
                            widths.push(direct_phase_width(phase, &constants, key));
                        }
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(
                    evaluations.replace(0),
                    if replay == 0 { phases.len() } else { 0 }
                );
            }
            assert_eq!(
                memo.current().widths,
                phases
                    .iter()
                    .map(|phase| direct_phase_width(phase, &constants, key))
                    .collect::<Vec<_>>()
            );
            if let Some(previous) = previous {
                assert_ne!(memo.current().widths, previous);
            }
            previous = Some(memo.current().widths.clone());
        }
    }

    /// Purpose: schedule, gate, policy, scalar, writer, fill and member inputs
    /// invalidate that structure's entry; unchanged inputs are the warm control.
    #[test]
    fn memo_invalidates_every_other_decision_input() {
        let constants = Constants::reference(HostClass::Generic);
        let base = memo_key(&constants);
        let identity = Arc::new(());
        let other_identity = Arc::new(());
        let variants = [
            DecisionKey {
                carries_team: false,
                ..base
            },
            DecisionKey {
                strategy: tenferro_cpu::CpuBatchStrategy::Inner,
                ..base
            },
            DecisionKey {
                bytes: base.bytes * 2,
                ..base
            },
            DecisionKey {
                reads_destination: true,
                ..base
            },
            DecisionKey {
                replays_plans: false,
                ..base
            },
            DecisionKey {
                destination_len: 1,
                ..base
            },
            DecisionKey {
                destination_capacity: 1,
                ..base
            },
            DecisionKey { members: 2, ..base },
        ];
        for (key, id, cost) in variants
            .into_iter()
            .map(|key| (key, &identity, Duration::ZERO))
            .chain([
                (base, &other_identity, Duration::ZERO),
                (base, &identity, Duration::from_nanos(1)),
            ])
        {
            let mut memo = WidthMemo::default();
            memo.update(
                base,
                Arc::downgrade(&identity),
                core::iter::once(Duration::ZERO),
                false,
                |widths, _| {
                    widths.push(1);
                    Ok(())
                },
            )
            .unwrap();
            memo.update(
                key,
                Arc::downgrade(id),
                core::iter::once(cost),
                false,
                |widths, _| {
                    widths.push(2);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(memo.current().widths, [2]);
            memo.update(
                key,
                Arc::downgrade(id),
                core::iter::once(cost),
                false,
                |_, _| panic!("warm key rebuilt"),
            )
            .unwrap();
        }
    }

    /// Purpose: a hit promotes its structure before bounded LRU replacement;
    /// the untouched least-recent entry is the eviction control.
    #[test]
    fn memo_promotes_hits_before_evicting_the_lru_structure() {
        let key = memo_key(&Constants::reference(HostClass::Generic));
        let identities: Vec<_> = (0..=MAX_DECISIONS).map(|_| Arc::new(())).collect();
        let mut memo = WidthMemo::default();
        for (index, identity) in identities[..MAX_DECISIONS].iter().enumerate() {
            memo.update(
                key,
                Arc::downgrade(identity),
                core::iter::empty(),
                false,
                |widths, _| {
                    widths.push(index);
                    Ok(())
                },
            )
            .unwrap();
        }
        memo.update(
            key,
            Arc::downgrade(&identities[0]),
            core::iter::empty(),
            false,
            |_, _| panic!("live structure rebuilt"),
        )
        .unwrap();
        memo.update(
            key,
            Arc::downgrade(&identities[MAX_DECISIONS]),
            core::iter::empty(),
            false,
            |widths, _| {
                widths.push(MAX_DECISIONS);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(memo.entries.len(), MAX_DECISIONS);
        memo.update(
            key,
            Arc::downgrade(&identities[0]),
            core::iter::empty(),
            false,
            |_, _| panic!("promoted structure evicted"),
        )
        .unwrap();
        let rebuilt = Cell::new(false);
        memo.update(
            key,
            Arc::downgrade(&identities[1]),
            core::iter::empty(),
            false,
            |_, _| {
                rebuilt.set(true);
                Ok(())
            },
        )
        .unwrap();
        assert!(rebuilt.get());
    }

    /// Purpose: a dead structure is replaced before a live LRU structure.
    #[test]
    fn memo_reuses_dead_structure_before_live_lru() {
        let key = memo_key(&Constants::reference(HostClass::Generic));
        let mut identities: Vec<_> = (0..MAX_DECISIONS).map(|_| Some(Arc::new(()))).collect();
        let mut memo = WidthMemo::default();
        for identity in &identities {
            memo.update(
                key,
                Arc::downgrade(identity.as_ref().unwrap()),
                core::iter::empty(),
                false,
                |widths, _| {
                    widths.push(1);
                    Ok(())
                },
            )
            .unwrap();
        }
        identities[MAX_DECISIONS - 1] = None;
        let replacement = Arc::new(());
        memo.update(
            key,
            Arc::downgrade(&replacement),
            core::iter::empty(),
            false,
            |widths, _| {
                widths.push(1);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(memo.entries.len(), MAX_DECISIONS);
        memo.update(
            key,
            Arc::downgrade(identities[0].as_ref().unwrap()),
            core::iter::empty(),
            false,
            |_, _| panic!("live LRU evicted before dead structure"),
        )
        .unwrap();
    }

    /// The planned extremes of a job whose roles of one class are equal.
    fn job_roles(job: &Job) -> Planned {
        let mut roles = Planned::default();
        for (class, count) in job.planned.iter().enumerate() {
            if let (Some(runs), Some(elements)) = (
                count.runs.checked_div(count.items),
                count.elements.checked_div(count.items),
            ) {
                roles.role(
                    class,
                    crate::movement::Point {
                        runs: runs as usize,
                        elements: elements as usize,
                    },
                );
            }
        }
        roles
    }

    fn compiled_jobs(jobs: &[Job]) -> Summary {
        let mut phase = Summary::default();
        for job in jobs {
            for (count, other) in phase.counts.iter_mut().zip(job.counts) {
                *count = count.add(other).unwrap();
            }
            for (count, other) in phase.planned.iter_mut().zip(job.planned) {
                *count = count.add(other).unwrap();
            }
            phase.record_job(&job.counts).unwrap();
            phase.prefix.last_mut().unwrap().roles = job_roles(job);
        }
        phase.finish().unwrap();
        phase
    }

    fn uniform_job(items: u64, elements: u64, runs: u64, planned: bool) -> Job {
        let mut counts = [Counts::default(); CLASSES];
        counts[0] = Counts {
            items,
            runs: runs * items,
            elements: elements * items,
        };
        Job {
            counts,
            planned: if planned {
                counts
            } else {
                [Counts::default(); CLASSES]
            },
            ..Job::default()
        }
    }

    fn synthetic_choice(phase: &Summary, budget: usize, admit: bool) -> (usize, Vec<f64>) {
        let costs = [(0.0, 0.0, 1.0); CLASSES];
        let dispatch = |_| 1.0;
        let bandwidth = |_| f64::INFINITY;
        let admits = |_, _| admit;
        let prices = Prices {
            bytes: 8.0,
            dispatch: &dispatch,
            bandwidth: &bandwidth,
            admits: &admits,
        };
        let model = super::fixed(phase, &costs);
        let chosen = choose(
            budget,
            phase.prefix.len(),
            0.0,
            |q| model(q, budget, &prices),
            dispatch,
            bandwidth,
        );
        let times = (1..=budget.min(phase.prefix.len()))
            .map(|q| if q > 1 { 1.0 } else { 0.0 } + model(q, budget, &prices))
            .collect();
        (chosen, times)
    }

    /// Purpose: large admitted roles keep leaves with inner fan-out; withholding
    /// that credit is the serial-item control that splits into outer leaves
    /// instead, as far as the heaviest job (216 elements) allows.
    #[test]
    fn large_planned_roles_choose_leaves_with_inner_fanout() {
        let phase = compiled_jobs(&[1, 4, 9, 4, 1].map(|items| uniform_job(items, 24, 0, true)));
        assert_eq!(
            synthetic_choice(&phase, 2, true),
            (1, vec![19.0 + 456.0 / 2.0, 1.0 + 336.0])
        );
        assert_eq!(
            synthetic_choice(&phase, 4, true),
            (
                1,
                vec![
                    19.0 + 456.0 / 4.0,
                    1.0 + 14.0 + 336.0 / 2.0,
                    1.0 + 216.0,
                    1.0 + 216.0
                ]
            )
        );
        assert_eq!(
            synthetic_choice(&phase, 2, false),
            (2, vec![456.0, 1.0 + 336.0])
        );
        assert_eq!(
            synthetic_choice(&phase, 4, false),
            (3, vec![456.0, 1.0 + 336.0, 1.0 + 216.0, 1.0 + 216.0])
        );
    }

    /// Purpose: distributed serial work still pays for outer splitting; dispatch
    /// dominating its total time is the inline control.
    #[test]
    fn dominant_serial_job_and_small_jobs_split() {
        let mut jobs = vec![uniform_job(1, 10, 1, false); 100];
        jobs[0] = uniform_job(1, 1000, 1, false);
        let phase = compiled_jobs(&jobs);
        let costs = [(0.0, 0.0, 1.0); CLASSES];
        for budget in [2, 4] {
            for (dispatch_ns, split) in [(10.0, true), (2000.0, false)] {
                let dispatch = |_| dispatch_ns;
                let bandwidth = |_| f64::INFINITY;
                let prices = Prices {
                    bytes: 8.0,
                    dispatch: &dispatch,
                    bandwidth: &bandwidth,
                    admits: &|_, _| true,
                };
                let model = super::fixed(&phase, &costs);
                let chosen = choose(
                    budget,
                    jobs.len(),
                    0.0,
                    |q| model(q, budget, &prices),
                    dispatch,
                    bandwidth,
                );
                assert_eq!(chosen > 1, split);
            }
        }
    }

    /// Purpose: a dominant admitted role retains inner fan-out while distributed
    /// work still splits at four slots; serial item pricing exhausts outer slots.
    #[test]
    fn dominant_admitted_roles_keep_a_split_with_inner_fanout() {
        let mut jobs = vec![uniform_job(1, 20, 0, true); 12];
        jobs[0] = uniform_job(1, 100, 0, true);
        let phase = compiled_jobs(&jobs);
        assert_eq!(
            synthetic_choice(&phase, 2, true),
            (2, vec![12.0 + 320.0 / 2.0, 1.0 + 160.0])
        );
        assert_eq!(
            synthetic_choice(&phase, 4, true),
            (
                2,
                vec![
                    12.0 + 320.0 / 4.0,
                    1.0 + 8.0 + 160.0 / 2.0,
                    1.0 + 120.0,
                    1.0 + 100.0
                ]
            )
        );
        assert_eq!(
            synthetic_choice(&phase, 4, false),
            (4, vec![320.0, 1.0 + 160.0, 1.0 + 120.0, 1.0 + 100.0])
        );
    }

    /// Purpose: small gated roles use every outer slot; a single ownership
    /// job is the indivisible control.
    #[test]
    fn small_roles_choose_the_budget_without_inner_credit() {
        let phase = compiled_jobs(&[uniform_job(1, 24, 0, true); 8]);
        for budget in [2, 4] {
            assert_eq!(
                synthetic_choice(&phase, budget, false),
                (
                    budget,
                    [
                        8.0 * 24.0,
                        1.0 + 4.0 * 24.0,
                        1.0 + 3.0 * 24.0,
                        1.0 + 2.0 * 24.0
                    ][..budget]
                        .to_vec()
                )
            );
            assert_eq!(
                synthetic_choice(
                    &compiled_jobs(&[uniform_job(8, 24, 0, true)]),
                    budget,
                    false
                ),
                (1, vec![8.0 * 24.0])
            );
        }
    }

    /// Purpose: a leaf credits inner fan-out for the planned roles its slots
    /// admit, not only when the phase's smallest role is admitted: one large
    /// role among many small ones keeps a leaf of at least two slots when that
    /// is predicted faster than the budget's one-slot leaves. Admitting no
    /// role (what gating on the phase's smallest role gave here) is the
    /// control: job 0 (589,824 of 1,050,624 elements) is alone in leaf 0 at
    /// every q >= 2 and runs serially there, so the phase time is constant in
    /// q while dispatch grows with q, and the narrowest split, 2, is chosen.
    #[test]
    fn a_dominant_admitted_role_among_small_roles_keeps_inner_fanout() {
        let mut jobs = vec![uniform_job(1, 2304, 1, true); 201];
        jobs[0] = uniform_job(1, 589_824, 1, true);
        let phase = compiled_jobs(&jobs);
        let costs = [(7.3, 1.48, 0.2228); CLASSES];
        let dispatch = |q: usize| 500.0 + 120.0 * q as f64;
        let bandwidth = |_| f64::INFINITY;
        for budget in [8, 16] {
            for (admits_large, fans_out) in [(true, true), (false, false)] {
                let admits = |slots: usize, elements: usize| {
                    admits_large && slots >= 2 && elements >= 100_000
                };
                let prices = Prices {
                    bytes: 8.0,
                    dispatch: &dispatch,
                    bandwidth: &bandwidth,
                    admits: &admits,
                };
                let model = super::fixed(&phase, &costs);
                let time = |q| if q > 1 { dispatch(q) } else { 0.0 } + model(q, budget, &prices);
                let chosen = choose(
                    budget,
                    jobs.len(),
                    0.0,
                    |q| model(q, budget, &prices),
                    dispatch,
                    bandwidth,
                );
                if fans_out {
                    let dominant = Cell::new(0);
                    leaf_max(
                        &phase.prefix,
                        0,
                        jobs.len(),
                        budget,
                        chosen,
                        0,
                        &|range, slots, _| {
                            if range.contains(&0) {
                                dominant.set(slots);
                            }
                            0.0
                        },
                    );
                    assert!(dominant.get() >= 2);
                    assert!(time(chosen) < time(budget));
                } else {
                    assert_eq!(chosen, 2);
                }
            }
        }
    }

    /// Purpose: slot count cannot change a serial-only job; an admitted planned
    /// job is the control whose aggregate time decreases on wider leaves.
    #[test]
    fn serial_only_items_are_independent_of_leaf_slots() {
        let costs = [(1.0, 1.0, 1.0); CLASSES];
        let prices = Prices {
            bytes: 8.0,
            dispatch: &|_| 1.0,
            bandwidth: &|_| f64::INFINITY,
            admits: &|_, _| true,
        };
        let serial = uniform_job(2, 100, 4, false);
        let planned = uniform_job(2, 100, 4, true);
        for slots in [1, 2, 4] {
            assert_eq!(
                prices.leaf(serial, job_roles(&serial), &costs, slots),
                210.0
            );
        }
        let roles = job_roles(&planned);
        assert!(prices.leaf(planned, roles, &costs, 4) < prices.leaf(planned, roles, &costs, 2));
    }

    /// Purpose: cumulative job components and the planned-extremes tree
    /// reproduce independent linear scans for every range and preserve S_q
    /// under the same actual leaf partition.
    #[test]
    fn prefix_leaf_sums_match_random_linear_scans() {
        let mut seed = 17u64;
        for len in 1..30 {
            let jobs = (0..len)
                .map(|_| {
                    let counts = core::array::from_fn(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let items = 1 + (seed >> 32) % 4;
                        Counts {
                            items,
                            runs: items * (1 + seed % 19),
                            elements: items * (1 + seed % 31),
                        }
                    });
                    let planned = core::array::from_fn(|c| {
                        if c % 2 == 0 {
                            counts[c]
                        } else {
                            Counts::default()
                        }
                    });
                    Job {
                        counts,
                        planned,
                        ..Job::default()
                    }
                })
                .collect::<Vec<_>>();
            let phase = compiled_jobs(&jobs);
            let costs = [(2.0, 3.0, 5.0); CLASSES];
            let prices = Prices {
                bytes: 8.0,
                dispatch: &|s| s as f64,
                bandwidth: &|s| 10.0 * s as f64,
                admits: &|_, _| true,
            };
            for q in 1..=len.min(8) {
                let (actual_sum, expected_sum) = (Cell::new(0.0), Cell::new(0.0));
                leaf_max(&phase.prefix, 0, len, 8, q, 0, &|range, slots, _| {
                    let mut expected = Job::default();
                    for job in &jobs[range.clone()] {
                        for (left, right) in expected.counts.iter_mut().zip(job.counts) {
                            left.items += right.items;
                            left.runs += right.runs;
                            left.elements += right.elements;
                        }
                        for (left, right) in expected.planned.iter_mut().zip(job.planned) {
                            left.items += right.items;
                            left.runs += right.runs;
                            left.elements += right.elements;
                        }
                    }
                    let roles = jobs[range.clone()]
                        .iter()
                        .fold(Planned::default(), |roles, job| roles.join(job_roles(job)));
                    assert_eq!(
                        planned_range(&phase.prefix, &phase.planned_jobs, range.clone()),
                        roles
                    );
                    let actual = job_range(&phase.prefix, range);
                    assert_eq!(actual, expected);
                    actual_sum.set(actual_sum.get() + prices.leaf(actual, roles, &costs, slots));
                    let linear_time = |counts: &[Counts; CLASSES]| {
                        counts
                            .iter()
                            .map(|c| (2 * c.items + 3 * c.runs + 5 * c.elements) as f64)
                            .sum::<f64>()
                    };
                    let total = linear_time(&expected.counts);
                    let planned = linear_time(&expected.planned);
                    let count = expected.planned.iter().map(|c| c.items).sum::<u64>() as f64;
                    let traffic = expected
                        .planned
                        .iter()
                        .enumerate()
                        .map(|(c, item)| item.elements as f64 * if c < 2 { 16.0 } else { 8.0 })
                        .sum::<f64>();
                    let linear = if slots == 1 {
                        total
                    } else {
                        total - planned
                            + planned.min(
                                count * slots as f64
                                    + (planned / slots as f64).max(traffic / (10 * slots) as f64),
                            )
                    };
                    expected_sum.set(expected_sum.get() + linear);
                    0.0
                });
                assert_eq!(actual_sum.get(), expected_sum.get());
            }
        }
    }

    /// Purpose: modeled ownership ranges and slot shares match actual Split
    /// leaves; flat job chunks are the uneven-boundary negative control.
    #[test]
    fn leaf_partition_matches_recursive_ownership_boundaries() {
        use core::ops::Range;
        struct Observe(usize);
        impl lanes::Work for Observe {
            type Job = (Range<usize>, usize);
            type Lane = Range<usize>;
            type Error = ();

            fn count(&self) -> usize {
                self.0
            }

            fn run(
                &self,
                _: usize,
                state: &mut Self::Job,
                lane: &mut Self::Lane,
                exec: lanes::Exec<'_>,
            ) -> Result<(), Self::Error> {
                *state = (lane.clone(), exec.budget());
                Ok(())
            }
        }

        for p in 1..=9 {
            let mut engine = tenferro_cpu::CpuEngine::new(
                tenferro_cpu::Pool::builder().threads(p).build().unwrap(),
            );
            for jobs in 1..=17 {
                for q in 1..=p {
                    let mut observed = vec![(0..0, 0); jobs];
                    crate::host_pool::lane_region(
                        &mut engine,
                        crate::host_pool::HostPoolSite::Replay,
                        |exec| {
                            lanes::run_native(
                                exec,
                                &Observe(jobs),
                                lanes::Split {
                                    threads: q,
                                    split: |left: &mut Range<usize>, cut: lanes::Cut| {
                                        let right = cut.job..left.end;
                                        left.end = cut.job;
                                        Ok(right)
                                    },
                                    tables: &mut lanes::SplitTables::default(),
                                },
                                &mut observed,
                                core::slice::from_mut(&mut (0..jobs)),
                            )
                            .unwrap()
                            .unwrap();
                        },
                    )
                    .unwrap();
                    observed.dedup();
                    let modeled = std::cell::RefCell::new(Vec::new());
                    leaf_max(&[], 0, jobs, p, q, 0, &|range, slots, _| {
                        modeled.borrow_mut().push((range, slots));
                        0.0
                    });
                    assert_eq!(*modeled.borrow(), observed, "jobs={jobs}, q={q}, p={p}");
                    if (jobs, q, p) == (7, 3, 8) {
                        assert_ne!(observed, [(0..3, 3), (3..6, 3), (6..7, 2)]);
                    }
                }
            }
        }
    }

    /// Purpose: the total-slot bandwidth floor applies equally to inline and
    /// split candidates; removing the floor allows the widest choice.
    #[test]
    fn aggregate_bandwidth_uses_all_slots_at_every_width() {
        assert_eq!(
            choose(
                4,
                8,
                1000.0,
                |q| 100.0 / q as f64,
                |_| 0.0,
                |slots| {
                    assert_eq!(slots, 4);
                    1.0
                }
            ),
            1
        );
        assert_eq!(
            choose(
                4,
                8,
                1000.0,
                |q| 100.0 / q as f64,
                |_| 0.0,
                |_| f64::INFINITY
            ),
            4
        );
    }

    /// Purpose: only approved candidate widths and the actual token budget are
    /// considered, never an unlisted job-count cap.
    #[test]
    fn candidate_widths_use_the_approved_ladder_and_budget() {
        assert_eq!(
            choose(7, 5, 0.0, |q| 100.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
            4
        );
        assert_eq!(
            choose(7, 7, 0.0, |q| 100.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
            7
        );
    }

    /// Purpose: a pack leaf pays column work plus its actual cold-fill share;
    /// warm scratch is the control without setup or fill traffic.
    #[test]
    fn pack_columns_and_cold_fill_share_add_their_prices() {
        let phase = compiled_jobs(&[uniform_job(1, 3, 1, false); 4]);
        let costs = [(1.0, 1.0, 1.0); CLASSES];
        let prices = Prices {
            bytes: 8.0,
            dispatch: &|_| 0.0,
            bandwidth: &|_| f64::INFINITY,
            admits: &|_, _| false,
        };
        assert_eq!(
            prefix_phase(&phase.prefix, 0, 4, &[], &costs, Some(8))(2, 4, &prices),
            16.0
        );
        assert_eq!(
            prefix_phase(&phase.prefix, 0, 4, &[], &costs, None)(2, 4, &prices),
            10.0
        );
        let tiny = std::cell::RefCell::new(Vec::new());
        leaf_max(&[], 0, 4, 4, 4, 1, &|_, _, fill| {
            tiny.borrow_mut().push(fill);
            0.0
        });
        assert_eq!(*tiny.borrow(), [0, 0, 0, 1]);
        // The split cuts the fill left to right: each leaf the floor of the
        // remainder over the leaves left, so the remainder goes to the last.
        let fills = std::cell::RefCell::new(Vec::new());
        leaf_max(&[], 0, 4, 4, 4, 10, &|_, _, fill| {
            fills.borrow_mut().push(fill);
            0.0
        });
        assert_eq!(*fills.borrow(), [2, 2, 3, 3]);
    }

    /// Purpose: fused member ranges pay setup once per role and range; the
    /// per-member setup model is the control with a different total.
    #[test]
    fn member_ranges_price_setup_at_the_executed_width() {
        let phase = compiled_jobs(&[uniform_job(1, 2, 1, false)]);
        let costs = [(1.0, 1.0, 1.0); CLASSES];
        let prices = Prices {
            bytes: 8.0,
            dispatch: &|_| 0.0,
            bandwidth: &|_| f64::INFINITY,
            admits: &|_, _| false,
        };
        assert_eq!(member_phase(&phase, &costs, 4)(1, 4, &prices), 13.0);
        assert_eq!(member_phase(&phase, &costs, 4)(2, 4, &prices), 7.0);
        assert_ne!(member_phase(&phase, &costs, 4)(2, 4, &prices), 8.0);
    }

    /// Purpose: an engine view takes a token-built decision of its key under
    /// another dispatch row as current, without a rebuild, and the token's
    /// own row hits it; a token under another row is the control that
    /// rebuilds.
    #[test]
    fn a_view_takes_the_token_built_decision_of_its_key() {
        let constants = Constants::reference(HostClass::Generic);
        let key = memo_key(&constants);
        let identity = Arc::new(());
        let (token_row, view_row) = (Duration::from_nanos(200), Duration::from_nanos(100));
        let mut memo = WidthMemo::default();
        let update = |memo: &mut WidthMemo, row, minted, rebuild: Option<usize>| {
            memo.update(
                key,
                Arc::downgrade(&identity),
                core::iter::once(row),
                minted,
                |widths, _| {
                    widths.push(rebuild.expect("no rebuild"));
                    Ok(())
                },
            )
            .unwrap();
            memo.current().widths.clone()
        };
        assert_eq!(update(&mut memo, token_row, true, Some(1)), [1]);
        assert_eq!(update(&mut memo, view_row, false, None), [1]);
        assert_eq!(update(&mut memo, token_row, true, None), [1]);
        assert_eq!(update(&mut memo, view_row, true, Some(2)), [2]);
    }

    /// Purpose: an engine view priced no higher than its token never hides
    /// a fork: over random phases and planned roles, whenever the cheaper of
    /// two dispatch rows decides that nothing forks (every width one, no
    /// gate widens), the dearer row decides the same widths and no fork
    /// either. Both outcomes occur.
    #[test]
    fn a_cheaper_view_never_suppresses_a_fork() {
        use crate::kernel_adapter::sealed::GateKeys;
        use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
        let mut seed = 47u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            seed >> 33
        };
        let decide = |phases: &[Summary], constants: &Constants, budget, bound, ns| {
            let row = WidthCosts::flat(Duration::from_nanos(ns));
            let pricing = Pricing {
                budget,
                carries_team: true,
                strategy: tenferro_cpu::CpuBatchStrategy::Auto,
                row: CostRow::Engine(DispatchCosts::new(row, row, row)),
            };
            let mut keys = GateKeys::default();
            pricing.prepare_keys(&mut keys, bound);
            let widths: Vec<_> = phases
                .iter()
                .map(|phase| {
                    width::<f64, _>(
                        &pricing,
                        Some(constants),
                        phase.prefix.len(),
                        phase.working_set as u128,
                        phase.traffic as u128,
                        || phase.counts.map(|count| count.elements as f64),
                        |slots, elements| keys.admits(slots, elements),
                        |costs| fixed(phase, costs),
                    )
                })
                .collect();
            let forks = widths.iter().any(|&width| width > 1) || pricing.widens(&keys, true, bound);
            (widths, forks)
        };
        let mut seen = [false; 2];
        for _ in 0..256 {
            let mut constants = Constants::reference(HostClass::Generic);
            let scale = [1.0, 1e3, 1e6][next() as usize % 3];
            constants.item_dispatch = (0..=8).map(|_| (next() % 1000) as f64 * scale).collect();
            constants.plan_dispatch = (0..=8).map(|_| (next() % 1000) as f64 * scale).collect();
            constants.calibrated = true;
            let budget = next() as usize % 7 + 2;
            let mut bound = 0;
            let phases: Vec<_> = (0..next() as usize % 3 + 1)
                .map(|_| {
                    let jobs: Vec<_> = (0..next() as usize % 8 + 1)
                        .map(|_| {
                            let items = next() % 3 + 1;
                            let elements = items * (next() % 100_000 + 1);
                            let job =
                                uniform_job(items, elements / items, next() % 4, next() % 2 == 0);
                            if job.planned[0].items > 0 {
                                bound = bound.max((elements / items) as usize);
                            }
                            job
                        })
                        .collect();
                    let mut phase = compiled_jobs(&jobs);
                    phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
                    phase.working_set = phase.traffic;
                    phase
                })
                .collect();
            let view = next() % 20_000;
            let token = view + next() % 20_000;
            let (view_widths, view_forks) = decide(&phases, &constants, budget, bound, view);
            let (token_widths, token_forks) = decide(&phases, &constants, budget, bound, token);
            seen[usize::from(view_forks)] = true;
            if !view_forks {
                assert!(!token_forks, "view {view} ns, token {token} ns");
                assert_eq!(view_widths, token_widths);
            }
        }
        assert_eq!(seen, [true, true]);
    }

    /// Purpose: one runnable job bypasses preparation even on a wider token;
    /// one slot is the matching control for a phase with multiple jobs.
    #[test]
    fn effective_single_width_skips_cost_preparation() {
        for (slots, jobs) in [(8, 1), (1, 8)] {
            let mut engine = tenferro_cpu::CpuEngine::new(
                tenferro_cpu::Pool::builder()
                    .threads(slots)
                    .build()
                    .unwrap(),
            );
            crate::host_pool::lane_region(
                &mut engine,
                crate::host_pool::HostPoolSite::Replay,
                |exec| {
                    assert_eq!(
                        width::<f64, _>(
                            &Pricing::token(&exec),
                            None,
                            jobs,
                            0,
                            0,
                            || panic!("element preparation"),
                            |_, _| false,
                            |_| -> fn(usize, usize, &Prices<'_>) -> f64 {
                                panic!("cost preparation")
                            }
                        ),
                        1
                    );
                },
            )
            .unwrap();
        }
    }

    /// Purpose: widths between measured knots retain the bandwidth roof;
    /// an entirely unmeasured ladder is the only infinity fallback.
    #[test]
    fn bandwidth_interpolates_the_measured_ladder() {
        let mut values = [f64::INFINITY; 9];
        for (q, value) in [(2, 10.0), (4, 30.0), (8, 70.0)] {
            values[q] = value;
        }
        interpolate_bandwidth(&mut values);
        assert_eq!(
            values,
            [10.0, 10.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
        );
        let mut empty = [f64::INFINITY; 3];
        interpolate_bandwidth(&mut empty);
        assert_eq!(empty, [f64::INFINITY; 3]);
    }

    /// Purpose: cache-resident bandwidth follows the element curve; applying
    /// the memory roof prematurely is the slower negative control.
    #[test]
    fn cache_resident_bandwidth_uses_the_element_curve() {
        let traffic = 128.0 * 16.0;
        let mut constants = Constants::reference(HostClass::Generic);
        // Synthetic cache and memory rows: e=2 through 2048 bytes, then e=8.
        constants.rows = [Row {
            a: 0.0,
            r: Curve {
                points: [(1, 0.0), (2, 0.0), (4, 0.0)],
                online: None,
            },
            e: Curve {
                points: core::array::from_fn(|i| (64 << i, if i < 6 { 2.0 } else { 8.0 })),
                online: None,
            },
        }; CLASSES];
        constants.memory_knees = constants.rows.map(|row| row.e.memory_knee());
        constants.bandwidth = vec![16.0; 5];
        let elements = [128.0, 0.0, 0.0, 0.0];
        let bandwidth = phase_bandwidth(traffic, traffic, elements, &constants);
        assert_eq!(traffic / bandwidth(4), 128.0 * 2.0 / 4.0);
        assert!(traffic / constants.bandwidth[4] > traffic / bandwidth(4));
    }

    /// Purpose: memory-resident phases stop gaining width above the measured
    /// aggregate plateau; cache-resident work is the control without this cap.
    #[test]
    fn memory_resident_bandwidth_stops_at_saturation() {
        let mut constants = Constants::reference(HostClass::Generic);
        constants.bandwidth = vec![
            f64::INFINITY,
            f64::INFINITY,
            60.0,
            80.0,
            80.0,
            80.0,
            80.0,
            80.0,
            80.0,
        ];
        let traffic = (128 << 20) as f64;
        let elements = [traffic / 16.0, 0.0, 0.0, 0.0];
        let bandwidth = phase_bandwidth(traffic, traffic, elements, &constants);
        assert_eq!(bandwidth(4), 80.0);
        let sum = elements[0] * constants.rows[0].e.at(traffic);
        assert_eq!(
            choose(8, 8, traffic, |q| sum / q as f64, |_| 0.0, bandwidth),
            2
        );
        assert!(phase_bandwidth((4 << 20) as f64, traffic, elements, &constants)(4) > 80.0);
    }

    /// Purpose: a too-slow or decreasing measurement is rejected before interpolation;
    /// a ladder meeting the same minimum and order is retained.
    #[test]
    fn invalid_saturated_measurements_are_rejected() {
        let mut values = [f64::INFINITY, f64::INFINITY, 40.0, 100.0, 80.0, 120.0];
        validate_bandwidth(&mut values, 50.0);
        assert_eq!(values[2], f64::INFINITY);
        assert_eq!(values[4], f64::INFINITY);
        interpolate_bandwidth(&mut values);
        assert_eq!(values, [100.0, 100.0, 100.0, 100.0, 110.0, 120.0]);
        let mut valid = [f64::INFINITY, f64::INFINITY, 60.0, 100.0, 100.0, 120.0];
        validate_bandwidth(&mut valid, 50.0);
        assert_eq!(&valid[2..], &[60.0, 100.0, 100.0, 120.0]);
    }

    /// Purpose: only active element curves determine the cache knee, and a
    /// phase-specific minimum rejects low prefix knots while retaining later ones.
    #[test]
    fn saturation_uses_active_curves_and_their_memory_rate() {
        let mut constants = Constants::reference(HostClass::Generic);
        assert_eq!(
            constants.memory_knees[..2],
            [(64 << 20) as f64, (32 << 20) as f64]
        );
        constants.bandwidth = vec![10.0, 10.0, 10.0, 80.0, 80.0];
        let elements = [0.0, 1000.0, 0.0, 0.0];
        assert_eq!(
            phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(4),
            80.0
        );
        assert!(phase_bandwidth((24 << 20) as f64, 16000.0, elements, &constants)(4) > 80.0);
        assert_eq!(
            phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(3),
            80.0
        );
        constants.bandwidth[3..].fill(10.0);
        assert!(phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(3) > 10.0);
    }

    /// Purpose: noise after the knee must not admit a cap below the current
    /// single-thread rate; a cap above that rate remains usable.
    #[test]
    fn saturated_cap_cannot_undercut_a_faster_curve_knot() {
        let mut constants = Constants::reference(HostClass::Generic);
        constants.bandwidth = vec![27.0; 5];
        let elements = [0.0, 1000.0, 0.0, 0.0];
        let actual = phase_bandwidth((64 << 20) as f64, 16000.0, elements, &constants)(4);
        assert!(actual > 27.0);
        constants.bandwidth.fill(40.0);
        assert_eq!(
            phase_bandwidth((64 << 20) as f64, 16000.0, elements, &constants)(4),
            40.0
        );
    }

    /// Purpose: mixed classes and logical read traffic use the same weighted
    /// element time as the serial model; a one-class phase is the control.
    #[test]
    fn mixed_curves_weight_the_serial_element_rate() {
        let constants = Constants::reference(HostClass::Generic);
        let working_set = 7376896.0;
        let elements = [100.0, 200.0, 300.0, 400.0];
        let traffic = 24000.0;
        let expected = 400.0 * constants.rows[0].e.at(working_set)
            + 600.0 * constants.rows[1].e.at(working_set);
        let actual = phase_bandwidth(working_set, traffic, elements, &constants)(4);
        assert!((traffic / actual - expected / 4.0).abs() < 1e-12);
        let one = phase_bandwidth(working_set, traffic, [1000.0, 0.0, 0.0, 0.0], &constants)(4);
        assert_ne!(actual, one);
    }

    /// Purpose: online run and element curves keep measured knots and follow
    /// the reference shape, scaled at the last measured knot, beyond them.
    #[test]
    fn online_curve_tails_preserve_reference_shape() {
        let close = |actual: f64, expected: f64| {
            assert!((actual - expected).abs() <= 32.0 * f64::EPSILON * expected.abs().max(1.0));
        };
        let mut run = CI_ROWS[1].r;
        run.online = Some([(1024, 1.0), (8192, 2.0), (65536, 4.0)]);
        close(run.at(8192.0), 2.0);
        close(run.at(65536.0), 4.0);
        close(run.at(4194304.0), 4.0 * 1.230226508449 / 1.334474262286);
        assert_ne!(run.at(4194304.0), 4.0);
        let mut element = CI_ROWS[0].e;
        element.online = Some([(65536, 0.5), (1048576, 1.0), (4194304, 2.0)]);
        close(element.at(1048576.0), 1.0);
        close(element.at(4194304.0), 2.0);
        close(
            element.at(134217728.0),
            2.0 * 0.3517858496209 / 0.1558782935818,
        );
        assert_ne!(element.at(134217728.0), 2.0);
    }

    /// One-run and many-run samples of the contiguous class with setup 7 ns,
    /// element costs shaped like a measured Xeon row (2.6-4x the reference)
    /// and per-run slopes `slope`, as `measure_row` takes them.
    fn contiguous_samples(element: [f64; 3], slope: [f64; 3]) -> (f64, f64, f64, [f64; 3]) {
        let (empty, a, small) = (100.0, 7.0, 0.2);
        let r0 = slope[0].max(0.0);
        let low = empty + a + r0 + 2.0 * small;
        let high = empty + a + r0 + 16.0 * small;
        let one = core::array::from_fn(|i| {
            empty + a + slope[i].max(0.0) + element[i] * (ONLINE_WORKING_SETS[i] / 16) as f64
        });
        (empty, low, high, one)
    }

    /// Purpose: a per-run slope below resolution (negative) fits r = 0 and
    /// keeps the measured setup and element costs, not the reference row's;
    /// the old all-terms-nonnegative rejection is the negative control that
    /// discarded this row. A non-positive element cost still rejects.
    #[test]
    fn negative_run_slopes_fit_zero_and_keep_measured_elements() {
        let close = |actual: f64, expected: f64| assert!((actual - expected).abs() < 1e-9);
        let element = [0.229, 0.424, 0.619];
        let slope = [1.9, -9.0, -42.9];
        let (empty, low, high, one) = contiguous_samples(element, slope);
        // The previous fit accepted a row only if every unconstrained term
        // was nonnegative, so these samples fell back to the reference row.
        assert!(!slope.iter().all(|&r| r >= 0.0));
        let row = fit_row(0, empty, low, high, one, slope).unwrap();
        close(row.a, 7.0);
        let run = row.r.online.unwrap();
        let fitted = row.e.online.unwrap();
        for (i, &expected) in element.iter().enumerate() {
            let bytes = ONLINE_WORKING_SETS[i] as f64;
            close(run[i].1, slope[i].max(0.0));
            close(fitted[i].1, expected);
            close(row.e.at(bytes), expected);
            assert!(row.e.at(bytes) > 2.0 * CI_ROWS[0].e.at(bytes));
        }

        let (empty, low, high, one) = contiguous_samples(element, [1.9, 3.0, 4.0]);
        // A setup below resolution (here -3 ns) fits a = 0.
        let negative_setup =
            fit_row(0, empty, low - 10.0, high - 10.0, one, [1.9, 3.0, 4.0]).unwrap();
        assert_eq!(negative_setup.a, 0.0);
        assert!(negative_setup.e.online.unwrap().iter().all(|p| p.1 > 0.0));
        assert!(fit_row(0, empty, low, high, one, [1.9, f64::NAN, 4.0]).is_none());

        let (empty, low, high, one) = contiguous_samples([0.229, -0.01, 0.619], slope);
        assert!(fit_row(0, empty, low, high, one, slope).is_none());
    }

    /// Purpose: a bandwidth ladder measured on a fixture smaller than the
    /// knee caps every phase at least that large; an unmeasured fixture size
    /// is the control that applies the cap only from the knee.
    #[test]
    fn bandwidth_cap_applies_from_the_measured_fixture_size() {
        let mut constants = Constants::reference(HostClass::Generic);
        constants.bandwidth = vec![f64::INFINITY, f64::INFINITY, 60.0, 80.0, 80.0];
        let working_set = (16 << 20) as f64;
        let elements = [working_set / 16.0, 0.0, 0.0, 0.0];
        assert!(working_set < constants.memory_knees[0]);
        constants.bandwidth_bytes = (8 << 20) as f64;
        assert_eq!(
            phase_bandwidth(working_set, working_set, elements, &constants)(4),
            80.0
        );
        assert!(phase_bandwidth((4 << 20) as f64, working_set, elements, &constants)(4) > 80.0);
        constants.bandwidth_bytes = f64::INFINITY;
        assert!(phase_bandwidth(working_set, working_set, elements, &constants)(4) > 80.0);
    }

    /// Purpose: saturated model counts still feed a finite cost and valid width;
    /// ordinary counts are the control exercising the same decision path.
    #[test]
    fn saturated_summary_keeps_a_valid_width() {
        for count in [1, usize::MAX] {
            let mut summary = Summary::default();
            for _ in 0..2 {
                let counts = summary
                    .push(
                        0,
                        crate::movement::Point {
                            runs: count,
                            elements: count,
                        },
                    )
                    .unwrap();
                summary
                    .record_job(&[
                        counts,
                        Counts::default(),
                        Counts::default(),
                        Counts::default(),
                    ])
                    .unwrap();
            }
            summary.finish().unwrap();
            let phase = super::fixed(&summary, &[(1.0, 1.0, 1.0); CLASSES]);
            let prices = Prices {
                bytes: 8.0,
                dispatch: &|_| 1.0,
                bandwidth: &|_| f64::INFINITY,
                admits: &|_, _| false,
            };
            assert!(phase(1, 4, &prices).is_finite());
            assert!((1..=4).contains(&choose(
                4,
                2,
                0.0,
                |q| phase(q, 4, &prices),
                |_| 1.0,
                |_| f64::INFINITY
            )));
            assert!(job_range(&summary.prefix, 1..2).counts[0].elements > 0);
        }
    }

    /// Purpose: admission reserves ladder bytes without allocating, and never undercharges actual capacity.
    #[test]
    fn ladder_reservation_is_charged_before_allocation() {
        let mut constants = Constants::reference(HostClass::Generic);
        constants.reserved_entries = 4;
        assert_eq!(constants.bandwidth.capacity(), 0);
        assert_eq!(
            constants.retained_bytes(),
            3 * constants.reserved_entries * std::mem::size_of::<f64>()
        );
        constants.bandwidth = Vec::with_capacity(3 * constants.reserved_entries);
        constants.item_dispatch = Vec::with_capacity(2 * constants.reserved_entries);
        constants.plan_dispatch = Vec::with_capacity(2 * constants.reserved_entries);
        assert_eq!(
            constants.retained_bytes(),
            (constants.bandwidth.capacity()
                + constants.item_dispatch.capacity()
                + constants.plan_dispatch.capacity())
                * std::mem::size_of::<f64>()
        );
    }

    /// Purpose: a failed calibration is retried at each later region until
    /// one succeeds, and a calibrated entry is not measured again.
    #[test]
    fn a_failed_calibration_is_retried_until_it_succeeds() {
        let mut engine =
            tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
        let calls = Cell::new(0);
        for expected in [false, true, true] {
            region_with(
                &mut engine,
                |_, _| {
                    calls.set(calls.get() + 1);
                    calls.get() == 2
                },
                |entry| {
                    entry.enter(true, |_, constants| {
                        assert_eq!(constants.unwrap().calibrated, expected);
                        Ok(())
                    })
                },
            )
            .unwrap();
        }
        assert_eq!(calls.get(), 2);
        assert!(movement_calibration_settled(&mut engine));
    }

    /// Purpose: an entry stops calibrating after its attempts and stays
    /// uncalibrated until trimmed; the fresh entry after a trim calibrates
    /// again.
    #[test]
    fn calibration_attempts_are_bounded_until_trim() {
        let mut engine =
            tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
        let calls = Cell::new(0);
        let failing_region = |engine: &mut tenferro_cpu::CpuEngine| {
            region_with(
                engine,
                |_, _| {
                    calls.set(calls.get() + 1);
                    false
                },
                |entry| {
                    entry.enter(true, |_, constants| {
                        assert!(!constants.unwrap().calibrated);
                        Ok(())
                    })
                },
            )
            .unwrap();
        };
        for _ in 0..CALIBRATION_ATTEMPTS {
            assert!(!movement_calibration_settled(&mut engine));
            failing_region(&mut engine);
        }
        assert!(movement_calibration_settled(&mut engine));
        failing_region(&mut engine);
        assert_eq!(calls.get(), CALIBRATION_ATTEMPTS);
        symtn_dense::engine_slot::clear(&mut engine);
        failing_region(&mut engine);
        assert_eq!(calls.get(), CALIBRATION_ATTEMPTS + 1);
    }

    /// Purpose: every bandwidth width has its D_item measured (the ladder is
    /// a subset of the dispatch ladder) and the budget is always measured;
    /// a width outside the dispatch ladder (128 of 192 slots) is the control
    /// the bandwidth ladder skips.
    #[test]
    fn bandwidth_widths_are_dispatch_widths() {
        for budget in [2, 3, 8, 24, 96, 97, 192, 256] {
            let dispatch: Vec<_> = dispatch_ladder(budget).collect();
            let bandwidth: Vec<_> = bandwidth_ladder(budget).collect();
            assert!(bandwidth.iter().all(|q| dispatch.contains(q)), "p={budget}");
            assert_eq!(bandwidth.last(), Some(&budget), "p={budget}");
        }
        assert!(!dispatch_ladder(192).any(|q| q == 128));
        assert!(!bandwidth_ladder(192).any(|q| q == 128));
    }

    /// Purpose: every leaf share a candidate split gives (the shares whose
    /// D_plan the model reads) is a measured share; a share no split gives
    /// is the control that is not measured.
    #[test]
    fn measured_leaf_shares_cover_every_candidate_split() {
        for budget in 2..=97 {
            for q in core::iter::once(1).chain(dispatch_ladder(budget)) {
                leaf_max(&[], 0, budget, budget, q, 0, &|_, slots, _| {
                    assert!(
                        slots < 2 || leaf_share(budget, slots),
                        "p={budget}, q={q}, s={slots}"
                    );
                    0.0
                });
            }
        }
        assert!(!leaf_share(96, 5));
    }

    /// Purpose: accepted online constants outrank references and survive warm reentry.
    #[test]
    fn accepted_online_constants_are_reused() {
        let mut engine =
            tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
        let calls = Cell::new(0);
        for _ in 0..2 {
            region_with(
                &mut engine,
                |_, constants| {
                    calls.set(calls.get() + 1);
                    constants.rows[0].a += 1.0;
                    constants.item_dispatch[2] = 110.0;
                    true
                },
                |entry| {
                    entry.enter(true, |_, constants| {
                        let constants = constants.unwrap();
                        let rows = constants.rows;
                        assert_eq!(rows[0].a, CI_ROWS[0].a + 1.0);
                        assert_ne!(rows[0].a, CI_ROWS[0].a);
                        assert_eq!(rows[1], CI_ROWS[1]);
                        assert!(constants.calibrated);
                        assert_eq!(constants.item_cost(2), 110.0);
                        Ok(())
                    })
                },
            )
            .unwrap();
        }
        assert_eq!(calls.get(), 1);
    }

    /// Purpose: serial engines skip calibration and retained state entirely.
    #[test]
    fn serial_engine_keeps_no_calibration_entry() {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        region_with(
            &mut engine,
            |_, _| panic!("serial calibration"),
            |entry| {
                entry.enter(true, |_, constants| {
                    assert!(constants.is_none());
                    Ok(())
                })
            },
        )
        .unwrap();
        assert_eq!(symtn_dense::engine_slot::retained_bytes(&mut engine), 0);
    }
}
