//! One movement model, with engine-local measurements and structural summaries.

use super::*;
use crate::movement_counts::{Counts, Summary, CLASSES};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use symtn_dense::cost::{single, CostModel, Grant, Place};
use symtn_dense::lanes;
use symtn_dense::machine_profile;
use tenferro_cpu::threadteam::HostClass;

mod calibrate;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use calibrate::install_test_constants;
#[cfg(any(test, feature = "testing"))]
pub use calibrate::settle_movement_calibration;
use calibrate::{calibrate, row};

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

// A change to these rows, to `calibrate::ROW_WORKING_SETS` or to the fixtures
// bumps `machine_profile::MOVEMENT_MODEL`, which invalidates stored entries.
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
    /// tree split of q leaves over the whole token, the fork of the lane
    /// fork and the member ranges.
    item_dispatch: Vec<f64>,
    /// Whether every row was measured; when not, every modeled phase runs
    /// serially.
    calibrated: bool,
    reserved_entries: usize,
    /// Calibrations this entry has run.
    attempts: usize,
    /// Regions an uncalibrated entry still runs serially before it
    /// calibrates again (see [`CALIBRATION_ATTEMPTS`]).
    retry_in: u64,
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
            calibrated: false,
            reserved_entries: 0,
            attempts: 0,
            retry_in: 0,
        }
    }

    /// A machine-profile entry in place of an online calibration: the
    /// constants are calibrated, so no region measures them.
    fn load(&mut self, entry: machine_profile::MovementEntry) {
        for inner in 0..2 {
            let row = row(
                inner,
                entry.a[inner],
                entry.run[inner],
                entry.element[inner],
            );
            self.rows[inner] = row;
            self.rows[inner + 2] = row;
        }
        self.memory_knees = core::array::from_fn(|c| self.rows[c].e.memory_knee());
        self.bandwidth = entry.bandwidth;
        self.bandwidth_bytes = entry.bandwidth_bytes;
        self.item_dispatch = entry.item_dispatch;
        self.calibrated = true;
        self.generation = next_generation();
    }

    fn row(&self, class: usize) -> Row {
        // There is one measured class per inner stride, so it is also the
        // slowest available entry for every unmeasured class of that stride.
        self.rows[class]
    }

    fn retained_bytes(&self) -> usize {
        // The slot already charges its inline value, including the rows.
        (self.bandwidth.capacity().max(self.reserved_entries)
            + self.item_dispatch.capacity().max(self.reserved_entries))
            * std::mem::size_of::<f64>()
    }

    /// D_item(q); a width outside the measured set is never chosen.
    fn item_cost(&self, q: usize) -> f64 {
        measured(&self.item_dispatch, q)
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
    pub widens_leaves: bool,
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
    /// Whether the decision [`fails_closed`]: then every modeled phase's
    /// movement runs on one slot.
    pub serial: bool,
    /// Whether a leaf gate of the call can widen a role
    /// ([`GateKeys::widens`](crate::kernel_adapter::sealed::GateKeys::widens)):
    /// a phase at width one still forks when it can.
    pub widens: bool,
    /// The lane-sliced direct replay's parts at the decided width, for a
    /// canonical destination whose direct width is above one; empty
    /// otherwise.
    pub lane_plan: crate::transform_structure::LanePlan,
    /// The lane-sliced replay's tile products at the decided width, each
    /// lane's from its start in `lane_gemm_starts`
    /// ([`lanes::lane_gemms`](super::lanes::lane_gemms)); empty otherwise.
    pub lane_gemms: Vec<symtn_dense::LaneGemm>,
    pub lane_gemm_starts: Vec<u32>,
    /// Whether a token's pricing built the decision.
    minted: bool,
}

impl WidthDecision {
    /// Whether the replay's region forks: a lane width above one, or a
    /// role its gate may widen.
    pub fn direct_forks(&self) -> bool {
        !self.serial && (self.widths[0] > 1 || self.widens)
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
        build: impl FnOnce(&mut Vec<usize>) -> Result<(), OperationError>,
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
        build(&mut entry.widths)?;
        entry.dispatch.clear();
        entry.dispatch.extend(dispatch);
        entry.identity = identity;
        entry.key = Some(key);
        entry.minted = minted;
        Ok(())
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
                        + entry.lane_plan.retained_bytes()
                        + entry.lane_gemms.capacity()
                            * core::mem::size_of::<symtn_dense::LaneGemm>()
                        + entry
                            .lane_gemms
                            .iter()
                            .map(symtn_dense::LaneGemm::retained_bytes)
                            .sum::<usize>()
                        + entry.lane_gemm_starts.capacity() * core::mem::size_of::<u32>()
                })
                .sum::<usize>()
    }
}

/// Whether a caller gate at `place` can widen a role of at most
/// `bound` elements. A token without team authority has no cost key, so it
/// is assumed to.
pub(super) fn widens(place: &Place<'_>, widens_leaves: bool, bound: usize) -> bool {
    let (budget, team) = (place.budget(), place.carries_team());
    widens_leaves
        && bound > 0
        && budget > 1
        && (!team || crate::kernel_adapter::sealed::GateKeys::new(*place, bound).widens())
}

pub(super) fn decision_key<D>(
    pricing: &Place<'_>,
    constants: Option<&Constants>,
    reads_destination: bool,
    widens_leaves: bool,
    members: usize,
) -> DecisionKey {
    DecisionKey {
        budget: pricing.budget(),
        carries_team: pricing.carries_team(),
        generation: constants.map_or(0, |constants| constants.generation),
        strategy: pricing.strategy(),
        bytes: core::mem::size_of::<D>(),
        reads_destination,
        widens_leaves,
        members,
    }
}

pub(super) fn dispatch_key<'a>(
    pricing: &'a Place<'_>,
) -> impl Iterator<Item = Duration> + Clone + 'a {
    let budget = if pricing.strategy() == tenferro_cpu::CpuBatchStrategy::Auto {
        pricing.budget()
    } else {
        1
    };
    (2..=budget).map(|q| pricing.dispatch(NonZeroUsize::new(q).unwrap()))
}

/// Calibrations one retained entry runs at consecutive regions before it
/// backs off.
///
/// Why retry: a calibration fails on one unusable point, and on a host with
/// noisy timing (preemption, a parked worker's wake-up quantum) that is a
/// property of the moment, not of the host, so a later region measures
/// again. Why back off rather than stop: an entry that stopped would keep
/// every modeled phase serial for the engine's lifetime because of one bad
/// moment. After failure `n >= CALIBRATION_ATTEMPTS` the entry runs the next
/// `2^(n - 2)` regions serially before it calibrates again, so over `R`
/// regions a host that never succeeds calibrates `O(log R)` times: the
/// calibration cost and the decision rebuilds it causes stay a vanishing
/// share of the work. A success is final.
const CALIBRATION_ATTEMPTS: usize = 3;

/// The serial regions after failed attempt number `attempts`.
fn retry_delay(attempts: usize) -> u64 {
    if attempts < CALIBRATION_ATTEMPTS {
        0
    } else {
        1 << (attempts + 1 - CALIBRATION_ATTEMPTS).min(63)
    }
}

/// The state of an engine's movement calibration, from
/// [`movement_calibration_status`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MovementCalibration {
    /// No constants are held: no modeled region has run since the engine
    /// was built or trimmed, or the entry was evicted. The next modeled
    /// region calibrates. When the extension store's limits refuse the
    /// entry's check-in, the slot stays empty: regions then hold no
    /// constants, calibrate nothing and run every modeled phase serially,
    /// and the status stays `Pending`.
    Pending,
    /// The constants are measured, online or from a matching machine-profile
    /// entry, and are not measured again.
    Calibrated,
    /// The last of `attempts` calibrations failed (a point was unusable,
    /// typically timing noise). Every modeled phase runs serially until a
    /// later region's calibration succeeds; retries back off (see
    /// `docs/backend_policy.md`).
    Failed { attempts: usize },
}

/// The state of `engine`'s movement calibration, or `None` when the movement
/// model does not price its regions (not a CPU engine, one thread, a forced
/// batch policy, or a broken engine). Measures nothing.
///
/// `&mut` only because the engine's store is reachable solely by moving it
/// out and back.
pub fn movement_calibration_status(engine: &mut dyn Engine) -> Option<MovementCalibration> {
    tenferro_cpu::with_cpu_engine(engine, |cpu| machine_profile::movement_modeled(cpu))
        .filter(|modeled| *modeled)?;
    let Some(constants) = symtn_dense::engine_slot::checkout::<Constants>(engine) else {
        return Some(MovementCalibration::Pending);
    };
    let status = if constants.calibrated {
        MovementCalibration::Calibrated
    } else if constants.attempts == 0 {
        MovementCalibration::Pending
    } else {
        MovementCalibration::Failed {
            attempts: constants.attempts,
        }
    };
    symtn_dense::engine_slot::checkin(
        engine,
        constants,
        Constants::retained_bytes,
        Constants::retained_bytes,
        |_, _| {},
    );
    Some(status)
}

/// A movement region before its token: `op` decides from [`Entry::view`]
/// whether it forks, then runs through [`Entry::enter`], which mints the
/// engine's token only for a region that forks or must calibrate.
///
/// The retained value itself records its attempts, failed ones included, and
/// its retry schedule (see [`CALIBRATION_ATTEMPTS`]).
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
        machine_profile::movement_modeled(cpu).then(|| {
            (
                cpu.num_threads(),
                cpu.has_team().then(|| Place::engine(cpu)),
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
        if let Some(entry) = machine_profile::with_profile(engine, |profile| {
            machine_profile::movement_entry(profile, budget).1
        }) {
            candidate.load(entry);
        }
        symtn_dense::engine_slot::checkin(
            engine,
            candidate,
            Constants::retained_bytes,
            Constants::retained_bytes,
            |_, _| {},
        );
        retained = symtn_dense::engine_slot::checkout::<Constants>(engine);
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let pending = match retained.as_mut() {
            None => true,
            Some(constants) if constants.calibrated => false,
            Some(constants) if constants.retry_in > 0 => {
                constants.retry_in -= 1;
                false
            }
            Some(_) => true,
        };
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
        symtn_dense::engine_slot::checkin(
            engine,
            constants,
            Constants::retained_bytes,
            Constants::retained_bytes,
            |_, _| {},
        );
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
    view: Option<Place<'static>>,
    constants: Option<&'a mut Constants>,
    /// Whether the constants are absent or still calibrate: only a token
    /// measures them.
    pending: bool,
    measure: &'a mut dyn FnMut(&mut lanes::Exec<'_>, &mut Constants) -> bool,
}

impl Entry<'_> {
    /// The engine's pricing and settled constants, or `None` when only a
    /// token can decide.
    pub fn view(&self) -> Option<(Place<'static>, Option<&Constants>)> {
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
                constants.calibrated = measure(&mut exec, constants);
                if !constants.calibrated {
                    constants.retry_in = retry_delay(constants.attempts);
                }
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

/// One phase's movement model: its candidate time is the split's fork
/// D_item(q) (none inline) plus the slowest leaf `phase(q)`, floored by the
/// phase's traffic over the bandwidth of all the place's slots.
///
/// `grant` and `time` are valid only at `budget == place.budget()`: `phase`
/// prices each leaf at the budget its builder ([`width_with`]) captured,
/// while the roof reads the budget each method is given.
pub(super) struct MovementPhase<P, D, B> {
    jobs: usize,
    traffic: f64,
    phase: P,
    dispatch: D,
    bandwidth: B,
}

impl<P: Fn(usize) -> f64, D: Fn(usize) -> f64, B: Fn(usize) -> f64> MovementPhase<P, D, B> {
    fn at(&self, q: usize, roof: f64) -> f64 {
        let fork = if q > 1 { (self.dispatch)(q) } else { 0.0 };
        fork + (self.phase)(q).max(roof)
    }
}

impl<P: Fn(usize) -> f64, D: Fn(usize) -> f64, B: Fn(usize) -> f64> CostModel
    for MovementPhase<P, D, B>
{
    type Time = f64;

    /// One candidate ladder, including inline execution: the cheapest
    /// candidate no wider than `budget` or the jobs, the smaller on a tie.
    /// The forced policy and the uncalibrated fallback are taken by
    /// [`decide`] before the phase is priced. Why not here: pricing the
    /// phase reads the movement constants and the phase's element counts,
    /// work those two answers never need.
    fn grant(&self, _place: Place<'_>, budget: usize) -> Grant {
        if budget.min(self.jobs) <= 1 {
            return single(1);
        }
        let mut best = 1;
        let mut time = f64::INFINITY;
        let roof = self.traffic / (self.bandwidth)(budget);
        for q in CANDIDATES
            .into_iter()
            .chain((!CANDIDATES.contains(&budget)).then_some(budget))
        {
            if q > budget.min(self.jobs) {
                continue;
            }
            let candidate = self.at(q, roof);
            if candidate < time {
                best = q;
                time = candidate;
            }
        }
        single(best)
    }

    fn time(&self, place: Place<'_>, grant: Grant) -> f64 {
        self.at(grant[0], self.traffic / (self.bandwidth)(place.budget()))
    }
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

/// Member ranges fuse each role into one serial walk; no leaf widens.
pub(super) fn member_phase(
    phase: &Summary,
    costs: &Costs,
    members: usize,
) -> impl Fn(usize) -> f64 {
    let (setup, work) = components(&phase.counts, costs);
    move |q| setup + members.div_ceil(q) as f64 * work
}

/// Whether the model is unavailable to an `Auto` region of more than one
/// slot (no calibrated constants). Such a region fails closed: every modeled
/// phase takes width one, and its movement runs on one slot, so
/// no role fans out inside it either. Forced policies keep their
/// widths and whole tokens.
pub(super) fn fails_closed(pricing: &Place<'_>, constants: Option<&Constants>) -> bool {
    pricing.strategy() == tenferro_cpu::CpuBatchStrategy::Auto
        && pricing.budget() > 1
        && !constants.is_some_and(|constants| constants.calibrated)
}

/// Each phase supplies its actual critical path; class remains table data.
/// A split's fork is priced by D_item. Without calibrated constants every
/// modeled phase runs serially.
pub(super) fn decide<D: DenseRecouplingScalar, F: Fn(usize) -> f64>(
    pricing: &Place<'_>,
    constants: Option<&Constants>,
    jobs: usize,
    working_set: u128,
    traffic: u128,
    elements: impl FnOnce() -> [f64; CLASSES],
    prepare: impl Fn(&Costs) -> F,
) -> usize {
    let budget = pricing.budget();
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
        *pricing,
        constants,
        std::mem::size_of::<D>(),
        jobs,
        working_set,
        traffic,
        elements,
        prepare,
        |q| constants.item_cost(q),
    )
}

pub(super) use decide as width;

#[allow(clippy::too_many_arguments)]
fn width_with<F: Fn(usize) -> f64>(
    place: Place<'_>,
    constants: &Constants,
    bytes: usize,
    jobs: usize,
    working_set: u128,
    traffic: u128,
    elements: impl FnOnce() -> [f64; CLASSES],
    prepare: impl Fn(&Costs) -> F,
    dispatch: impl Fn(usize) -> f64,
) -> usize {
    let budget = place.budget();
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
    MovementPhase {
        jobs,
        traffic,
        phase,
        dispatch: &dispatch,
        bandwidth: &bandwidth,
    }
    .grant(place, budget)[0]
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
