//! The measurement protocol `settle-rounds/3` shared by the hetero benches:
//! every timed window starts from the same defined state, the steady state
//! of the timed call's own repeated load on caches that only that call
//! filled.
//!
//! - **One row per process.** [`run_row`] runs once per process; a bench
//!   selects its row with `--row` and the runner loops over rows. Why not
//!   several rows in one process: process state that no hook clears (the
//!   heap, the engine's extension stores) moved a row by about 4 % with its
//!   position in the process, and a fresh process is the only reset of it.
//! - **Prime**, once per process before the row: [`prime`] settles a
//!   fixed U(1) permute on the CPU engine. Its first movement region
//!   calibrates the engine's movement constants, so no measured call does;
//!   a row whose engine is still uncalibrated after it is refused, as a
//!   failed calibration retries on a back-off inside the timed rounds.
//! - **Cold phase**, per cell in rule order: clear the caches
//!   ([`Hooks::clear`]), settle the cell's call, clear again, time one call
//!   (`cold_us`).
//! - **Warm phase**, [`ROUNDS`] times over the cells in rule order: clear
//!   the caches, settle the cell's call, reset the transfer counters, then
//!   the timed window starts at once and runs until `min_reps` and either
//!   `max_reps` or the budget.
//! - Per cell: `median_us` is the median of the round medians, `min_us` the
//!   minimum over all rounds, `reps` the total; `round_lo_us`/`round_hi_us`
//!   are the smallest and largest round median; bytes are per warm call.
//!   Diagnostics ([`DIAGNOSTICS`], [`diagnostics`]): the round medians in
//!   round order and the minor page faults of each round's window (Linux
//!   `/proc/self/stat`; empty where that file does not exist).
//!
//! To settle is to run the call back to back, untimed, for [`SETTLE`] and
//! at least [`SETTLE_MIN_CALLS`] calls. Why the call's own load and not an
//! idle or a fixed preload: the team's park state and the host's clock and
//! idle states relax on unobservable time constants, so only a state the
//! rule itself sustains is the same whatever ran before; it is also the
//! state a repeated same-shape workload runs in.
//!
//! Why a clear before every settle: the caches hold state that the first
//! caller decides and later callers inherit. A network plan-cache entry is
//! keyed by topology only, so the cells of a row (rules, and the full
//! fixture and its degeneracy-1 twin) share one entry; its contraction order
//! is searched at the dims of the first call after a clear and then kept,
//! and its idle workspaces are admitted first come into one byte budget per
//! runtime. Without the clear, a cell runs the order and the workspace
//! admission of whichever cell used the entry before it. After the clear
//! the settle's first call plans at the cell's own dims and only the cell's
//! own workspaces are parked, so the window measures that cell alone.
//!
//! [`run_row`] is the only place that orders settle, clear, cold call and
//! windows. Results without the `protocol=` header line are not comparable
//! with results that have it.
#![allow(dead_code)]

use std::{
    hint::black_box,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use symtn::expert::{
    machine_profile_status, movement_calibration_status, MachineProfileStatus, MachineProfileTable,
    MovementCalibration,
};
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, GradedSpace, Runtime, TensorMap};

pub const PROTOCOL: &str = "settle-rounds/3";
pub const SETTLE: Duration = Duration::from_millis(1000);
pub const SETTLE_MIN_CALLS: usize = 3;
pub const ROUNDS: usize = 3;

/// One round's window: `min_reps` calls, then more until `max_reps` or
/// `budget`.
pub struct Limits {
    pub min_reps: usize,
    pub max_reps: usize,
    pub budget: Duration,
}

/// One call of a cell: the operation and its completion barrier; pushes
/// one timing in µs per column (see [`timed`]).
pub type Call<'a, C> = Box<dyn FnMut(&mut C, &mut Vec<f64>) + 'a>;

/// The engine-side steps the protocol cannot name: the cache clear before
/// every settle and before the cold call (every cache a call fills and a
/// later call reads: structure caches, and a network plan cache with its
/// idle workspaces), and the transfer counters around a window (`[h2d, d2h]`
/// bytes).
pub struct Hooks<C> {
    pub clear: fn(&mut C),
    pub window_start: fn(),
    pub window_end: fn() -> [u64; 2],
}

/// The validation-only cell order inside a row.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RuleOrder {
    Forward,
    Reverse,
}

impl RuleOrder {
    pub fn parse(raw: &str) -> Self {
        match raw {
            "forward" => Self::Forward,
            "reverse" => Self::Reverse,
            _ => panic!("--rule-order is forward or reverse"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Reverse => "reverse",
        }
    }
}

pub struct Stats {
    pub median_us: f64,
    pub min_us: f64,
    pub reps: usize,
    pub round_lo_us: f64,
    pub round_hi_us: f64,
    /// The round medians in round order.
    pub rounds_us: Vec<f64>,
}

/// One cell's result: the cold call and the warm statistics per column.
pub struct Cell {
    pub cold_us: Vec<f64>,
    pub columns: Vec<Stats>,
    /// `[h2d, d2h]` bytes per warm call.
    pub bytes: [u64; 2],
    /// Minor page faults of each round's window, in round order.
    pub minflt: Vec<Option<u64>>,
}

/// The diagnostic CSV columns, appended after a bench's own columns.
pub const DIAGNOSTICS: &str = "round1_us,round2_us,round3_us,minflt1,minflt2,minflt3";
const _: () = assert!(ROUNDS == 3, "DIAGNOSTICS names three rounds");

/// `stats`'s round medians and `cell`'s window faults as [`DIAGNOSTICS`]
/// fields, with a leading comma.
pub fn diagnostics(stats: &Stats, cell: &Cell) -> String {
    let mut out = String::new();
    for us in &stats.rounds_us {
        out += &format!(",{us:.1}");
    }
    for faults in &cell.minflt {
        out += &faults.map_or(",".into(), |n| format!(",{n}"));
    }
    out
}

/// This process's minor page faults so far: field 10 of `/proc/self/stat`,
/// counted after the parenthesised command name, which may hold spaces.
fn minflt() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    stat.rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(7)?
        .parse()
        .ok()
}

/// Times `op` followed by `barrier`; the output is dropped after the clock
/// is read.
pub fn timed<C, T>(ctx: &mut C, op: impl FnOnce(&mut C) -> T, barrier: impl FnOnce(&mut C)) -> f64 {
    let start = Instant::now();
    let output = op(ctx);
    barrier(ctx);
    let us = start.elapsed().as_secs_f64() * 1e6;
    drop(black_box(output));
    us
}

fn settle<C>(ctx: &mut C, call: &mut Call<'_, C>, out: &mut Vec<f64>) {
    let start = Instant::now();
    let mut calls = 0;
    while calls < SETTLE_MIN_CALLS || start.elapsed() < SETTLE {
        out.clear();
        call(ctx, out);
        calls += 1;
    }
}

/// Process start: settles the fixed primer, a nonidentity permute of a
/// three-block U(1) tensor on `cpu`. On a team engine under the `Auto`
/// policy its transform replay opens a movement region, which calibrates
/// the engine's pending movement constants. A failed calibration is retried
/// on a back-off (regions 2, 3, 6, 11, 20, ...), so a retry can land inside
/// a timed round: [`movement`] reports such an engine as `failed` and
/// [`run_row`] refuses its row.
pub fn prime(cpu: &mut CpuEngine) {
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::try_new(
        rule,
        [(-1, 5), (0, 6), (1, 4)].map(|(q, d)| (U1Irrep::new(q).unwrap(), d)),
    )
    .unwrap();
    let x =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v], 11)
            .unwrap();
    let mut primer: Call<'_, CpuEngine> = Box::new(|cpu, out| {
        out.push(timed(
            cpu,
            |cpu| x.permute(cpu, &[2, 0], &[1]).unwrap(),
            |_| {},
        ));
    });
    settle(cpu, &mut primer, &mut Vec::new());
}

/// Where `cpu`'s movement constants come from: `online`, `profile`, or
/// `none` on an engine the movement model does not price; `failed` or
/// `pending` when the engine holds no calibrated constants after [`prime`],
/// so its measured calls would run serial transforms or calibrate, and
/// [`run_row`] then refuses the row.
pub fn movement(cpu: &mut CpuEngine) -> &'static str {
    let uncalibrated = match movement_calibration_status(cpu) {
        Some(MovementCalibration::Failed { .. }) => Some("failed"),
        Some(MovementCalibration::Pending) => Some("pending"),
        _ => None,
    };
    if let Some(state) = uncalibrated {
        MOVEMENT_UNCALIBRATED.store(true, Ordering::Relaxed);
        return state;
    }
    machine_profile_status(cpu)
        .into_iter()
        .find(|(table, _)| *table == MachineProfileTable::Movement)
        .map_or("none", |(_, status)| match status {
            MachineProfileStatus::Profile { .. } => "profile",
            _ => "online",
        })
}

static MOVEMENT_UNCALIBRATED: AtomicBool = AtomicBool::new(false);

/// The CPUs the process may run on; a bench refuses more threads, whose
/// members would wait with a throttled spin budget.
pub fn affinity_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The first CSV comment line; `row` is the process's one row.
pub fn header(order: RuleOrder, movement: &str, affinity_cpus: usize, row: &str) -> String {
    format!(
        "# protocol={PROTOCOL} settle_ms={} settle_min_calls={SETTLE_MIN_CALLS} rounds={ROUNDS} \
         rule_order={} movement={movement} affinity_cpus={affinity_cpus} row={row}",
        SETTLE.as_millis(),
        order.name(),
    )
}

static ROW_RAN: AtomicBool = AtomicBool::new(false);

/// Whether this process has run its row; a bench whose `--row` matched
/// nothing refuses to exit cleanly.
pub fn row_ran() -> bool {
    ROW_RAN.load(Ordering::Relaxed)
}

/// One row: the cold phase, then [`ROUNDS`] warm rounds, cells in `order`.
/// Results are in the input order of `cells`. Panics on a second row in the
/// process.
pub fn run_row<C>(
    ctx: &mut C,
    limits: &Limits,
    hooks: &Hooks<C>,
    order: RuleOrder,
    cells: &mut [Call<'_, C>],
) -> Vec<Cell> {
    assert!(
        !ROW_RAN.swap(true, Ordering::Relaxed),
        "{PROTOCOL} measures one row per process"
    );
    assert!(
        !MOVEMENT_UNCALIBRATED.load(Ordering::Relaxed),
        "{PROTOCOL} refuses a row whose engine's movement calibration did not succeed in prime"
    );
    let n = cells.len();
    let sequence: Vec<usize> = match order {
        RuleOrder::Forward => (0..n).collect(),
        RuleOrder::Reverse => (0..n).rev().collect(),
    };
    let mut out = Vec::new();
    let mut cold = vec![Vec::new(); n];
    for &i in &sequence {
        (hooks.clear)(ctx);
        settle(ctx, &mut cells[i], &mut out);
        (hooks.clear)(ctx);
        out.clear();
        cells[i](ctx, &mut out);
        cold[i] = out.clone();
    }
    // `rounds[i][r][column]`: the samples of cell `i` in round `r`.
    let mut rounds: Vec<Vec<Vec<Vec<f64>>>> = vec![Vec::with_capacity(ROUNDS); n];
    let mut moved = vec![[0u64; 2]; n];
    let mut faults = vec![Vec::with_capacity(ROUNDS); n];
    for _ in 0..ROUNDS {
        for &i in &sequence {
            let mut samples = vec![Vec::with_capacity(limits.max_reps); cold[i].len()];
            (hooks.clear)(ctx);
            settle(ctx, &mut cells[i], &mut out);
            (hooks.window_start)();
            let faults_before = minflt();
            let window = Instant::now();
            let mut reps = 0;
            while reps < limits.min_reps
                || (reps < limits.max_reps && window.elapsed() < limits.budget)
            {
                out.clear();
                cells[i](ctx, &mut out);
                for (column, &us) in samples.iter_mut().zip(&out) {
                    column.push(us);
                }
                reps += 1;
            }
            let faults_after = minflt();
            let [h2d, d2h] = (hooks.window_end)();
            faults[i].push(faults_before.zip(faults_after).map(|(a, b)| b - a));
            moved[i][0] += h2d;
            moved[i][1] += d2h;
            rounds[i].push(samples);
        }
    }
    cold.into_iter()
        .zip(rounds)
        .zip(moved)
        .zip(faults)
        .map(|(((cold_us, mut rounds), moved), minflt)| {
            let columns = (0..cold_us.len())
                .map(|c| stats(rounds.iter_mut().map(|round| &mut round[c])))
                .collect::<Vec<_>>();
            let reps = columns.first().map_or(0, |s: &Stats| s.reps).max(1) as u64;
            Cell {
                cold_us,
                columns,
                bytes: moved.map(|b| b / reps),
                minflt,
            }
        })
        .collect()
}

fn stats<'a>(rounds: impl Iterator<Item = &'a mut Vec<f64>>) -> Stats {
    let mut medians = Vec::with_capacity(ROUNDS);
    let (mut min_us, mut reps) = (f64::INFINITY, 0);
    for samples in rounds {
        samples.sort_by(f64::total_cmp);
        medians.push(samples[samples.len() / 2]);
        min_us = min_us.min(samples[0]);
        reps += samples.len();
    }
    let rounds_us = medians.clone();
    medians.sort_by(f64::total_cmp);
    Stats {
        rounds_us,
        median_us: medians[medians.len() / 2],
        min_us,
        reps,
        round_lo_us: medians[0],
        round_hi_us: medians[medians.len() - 1],
    }
}
