use super::*;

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
            source_len: src.required_len(),
            destination_len: dst.required_len(),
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
            InlineSingles::Schedule,
            destination,
            source,
            &writer,
            &mut (),
            &mut Vec::new(),
            &mut [0; 2],
            &mut LeafGate::new(task.layouts().max_wide_elements()),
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
    for (i, w) in ROW_WORKING_SETS[inner].into_iter().enumerate() {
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
pub(super) fn fit_row(
    inner: usize,
    empty: f64,
    low: f64,
    high: f64,
    one: [f64; 3],
    slope: [f64; 3],
) -> Option<Row> {
    let working_sets = ROW_WORKING_SETS[inner];
    let finite = |value: f64| value.is_finite().then_some(value);
    let run: [f64; 3] = core::array::from_fn(|i| finite(slope[i]).map_or(f64::NAN, |r| r.max(0.0)));
    let a = finite(low - empty - (high - low) * (2.0 / 14.0) - run[0])?.max(0.0);
    let element: [f64; 3] =
        core::array::from_fn(|i| (one[i] - empty - a - run[i]) / (working_sets[i] / 16) as f64);
    if !run.iter().all(|r| r.is_finite()) || !element.iter().all(|e| e.is_finite() && *e > 0.0) {
        return None;
    }
    Some(row(inner, a, run, element))
}

/// The online working sets of each inner stride's row samples. Changing
/// them bumps `machine_profile::MOVEMENT_MODEL`.
const ROW_WORKING_SETS: [[usize; 3]; 2] = [ONLINE_WORKING_SETS, [1024, 8192, 65536]];

/// The row of inner stride `inner` from its setup `a` and its per-run and
/// per-element prices at [`ROW_WORKING_SETS`]; past them the reference
/// curve's shape.
pub(super) fn row(inner: usize, a: f64, run: [f64; 3], element: [f64; 3]) -> Row {
    let at = |values: [f64; 3]| core::array::from_fn(|i| (ROW_WORKING_SETS[inner][i], values[i]));
    Row {
        a,
        r: Curve {
            points: CI_ROWS[inner].r.points,
            online: Some(at(run)),
        },
        e: Curve {
            points: CI_ROWS[inner].e.points,
            online: Some(at(element)),
        },
    }
}

/// The widths whose D_item is measured: the chooser's candidates below the
/// budget, then the budget.
pub(super) fn dispatch_ladder(budget: usize) -> impl Iterator<Item = usize> {
    CANDIDATES
        .into_iter()
        .filter(move |&q| (2..budget).contains(&q))
        .chain([budget])
}

/// The widths whose B(q) is measured: the powers of two of
/// [`dispatch_ladder`], then the budget, so only widths the chooser can take
/// are measured. The model reads widths between them by linear
/// interpolation in q.
pub(super) fn bandwidth_ladder(budget: usize) -> impl Iterator<Item = usize> {
    dispatch_ladder(budget).filter(move |&q| q.is_power_of_two() || q == budget)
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

/// The movement split with nothing to do: one job per leaf, no work.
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
/// `Split` of q leaves over the whole token (as the lane fork and the
/// member phase run it), with empty leaves.
fn measure_item_dispatch(exec: &mut lanes::Exec<'_>, constants: &mut Constants) -> bool {
    let mut tables = lanes::SplitTables::default();
    for q in dispatch_ladder(exec.budget()) {
        let mut states = vec![(); q];
        let measured = median_ns(|| {
            let split =
                super::super::lanes::split(q, |_: &mut (), _| Ok::<(), ()>(()), &mut tables);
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

/// The bandwidth fixture's leaves: leaf `job` copies source part `job` into
/// its lane's destination part, serially, and leaves the copy's own time in
/// ns in its job state.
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
    type Job = f64;
    type Lane = (usize, &'f mut [MaybeUninit<f64>]);
    type Error = ();

    fn count(&self) -> usize {
        self.parts
    }

    fn run(
        &self,
        job: usize,
        time: &mut f64,
        lane: &mut Self::Lane,
        exec: lanes::Exec<'_>,
    ) -> Result<(), ()> {
        let at = (job - lane.0) * self.part;
        let destination = lane.1.get_mut(at..at + self.part).ok_or(())?;
        let source = self
            .source
            .get(job * self.part..(job + 1) * self.part)
            .ok_or(())?;
        let start = Instant::now();
        self.fixture
            .run(exec.limit(NonZeroUsize::MIN), source, destination)
            .map_err(|_| ())?;
        // The states of several leaves share a cache line: written only here,
        // after the timed copy.
        *time = start.elapsed().as_secs_f64() * 1e9;
        Ok(())
    }
}

/// Runs per bandwidth point.
const BANDWIDTH_RUNS: usize = 3;

/// B(q) in bytes per ns from the leaf times in ns of [`BANDWIDTH_RUNS`] runs
/// of `bytes` of traffic each, run by run with `q` leaves each: `bytes` over
/// the median run's longest leaf; `None` when that is not finite and positive.
///
/// The model adds the copies' time to D_item(q), which already holds the
/// fork, the spread of the leaves' starts and the join, so a run counts only
/// its longest leaf. Why not the run's whole time less D_item(q): at wide
/// splits the fork takes as long as the copies, and the difference of two
/// such noisy times can be zero or negative.
pub(super) fn fit_bandwidth(bytes: f64, q: usize, leaves: &[f64]) -> Option<f64> {
    let mut longest = [0.0; BANDWIDTH_RUNS];
    for (longest, run) in longest.iter_mut().zip(leaves.chunks_exact(q)) {
        *longest = run.iter().copied().fold(0.0, f64::max);
    }
    longest.sort_by(f64::total_cmp);
    let bandwidth = bytes / longest[BANDWIDTH_RUNS / 2];
    (bandwidth.is_finite() && bandwidth > 0.0).then_some(bandwidth)
}

/// B(q) on the doubling ladder: q serial copy leaves of the movement
/// split over the whole token, timed by the leaves ([`fit_bandwidth`]).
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
        let mut leaves = vec![0.0; BANDWIDTH_RUNS * q];
        for times in leaves.chunks_exact_mut(q) {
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
            let split = super::super::lanes::split(q, |lane, cut| work.cut(lane, cut), &mut tables);
            let ran = lanes::run_native(
                exec.reborrow(),
                &work,
                split,
                times,
                core::slice::from_mut(&mut lane),
            );
            if !matches!(ran, Ok(Ok(()))) {
                return false;
            }
        }
        let bytes = (part * q * pair) as f64;
        let (Some(bandwidth), Some(slot)) = (
            fit_bandwidth(bytes, q, &leaves),
            constants.bandwidth.get_mut(q),
        ) else {
            return false;
        };
        *slot = bandwidth;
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
/// measured ones; `None` is a failed calibration whose retry is parked, so
/// it stays failed. A serial engine keeps none, as it never calibrates.
#[cfg(test)]
pub(in crate::transform_replay) fn install_test_constants(
    engine: &mut dyn Engine,
    ns: Option<f64>,
) {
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
    constants.calibrated = ns.is_finite();
    constants.attempts = CALIBRATION_ATTEMPTS;
    constants.retry_in = u64::MAX;
    symtn_dense::engine_slot::checkin(
        engine,
        constants,
        Constants::retained_bytes,
        Constants::retained_bytes,
        |_, _| {},
    );
}

/// Test support: runs `region`, an operation that opens an `Auto` movement
/// region on `engine`, until the engine's movement calibration has
/// succeeded, at most [`CALIBRATION_ATTEMPTS`] times. An entry still failed
/// after them has its retry parked, so no later region calibrates. A fresh
/// engine has not calibrated, so `region` runs at least once.
///
/// Why: a region that calibrates allocates, forks its dispatch probes on the
/// region's root and gives the constants a fresh generation, so retained
/// decisions rebuild; a test that observes later calls as warm settles
/// first. Why park: a production entry retries a failed calibration on a
/// back-off schedule, which would make such a test's counts depend on host
/// noise; a test that needs a calibrated engine installs its constants or
/// forces a policy instead.
///
/// # Panics
///
/// When `region` opens no calibrating movement region (a serial engine, a
/// forced policy), as the engine then keeps no calibration.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn settle_movement_calibration(
    engine: &mut dyn Engine,
    mut region: impl FnMut(&mut dyn Engine),
) {
    for _ in 0..CALIBRATION_ATTEMPTS {
        if movement_calibration_status(engine) == Some(MovementCalibration::Calibrated) {
            return;
        }
        region(engine);
    }
    let mut constants = symtn_dense::engine_slot::checkout::<Constants>(engine)
        .expect("a movement calibration settles within its attempts");
    if !constants.calibrated {
        constants.retry_in = u64::MAX;
    }
    symtn_dense::engine_slot::checkin(
        engine,
        constants,
        Constants::retained_bytes,
        Constants::retained_bytes,
        |_, _| {},
    );
}

/// Every row once, with fixed sample counts and no deadline; `false` (the
/// calibration fails closed) when any point fails.
pub(super) fn calibrate(exec: &mut lanes::Exec<'_>, constants: &mut Constants) -> bool {
    if !measure_item_dispatch(exec, constants) {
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
