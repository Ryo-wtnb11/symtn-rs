use super::*;

/// One lane's typed scratch per scalar, set up once with the lane.
#[derive(Default)]
pub(crate) struct TypedScratch {
    pub(super) f32: ScalarScratch<f32>,
    pub(super) f64: ScalarScratch<f64>,
    pub(super) c32: ScalarScratch<Complex32>,
    pub(super) c64: ScalarScratch<Complex64>,
}

/// One scalar's lane scratch: zero-filled values and real spectrum, and an
/// empty Householder coefficient `Vec` whose capacity covers every block of
/// the lane.
#[derive(Default)]
pub(crate) struct ScalarScratch<T: Scalar> {
    values: Vec<T>,
    spectrum: Vec<<T as Element>::Spectrum>,
    coeff: Vec<T>,
}

impl<T: Scalar> ScalarScratch<T> {
    fn new(values: usize, spectrum: usize, coeff: usize) -> Self {
        Self {
            values: vec![T::ZERO; values],
            spectrum: vec![Default::default(); spectrum],
            coeff: Vec::with_capacity(coeff),
        }
    }
}

/// One destination lane: its blocks' largest needs, the count of its blocks
/// still to run and, from its first block's run to its last, its buffers.
///
/// Why the buffers are not built in [`BlockOp::lane`]: that runs on the
/// caller before the fork, so every lane's setup and release would be serial
/// there while their pages still fault on the lane threads. The lane's own
/// thread builds them in its first block's run and frees them after its
/// last; a panic drops whatever remains through `Drop`.
pub(crate) struct IntoLane {
    needs: Needs,
    remaining: usize,
    buffers: Option<LaneBuffers>,
}

/// One lane's provider workspace and typed scratch: the largest need of the
/// lane's blocks, allocated once before its first block.
pub(crate) struct LaneBuffers {
    workspace: Vec<MaybeUninit<u8>>,
    typed: TypedScratch,
    /// A process-unique id of this lane setup.
    #[cfg(test)]
    id: usize,
    /// The allocation calls of this lane's buffer setup.
    #[cfg(test)]
    setup_allocs: Option<u64>,
    /// The thread that set the buffers up.
    #[cfg(test)]
    thread: std::thread::ThreadId,
}

/// Records which thread frees each lane setup's buffers.
#[cfg(test)]
impl Drop for LaneBuffers {
    fn drop(&mut self) {
        owners::released(self.id);
    }
}

/// The largest workspace bytes and typed scratch elements (per scalar, in
/// [`TypedScratch`] field order) of one lane's blocks.
#[derive(Default)]
struct Needs {
    bytes: usize,
    typed: [usize; 4],
    spectrum: [usize; 4],
    coeff: [usize; 4],
}

/// One block of a destination batch: its validated input, its signed
/// strides, its destination, its resolved product plans, a plan resolution
/// or workspace query that failed before its solve, and, once run, its
/// outcome.
pub(crate) struct IntoJob<'a, 'd, 'w> {
    pub(super) input: DenseRead<'a>,
    pub(super) strides: StrideVec,
    pub(super) dest: &'d mut FactorDest<'w>,
    pub(super) plans: Plans,
    pub(super) sizing: Option<DenseError>,
    /// The gauge the solved block is brought to on its lane.
    pub(super) gauge: Option<factor_gauge::Kind>,
    pub(super) outcome: Option<Result<(), FactorFailure>>,
    /// The id, workspace length and setup thread of the lane setup this
    /// block ran with, and the thread of its solve.
    #[cfg(test)]
    pub(super) lane_seen: Option<(usize, usize, std::thread::ThreadId, std::thread::ThreadId)>,
}

/// Factorization `F` of each block into its destination on the lane driver.
pub(super) struct IntoBlocks<'a, 'd, 'w, F>(pub(super) PhantomData<IntoMarker<'a, 'd, 'w, F>>);

/// [`IntoBlocks`]' variance and auto-trait marker.
type IntoMarker<'a, 'd, 'w, F> = fn() -> (&'a (), &'d (), &'w (), F);

impl<'a, 'd, 'w: 'd, F: FactorInto> BlockOp for IntoBlocks<'a, 'd, 'w, F> {
    type Job = IntoJob<'a, 'd, 'w>;
    const ENTRY: Entry = Entry::Linalg;
    const KIND: OpKind = OpKind::Factorization;
    const LABEL: &'static str = F::ENTRY;
    type Lane = IntoLane;
    const DIVISIBLE: bool = true;

    fn parts(&self, _: usize, job: &Self::Job, _: &Exec<'_>, _: usize) -> usize {
        cut::axis::<F>(job).map_or(1, |axis| job.input.shape()[axis])
    }

    fn run_cut(
        &self,
        exec: &mut Exec<'_>,
        jobs: &mut [Self::Job],
        pieces: &[usize],
        tables: &mut LaneTables,
    ) -> tenferro_tensor::Result<lanes::Outcome<DenseError>> {
        cut::run::<F>(exec, jobs, pieces, tables)
    }

    fn lane(&self, jobs: &mut LaneMembers<'_, Self::Job>, exec: &Exec<'_>) -> IntoLane {
        let mut needs = Needs::default();
        let mut remaining = 0;
        jobs(&mut |job| {
            remaining += 1;
            if let Err(error) =
                needs_of::<F>(job.input, job.dest.placement(), job.gauge, exec, &mut needs)
            {
                job.sizing = Some(error);
            }
        });
        IntoLane {
            needs,
            remaining,
            buffers: None,
        }
    }

    fn work(&self, _: usize, job: &Self::Job) -> f64 {
        work::<F>(job.input)
    }

    fn serial(&self, _: usize, job: &Self::Job, model: &WorkModel, work: f64) -> Duration {
        match stages::<F>(job, model, None) {
            Some(stages) => stages
                .iter()
                .fold(Duration::ZERO, |sum, &(time, _)| sum.saturating_add(time)),
            None => driver::cost(OpKind::Factorization, work, model),
        }
    }

    fn modeled(&self, _: usize, job: &Self::Job) -> bool {
        single_item::<F>(job.input).is_some()
    }

    fn grant(
        &self,
        _: usize,
        job: &Self::Job,
        exec: &Exec<'_>,
        budget: usize,
        _: Duration,
    ) -> Grant {
        match stages::<F>(job, &exec.batch_policy().model, Some((exec, budget, None))) {
            Some(stages) => stages.map(|(_, width)| width),
            None => cost::single(
                single_item::<F>(job.input).map_or(1, |item| grant(exec, budget, item)),
            ),
        }
    }

    // Only the factorization stage has a profile: a product's grant ends in
    // tcontract's one-item decision, queried at each width.
    fn grant_row(
        &self,
        _: usize,
        job: &Self::Job,
        exec: &Exec<'_>,
        _: Duration,
        row: &mut [Grant],
        scratch: &mut Vec<NonZeroUsize>,
    ) {
        let Some(factorization) = factorization_item::<F>(job) else {
            return single_row(exec, single_item::<F>(job.input), row, scratch);
        };
        grant_row(exec, factorization, row, scratch);
        let model = &exec.batch_policy().model;
        for (budget, cell) in (1..).zip(row) {
            if let Some(stages) = stages::<F>(job, model, Some((exec, budget, Some(cell[0])))) {
                *cell = stages.map(|(_, width)| width);
            }
        }
    }

    fn item(
        &self,
        _: usize,
        job: &Self::Job,
        exec: &Exec<'_>,
        serial: Duration,
        grant: Grant,
    ) -> Duration {
        match stages::<F>(job, &exec.batch_policy().model, None) {
            Some(stages) => {
                stages
                    .iter()
                    .zip(grant)
                    .fold(Duration::ZERO, |sum, (&(time, _), width)| {
                        sum.saturating_add(cost::item_time(cost::Place::Exec(exec), time, width))
                    })
            }
            None => cost::item_time(cost::Place::Exec(exec), serial, grant[0]),
        }
    }

    // A composite job's stages are a function of its op, its scalar, its
    // extents and whether its plans resolved, given the context: its
    // estimates, product geometries and plans (a plan is a pure function of
    // scalar and geometry).
    fn grant_key(&self, _: usize, job: &Self::Job) -> GrantKey {
        match (F::COMPOSITE, job.input.shape()) {
            (0, _) | (_, [] | [_]) => item_key(single_item::<F>(job.input)),
            (op, &[m, n, ..]) => {
                let complete =
                    u64::from(job.plans.iter().flatten().count() == products::<F>([m, n]));
                [
                    m as u64,
                    n as u64,
                    (op << 3) | (dtype_tag(job.input) << 1) | complete,
                    0,
                ]
            }
        }
    }

    // A block's error is its own outcome, not the driver's: the caller
    // delivers every block's outcome in input order.
    fn run(
        &self,
        _: usize,
        job: &mut Self::Job,
        into: &mut IntoLane,
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let needs = &into.needs;
        let lane = into.buffers.get_or_insert_with(|| LaneBuffers::new(needs));
        #[cfg(test)]
        {
            job.lane_seen = Some((
                lane.id,
                lane.workspace.len(),
                lane.thread,
                std::thread::current().id(),
            ));
        }
        let sizing = job.sizing.take();
        #[cfg(test)]
        let (setup, id, input) = (lane.setup_allocs, lane.id, owners::address(job.input));
        let plans = &job.plans;
        let gauge = job.gauge;
        let solve = || match job.input {
            DenseRead::F32(view) => factor_into_typed::<F, _>(
                view,
                &job.strides,
                job.dest,
                plans,
                sizing,
                gauge,
                lane,
                &mut exec,
            ),
            DenseRead::F64(view) => factor_into_typed::<F, _>(
                view,
                &job.strides,
                job.dest,
                plans,
                sizing,
                gauge,
                lane,
                &mut exec,
            ),
            DenseRead::C32(view) => factor_into_typed::<F, _>(
                view,
                &job.strides,
                job.dest,
                plans,
                sizing,
                gauge,
                lane,
                &mut exec,
            ),
            DenseRead::C64(view) => factor_into_typed::<F, _>(
                view,
                &job.strides,
                job.dest,
                plans,
                sizing,
                gauge,
                lane,
                &mut exec,
            ),
            _ => unreachable!("preflight admits the provider's dtypes only"),
        };
        #[cfg(test)]
        let outcome = {
            let (outcome, solve_allocs) = owners::measured(solve);
            owners::record(input, id, setup, solve_allocs, owners::take_products());
            outcome
        };
        #[cfg(not(test))]
        let outcome = solve();
        job.outcome = Some(outcome);
        into.remaining = into.remaining.saturating_sub(1);
        if into.remaining == 0 {
            into.buffers = None;
        }
        Ok(())
    }
}

impl LaneBuffers {
    /// Allocates one lane's buffers at its blocks' largest `needs`.
    fn new(needs: &Needs) -> Self {
        let build = || {
            (
                vec![MaybeUninit::uninit(); needs.bytes],
                TypedScratch {
                    f32: ScalarScratch::new(needs.typed[0], needs.spectrum[0], needs.coeff[0]),
                    f64: ScalarScratch::new(needs.typed[1], needs.spectrum[1], needs.coeff[1]),
                    c32: ScalarScratch::new(needs.typed[2], needs.spectrum[2], needs.coeff[2]),
                    c64: ScalarScratch::new(needs.typed[3], needs.spectrum[3], needs.coeff[3]),
                },
            )
        };
        #[cfg(test)]
        let ((workspace, typed), setup_allocs) = owners::measured(build);
        #[cfg(not(test))]
        let (workspace, typed) = build();
        LaneBuffers {
            workspace,
            typed,
            #[cfg(test)]
            id: {
                static SETUPS: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(1);
                SETUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            #[cfg(test)]
            setup_allocs,
            #[cfg(test)]
            thread: std::thread::current().id(),
        }
    }
}

/// Folds `input`'s workspace and typed scratch into `needs` at the lane's
/// context `exec`. An input whose rank, squareness or extents the solve
/// refuses or skips needs nothing; a failed workspace query is that input's
/// own outcome.
fn needs_of<F: FactorInto>(
    input: DenseRead<'_>,
    placement: FactorPlacement,
    gauge: Option<factor_gauge::Kind>,
    exec: &Exec<'_>,
    needs: &mut Needs,
) -> Result<(), DenseError> {
    fn of<F: FactorInto, T: Scalar>(
        shape: &[usize],
        placement: FactorPlacement,
        gauge: Option<factor_gauge::Kind>,
        exec: &Exec<'_>,
        slot: usize,
        needs: &mut Needs,
    ) -> Result<(), DenseError> {
        let Some((dims @ [m, n], items)) = solvable::<F>(shape) else {
            return Ok(());
        };
        let bytes =
            F::workspace::<T>(dims, items, exec).map_err(|err| F::provider_failure(err, shape))?;
        needs.bytes = needs.bytes.max(bytes);
        let gauge = gauge.map_or(0, |kind| factor_gauge::multipliers_len(kind, m, n));
        needs.typed[slot] =
            needs.typed[slot].max(F::scratch_len::<T>(dims, items, placement) + gauge);
        needs.spectrum[slot] = needs.spectrum[slot].max(F::spectrum_len(dims, items));
        needs.coeff[slot] = needs.coeff[slot].max(F::coeff_len(dims, items));
        Ok(())
    }
    match input {
        DenseRead::F32(view) => of::<F, f32>(view.shape(), placement, gauge, exec, 0, needs),
        DenseRead::F64(view) => of::<F, f64>(view.shape(), placement, gauge, exec, 1, needs),
        DenseRead::C32(view) => of::<F, Complex32>(view.shape(), placement, gauge, exec, 2, needs),
        DenseRead::C64(view) => of::<F, Complex64>(view.shape(), placement, gauge, exec, 3, needs),
        _ => Ok(()),
    }
}

/// [`factor_typed`]'s checks in the same order (rank, square, the op's own
/// admission, the empty-extent shortcut, layout), then the failed plan
/// resolution or workspace query, or the destination job on the lane's
/// buffers; every failure but the job's output check is
/// [`FactorFailure::Solver`].
#[allow(clippy::too_many_arguments)]
fn factor_into_typed<F: FactorInto, T: Scalar>(
    view: DenseView<'_, T>,
    strides: &[isize],
    dest: &mut FactorDest<'_>,
    plans: &Plans,
    sizing: Option<DenseError>,
    gauge: Option<factor_gauge::Kind>,
    lane: &mut LaneBuffers,
    exec: &mut Exec<'_>,
) -> Result<(), FactorFailure> {
    let shape = view.shape();
    let op = F::validation(shape);
    let [m, n, batch @ ..] = shape else {
        return Err(FactorFailure::Solver(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::rank_mismatch(op, 2, shape.len()),
        )));
    };
    if F::SQUARE && m != n {
        return Err(FactorFailure::Solver(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::shape_mismatch(op, vec![*m], vec![*n]),
        )));
    }
    F::admit([*m, *n]).map_err(FactorFailure::Solver)?;
    if shape.contains(&0) {
        F::empty_into::<T>([*m, *n], &mut dest.outputs);
        return Ok(());
    }
    // A nonempty view's element count fits, so its batch product does.
    let items = batch.iter().product::<usize>();
    with_provider_read::<F, T, _>(view, strides, |raw| {
        if let Some(error) = sizing {
            return Ok(Err(FactorFailure::Solver(error)));
        }
        let placement = dest.placement();
        let scratch = T::scratch(&mut lane.typed);
        let factor_len = F::scratch_len::<T>([*m, *n], items, placement);
        let (values, multipliers) = scratch.values.split_at_mut(factor_len);
        let solved = F::factor_into::<T>(
            raw,
            [*m, *n],
            items,
            dest,
            &mut lane.workspace,
            values,
            &mut scratch.spectrum,
            &mut scratch.coeff,
            plans,
            exec,
        );
        // The gauge runs on the lane that solved the block, on its team.
        if let (Ok(()), Some(kind)) = (&solved, gauge) {
            factor_gauge::gauge_into::<T>(
                kind,
                &mut dest.outputs,
                multipliers,
                &mut Sweep::Team(&mut *exec),
            );
        }
        Ok(solved.map_err(|error| error.into_failure::<F>(shape)))
    })
    .map_err(FactorFailure::Solver)?
}

/// The destination batch's dispatch; the caller validated `dests`.
pub(crate) fn factorize_into(
    engine: &mut dyn tenferro_tensor::Engine,
    op: crate::DenseFactorization,
    inputs: &[DenseRead<'_>],
    dests: &mut [FactorDest<'_>],
    sink: &mut FactorSink<'_>,
) -> Result<(), DenseError> {
    use crate::DenseFactorization as Op;
    match op {
        Op::Svd => factorize_into_batch::<Svd>(engine, op, inputs, dests, sink),
        Op::SvdFull => factorize_into_batch::<SvdFull>(engine, op, inputs, dests, sink),
        Op::Qr => factorize_into_batch::<Qr>(engine, op, inputs, dests, sink),
        Op::Eigh => factorize_into_batch::<Eigh>(engine, op, inputs, dests, sink),
        Op::Lq => factorize_into_batch::<Lq>(engine, op, inputs, dests, sink),
        Op::QrFull => factorize_into_batch::<QrFull>(engine, op, inputs, dests, sink),
        Op::QrNull => factorize_into_batch::<QrNull>(engine, op, inputs, dests, sink),
        Op::LeftPolar => factorize_into_batch::<Polar<true>>(engine, op, inputs, dests, sink),
        Op::RightPolar => factorize_into_batch::<Polar<false>>(engine, op, inputs, dests, sink),
        Op::ExpViaEigh => factorize_into_batch::<ExpViaEigh>(engine, op, inputs, dests, sink),
        Op::ExpViaPade => factorize_into_batch::<ExpViaPade>(engine, op, inputs, dests, sink),
        Op::Inv => factorize_into_batch::<Inv>(engine, op, inputs, dests, sink),
        Op::Solve => factorize_into_batch::<Solve>(engine, op, inputs, dests, sink),
        Op::EighVals => factorize_into_batch::<EighVals>(engine, op, inputs, dests, sink),
        Op::SvdVals => factorize_into_batch::<SvdVals>(engine, op, inputs, dests, sink),
        Op::Eig => factorize_into_batch::<Eig>(engine, op, inputs, dests, sink),
        Op::EigVals => factorize_into_batch::<EigVals>(engine, op, inputs, dests, sink),
    }
}

fn factorize_into_batch<F: FactorInto>(
    engine: &mut dyn tenferro_tensor::Engine,
    op: crate::DenseFactorization,
    inputs: &[DenseRead<'_>],
    dests: &mut [FactorDest<'_>],
    sink: &mut FactorSink<'_>,
) -> Result<(), DenseError> {
    with_cpu_engine(engine, |cpu| {
        batch_into_on::<F>(cpu, op, inputs, dests, sink)
    })
    .unwrap_or_else(|| {
        Err(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::unsupported(F::ENTRY, NOT_A_CPU_ENGINE),
        ))
    })
}

/// [`batch_on`] into destinations: the same preflight, admission, lanes and
/// ordered post-join delivery, with each block's outcome kept as
/// `Result<(), FactorFailure>` instead of its factors.
fn batch_into_on<F: FactorInto>(
    cpu: &mut CpuEngine,
    op: crate::DenseFactorization,
    inputs: &[DenseRead<'_>],
    dests: &mut [FactorDest<'_>],
    sink: &mut FactorSink<'_>,
) -> Result<(), DenseError> {
    let mut jobs = Vec::with_capacity(inputs.len());
    let mut slots = dests.iter_mut();
    let mut refused = None;
    for (&input, dest) in inputs.iter().zip(&mut slots) {
        match preflight::<F>(input) {
            Ok(strides) => jobs.push(IntoJob {
                input,
                strides,
                gauge: factor_gauge::kind(op, dest.placement(), dest.gauge()),
                dest,
                plans: [None, None],
                sizing: None,
                outcome: None,
                #[cfg(test)]
                lane_seen: None,
            }),
            Err(error) => {
                refused = Some((error, dest));
                break;
            }
        }
    }
    resolve_plans::<F>(&mut jobs, cpu.num_threads() == 1);
    if !jobs.is_empty() {
        driver::drive(
            cpu,
            &IntoBlocks::<F>(PhantomData),
            &mut jobs,
            &mut LaneTables::default(),
        )?;
    }
    let admitted = jobs.len();
    for (index, job) in jobs.into_iter().enumerate() {
        let outcome = job
            .outcome
            .unwrap_or_else(|| unreachable!("the driver runs every admitted job"));
        sink(index, job.dest, outcome)?;
    }
    match refused {
        Some((error, dest)) => sink(admitted, dest, Err(FactorFailure::Solver(error))),
        None => Ok(()),
    }
}
