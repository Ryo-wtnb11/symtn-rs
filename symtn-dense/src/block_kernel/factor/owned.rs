use super::*;

/// One block: its validated input, its signed strides and, once run, its
/// own outcome (factors or that block's error).
pub(crate) struct Job<'a> {
    pub(super) input: DenseRead<'a>,
    pub(super) strides: StrideVec,
    pub(super) outcome: Option<Result<Vec<DenseTensor>, DenseError>>,
}

/// Factorization `F` of each block on the lane driver.
pub(super) struct Blocks<'a, F>(pub(super) PhantomData<fn() -> (&'a (), F)>);

impl<'a, F: Factor> BlockOp for Blocks<'a, F> {
    type Job = Job<'a>;
    const ENTRY: Entry = Entry::Linalg;
    const KIND: OpKind = OpKind::Factorization;
    const LABEL: &'static str = F::ENTRY;
    type Lane = ();

    fn lane(&self, _: &mut LaneMembers<'_, Job<'a>>, _: &Exec<'_>) {}

    fn work(&self, _: usize, job: &Job<'a>) -> f64 {
        work::<F>(job.input)
    }

    fn modeled(&self, _: usize, job: &Job<'a>) -> bool {
        single_item::<F>(job.input).is_some()
    }

    fn grant(&self, _: usize, job: &Job<'a>, exec: &Exec<'_>, budget: usize, _: Duration) -> Grant {
        cost::single(single_item::<F>(job.input).map_or(1, |item| grant(exec, budget, item)))
    }

    fn grant_row(
        &self,
        _: usize,
        job: &Job<'a>,
        exec: &Exec<'_>,
        _: Duration,
        row: &mut [Grant],
        scratch: &mut Vec<NonZeroUsize>,
    ) {
        single_row(exec, single_item::<F>(job.input), row, scratch);
    }

    fn grant_key(&self, _: usize, job: &Job<'a>) -> GrantKey {
        item_key(single_item::<F>(job.input))
    }

    // A block's error is its own outcome, not the driver's: the caller
    // delivers every block's outcome in input order.
    fn run(
        &self,
        _: usize,
        job: &mut Job<'a>,
        (): &mut (),
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        job.outcome = Some(factor::<F>(job.input, &job.strides, &mut exec));
        Ok(())
    }
}

/// The batch's outcome sink (see [`crate::DenseExecutor::factorize_batch`]).
pub(crate) type Sink<'s> =
    dyn FnMut(usize, Result<Vec<DenseTensor>, DenseError>) -> Result<(), DenseError> + 's;

/// Factorization `F` of every input, delivering each input's outcome to
/// `sink` in input order exactly as tenferro's per-matrix entry (`svd`,
/// `qr`, `eigh`, `eigvalsh`, `svdvals`, `eig`, `eigvals`) returns it; LQ,
/// which has no per-matrix entry, reports the QR entry's errors.
///
/// Checks run in the per-matrix entry's order: the engine kind, then per
/// input the view and the dtype (before the engine is entered), then rank,
/// layout and the factorization (inside it). The first input that fails a
/// pre-entry check is delivered after every input before it; inputs above it
/// are not run. A refused engine entry is returned with no outcome
/// delivered.
pub(crate) fn factorize_batch<F: Factor>(
    engine: &mut dyn tenferro_tensor::Engine,
    inputs: &[DenseRead<'_>],
    sink: &mut Sink<'_>,
) -> Result<(), DenseError> {
    with_cpu_engine(engine, |cpu| batch_on::<F>(cpu, inputs, sink)).unwrap_or_else(|| {
        Err(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::unsupported(F::ENTRY, NOT_A_CPU_ENGINE),
        ))
    })
}

/// [`factorize_batch`] of the factorization `op` names.
pub(crate) fn factorize(
    engine: &mut dyn tenferro_tensor::Engine,
    op: crate::DenseFactorization,
    inputs: &[DenseRead<'_>],
    sink: &mut Sink<'_>,
) -> Result<(), DenseError> {
    use crate::DenseFactorization as Op;
    match op {
        Op::Svd => factorize_batch::<Svd>(engine, inputs, sink),
        Op::SvdFull => factorize_batch::<SvdFull>(engine, inputs, sink),
        Op::Qr => factorize_batch::<Qr>(engine, inputs, sink),
        Op::Eigh => factorize_batch::<Eigh>(engine, inputs, sink),
        Op::EighVals => factorize_batch::<EighVals>(engine, inputs, sink),
        Op::SvdVals => factorize_batch::<SvdVals>(engine, inputs, sink),
        Op::Eig => factorize_batch::<Eig>(engine, inputs, sink),
        Op::EigVals => factorize_batch::<EigVals>(engine, inputs, sink),
        Op::Lq => factorize_batch::<Lq>(engine, inputs, sink),
        Op::QrFull => factorize_batch::<QrFull>(engine, inputs, sink),
        Op::QrNull => factorize_batch::<QrNull>(engine, inputs, sink),
        Op::LeftPolar | Op::RightPolar | Op::ExpViaEigh | Op::ExpViaPade | Op::Inv | Op::Solve => {
            Err(crate::executor::destination_only_error(op))
        }
    }
}

pub(super) fn batch_on<F: Factor>(
    cpu: &mut CpuEngine,
    inputs: &[DenseRead<'_>],
    sink: &mut Sink<'_>,
) -> Result<(), DenseError> {
    let mut jobs = Vec::with_capacity(inputs.len());
    let mut refused = None;
    for &input in inputs {
        match preflight::<F>(input) {
            Ok(strides) => jobs.push(Job {
                input,
                strides,
                outcome: None,
            }),
            Err(error) => {
                refused = Some(error);
                break;
            }
        }
    }
    if !jobs.is_empty() {
        driver::drive(
            cpu,
            &Blocks::<F>(PhantomData),
            &mut jobs,
            &mut LaneTables::default(),
        )?;
    }
    let admitted = jobs.len();
    for (index, job) in jobs.into_iter().enumerate() {
        sink(
            index,
            job.outcome
                .unwrap_or_else(|| unreachable!("the driver runs every admitted job")),
        )?;
    }
    match refused {
        Some(error) => sink(admitted, Err(error)),
        None => Ok(()),
    }
}
