use symtn_dense::Engine;
// The one `DenseExecutor` test double: every kernel entry forwards to
// the compiled `DefaultDenseExecutor` and is counted where it enters the
// executor; selected kernels can fail on their n-th call, and a strict spy
// panics on any kernel outside the set a test allows. Included with
// `include!` so the integration tests and the crate's own unit tests share it;
// the includer brings the dense names into scope (`symtn::expert::*` in
// integration tests, `symtn_dense::*` in the crate):
// `DefaultDenseExecutor, DenseBackend, DenseDotConfig, DenseError,
// DenseExecutor, DenseFactorization, DenseGemmBatchJob, DenseRead,
// DenseScalar, DenseTensor, DenseWrite, FactorDest, FactorFailure, MatrixOp`.
//
// The factorization batches forward one input at a time, counted as the
// per-input kernel of their op, so every solve an operation reaches is
// observed here rather than inside the wrapped backend; a fault on that kernel
// is the input's outcome.

/// One counted executor entry point.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Svd,
    SvdVals,
    Qr,
    Eigh,
    EighVals,
    Eig,
    EigVals,
    Solve,
    DotGeneral,
    MatmulBatch,
}

#[allow(dead_code)]
impl Kernel {
    const ALL: [Kernel; 10] = [
        Kernel::Svd,
        Kernel::SvdVals,
        Kernel::Qr,
        Kernel::Eigh,
        Kernel::EighVals,
        Kernel::Eig,
        Kernel::EigVals,
        Kernel::Solve,
        Kernel::DotGeneral,
        Kernel::MatmulBatch,
    ];
    const SVD: &'static [Kernel] = &[Kernel::Svd];
    const QR: &'static [Kernel] = &[Kernel::Qr];
    const EIGH: &'static [Kernel] = &[Kernel::Eigh];
    /// Every GEMM entry.
    const GEMM: &'static [Kernel] = &[Kernel::DotGeneral, Kernel::MatmulBatch];

    /// The per-input kernel of a factorization `op`.
    fn of_factorization(op: DenseFactorization) -> Kernel {
        match op {
            DenseFactorization::Svd
            | DenseFactorization::SvdFull
            | DenseFactorization::LeftPolar
            | DenseFactorization::RightPolar => Kernel::Svd,
            DenseFactorization::SvdVals => Kernel::SvdVals,
            DenseFactorization::Eigh | DenseFactorization::ExpViaEigh => Kernel::Eigh,
            DenseFactorization::EighVals => Kernel::EighVals,
            DenseFactorization::Eig => Kernel::Eig,
            DenseFactorization::EigVals => Kernel::EigVals,
            DenseFactorization::Inv => Kernel::Solve,
            _ => Kernel::Qr,
        }
    }

    /// The executor method name, used as the `op` of an injected error.
    fn op(self) -> &'static str {
        match self {
            Kernel::Svd => "svd",
            Kernel::SvdVals => "svd_vals",
            Kernel::Qr => "qr",
            Kernel::Eigh => "eigh",
            Kernel::EighVals => "eigh_vals",
            Kernel::Eig => "eig",
            Kernel::EigVals => "eig_vals",
            Kernel::Solve => "solve_into",
            Kernel::DotGeneral => "dot_general_into",
            Kernel::MatmulBatch => "matmul_batch_axpby_into",
        }
    }
}

/// Per-entry call counts, shared with the test through an `Arc`.
#[allow(dead_code)]
#[derive(Default)]
struct SpyCounts {
    calls: [std::sync::atomic::AtomicUsize; 10],
    /// Jobs submitted through the batched GEMM entries.
    batch_jobs: std::sync::atomic::AtomicUsize,
}

#[allow(dead_code)]
impl SpyCounts {
    fn get(&self, kernel: Kernel) -> usize {
        self.calls[kernel as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Calls summed over `kernels`.
    fn of(&self, kernels: &[Kernel]) -> usize {
        kernels.iter().map(|&kernel| self.get(kernel)).sum()
    }

    /// Calls of every entry not in `kernels`: zero proves an operation reached
    /// only the listed kernels.
    fn others(&self, kernels: &[Kernel]) -> usize {
        Kernel::ALL
            .iter()
            .filter(|kernel| !kernels.contains(kernel))
            .map(|&kernel| self.get(kernel))
            .sum()
    }

    /// Calls of every entry.
    fn total(&self) -> usize {
        self.others(&[])
    }

    /// Zeroes every count, for a test that measures several phases.
    fn reset(&self) {
        for calls in &self.calls {
            calls.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        self.batch_jobs
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn batch_jobs(&self) -> usize {
        self.batch_jobs.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Fails the `nth` call (1-based, counted over `kernels` together), or every
/// call when `nth` is `None`, with the `DenseError` named by `kind`.
#[allow(dead_code)]
struct SpyFault {
    kernels: &'static [Kernel],
    nth: Option<usize>,
    message: &'static str,
    kind: SpyFaultKind,
}

/// The `DenseError` a [`SpyFault`] reports.
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum SpyFaultKind {
    /// `Backend { op, message }`.
    Backend,
    /// `Unsupported`: a missing capability.
    Unsupported,
    /// `NumericalFailure`: the backend's own numerical failure.
    Numerical,
}

#[allow(dead_code)]
#[derive(Default)]
struct SpyExecutor {
    inner: DefaultDenseExecutor,
    counts: std::sync::Arc<SpyCounts>,
    faults: Vec<SpyFault>,
    /// `(allowed kernels, reason)`: any other entry panics with `reason`.
    only: Option<(&'static [Kernel], &'static str)>,
    /// Where each GEMM entry's views point, when a test asks.
    gemms: Option<std::sync::Arc<std::sync::Mutex<Vec<SpyGemm>>>>,
    /// Where each destination-batch input's outputs point, in the op's
    /// output order, when a test asks.
    destinations: Option<SpyDestinations>,
}

/// Each destination-batch input's output address ranges, in the op's order.
#[allow(dead_code)]
type SpyDestinations = std::sync::Arc<std::sync::Mutex<Vec<Vec<std::ops::Range<usize>>>>>;

/// The address ranges of the buffers one GEMM entry wrote and read, so a test
/// can prove which storage a kernel touched (an operand read in place, an
/// output written into its published buffer) instead of inferring it from
/// allocation totals.
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct SpyGemm {
    kernel: Kernel,
    output: std::ops::Range<usize>,
    lhs: std::ops::Range<usize>,
    rhs: std::ops::Range<usize>,
}

#[allow(dead_code)]
fn spy_span<T>(data: &[T]) -> std::ops::Range<usize> {
    let range = data.as_ptr_range();
    range.start as usize..range.end as usize
}

#[allow(dead_code)]
fn spy_read_span(view: &DenseRead<'_>) -> std::ops::Range<usize> {
    match view {
        DenseRead::F32(view) => spy_span(view.data()),
        DenseRead::F64(view) => spy_span(view.data()),
        DenseRead::I32(view) => spy_span(view.data()),
        DenseRead::I64(view) => spy_span(view.data()),
        DenseRead::Bool(view) => spy_span(view.data()),
        DenseRead::C32(view) => spy_span(view.data()),
        DenseRead::C64(view) => spy_span(view.data()),
    }
}

#[allow(dead_code)]
fn spy_write_span(view: &DenseWrite<'_>) -> std::ops::Range<usize> {
    match view {
        DenseWrite::F32(view) => spy_span(view.data()),
        DenseWrite::F64(view) => spy_span(view.data()),
        DenseWrite::I32(view) => spy_span(view.data()),
        DenseWrite::I64(view) => spy_span(view.data()),
        DenseWrite::Bool(view) => spy_span(view.data()),
        DenseWrite::C32(view) => spy_span(view.data()),
        DenseWrite::C64(view) => spy_span(view.data()),
    }
}

#[allow(dead_code)]
impl SpyExecutor {
    /// A spy counting into `counts`.
    fn counting(counts: &std::sync::Arc<SpyCounts>) -> Self {
        Self {
            counts: std::sync::Arc::clone(counts),
            ..Self::default()
        }
    }

    /// Panics with `reason` on any entry outside `kernels`, so a test proves
    /// the operation reaches no other dense kernel.
    fn only(mut self, kernels: &'static [Kernel], reason: &'static str) -> Self {
        self.only = Some((kernels, reason));
        self
    }

    /// Logs every GEMM entry's buffer addresses into `log`; see [`SpyGemm`].
    fn recording_gemms(mut self, log: &std::sync::Arc<std::sync::Mutex<Vec<SpyGemm>>>) -> Self {
        self.gemms = Some(std::sync::Arc::clone(log));
        self
    }

    /// Logs the output buffer addresses of every destination-batch input into
    /// `log`, so a test can prove a factorization wrote its published storage.
    fn recording_destinations(mut self, log: &SpyDestinations) -> Self {
        self.destinations = Some(std::sync::Arc::clone(log));
        self
    }

    fn record_gemm(
        &self,
        kernel: Kernel,
        output: &DenseWrite<'_>,
        lhs: &DenseRead<'_>,
        rhs: &DenseRead<'_>,
    ) {
        if let Some(log) = &self.gemms {
            log.lock().unwrap().push(SpyGemm {
                kernel,
                output: spy_write_span(output),
                lhs: spy_read_span(lhs),
                rhs: spy_read_span(rhs),
            });
        }
    }

    /// Adds a fault; see [`SpyFault`].
    fn failing(
        mut self,
        kernels: &'static [Kernel],
        nth: Option<usize>,
        message: &'static str,
    ) -> Self {
        self.faults.push(SpyFault {
            kernels,
            nth,
            message,
            kind: SpyFaultKind::Backend,
        });
        self
    }

    /// Like [`Self::failing`], with `DenseError::NumericalFailure`.
    fn failing_numerically(
        mut self,
        kernels: &'static [Kernel],
        nth: Option<usize>,
        message: &'static str,
    ) -> Self {
        self.faults.push(SpyFault {
            kernels,
            nth,
            message,
            kind: SpyFaultKind::Numerical,
        });
        self
    }

    /// Makes `kernels` report `DenseError::Unsupported`, as an executor that
    /// leaves them at the trait default does.
    fn without(mut self, kernels: &'static [Kernel], message: &'static str) -> Self {
        self.faults.push(SpyFault {
            kernels,
            nth: None,
            message,
            kind: SpyFaultKind::Unsupported,
        });
        self
    }

    fn enter(&self, kernel: Kernel) -> Result<(), DenseError> {
        if let Some((allowed, reason)) = self.only {
            assert!(allowed.contains(&kernel), "{reason}: unexpected {kernel:?}");
        }
        self.counts.calls[kernel as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for fault in &self.faults {
            if fault.kernels.contains(&kernel)
                && fault
                    .nth
                    .is_none_or(|nth| self.counts.of(fault.kernels) == nth)
            {
                let (op, message) = (kernel.op(), fault.message.to_string());
                return Err(match fault.kind {
                    SpyFaultKind::Unsupported => DenseError::Unsupported { op, message },
                    SpyFaultKind::Backend => DenseError::Backend {
                        backend: DenseBackend::Tenferro,
                        op,
                        message,
                    },
                    SpyFaultKind::Numerical => DenseError::NumericalFailure {
                        backend: DenseBackend::Tenferro,
                        op,
                        message,
                    },
                });
            }
        }
        Ok(())
    }
}

impl DenseExecutor for SpyExecutor {
    fn factorize_batch(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        inputs: &[DenseRead<'_>],
        sink: &mut dyn FnMut(usize, Result<Vec<DenseTensor>, DenseError>) -> Result<(), DenseError>,
    ) -> Result<(), DenseError> {
        for (index, input) in inputs.iter().enumerate() {
            let outcome = match self.enter(Kernel::of_factorization(op)) {
                Err(error) => Err(error),
                Ok(()) => {
                    let mut outcome = None;
                    self.inner.factorize_batch(
                        engine,
                        op,
                        std::slice::from_ref(input),
                        &mut |_, delivered| {
                            outcome = Some(delivered);
                            Ok(())
                        },
                    )?;
                    outcome.expect("a one-input batch delivers its input")
                }
            };
            sink(index, outcome)?;
        }
        Ok(())
    }
    fn factorize_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        inputs: &[DenseRead<'_>],
        dests: &mut [FactorDest<'_>],
        sink: &mut dyn FnMut(
            usize,
            &mut FactorDest<'_>,
            Result<(), FactorFailure>,
        ) -> Result<(), DenseError>,
    ) -> Result<(), DenseError> {
        if dests.len() != inputs.len() {
            return self
                .inner
                .factorize_batch_into(engine, op, inputs, dests, sink);
        }
        for (index, (input, dest)) in inputs.iter().zip(dests.iter_mut()).enumerate() {
            if let Some(log) = &self.destinations {
                let spans = dest.outputs_mut().iter().flatten().map(spy_write_span).collect();
                log.lock().unwrap().push(spans);
            }
            let outcome = match self.enter(Kernel::of_factorization(op)) {
                Err(error) => Err(FactorFailure::Solver(error)),
                Ok(()) => {
                    let mut outcome = None;
                    self.inner.factorize_batch_into(
                        engine,
                        op,
                        std::slice::from_ref(input),
                        std::slice::from_mut(dest),
                        &mut |_, _, delivered| {
                            outcome = Some(delivered);
                            Ok(())
                        },
                    )?;
                    outcome.expect("a one-input batch delivers its input")
                }
            };
            sink(index, dest, outcome)?;
        }
        Ok(())
    }
    fn solve_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        a: &[DenseRead<'_>],
        b: &[DenseRead<'_>],
        x: &mut [DenseWrite<'_>],
    ) -> Result<(), DenseError> {
        for ((a, b), x) in a.iter().zip(b).zip(x.iter_mut()) {
            self.enter(Kernel::Solve)?;
            self.inner.solve_batch_into(
                engine,
                std::slice::from_ref(a),
                std::slice::from_ref(b),
                std::slice::from_mut(x),
            )?;
        }
        Ok(())
    }
    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        self.enter(Kernel::DotGeneral)?;
        self.record_gemm(Kernel::DotGeneral, &output, &lhs, &rhs);
        self.inner.dot_general_into(engine, output, lhs, rhs, config)
    }
    #[allow(clippy::too_many_arguments)]
    fn matmul_batch_axpby_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        jobs: &[DenseGemmBatchJob],
        runs: &[usize], members: usize, strides: [usize; 3],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError> {
        self.enter(Kernel::MatmulBatch)?;
        self.record_gemm(Kernel::MatmulBatch, &output, &lhs, &rhs);
        self.counts
            .batch_jobs
            .fetch_add(jobs.len(), std::sync::atomic::Ordering::Relaxed);
        self.inner
            .matmul_batch_axpby_into(engine, output, lhs, rhs, jobs, runs, members, strides, ops, alpha, beta)
    }
}
