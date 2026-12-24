use crate::fresh::{dispatch_fresh, fresh_serial, FRESH_OP};
use crate::{
    DenseDType, DenseDotConfig, DenseError, DenseFreshSegments, DenseRead, DenseScalar,
    DenseTensor, DenseWrite, Engine, FactorDest, FactorFailure,
};

/// One GEMM of a batched matmul over shared flat buffers: the column-major
/// `rows x cols` destination block at `dst_offset` receives
/// `alpha * op(lhs_block) * op(rhs_block) + beta * dst_block`. Offsets are
/// element offsets relative to the corresponding view's own offset. Callers
/// guarantee the destination blocks of a batch are pairwise disjoint, so
/// executors may run jobs in any order or concurrently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseGemmBatchJob {
    pub dst_offset: usize,
    pub lhs_offset: usize,
    pub rhs_offset: usize,
    pub rows: usize,
    pub contracted: usize,
    pub cols: usize,
}

/// Matrix interpretation for one operand of a rank-2 batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatrixOp {
    #[default]
    Identity,
    Transpose,
    Adjoint,
}

/// The per-matrix factorization a [`DenseExecutor::factorize_batch`] or
/// [`DenseExecutor::factorize_batch_into`] applies to each input. The owned
/// outputs are listed per variant; [`FactorDest`] gives the destination
/// shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DenseFactorization {
    /// Compact SVD `X = U S Vh`: `[U, S, Vh]` of shapes `[m, k, b..]`,
    /// `[k, b..]` and `[k, n, b..]` with `k = min(m, n)`, `S` real.
    Svd,
    /// Compact QR `X = Q R`: `[Q, R]` of shapes `[m, k, b..]` and
    /// `[k, n, b..]`.
    Qr,
    /// Hermitian eigendecomposition of an `n x n` input (the provider reads
    /// one triangle): `[values, vectors]` of shapes `[n, b..]` (real,
    /// ascending) and `[n, n, b..]`.
    Eigh,
    /// [`Self::Eigh`]'s values only, delivered as a one-tensor output.
    EighVals,
    /// [`Self::Svd`]'s singular values only, delivered as a one-tensor
    /// output.
    SvdVals,
    /// General (non-Hermitian) eigendecomposition `[values, vectors]`, both
    /// complex regardless of the input scalar.
    Eig,
    /// [`Self::Eig`]'s values only, delivered as a one-tensor output.
    EigVals,
    /// Compact LQ `X = L Q`: `[L, Q]` of shapes `[m, k, b..]` and
    /// `[k, n, b..]` with `k = min(m, n)`, `Q` with orthonormal rows, in the
    /// provider's gauge.
    Lq,
    /// Full QR `X = Q R`: `[Q, R]` of shapes `[m, m, b..]` and `[m, n, b..]`,
    /// `Q` unitary and `R` upper trapezoidal, in the provider's gauge. Past
    /// the first `min(m, n)`, `Q`'s columns are an orthonormal basis of the
    /// complement and may differ by provider.
    QrFull,
    /// The shape-based null basis of `X`'s columns (MatrixAlgebraKit
    /// `qr_null`): `[N]` of shape `[m, m - min(m, n), b..]` with orthonormal
    /// columns orthogonal to every column of `X`, the trailing columns of a
    /// full QR's `Q`; any orthonormal basis of that complement, which may
    /// differ by provider.
    QrNull,
    /// Full SVD `X = U S Vh` (MatrixAlgebraKit `svd_full`): `[U, S, Vh]` of
    /// shapes `[m, m, b..]`, `[k, b..]` and `[n, n, b..]` with
    /// `k = min(m, n)`, `U` and `Vh` unitary, `S` real, non-negative and
    /// non-increasing, in the provider's gauge. Past the first `k`, `U`'s
    /// columns and `Vh`'s rows are an orthonormal basis of the complement
    /// and may differ by provider; an input with a zero extent has identity
    /// `U` and `Vh`.
    SvdFull,
    /// Left polar decomposition `X = W P` of an `m x n` input with `m >= n`
    /// (MatrixAlgebraKit `left_polar!` via `PolarViaSVD`): `[W, P]` of shapes
    /// `[m, n, b..]` and `[n, n, b..]`, `W` with orthonormal columns and `P`
    /// Hermitian positive semidefinite. From the compact SVD `X = U S Vh`:
    /// `W = U Vh` and `P = (sqrt(S) Vh)^H (sqrt(S) Vh)`, projected exactly
    /// Hermitian. `P` is unique; `W` is unique only when `X` has full column
    /// rank and may otherwise differ by provider or lane width. Destination
    /// form only ([`DenseExecutor::factorize_batch_into`]); an input with
    /// `m < n` is refused.
    LeftPolar,
    /// Right polar decomposition `X = P Wh` of an `m x n` input with
    /// `n >= m` (MatrixAlgebraKit `right_polar!`): `[P, Wh]` of shapes
    /// `[m, m, b..]` and `[m, n, b..]`, `Wh` with orthonormal rows and
    /// `P = (U sqrt(S)) (U sqrt(S))^H`, otherwise as [`Self::LeftPolar`]
    /// (`Wh` unique only for full row rank); an input with `n < m` is
    /// refused.
    RightPolar,
    /// Exponential of a Hermitian `n x n` input (MatrixAlgebraKit
    /// `exponential!` via `MatrixFunctionViaEigh`): `[exp]` of shape
    /// `[n, n, b..]`, exactly Hermitian. From the Hermitian eigendecomposition
    /// `X = V D V^H` (the provider reads one triangle, as for
    /// [`Self::Eigh`]): `exp(X) = Y Y^H` with `Y = V exp(D / 2)`, so a result
    /// is finite whenever it is representable, even where `exp(D)` alone
    /// would overflow. A nonfinite eigenvalue is the input's
    /// [`FactorFailure::Output`] (`NumericalFailure` with op
    /// [`crate::EIGH_EIGENVALUE_CHECK`]) and skips the product. Destination
    /// form only ([`DenseExecutor::factorize_batch_into`]); a non-square
    /// input is refused.
    ExpViaEigh,
    /// Inverse of a square `n x n` input: `[inv]` of shape `[n, n, b..]`,
    /// the solution `Y` of `X Y = I` by partial-pivot LU, the provider's
    /// solve semantics exactly (its singularity rule and error, typically a
    /// [`DenseError::NumericalFailure`] for an exactly zero pivot). An input
    /// with a zero extent writes nothing. Destination form only
    /// ([`DenseExecutor::factorize_batch_into`]); a non-square input is
    /// refused.
    Inv,
}

impl DenseFactorization {
    /// Whether `self` has only a destination form, which the owned
    /// [`DenseExecutor::factorize_batch`] refuses.
    pub(crate) fn destination_only(self) -> bool {
        matches!(
            self,
            Self::LeftPolar | Self::RightPolar | Self::ExpViaEigh | Self::Inv
        )
    }
}

/// The owned batch's refusal of a destination-only `op`.
pub(crate) fn refuse_destination_only(op: DenseFactorization) -> Result<(), DenseError> {
    if op.destination_only() {
        return Err(destination_only_error(op));
    }
    Ok(())
}

/// The owned batch's error for the destination-only `op`.
pub(crate) fn destination_only_error(op: DenseFactorization) -> DenseError {
    DenseError::Unsupported {
        op: "factorize_batch",
        message: format!("{op:?} has only a destination form"),
    }
}

mod sealed {
    /// Lends any sized executor as a trait object, so that
    /// [`super::DenseExecutor::with_linalg_scope`]'s default can pass `self`
    /// to its body even when it is called through
    /// `E: DenseExecutor + ?Sized`. Blanket-implemented; not nameable outside
    /// this crate.
    pub trait AsDynDenseExecutor {
        fn as_dyn_dense_executor(&mut self) -> &mut dyn super::DenseExecutor;
    }

    impl<T: super::DenseExecutor> AsDynDenseExecutor for T {
        fn as_dyn_dense_executor(&mut self) -> &mut dyn super::DenseExecutor {
            self
        }
    }
}

/// The body of a [`DenseExecutor::with_linalg_scope`].
pub type DenseLinalgScopeBody<'a> =
    dyn FnMut(&mut dyn DenseExecutor, &mut dyn Engine) -> Result<(), DenseError> + Send + 'a;

/// The dense backend boundary: one batched entry per operation family.
///
/// Factorizations go through [`Self::factorize_batch`] (owned outputs, which
/// allocate by contract) or [`Self::factorize_batch_into`] (caller-owned
/// destinations); linear solves through [`Self::solve_batch_into`];
/// contractions through [`Self::dot_general_into`] and rank-2 GEMMs through
/// [`Self::matmul_batch_axpby_into`] and [`Self::matmul_batch_fresh`]. A
/// single matrix is a batch of one.
pub trait DenseExecutor: sealed::AsDynDenseExecutor {
    /// Runs `body` once with this executor, letting the sequence of batch
    /// calls it makes share one backend admission where the executor has a
    /// per-call admission cost. A streaming per-block loop uses this instead of
    /// one [`Self::factorize_batch`] over every block when holding every
    /// block's output at once would raise its working set.
    ///
    /// The body runs exactly once, and its calls reach this executor in the
    /// order it makes them. It may run on another thread than the caller, so
    /// it must not rely on the caller's thread-local state. It must reach
    /// dense work only through the executor it is given: another executor, or
    /// work started on other threads that re-enters this one, can panic in the
    /// backend's re-entry guard. The body receives the same caller engine; it
    /// must pass that engine to every executor call it makes. The default runs
    /// `body(self, engine)` on the calling thread.
    fn with_linalg_scope(
        &mut self,
        engine: &mut dyn Engine,
        body: &mut DenseLinalgScopeBody<'_>,
    ) -> Result<(), DenseError> {
        body(self.as_dyn_dense_executor(), engine)
    }

    /// Applies `op` to each input and hands `sink` each delivered input's
    /// owned outputs in the order [`DenseFactorization`] lists them (a
    /// values-only op's tensor as a one-element vector).
    ///
    /// Outcomes reach `sink` in ascending input order, each at most once. An
    /// `Err` from `sink` stops delivery and is returned. An executor-level
    /// failure (such as an engine the executor cannot use) is returned
    /// without calling `sink` further. An executor may solve the inputs
    /// concurrently on the engine's lanes before delivering their outcomes in
    /// order.
    ///
    /// A destination-only `op` ([`DenseFactorization::LeftPolar`],
    /// [`DenseFactorization::RightPolar`], [`DenseFactorization::ExpViaEigh`],
    /// [`DenseFactorization::Inv`]) is [`DenseError::Unsupported`] before any
    /// solve.
    ///
    /// The default reports [`DenseError::Unsupported`] without calling
    /// `sink`, for an executor without factorizations.
    fn factorize_batch(
        &mut self,
        engine: &mut dyn Engine,
        op: DenseFactorization,
        inputs: &[DenseRead<'_>],
        sink: &mut dyn FnMut(usize, Result<Vec<DenseTensor>, DenseError>) -> Result<(), DenseError>,
    ) -> Result<(), DenseError> {
        let _ = (engine, op, inputs, sink);
        Err(unsupported("factorize_batch", "factorizations"))
    }

    /// [`Self::factorize_batch`] of the compact QR, compact LQ, full QR, QR
    /// null basis, compact or full SVD or Hermitian eigendecomposition `op`
    /// with each input's outputs written into its caller-owned destination
    /// `dests[i]` (see [`FactorDest`] for the shapes, dtypes and
    /// [`crate::FactorPlacement`]), and the destination-only left and right
    /// polar decompositions, Hermitian exponential and inverse; any other
    /// `op` is [`DenseError::Unsupported`].
    ///
    /// Every destination is validated before any input is solved or any
    /// destination written: the count, each destination's outputs, then
    /// each output's dtype ([`DenseError::DTypeMismatch`]), shape and
    /// compact column-major layout ([`DenseError::ShapeMismatch`]), and its
    /// [`crate::FactorGauge`] against `op` ([`DenseError::Unsupported`]); a
    /// rejected batch leaves every destination untouched.
    ///
    /// `sink(i, &mut dests[i], outcome)` is called once per delivered input,
    /// in ascending input order, after that input's solve has completed and
    /// a solved destination has been brought to its gauge; it
    /// may read and rewrite that destination in place. A solver failure is
    /// [`FactorFailure::Solver`], outputs that fail the op's own output check
    /// [`FactorFailure::Output`]; after either, that destination's contents
    /// are unspecified. An `Err` from `sink` stops delivery and is returned;
    /// an executor-level failure is returned without calling `sink` further.
    /// An executor that solves the inputs on lanes may write the destinations
    /// directly and deliver every outcome after the lanes join.
    ///
    /// The default reports [`DenseError::Unsupported`] without touching any
    /// destination, for an executor without factorizations.
    #[expect(
        clippy::type_complexity,
        reason = "the sink's index, destination and tagged outcome are the documented delivery contract"
    )]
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
        let _ = (engine, op, inputs, dests, sink);
        Err(unsupported("factorize_batch_into", "factorizations"))
    }

    /// Solves `a[i] * x[i] = b[i]` for every `i` into caller-owned `x[i]` by
    /// partial-pivot LU; `x[i]` has `b[i]`'s dtype and shape.
    ///
    /// Unequal slice lengths are [`DenseError::ShapeMismatch`] with op
    /// `solve_batch_into` (expected `a.len()`; `b` is checked, then `x`)
    /// before any solve. Otherwise the result is the error of the
    /// lowest-indexed failing system, or `Ok`; after an error the contents
    /// of every `x[i]` are unspecified. An executor may solve the systems
    /// concurrently and report the lowest-indexed error after they ran.
    ///
    /// The default reports [`DenseError::Unsupported`] without writing, for
    /// an executor without linear solves.
    fn solve_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        a: &[DenseRead<'_>],
        b: &[DenseRead<'_>],
        x: &mut [DenseWrite<'_>],
    ) -> Result<(), DenseError> {
        let _ = (engine, a, b, x);
        Err(unsupported("solve_batch_into", "linear solves"))
    }

    /// Solves `x[i] · op(a[i]) = b[i]` for every `i` into caller-owned
    /// `x[i]`, with `a[i]` square and upper triangular (only its upper
    /// triangle is read), `op` applied to every `a[i]`, and `x[i]` of
    /// `b[i]`'s dtype and shape: the right-side triangular solves of the QR
    /// derivatives, `B R⁻¹` (`MatrixOp::Identity`) and `B R⁻ᴴ`
    /// (`MatrixOp::Adjoint`).
    ///
    /// Unequal slice lengths are [`DenseError::ShapeMismatch`] with op
    /// `triangular_solve_batch_into` (expected `a.len()`; `b` is checked,
    /// then `x`) before any solve. Otherwise the result is the error of the
    /// lowest-indexed failing system, or `Ok`; after an error the contents
    /// of every `x[i]` are unspecified. Pivots are not checked: a zero
    /// diagonal entry gives non-finite values, as a BLAS `trsm` does.
    ///
    /// The default reports [`DenseError::Unsupported`] without writing, for
    /// an executor without triangular solves.
    fn triangular_solve_batch_into(
        &mut self,
        engine: &mut dyn Engine,
        op: MatrixOp,
        a: &[DenseRead<'_>],
        b: &[DenseRead<'_>],
        x: &mut [DenseWrite<'_>],
    ) -> Result<(), DenseError> {
        let _ = (engine, op, a, b, x);
        Err(unsupported(
            "triangular_solve_batch_into",
            "triangular solves",
        ))
    }

    /// The general strided contraction `output = dot(lhs, rhs)` that
    /// `config` describes (contracting and batch dimensions, operand
    /// conjugation).
    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError>;

    /// Batched accumulate-form rank-2 GEMM over shared flat buffers: for
    /// each job, the destination block receives
    /// `alpha * ops[0](lhs_block) * ops[1](rhs_block) + beta * dst_block`
    /// (column-major, BLAS gemm semantics; see [`DenseGemmBatchJob`]). One
    /// GEMM is a one-job batch.
    ///
    /// `runs` is the plan-time run partition of `jobs` (see
    /// [`strided_batch_runs`]): consecutive run lengths summing
    /// to `jobs.len()`. It is a routing hint only: the result is the per-job
    /// GEMM above for every `runs`. Backends that route runs differently read
    /// it to avoid recomputing the partition per replay, but must check that a
    /// run they batch is one same-shape, constant-stride run and otherwise
    /// execute its jobs individually.
    #[expect(
        clippy::too_many_arguments,
        reason = "the dense backend boundary keeps three buffers, batch metadata, operand ops and BLAS alpha/beta explicit"
    )]
    fn matmul_batch_axpby_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        jobs: &[DenseGemmBatchJob],
        runs: &[usize],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError>;

    /// [`Self::matmul_batch_axpby_into`] for each of `members` stacked
    /// members: `jobs` address member 0, and member `i` of the destination,
    /// the left and the right operand lies `i * strides[0]`, `i * strides[1]`
    /// and `i * strides[2]` elements later. Every job stays inside one member
    /// (its end is at most the stride), so members are disjoint. The operands
    /// are flat, and the executor chooses the order and the lanes.
    ///
    /// The default submits one member at a time.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn matmul_members_axpby_into(
        &mut self,
        engine: &mut dyn Engine,
        mut output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        jobs: &[DenseGemmBatchJob],
        members: usize,
        strides: [usize; 3],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError> {
        let runs = strided_batch_runs(jobs);
        let mut member_jobs = jobs.to_vec();
        for member in 0..members {
            let shift = |offset: usize, stride: usize| {
                member
                    .checked_mul(stride)
                    .and_then(|start| start.checked_add(offset))
                    .ok_or(DenseError::OffsetOverflow { value: offset })
            };
            for (at, job) in member_jobs.iter_mut().zip(jobs) {
                at.dst_offset = shift(job.dst_offset, strides[0])?;
                at.lhs_offset = shift(job.lhs_offset, strides[1])?;
                at.rhs_offset = shift(job.rhs_offset, strides[2])?;
            }
            self.matmul_batch_axpby_into(
                engine,
                output.reborrow(),
                lhs,
                rhs,
                &member_jobs,
                &runs,
                ops,
                alpha,
                beta,
            )?;
        }
        Ok(())
    }

    /// Batched overwrite matmul into uninitialized destination memory: each
    /// job's column-major `rows x cols` output becomes
    /// `alpha * op(lhs_block) op(rhs_block)` with `op = ops[0], ops[1]`
    /// applied as in [`Self::matmul_batch_axpby_into`], written into
    /// its piece of `segments` (see [`DenseFreshSegments`] for the layout
    /// contract). No prior destination value is read.
    ///
    /// On `Ok`, every job has been reported exactly once through the
    /// carrier's `written` callback with its own piece, in job order, after
    /// every job finished; a job with an empty output is reported with an
    /// empty slice. On `Err`, no job is reported. The default zero-fills each
    /// job's piece through the carrier's `zeroed` callback and runs it as a
    /// one-job [`Self::matmul_batch_axpby_into`] with `beta = 0`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn matmul_batch_fresh<'a>(
        &mut self,
        engine: &mut dyn Engine,
        segments: DenseFreshSegments<'_, 'a>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        jobs: &[DenseGemmBatchJob],
        ops: [MatrixOp; 2],
        alpha: DenseScalar,
    ) -> Result<(), DenseError> {
        dispatch_fresh!(FRESH_OP, segments, lhs, rhs, |parts, lhs, rhs| {
            fresh_serial(self, engine, parts, lhs, rhs, jobs, ops, alpha)
        })
    }

    /// Whether this executor's batch entries carry out a forced engine batch
    /// policy (`Inner`, `Outer`, `Split`) as the engine's batch decision
    /// places it. A replay that cannot honor such a policy through its
    /// executor refuses it rather than running another placement. The default
    /// (faer) executor answers `true`; every custom executor answers `false`.
    #[doc(hidden)]
    fn honors_forced_batch_policy(&self) -> bool {
        false
    }
}

/// A trait default's refusal of a capability the executor does not have.
fn unsupported(op: &'static str, what: &str) -> DenseError {
    DenseError::Unsupported {
        op,
        message: format!("executor does not implement {what}"),
    }
}

/// [`DenseExecutor::solve_batch_into`]'s slice-length check.
pub(crate) fn check_solve_batch(
    a: &[DenseRead<'_>],
    b: &[DenseRead<'_>],
    x: &[DenseWrite<'_>],
) -> Result<(), DenseError> {
    for len in [b.len(), x.len()] {
        if len != a.len() {
            return Err(arity_mismatch("solve_batch_into", a.len(), len));
        }
    }
    Ok(())
}

/// Executor-returned output count disagrees with the decomposition's arity.
///
/// Shared with the matrix-algebra crate: a short or long executor answer is
/// symtn's own check, so it is a [`DenseError::ShapeMismatch`] wherever it is
/// detected, never a backend error.
pub fn arity_mismatch(op: &'static str, expected: usize, actual: usize) -> DenseError {
    DenseError::ShapeMismatch {
        op,
        expected: vec![expected],
        actual: vec![actual],
    }
}

/// Batched matmul operands must share one scalar dtype; report the first
/// operand that disagrees with the destination, or `Unsupported` when all
/// agree on a dtype the batched route does not cover (integers, bool).
pub(crate) fn batch_operand_error(
    op: &'static str,
    out: DenseDType,
    lhs: DenseDType,
    rhs: DenseDType,
) -> DenseError {
    match [lhs, rhs].into_iter().find(|&d| d != out) {
        Some(actual) => DenseError::DTypeMismatch {
            op,
            expected: out,
            actual,
        },
        None => DenseError::Unsupported {
            op,
            message: format!("batched matmul requires f32/f64/c32/c64 operands, got {out:?}"),
        },
    }
}

/// Checks an executor-returned contiguous output against the destination
/// shape the caller derived, returning its element count.
///
/// Shared with the matrix-algebra crate: the comparison is symtn's own, so a
/// mismatch is [`DenseError::ShapeMismatch`] (expected = destination), never a
/// backend error.
pub fn check_contiguous_output(
    op: &'static str,
    source_len: usize,
    source_shape: &[usize],
    expected_shape: &[usize],
) -> Result<usize, DenseError> {
    if source_shape != expected_shape {
        return Err(DenseError::ShapeMismatch {
            op,
            expected: expected_shape.to_vec(),
            actual: source_shape.to_vec(),
        });
    }
    let expected =
        source_shape
            .iter()
            .try_fold(1usize, |acc, &dim| match acc.checked_mul(dim) {
                Some(count) => Ok(count),
                None => Err(DenseError::ElementCountOverflow),
            })?;
    if source_len != expected {
        return Err(DenseError::ShapeMismatch {
            op,
            expected: vec![expected],
            actual: vec![source_len],
        });
    }
    Ok(expected)
}

pub(crate) fn batch_offset(base: usize, offset: usize) -> Result<usize, DenseError> {
    match base.checked_add(offset) {
        Some(end) => Ok(end),
        None => Err(DenseError::OffsetOverflow { value: offset }),
    }
}

fn same_gemm_shape(lhs: &DenseGemmBatchJob, rhs: &DenseGemmBatchJob) -> bool {
    lhs.rows == rhs.rows && lhs.contracted == rhs.contracted && lhs.cols == rhs.cols
}

pub(crate) fn strided_batch_run_len(jobs: &[DenseGemmBatchJob], start: usize) -> usize {
    let Some(first) = jobs.get(start) else {
        return 0;
    };
    let Some(second) = jobs.get(start + 1) else {
        return 1;
    };
    if !same_gemm_shape(first, second) {
        return 1;
    }
    let Some(dst_stride) = second.dst_offset.checked_sub(first.dst_offset) else {
        return 1;
    };
    if dst_stride == 0 {
        return 1;
    }
    let Some(lhs_stride) = second.lhs_offset.checked_sub(first.lhs_offset) else {
        return 1;
    };
    let Some(rhs_stride) = second.rhs_offset.checked_sub(first.rhs_offset) else {
        return 1;
    };

    let mut len = 2usize;
    while let Some(next) = jobs.get(start + len) {
        let prev = &jobs[start + len - 1];
        if !same_gemm_shape(first, next) {
            break;
        }
        if prev.dst_offset.checked_add(dst_stride) != Some(next.dst_offset)
            || prev.lhs_offset.checked_add(lhs_stride) != Some(next.lhs_offset)
            || prev.rhs_offset.checked_add(rhs_stride) != Some(next.rhs_offset)
        {
            break;
        }
        len += 1;
    }
    len
}

/// Plan-time run partition of a batch: the maximal same-shape, constant-stride
/// run lengths over `jobs`, in order, summing to `jobs.len()`. A run is a
/// contiguous sequence of jobs with identical GEMM shape whose lhs/rhs/dst
/// offsets advance by a constant stride (exactly what the strided-batch seam
/// can dispatch as one call); a shape or stride break, or a singleton, ends the
/// run at length 1.
///
/// This is a backend-agnostic shape fact — it depends only on job shapes and
/// offsets, not on which dense backend runs the batch — so the plan layer
/// computes it once when a batch plan is compiled and stores it alongside the
/// jobs. The executor then reads the partition to route each run without recomputing it on every replay.
pub fn strided_batch_runs(jobs: &[DenseGemmBatchJob]) -> Vec<usize> {
    let mut runs = Vec::new();
    strided_batch_runs_into(jobs, &mut runs);
    runs
}

/// Whether a batch of `jobs` (partitioned into `runs`) is one strided
/// submission: one job, or one affine run of at least two jobs whose
/// destination step covers a whole block (the O(1) proof that the rank-3
/// destination is self-disjoint). The executor runs such a batch on the
/// strided entry, which places no blocks on lanes; an op-bearing run also
/// needs a layout its views admit.
pub(crate) fn single_strided_batch(jobs: &[DenseGemmBatchJob], runs: &[usize]) -> bool {
    jobs.len() == 1
        || runs == [jobs.len()]
            && jobs.len() >= 2
            && strided_batch_run_len(jobs, 0) == jobs.len()
            && jobs[1]
                .dst_offset
                .checked_sub(jobs[0].dst_offset)
                .zip(jobs[0].rows.checked_mul(jobs[0].cols))
                .is_some_and(|(dst_step, block)| dst_step >= block)
}

/// Writes [`strided_batch_runs`] into caller-owned scratch.
pub fn strided_batch_runs_into(jobs: &[DenseGemmBatchJob], runs: &mut Vec<usize>) {
    runs.clear();
    let mut start = 0usize;
    while start < jobs.len() {
        let run_len = strided_batch_run_len(jobs, start);
        runs.push(run_len);
        start += run_len;
    }
}
