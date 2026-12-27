//! Stacked QR, LQ and shape-based null spaces.

use super::factor::StackFactorExec;
use super::routes::{routed_op, FactorSpaces, ModeError, Read, RoutedOp};
use super::*;
use crate::typed::{ExecContext, Lq, Qr};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    compact_factor_routes, full_factor_spaces, null_factor_space,
    op::{LeftNull, LqCompact, LqFull, QrCompact, QrFull, RightNull},
    FactorFamily,
};

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: StackExec<D>,
{
    /// The compact QR `t = q r` of every member: member `i` of `q` and `r` is
    /// [`TensorMap::qr_compact`] of member `i`, with its spaces and its
    /// positive-diagonal gauge.
    ///
    /// `rows` and `cols` are that method's: the operation acts on the matrix
    /// view `permute(rows, cols)` of every member (see *Leg roles*). On the
    /// current split of a serial Host engine the factors are the eager ones
    /// bit for bit; on a pooled one, or after a permute, they may differ in
    /// the last bits.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, Qr, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 3), (charge(1), 2)])?;
    /// let members = [1, 2]
    ///     .map(|seed| TensorMap::<_, f64>::rand_with_seed(engine, [&v], [&v], seed).unwrap());
    /// let stack = StackedTensorMap::pack(&members)?;
    ///
    /// let Qr { q, r } = stack.qr_compact(engine, &[0], &[1])?;
    /// for (i, a) in members.iter().enumerate() {
    ///     let (q, r) = (q.member(engine, i)?, r.member(engine, i)?);
    ///     let rebuilt = q.compose(engine, &r)?;
    ///     assert!(rebuilt.axpby(engine, 1.0, a, -1.0)?.norm(engine)? < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Leg roles
    ///
    /// The members' current split (`0..nout` and `nout..rank`) is read in
    /// place. Any other split first permutes all members in one replay, whose
    /// structure is cached as for [`TensorMap::permute`], into a payload that
    /// lives until the call returns; it needs a symmetric braiding, and on
    /// CUDA has a size limit that *Errors* states.
    ///
    /// # Cost
    ///
    /// The coupled-sector routes are derived per call, as eager does, once
    /// whatever the member count `B`. Every member is scanned for non-finite
    /// entries before any solve. The solve is one executor batch with one
    /// strided `[m, n, B]` input per nonempty coupled sector.
    /// Each factor is one allocation. The solver's output, as large as the
    /// solved blocks of both factors, stays in the caller's CPU engine
    /// between calls while it fits the engine's limit ([`crate::scratch`]),
    /// and is copied once into the factors.
    ///
    /// # Errors
    ///
    /// The call fails as a whole, and no factor is returned.
    /// [`BatchError::Operation`] is the error the eager operation reports for
    /// the first member with a non-finite entry or the first failing coupled
    /// sector, and for leg roles its permute refuses. No member is rejected on
    /// its own.
    ///
    /// On CUDA, a permute to another split can refuse a stack whose members
    /// each work alone: when one recoupling block that goes through a GEMM has
    /// more than `i32::MAX` elements over all members, the call is
    /// [`OperationError::Dense`] with
    /// [`DenseError::Unsupported`](symtn_dense::DenseError::Unsupported),
    /// before anything is written (see `docs/backend_policy.md`).
    ///
    /// # CUDA storage
    ///
    /// Each member is the device tensor's factorization, by one body with it:
    /// see [`TensorMap::qr_compact`]'s *CUDA storage* for the solvers. The
    /// member count changes neither launches nor transfers of the blocks the
    /// small-block kernel takes, nor of a compact factorization: the
    /// finite-input scan is one device pass and one download for the whole
    /// stack, the kernel one job-table upload and one launch, and another
    /// block of a compact factorization one solver call and one copy per
    /// factor. The columns of a square `q` or of a null basis, on a block
    /// too large for the kernel, are solved and copied once per member. The
    /// identities of absent sectors are one launch. A stack may send a block
    /// to the kernel that one tensor leaves to the solver, so a member agrees
    /// with the device tensor's factors to rounding.
    pub fn qr_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, BatchError>
    where
        S: StackFactorExec<R, D, QrCompact>,
    {
        self.factor(cx, rows, cols, &QrCompact)
    }

    /// The full QR `t = q r` of every member, with a square `q` in every
    /// coupled sector of the codomain: [`TensorMap::qr_full`] of each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// A codomain sector the members have no block in gets the identity in
    /// `q`, without a solve.
    pub fn qr_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, BatchError>
    where
        S: StackFactorExec<R, D, QrFull>,
    {
        self.factor(cx, rows, cols, &QrFull)
    }

    /// The compact LQ `t = l q` of every member: [`TensorMap::lq_compact`] of
    /// each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    pub fn lq_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, BatchError>
    where
        S: StackFactorExec<R, D, LqCompact>,
    {
        self.factor(cx, rows, cols, &LqCompact)
    }

    /// The full LQ `t = l q` of every member, with a square `q` in every
    /// coupled sector of the domain: [`TensorMap::lq_full`] of each member.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// Each block is the full QR of its transpose, read in place, and both
    /// factors are transposed by the copy out of the solver's output. A
    /// domain sector the members have no block in gets the identity in `q`,
    /// without a solve.
    pub fn lq_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, BatchError>
    where
        S: StackFactorExec<R, D, LqFull>,
    {
        self.factor(cx, rows, cols, &LqFull)
    }

    /// An orthonormal basis `n : codomain <- W` of the left null space of
    /// every member, `n† t = 0`: [`TensorMap::left_null`] of each member. The
    /// null dimension follows from the space alone, so the members share `W`.
    ///
    /// Leg roles, bits, cost, errors and storages are [`Self::qr_compact`]'s.
    /// Only coupled sectors with more rows than columns are solved. A
    /// codomain sector the members have no block in is entirely null, with
    /// the identity as its basis.
    pub fn left_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError>
    where
        S: StackFactorExec<R, D, LeftNull>,
    {
        self.factor(cx, rows, cols, &LeftNull)
    }

    /// An orthonormal basis `n : W <- domain` of the right null space of
    /// every member, `t n† = 0`: [`TensorMap::right_null`] of each member.
    ///
    /// As [`Self::left_null`], for coupled sectors with more columns than
    /// rows, each solved on its transpose, read in place.
    pub fn right_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError>
    where
        S: StackFactorExec<R, D, RightNull>,
    {
        self.factor(cx, rows, cols, &RightNull)
    }
}

/// The spaces of the compact factors, left then right.
fn compact_spaces<R>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<FactorSpaces<R>, ModeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    let plan = compact_factor_routes::<R::Mode, R>(source)?;
    Ok((
        vec![plan.left_space(source)?, plan.right_space(source)?],
        None,
    ))
}

routed_op!(
    QrCompact,
    "qr_compact",
    Qr,
    Qr,
    PositiveDiagonal,
    Block,
    |source| compact_spaces(source)?,
    Qr<T>,
    |next, _| Qr {
        q: next()?,
        r: next()?
    },
);
routed_op!(
    QrFull,
    "qr_full",
    Qr,
    QrFull,
    PositiveDiagonal,
    Block,
    |source| (
        full_factor_spaces::<R::Mode, R>(source, false)?.into(),
        None
    ),
    Qr<T>,
    |next, _| Qr {
        q: next()?,
        r: next()?
    },
);
routed_op!(
    LqCompact,
    "lq_compact",
    Lq,
    Lq,
    PositiveDiagonal,
    Block,
    |source| compact_spaces(source)?,
    Lq<T>,
    |next, _| Lq {
        l: next()?,
        q: next()?
    },
);
routed_op!(
    LqFull,
    "lq_full",
    Lq,
    QrFull,
    PositiveDiagonal,
    Transposed,
    |source| {
        let [l, q] = full_factor_spaces::<R::Mode, R>(source, true)?;
        (vec![q, l], None)
    },
    Lq<T>,
    |next, _| Lq {
        q: next()?,
        l: next()?
    },
);
routed_op!(
    LeftNull,
    "left_null",
    Null,
    QrNull,
    AsSolved,
    Block,
    |source| (vec![null_factor_space::<R::Mode, R>(source, false)?], None),
    T,
    |next, _| next()?,
);
routed_op!(
    RightNull,
    "right_null",
    Null,
    QrNull,
    AsSolved,
    Transposed,
    |source| (vec![null_factor_space::<R::Mode, R>(source, true)?], None),
    T,
    |next, _| next()?,
);
