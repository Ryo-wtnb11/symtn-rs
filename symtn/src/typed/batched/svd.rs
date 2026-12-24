//! Stacked SVD and polar decompositions.

use super::factor::{StackFactorExec, StackFactors, StackOp, StackRoutes};
use super::routes::{factor_routes, stack_op, Read};
use super::*;
use crate::typed::{ExecContext, LeftPolar, RightPolar, Svd};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    compact_factor_routes, full_svd_spaces,
    op::{LeftPolar as PolarLeft, RightPolar as PolarRight, SvdCompact, SvdFull},
    polar_factor_spaces, FactorFamily,
};

/// The factors of a stacked SVD on storage `S`; `s` is real.
type StackSvd<R, D, S> = Svd<
    StackedTensorMap<R, D, S>,
    StackedTensorMap<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>,
>;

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
    S: FactorExec<R, D> + StackExec<D>,
{
    /// The compact SVD `t = u s vh` of every member: member `i` of `u`, `s`
    /// and `vh` is [`TensorMap::svd_compact`] of member `i`, with its spaces,
    /// its descending order in each coupled sector and its gauge. `s` is a
    /// dense real stack; read its singular values with [`Self::diagview`].
    ///
    /// `rows` and `cols` are that method's. A stack has no batched permute,
    /// so they must be the members' current split (`0..nout` and
    /// `nout..rank`). On a serial Host engine the factors are the eager ones
    /// bit for bit; on a pooled one they may differ in the last bits where
    /// the solver runs a block at another thread width than eager.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, Svd, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // Singular values `x + 1` and `x - 1`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { x } else { 1.0 }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member(1.0)?, member(5.0)?])?;
    ///
    /// let Svd { u, s, vh } = stack.svd_compact(engine, &[0], &[1])?;
    /// // One entry per sector, the members one after the other.
    /// let expected: [f64; 4] = [2.0, 0.0, 6.0, 4.0];
    /// for (got, want) in s.diagview(engine)?[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// assert_eq!((u.len(), vh.len()), (2, 2));
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The coupled-sector routes are derived per call, as eager does, once
    /// whatever the member count `B`. Every member is scanned for non-finite
    /// entries before any solve. The solve is one executor batch with one
    /// strided `[m, n, B]` input per nonempty coupled sector, read in place.
    /// Each factor is one allocation. The solver's output, as large as the
    /// solved blocks of the factors, stays in the caller's CPU engine between
    /// calls while it fits the engine's limit ([`crate::scratch`]), and is
    /// copied once into the factors.
    ///
    /// # Errors
    ///
    /// The call fails as a whole, and no factor is returned.
    /// [`BatchError::Operation`] is the error the eager operation reports for
    /// the first member with a non-finite entry or the first failing coupled
    /// sector, and [`Error::InvalidArgument`] for leg roles other than the
    /// current split. No member is rejected on its own.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no SVD or polar decomposition, so the call does not
    /// compile.
    #[cfg_attr(
        feature = "cuda",
        doc = "
```compile_fail,E0277
use symtn::sector::U1FusionRule;
use symtn::{CudaEngine, CudaStorage, StackedTensorMap};
fn factor(
    cx: &mut CudaEngine,
    stack: &StackedTensorMap<U1FusionRule, f64, CudaStorage<f64>>,
) {
    let _ = stack.svd_compact(cx, &[0], &[1]);
}
```"
    )]
    pub fn svd_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<StackSvd<R, D, S>, BatchError>
    where
        S: StackFactorExec<R, D, SvdCompact>,
    {
        self.factor(cx, rows, cols, &SvdCompact)
    }

    /// The full SVD `t = u s vh` of every member, with square `u` and `vh` in
    /// every coupled sector of the codomain and of the domain:
    /// [`TensorMap::svd_full`] of each member, `s` in the dense layout.
    ///
    /// Leg roles, bits, cost, errors and storages are
    /// [`Self::svd_compact`]'s. A codomain (domain) sector the members have
    /// no block in gets the identity in `u` (`vh`), without a solve.
    pub fn svd_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<StackSvd<R, D, S>, BatchError>
    where
        S: StackFactorExec<R, D, SvdFull>,
    {
        self.factor(cx, rows, cols, &SvdFull)
    }

    /// The left polar decomposition `t = w p` of every member:
    /// [`TensorMap::left_polar`] of each member, with its requirement that
    /// every coupled-sector block has at least as many rows as columns.
    ///
    /// Leg roles, bits, cost, errors and storages are
    /// [`Self::svd_compact`]'s. The solver job of a block also forms the
    /// products `w = u vh` and `p = vh† s vh`, on the lane that solved it.
    pub fn left_polar(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<LeftPolar<Self>, BatchError>
    where
        S: StackFactorExec<R, D, PolarLeft>,
    {
        self.factor(cx, rows, cols, &PolarLeft)
    }

    /// The right polar decomposition `t = p wh` of every member:
    /// [`TensorMap::right_polar`] of each member, with its requirement that
    /// every coupled-sector block has at least as many columns as rows.
    ///
    /// As [`Self::left_polar`], with `p = u s u†`.
    pub fn right_polar(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RightPolar<Self>, BatchError>
    where
        S: StackFactorExec<R, D, PolarRight>,
    {
        self.factor(cx, rows, cols, &PolarRight)
    }
}

stack_op!(
    SvdCompact,
    "a stacked svd_compact",
    Svd,
    Svd,
    LargestInLeft,
    Block,
    |source| {
        let plan = compact_factor_routes::<MultiplicityFreeAdmissionMode, R>(source)?;
        let bond = plan.bond_space::<MultiplicityFreeAdmissionMode, R>(source)?;
        (
            [plan.left_space(source)?, plan.right_space(source)?],
            Some(bond),
        )
    },
    StackSvd<R, D, S>,
    |factors| Svd {
        u: factors.payload()?,
        s: factors.real()?,
        vh: factors.payload()?
    },
);
stack_op!(
    SvdFull,
    "a stacked svd_full",
    Svd,
    SvdFull,
    LargestInLeft,
    Block,
    |source| {
        let [u, vh, s] = full_svd_spaces::<MultiplicityFreeAdmissionMode, R>(source)?;
        ([u, vh], Some(s))
    },
    StackSvd<R, D, S>,
    |factors| Svd {
        u: factors.payload()?,
        s: factors.real()?,
        vh: factors.payload()?
    },
);
stack_op!(
    PolarLeft,
    "a stacked left_polar",
    Polar,
    LeftPolar,
    AsSolved,
    Block,
    |source| {
        let factors = polar_factor_spaces::<MultiplicityFreeAdmissionMode, R>(source, false)?;
        (factors, None)
    },
    LeftPolar<StackedTensorMap<R, D, S>>,
    |factors| LeftPolar {
        w: factors.payload()?,
        p: factors.payload()?
    },
);
stack_op!(
    PolarRight,
    "a stacked right_polar",
    Polar,
    RightPolar,
    AsSolved,
    Block,
    |source| {
        let [wh, p] = polar_factor_spaces::<MultiplicityFreeAdmissionMode, R>(source, true)?;
        ([p, wh], None)
    },
    RightPolar<StackedTensorMap<R, D, S>>,
    |factors| RightPolar {
        p: factors.payload()?,
        wh: factors.payload()?
    },
);
