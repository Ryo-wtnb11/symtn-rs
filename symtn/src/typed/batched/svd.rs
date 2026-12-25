//! Stacked SVD and polar decompositions.

use super::factor::{StackFactorExec, StackOp, StackRoutes};
use super::routes::{routed_op, values_routes, FactorSpaces, ModeError, Read, RoutedOp};
use super::values::SpectraExec;
use super::*;
use crate::typed::dispatch::TypedTruncationDispatch;
use crate::typed::factorize::{svd_bond_legs, RealSpectra};
use crate::typed::{ExecContext, LeftPolar, RightPolar, Svd, Truncation};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    compact_factor_routes, full_svd_spaces,
    op::{LeftPolar as PolarLeft, RightPolar as PolarRight, SvdCompact, SvdFull, SvdVals},
    polar_factor_spaces, FactorFamily,
};

/// The factors of a stacked SVD on storage `S`; `s` is real.
type StackSvd<R, D, S> = Svd<
    StackedTensorMap<R, D, S>,
    StackedTensorMap<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>,
>;

/// What a stacked truncation keeps ([`StackedTensorMap::svd_trunc`]): one bond
/// for all members, and what each member would keep alone.
pub struct StackTruncation<R> {
    /// The common bond subspace: every state in one of [`Self::members`].
    pub selection: LegSelection<R>,
    /// Per member, the states its own truncation keeps;
    /// [`LegSelection::subspace`] has their number in each sector.
    pub members: Vec<LegSelection<R>>,
    /// Per member, [`TruncatedSelection::error`](crate::TruncatedSelection)
    /// of what it discards on the common bond.
    pub errors: Vec<f64>,
}

// Hand-written: the derives would demand `R: Clone` and `R: Debug`, and the
// provider lives behind an `Arc`.
impl<R> Clone for StackTruncation<R> {
    fn clone(&self) -> Self {
        Self {
            selection: self.selection.clone(),
            members: self.members.clone(),
            errors: self.errors.clone(),
        }
    }
}

impl<R> core::fmt::Debug for StackTruncation<R>
where
    R: TypedSectorAdmission + core::fmt::Debug,
{
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("StackTruncation")
            .field("selection", &self.selection)
            .field("members", &self.members)
            .field("errors", &self.errors)
            .finish()
    }
}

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
    /// Each member is the device tensor's factorization, by one body with it:
    /// see [`TensorMap::svd_compact`], [`TensorMap::svd_full`] and
    /// [`TensorMap::left_polar`]. On given routes the member count changes no
    /// launch, transfer or solver call: the finite-input scan is one device pass and one
    /// download for the whole stack, the small-block kernel one job-table
    /// upload, one launch and one status download, and every other block one
    /// solver call, one gauge launch and one copy per factor. Inside its one
    /// call the solver factors such a block member by member, so a stack may
    /// send a block to the kernel that one tensor leaves to the solver, and a
    /// member agrees with the device tensor's factors to rounding.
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

    /// The truncated SVD `t ≈ u s vh` of every member on one common bond, with
    /// the [`StackTruncation`] that decided it.
    ///
    /// Members that keep different states have different bond spaces and are
    /// not one stack. `truncation` therefore decides every member alone, as
    /// [`TensorMap::svd_trunc`] does, and the common bond keeps every state
    /// that at least one member keeps. In a sector where every member keeps its
    /// leading states, that is the largest rank any of them asked for. All
    /// members are cut to that bond. A member that alone would keep fewer
    /// states keeps more of its own singular triplets, never zeros:
    ///
    /// - every member's error is at most the one of its own truncation, so an
    ///   error bound holds for all of them;
    /// - a rank cap can be exceeded, as below: the common bond has at most `B`
    ///   times the cap for `B` members, and never more states than the bond of
    ///   [`Self::svd_compact`]. [`Truncation::space`], alone or joined to
    ///   another policy by [`Truncation::and`], is a hard cap, because every
    ///   member keeps only states of that one space;
    /// - a member's factors depend on the other members. They are its
    ///   [`Self::svd_compact`] restricted to `kept.selection`. With
    ///   [`Truncation::space`] every member keeps the same given states, and
    ///   member `i` is [`TensorMap::svd_trunc`] of member `i`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule, U1Irrep};
    /// use symtn::{GradedSpace, StackedTensorMap, Svd, TensorMap, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 3), (charge(1), 1)])?;
    /// // Three singular values in sector 0 and one in sector 1.
    /// let sector_zero = U1Irrep::new(0)?;
    /// let mut member = |zero: [f64; 3], one: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
    ///         match (*trees.coupled() == sector_zero, at[0] == at[1]) {
    ///             (_, false) => 0.0,
    ///             (true, true) => zero[at[0]],
    ///             (false, true) => one,
    ///         }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[
    ///     member([4.0, 3.0, 1.0], 2.0)?,
    ///     member([5.0, 1.0, 0.5], 2.0)?,
    /// ])?;
    ///
    /// let (Svd { s, .. }, kept) = stack.svd_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    /// // Alone, member 0 keeps 4 and 3, and member 1 keeps 5 and 2.
    /// assert_eq!(kept.members[0].subspace().degeneracies(), [2]);
    /// assert_eq!(kept.members[1].subspace().degeneracies(), [1, 1]);
    /// // The common bond has two states of sector 0 and one of sector 1: three
    /// // for a cap of two. Member 0 also keeps its 2, member 1 its 1.
    /// assert_eq!(kept.selection.subspace().degeneracies(), [2, 1]);
    /// assert_eq!(s.diagview(engine)?[0].values.len(), 2 * 2);
    /// // The error is of what the common bond discards: 1 of member 0, which
    /// // alone would discard 2 and 1, and 0.5 of member 1.
    /// assert!((kept.errors[0] - 1.0).abs() < 1e-12);
    /// assert!((kept.errors[1] - 0.5).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// Leg roles, bits and storages are [`Self::svd_compact`]'s.
    ///
    /// # Cost
    ///
    /// [`Self::svd_compact`]'s, one [`Self::diagview`] of `s`, one
    /// spectrum-sized decision per member, and one [`Self::restrict_leg`] of
    /// each factor. The compact factors of all `B` members exist at once,
    /// where a loop over the members holds those of one.
    ///
    /// # CUDA storage
    ///
    /// The decision runs on the Host; the factors stay on the device. Beyond
    /// [`Self::svd_compact`] a call uploads one table and makes one launch to
    /// gather the spectra of all members, downloads them once, and uploads one
    /// table and makes one launch per cut factor, whatever `B`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::svd_compact`], [`GradedSpace::find_truncated`] and
    /// [`Self::restrict_leg`], as [`BatchError::Operation`].
    #[allow(clippy::type_complexity)]
    pub fn svd_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<(StackSvd<R, D, S>, StackTruncation<R>), BatchError>
    where
        R::Mode: TypedTruncationDispatch<R>,
        S: StackFactorExec<R, D, SvdCompact>,
        S::Spectrum: StackExec<RealOf<D>>,
    {
        self.admit_split("svd_trunc", rows, cols)?;
        let Svd { u, s, vh } = self.svd_compact(cx, rows, cols)?;
        let bond = GradedSpace {
            provider: Arc::clone(s.space.provider_arc()),
            leg: s.space.space().homspace().domain().legs()[0].clone(),
        };
        let (spectra, decision) =
            bond.decide_truncation(&s.diagview(cx)?, self.members, truncation)?;
        let selection = bond.masked(&spectra, &decision.kept)?;
        let member = |member: usize| match decision.members.get(member) {
            Some(own) if *own != decision.kept => bond.masked(&spectra, own),
            _ => Ok(selection.clone()),
        };
        let kept = StackTruncation {
            members: (0..self.members).map(member).collect::<Result<_, _>>()?,
            selection,
            errors: decision.errors,
        };
        let [u_legs, s_legs, vh_legs] = svd_bond_legs(u.space.space().nout(), &kept.selection);
        // Each compact factor is freed before the next one is cut, the dense
        // `s`, whose cut is the smallest, first.
        let s = {
            let compact = s;
            compact.restrict_leg(cx, &s_legs)?
        };
        let mut cut = |compact: Self, legs: &[_]| compact.restrict_leg(cx, legs);
        let (u, vh) = (cut(u, &u_legs)?, cut(vh, &vh_legs)?);
        Ok((Svd { u, s, vh }, kept))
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
    /// [`Self::svd_compact`]'s; a block with fewer rows than columns is also a
    /// [`BatchError::Operation`], found from the spaces. The solver job of a
    /// block also forms the products `w = u vh` and `p = vh† s vh`, on the lane
    /// that solved it; a device stack forms them after the solves, in as many
    /// launches and GEMMs as the device tensor.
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
    /// As [`Self::left_polar`], with `p = u s u†`; a block with fewer columns
    /// than rows is the error.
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
    S: SpectraExec<R, D>,
{
    /// The singular values of every member, without singular vectors:
    /// [`TensorMap::svd_vals`] of member `i`, descending within each sector.
    ///
    /// One entry per coupled sector, in that method's order. As in
    /// [`Self::diagview`], its `values` hold every member's singular values in
    /// member order: with `k = values.len() / self.len()`, member `i` has
    /// `values[i * k..(i + 1) * k]`.
    ///
    /// `rows` and `cols` must be the members' current split. On a serial Host
    /// engine the values are the eager ones bit for bit. They agree with the
    /// `s` of [`Self::svd_compact`] to rounding only: the solver takes another
    /// path without vectors.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let mut member = |values: [f64; 2]| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { values[at[0]] } else { 0.0 }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member([3.0, -4.0])?, member([2.0, 1.0])?])?;
    ///
    /// let spectra = stack.svd_vals(engine, &[0], &[1])?;
    /// let expected: [f64; 4] = [4.0, 3.0, 2.0, 1.0];
    /// for (got, want) in spectra[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// One executor batch with one strided `[m, n, B]` input per nonempty
    /// coupled sector, read in place, and one allocation per sector for the
    /// result, whatever the member count `B`. No singular vector is computed.
    ///
    /// # Errors
    ///
    /// Those of [`Self::svd_compact`].
    ///
    /// # CUDA storage
    ///
    /// One body with the device tensor's [`TensorMap::svd_vals`]. The spectra
    /// of all sectors and members are one download. On given routes the member
    /// count changes no transfer, kernel launch or solver call; inside its one
    /// call per block the solver takes one member after the other.
    pub fn svd_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, BatchError> {
        self.values(cx, rows, cols, &SvdVals)
    }
}

impl<R, D> StackOp<R, D> for SvdVals
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "svd_vals";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::SvdVals, FactorGauge::AsSolved);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Svd);
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        values_routes(source)
    }
}

routed_op!(
    SvdCompact,
    "svd_compact",
    Svd,
    Svd,
    LargestInLeft,
    Block,
    |source| {
        let plan = compact_factor_routes::<R::Mode, R>(source)?;
        let bond = plan.bond_space::<R::Mode, R>(source)?;
        let factors = vec![plan.left_space(source)?, plan.right_space(source)?];
        (factors, Some(bond))
    },
    Svd<T, V>,
    |next, spectrum| Svd {
        u: next()?,
        s: spectrum()?,
        vh: next()?
    },
);
routed_op!(
    SvdFull,
    "svd_full",
    Svd,
    SvdFull,
    LargestInLeft,
    Block,
    |source| {
        let [u, vh, s] = full_svd_spaces::<R::Mode, R>(source)?;
        (vec![u, vh], Some(s))
    },
    Svd<T, V>,
    |next, spectrum| Svd {
        u: next()?,
        s: spectrum()?,
        vh: next()?
    },
);
routed_op!(
    PolarLeft,
    "left_polar",
    Polar,
    LeftPolar,
    AsSolved,
    Block,
    |source| (
        polar_factor_spaces::<R::Mode, R>(source, false)?.into(),
        None
    ),
    LeftPolar<T>,
    |next, _| LeftPolar {
        w: next()?,
        p: next()?
    },
);
routed_op!(
    PolarRight,
    "right_polar",
    Polar,
    RightPolar,
    AsSolved,
    Block,
    |source| {
        let [wh, p] = polar_factor_spaces::<R::Mode, R>(source, true)?;
        (vec![p, wh], None)
    },
    RightPolar<T>,
    |next, _| RightPolar {
        p: next()?,
        wh: next()?
    },
);
