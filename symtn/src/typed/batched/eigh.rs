use super::factor::{missing_factor, StackFactorExec, StackOp, StackRoutes};
use super::routes::{factor_routes, regions_of, values_routes, Read};
use super::truncation::StackTruncation;
use super::values::SpectraExec;
use super::*;
use crate::typed::dispatch::TypedTruncationDispatch;
use crate::typed::factorize::{bond_legs, RealSpectra};
use crate::typed::{Eigh, ExecContext, Truncation};
use symtn_dense::{DenseError, DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    op::{EighFull, EighVals},
    order_eigh_sector, order_eigh_values, EigenScratch, EndomorphismFamily, FactorFamily, Solved,
    EIGH_EIGENVALUE_CHECK, EIG_EIGENVALUE_CHECK,
};

impl<R, D, S> StackedTensor<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: StackFactorExec<R, D, EighFull>,
{
    /// The Hermitian eigendecomposition `t v = v d` of every member: member
    /// `i` of `d` and `v` is [`Tensor::eigh_full`] of member `i`, with its
    /// spaces, ascending order and gauge. `d` is a dense stack; read its
    /// eigenvalues with [`Self::diagview`].
    ///
    /// `rows`, `cols` and `hermitian_tol` are that method's, with the *Leg
    /// roles* of [`Self::qr_compact`]. On the current split of a serial Host
    /// engine the factors are the eager ones bit for bit; on a pooled one, or
    /// after a permute, they may differ in the last bits.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, StackedTensor, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// // Eigenvalues `x - 1` and `x + 1`.
    /// let mut member = |x: f64| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { x } else { 1.0 }
    ///     })
    /// };
    /// let rho = StackedTensor::pack(&[member(1.0)?, member(5.0)?])?;
    ///
    /// let Eigh { d, v } = rho.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    /// let spectra = d.diagview(engine)?;
    /// // One entry per sector, the members one after the other.
    /// let expected: [f64; 4] = [0.0, 2.0, 4.0, 6.0];
    /// for (got, want) in spectra[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// assert_eq!(v.len(), 2);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The coupled-sector routes are derived per call, as eager does, once
    /// whatever the member count `B`.
    ///
    /// **Host**: every member is admitted (the eager Hermitian and
    /// finite-input rules) before any member is solved. The solve is one
    /// executor batch with one strided `[n, n, B]` input per nonempty coupled
    /// sector. Two output buffers are allocated. The solver's
    /// output (as large as `v` plus the eigenvalues) stays in the caller's
    /// CPU engine between calls while it fits the engine's limit
    /// ([`crate::scratch`]); beyond the limit it is allocated per call. The
    /// number of allocations of a warm call does not grow with `B` on a
    /// serial engine.
    ///
    /// **CUDA**: each member is solved as eager's CUDA route solves it, in
    /// submissions shared by all members. Per call, whatever `B`: one
    /// admission upload, launch and download; for the small blocks, one
    /// upload of a job table (a block and member each), one launch of symtn's
    /// small-block EIGH and one download of its statuses; for each other
    /// coupled sector, one Tenferro solver call (which reads its solver
    /// status, a host barrier, inside the backend), one strided copy of its
    /// eigenvalues onto `d`'s diagonals, one gauge launch and one copy into
    /// `v`; and for those sectors together one spectra download, from which
    /// the host derives the ascending order, and one upload of the ordered
    /// values. A sector whose solver order is not ascending takes its columns
    /// through a gather, with a `[B · n, 2]` index upload, before that copy.
    /// `d` and `v` are one zeroed device allocation each (a memset, no
    /// upload). Every buffer is freed in the order of the engine's stream,
    /// after the work submitted before, also when the call fails. A solver
    /// call is one cuSOLVER `XsyevBatched` launch on cuSOLVER 11.7.1 or
    /// newer; an older library runs one `syevd` per member inside it. With
    /// `B > 1` that batched solver may differ from eager in the last bits, so
    /// device results are deterministic for a fixed `B` but not bit-stable
    /// across `B`.
    ///
    /// # Errors
    ///
    /// The batch fails as a whole, and no factor is returned.
    ///
    /// - [`BatchError::MemberRejected`] lists every non-Hermitian member,
    ///   found before any solve, or every member with a non-finite
    ///   eigenvalue, found after the solves.
    /// - [`BatchError::Operation`] is the error the eager operation reports,
    ///   also for leg roles its permute refuses. Each member's first failing coupled sector decides, as in
    ///   eager: on Host an eigensolver that does not converge is the error of
    ///   the whole call. The solver does not say which member of a sector
    ///   failed, so when members are already rejected the sector is solved
    ///   again for each of the others.
    /// - [`BatchError::Solver`] on CUDA, when the solver reports a numerical
    ///   failure on a block.
    #[allow(clippy::type_complexity)]
    pub fn eigh_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, StackedTensor<R, RealOf<D>, S::Spectrum>>, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            // Checked before the admission of a member, which reads every
            // `InvalidArgument` of the region check as a non-Hermitian member.
            hermitian_tol.validate().map_err(Error::from)?;
            let solved = t.solve_blocks(engines, &EighFull { hermitian_tol })?;
            let (mut factors, spectrum) = t.stacks(solved)?;
            Ok(Eigh {
                d: spectrum.ok_or_else(missing_factor)?,
                v: factors.next().ok_or_else(missing_factor)?,
            })
        })
    }

    /// The truncated Hermitian eigendecomposition `t ≈ v d v^H` of every
    /// member on one common bond, with the [`StackTruncation`] that decided
    /// it.
    ///
    /// Each member is decided alone, as by [`Tensor::eigh_trunc`], and the
    /// common bond, its errors and the rank it can reach are
    /// [`Self::svd_trunc`]'s, with eigenpairs in place of singular triplets.
    /// A member's factors are its [`Self::eigh_full`] restricted to
    /// `kept.selection`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, StackedTensor, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 3)])?;
    /// let mut member = |values: [f64; 3]| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { values[at[0]] } else { 0.0 }
    ///     })
    /// };
    /// let stack = StackedTensor::pack(&[member([-4.0, 1.0, 2.0])?, member([1.0, 2.0, 5.0])?])?;
    ///
    /// let (Eigh { d, .. }, kept) =
    ///     stack.eigh_trunc(engine, &[0], &[1], HermitianTol::DEFAULT, &Truncation::rank(1))?;
    /// // Alone, member 0 keeps -4 and member 1 keeps 5, the first and the last
    /// // state of the ascending order. The common bond has both.
    /// let expected: [f64; 4] = [-4.0, 2.0, 1.0, 5.0];
    /// for (got, want) in d.diagview(engine)?[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// // The discarded eigenvalues: 1 of member 0 and 2 of member 1.
    /// assert!((kept.errors[0] - 1.0).abs() < 1e-12);
    /// assert!((kept.errors[1] - 2.0).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// [`Self::eigh_full`]'s, one [`Self::diagview`] of `d`, one
    /// spectrum-sized decision per member, and one [`Self::restrict_leg`] of
    /// each factor.
    ///
    /// # CUDA storage
    ///
    /// Beyond [`Self::eigh_full`] the transfers and launches of
    /// [`Self::svd_trunc`], for `d` and the one factor `v`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eigh_full`], and those of
    /// [`GradedSpace::find_truncated`] and [`Self::restrict_leg`] as
    /// [`BatchError::Operation`].
    #[allow(clippy::type_complexity)]
    pub fn eigh_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
        truncation: &Truncation,
    ) -> Result<
        (
            Eigh<Self, StackedTensor<R, RealOf<D>, S::Spectrum>>,
            StackTruncation<R>,
        ),
        BatchError,
    >
    where
        R::Mode: TypedTruncationDispatch<R>,
        S::Spectrum: StackExec<RealOf<D>>,
    {
        let Eigh { d, v } = self.eigh_full(cx, rows, cols, hermitian_tol)?;
        let (d, kept) = d.truncate_bond(cx, truncation)?;
        let [legs, ..] = bond_legs(v.space.space().nout(), &kept.selection);
        let v = v.restrict_leg(cx, &legs)?;
        Ok((Eigh { d, v }, kept))
    }
}

impl<R, D, S> StackedTensor<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: SpectraExec<R, D>,
{
    /// The Hermitian eigenvalues of every member, without eigenvectors:
    /// [`Tensor::eigh_vals`] of member `i`, ascending within each sector.
    ///
    /// One entry per coupled sector, in that method's order. As in
    /// [`Self::diagview`], its `values` hold every member's eigenvalues in
    /// member order: with `n = values.len() / self.len()`, member `i` has
    /// `values[i * n..(i + 1) * n]`.
    ///
    /// The members are admitted as by [`Self::eigh_full`], with its leg roles.
    /// On the current split of a serial Host engine the values are the
    /// eager ones bit for bit. They agree with the `d` of `eigh_full` to
    /// rounding only: the solver takes another path without vectors.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, HermitianTol, StackedTensor, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// // Eigenvalues `x - 1` and `x + 1`.
    /// let mut member = |x: f64| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { x } else { 1.0 }
    ///     })
    /// };
    /// let rho = StackedTensor::pack(&[member(1.0)?, member(5.0)?])?;
    ///
    /// let spectra = rho.eigh_vals(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    /// let expected: [f64; 4] = [0.0, 2.0, 4.0, 6.0];
    /// for (got, want) in spectra[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// One executor batch with one strided `[n, n, B]` input per nonempty
    /// coupled sector, and one allocation per sector for the
    /// result, whatever the member count `B`. No eigenvector is computed.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eigh_full`].
    ///
    /// # CUDA storage
    ///
    /// One body with the device tensor's [`Tensor::eigh_vals`], on the
    /// admission and routes of [`Self::eigh_full`]. The spectra of all sectors
    /// and members are one download. On given routes the member count changes
    /// no transfer, kernel launch or solver call; inside its one call per
    /// block the solver takes all members in one launch from cuSOLVER 11.7.1
    /// on, and one after the other before.
    pub fn eigh_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            hermitian_tol.validate().map_err(Error::from)?;
            t.values(engines, &EighVals { hermitian_tol })
        })
    }
}

/// `eigh_full` keeps every eigenpair, so nothing in its routes depends on the
/// payload.
impl<R, D> StackOp<R, D> for EighFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    const NAME: &'static str = "eigh_full";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Eigh, FactorGauge::LargestInLeft);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Eigh);
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        eigen_routes(
            source,
            DenseFactorization::Eigh,
            EndomorphismFamily::EighFull,
        )
    }

    /// The Hermitian rule also rejects every non-finite entry, so there is no
    /// separate finite-input scan.
    fn admit(&self, member: &[D], routes: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        admit_hermitian(member, routes, self.hermitian_tol)
    }

    fn hermitian_tol(&self) -> Option<HermitianTol> {
        Some(self.hermitian_tol)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        non_finite_eigenvalue(error)
    }

    fn settle(
        &self,
        shapes: &[[usize; 2]],
    ) -> impl FnMut(&mut Solved<'_, D, RealOf<D>>) -> Result<(), OperationError> + Send {
        let max_n = shapes.iter().map(|shape| shape[0]).max().unwrap_or(0);
        let mut scratch = EigenScratch::for_order(max_n);
        move |solved| {
            let [vectors, _] = &mut solved.payload;
            order_eigh_sector(solved.spectra, vectors, &mut scratch)
        }
    }
}

impl<R, D> StackOp<R, D> for EighVals
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "eigh_vals";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::EighVals, FactorGauge::AsSolved);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Eigh);
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        require_endomorphism(source, EndomorphismFamily::EighVals)?;
        values_routes(source)
    }

    fn admit(&self, member: &[D], routes: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        admit_hermitian(member, routes, self.hermitian_tol)
    }

    fn hermitian_tol(&self) -> Option<HermitianTol> {
        Some(self.hermitian_tol)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        non_finite_eigenvalue(error)
    }

    fn settle(
        &self,
        _: &[[usize; 2]],
    ) -> impl FnMut(&mut Solved<'_, D, RealOf<D>>) -> Result<(), OperationError> + Send {
        |solved| order_eigh_values(solved.spectra)
    }
}

/// Eager's structural admission of an eigenvalue problem: an endomorphism
/// whose blocks stack rows and columns alike.
pub(super) fn require_endomorphism<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    family: EndomorphismFamily,
) -> Result<(), Error> {
    family.require_endomorphism(source.space().homspace())?;
    let regions = regions_of(source)?;
    symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(&regions, family)?;
    Ok(())
}

/// The routes of the eigendecomposition `kernel`: each coupled sector's rank
/// is its full `n`.
pub(super) fn eigen_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    kernel: DenseFactorization,
    family: EndomorphismFamily,
) -> Result<StackRoutes<R>, Error>
where
    R: TypedSectorAdmission<
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra,
{
    require_endomorphism(source, family)?;
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<
        symtn_core::MultiplicityFreeFusion,
        R,
    >(source)?;
    let middle = plan.bond_space::<symtn_core::MultiplicityFreeFusion, R>(source)?;
    let vectors = [plan.left_space(source)?];
    factor_routes(source, kernel, Read::Block, vectors, Some(middle))
}

/// symtn's own eigenvalue checks fail for the member they ran on; any other
/// error is the whole call's.
pub(super) fn non_finite_eigenvalue(error: OperationError) -> Result<MemberFault, OperationError> {
    match error {
        OperationError::Dense(DenseError::NumericalFailure {
            op: EIGH_EIGENVALUE_CHECK | EIG_EIGENVALUE_CHECK,
            ..
        }) => Ok(MemberFault::NonFiniteEigenvalue),
        error => Err(error),
    }
}

/// Eager's Hermitian rule on one member, which also refuses every non-finite
/// entry.
fn admit_hermitian<R, D: FactorScalar>(
    member: &[D],
    routes: &StackRoutes<R>,
    hermitian_tol: HermitianTol,
) -> Result<Option<MemberFault>, Error> {
    let regions = &routes.source_regions;
    match symtn_matrixalgebra::seam::validate_hermitian_regions(member, regions, hermitian_tol) {
        Ok(()) => Ok(None),
        // The routes admitted the shapes, so this is the content rule,
        // the only other error the check reports.
        Err(OperationError::InvalidArgument { .. }) => Ok(Some(MemberFault::NotHermitian)),
        Err(other) => Err(other.into()),
    }
}
