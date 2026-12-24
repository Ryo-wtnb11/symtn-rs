#[cfg(feature = "cuda")]
use super::factor::CudaStackOp;
use super::factor::{StackFactorExec, StackFactors, StackOp, StackRoutes};
use super::routes::{factor_routes, Read};
use super::*;
use crate::typed::{Eigh, ExecContext};
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{op::EighFull, EighScratch, FactorFamily, Solved};

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: StackFactorExec<R, D, EighFull>,
{
    /// The Hermitian eigendecomposition `t v = v d` of every member: member
    /// `i` of `d` and `v` is [`TensorMap::eigh_full`] of member `i`, with its
    /// spaces, ascending order and gauge. `d` is a dense stack; read its
    /// eigenvalues with [`Self::diagview`].
    ///
    /// `rows`, `cols` and `hermitian_tol` are that method's. A stack has no
    /// batched permute, so `rows` and `cols` must be the members' current
    /// split (`0..nout` and `nout..rank`). On a serial Host engine the
    /// factors are the eager ones bit for bit; on a pooled one they may
    /// differ in the last bits where the solver runs a block at another
    /// thread width than eager.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // Eigenvalues `x - 1` and `x + 1`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { x } else { 1.0 }
    ///     })
    /// };
    /// let rho = StackedTensorMap::pack(&[member(1.0)?, member(5.0)?])?;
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
    /// sector, read in place. Two output buffers are allocated. The solver's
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
    ///   and [`Error::InvalidArgument`] for leg roles other than the current
    ///   split. Each member's first failing coupled sector decides, as in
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
    ) -> Result<Eigh<Self, StackedTensorMap<R, RealOf<D>, S::Spectrum>>, BatchError> {
        // Checked before the admission of a member, which reads every
        // `InvalidArgument` of the region check as a non-Hermitian member.
        hermitian_tol.validate().map_err(Error::from)?;
        self.factor(cx, rows, cols, &EighFull { hermitian_tol })
    }
}

/// `eigh_full` keeps every eigenpair, so nothing in its routes depends on the
/// payload.
impl<R, D> StackOp<R, D> for EighFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    const NAME: &'static str = "eigh_full";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Eigh, FactorGauge::LargestInLeft);
    const FAMILY: FactorFamily = FactorFamily::Eigh;
    type Output<S: FactorExec<R, D>> =
        Eigh<StackedTensorMap<R, D, S>, StackedTensorMap<R, RealOf<D>, S::Spectrum>>;

    /// Eager's routes: each coupled sector's rank is its full `n`.
    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        let space = source.space();
        symtn_matrixalgebra::seam::EndomorphismFamily::EighFull
            .require_endomorphism(space.homspace())?;
        let regions = space
            .structure()
            .coupled_sector_regions(space.nout())?
            .ok_or(OperationError::Internal {
                message: "a stacked eigh_full needs packed coupled-sector regions",
            })?;
        if regions.iter().any(|region| region.rows() != region.cols()) {
            return Err(OperationError::SpaceMismatch {
                message: symtn_matrixalgebra::seam::EIGH_NOT_SQUARE,
            }
            .into());
        }
        symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(
            &regions,
            symtn_matrixalgebra::seam::EndomorphismFamily::EighFull,
        )?;
        let plan = symtn_matrixalgebra::seam::compact_factor_routes::<
            symtn_core::MultiplicityFreeAdmissionMode,
            R,
        >(source)?;
        let middle = plan.bond_space::<symtn_core::MultiplicityFreeAdmissionMode, R>(source)?;
        let kernel = DenseFactorization::Eigh;
        let vectors = [plan.left_space(source)?];
        factor_routes(source, kernel, Read::Block, vectors, Some(middle))
    }

    /// The Hermitian rule also rejects every non-finite entry, so there is no
    /// separate finite-input scan.
    fn admit(&self, member: &[D], routes: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        match symtn_matrixalgebra::seam::validate_hermitian_regions(
            member,
            &routes.source_regions,
            self.hermitian_tol,
        ) {
            Ok(()) => Ok(None),
            // The routes admitted the shapes, so this is the content rule,
            // the only other error the check reports.
            Err(OperationError::InvalidArgument { .. }) => Ok(Some(MemberFault::NotHermitian)),
            Err(other) => Err(other.into()),
        }
    }

    fn settle(
        &self,
        shapes: &[[usize; 2]],
    ) -> impl FnMut([usize; 2], &mut Solved<'_, D>) -> Result<(), MemberFault> + Send {
        let max_n = shapes.iter().map(|shape| shape[0]).max().unwrap_or(0);
        let mut scratch = EighScratch::<D>::for_order(max_n);
        move |[n, _], solved| {
            let [vectors, _] = &mut solved.payload;
            symtn_matrixalgebra::seam::order_eigh_sector(solved.real, vectors, n, &mut scratch)
                .map_err(|_| MemberFault::NonFiniteEigenvalue)
        }
    }

    fn finish<S: FactorExec<R, D>>(
        &self,
        mut factors: StackFactors<'_, R, D, S>,
    ) -> Result<Self::Output<S>, Error> {
        Ok(Eigh {
            d: factors.real()?,
            v: factors.payload()?,
        })
    }
}

#[cfg(feature = "cuda")]
impl<R, D> CudaStackOp<R, D> for EighFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    fn hermitian_tol(&self) -> Option<HermitianTol> {
        Some(self.hermitian_tol)
    }
}
