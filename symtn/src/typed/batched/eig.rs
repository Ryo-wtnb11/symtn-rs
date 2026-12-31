//! General eigendecompositions: complex factors and spectra whatever the
//! payload.

use super::eigh::{eigen_routes, non_finite_eigenvalue, require_endomorphism};
use super::factor::{factor_stack_host, StackPayloads};
use super::factor::{missing_factor, StackOp, StackRoutes};
use super::routes::values_routes;
use super::truncation::StackTruncation;
use super::values::{sector_spectra, stack_values_host, SolvedValues};
use super::*;
use crate::typed::dispatch::{TypedTensorTransformDispatch, TypedTruncationDispatch};
use crate::typed::factorize::{bond_legs, truncate_bond};
use crate::typed::{
    AdvancedLinalgScalar, Eig, ExecContext, ExecToken, TruncatedSelection, Truncation,
    TypedStorage, EXEC,
};
use num_complex::Complex64;
use symtn_core::MultiplicityFreeFusion;
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    op::{EigFull, EigVals},
    order_eig_sector, order_eig_values, EigenScratch, EndomorphismFamily, FactorFamily, Solved,
};

/// The scalar of a general eigendecomposition of a payload `D`.
pub(super) type EigOf<D> = <D as FactorScalar>::Eig;

/// The general eigendecompositions of tensors and stacks on one storage.
#[doc(hidden)]
pub trait EigExec<R, D>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// The storage of the complex factors.
    type Factor: TypedStorage<R, EigOf<D>> + StackExec<EigOf<D>>;

    /// [`Tensor::eig_full`].
    #[allow(clippy::type_complexity)]
    fn eig_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<Tensor<R, EigOf<D>, Self::Factor>>, Error>;

    /// [`Tensor::eig_trunc`].
    #[allow(clippy::type_complexity)]
    fn eig_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<
        (
            Eig<Tensor<R, EigOf<D>, Self::Factor>>,
            TruncatedSelection<R>,
        ),
        Error,
    >
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>;

    /// [`Tensor::eig_vals`].
    fn eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<SectorSpectrum<R::Sector, Complex64>>, Error>;

    /// The payloads of `op`, a decomposition with eigenvectors, on every member
    /// of `source`, whose structure `routes` admitted.
    fn stack_eig_full<O: StackOp<R, D, Factor = EigOf<D>, Spectrum = EigOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Self::Factor, Self::Factor>, BatchError>;

    /// The eigenvalues of every member of `source`, whose structure `routes`
    /// admitted.
    fn stack_eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<SolvedValues<Complex64>, BatchError>;
}

impl<R, D> EigExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
    EigOf<D>: TensorScalar,
{
    type Factor = Vec<EigOf<D>>;

    fn eig_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<Tensor<R, EigOf<D>>>, Error> {
        t.eig_full_host(engines, rows, cols)
    }

    fn eig_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<
        (
            Eig<Tensor<R, EigOf<D>, Self::Factor>>,
            TruncatedSelection<R>,
        ),
        Error,
    >
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    {
        let Eig { d, v } = t.eig_full_host(engines, rows, cols)?;
        let spectra = d.diagview(&mut *engines)?;
        let (v, d, found) = truncate_bond(engines, &v, &d, &spectra, truncation)?;
        Ok((Eig { d, v }, found))
    }

    fn eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<SectorSpectrum<R::Sector, Complex64>>, Error> {
        t.eig_vals_host(engines, rows, cols)
    }

    fn stack_eig_full<O: StackOp<R, D, Factor = EigOf<D>, Spectrum = EigOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<StackPayloads<Vec<EigOf<D>>, Vec<EigOf<D>>>, BatchError> {
        factor_stack_host(engines, source, routes, op)
    }

    fn stack_eig_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensor<R, D>,
        routes: &StackRoutes<R>,
    ) -> Result<SolvedValues<Complex64>, BatchError> {
        stack_values_host(
            engines,
            source,
            routes,
            &EigVals,
            FactorScalar::widen_complex,
        )
    }
}

impl<R, D, S> StackedTensor<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: AdvancedLinalgScalar,
    EigOf<D>: TensorScalar,
    S: EigExec<R, D>,
{
    /// The general eigendecomposition `t v = v d` of every member: member `i`
    /// of `d` and `v` is [`Tensor::eig_full`] of member `i`, complex for a
    /// real payload too, with its spaces, its order in each coupled sector and
    /// its unit 2-norm eigenvector columns and gauge. `d` is a dense stack;
    /// read its eigenvalues with [`Self::diagview`].
    ///
    /// `rows` and `cols` are that method's, with the *Leg roles* of
    /// [`Self::qr_compact`]. On the current split of a serial Host engine the
    /// factors are the eager ones bit for bit.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eig, GradedSpace, StackedTensor, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// // `[[0, -x], [x, 0]]`: eigenvalues `-ix` and `ix`.
    /// let mut member = |x: f64| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         x * (at[0] as f64 - at[1] as f64)
    ///     })
    /// };
    /// let stack = StackedTensor::pack(&[member(1.0)?, member(3.0)?])?;
    ///
    /// let Eig { d, v } = stack.eig_full(engine, &[0], &[1])?;
    /// // One entry per sector, the members one after the other.
    /// for (got, want) in d.diagview(engine)?[0].values.iter().zip([-1.0, 1.0, -3.0, 3.0]) {
    ///     assert!((got - Complex64::new(0.0, want)).norm() < 1e-12);
    /// }
    /// assert_eq!(v.len(), 2);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// **Host**: the solve of [`Self::eigh_full`] with a general eigensolver;
    /// order, normalization and gauge of the eigenvectors run on the calling
    /// thread.
    ///
    /// # Errors
    ///
    /// The call fails as a whole, and no factor is returned.
    ///
    /// - [`BatchError::MemberRejected`] lists every member with a non-finite
    ///   eigenvalue, found after the solves.
    /// - [`BatchError::Operation`] is the error the eager operation reports,
    ///   for a non-finite entry of a member, an eigensolver that does not
    ///   converge or an eigenvector without a finite norm, and for leg roles
    ///   its permute refuses. As for [`Self::eigh_full`], the solver does not say which
    ///   member failed.
    ///
    /// # CUDA storage
    ///
    /// Each block of each member is solved, checked and refused as by the
    /// device's [`Tensor::eig_full`], one after the other: a stack saves the
    /// scans, downloads and the launch that writes the eigenvectors, one each
    /// whatever `B`, but no solver call. A failed solve or check is a
    /// [`BatchError::Solver`], which names the block and not the member.
    #[allow(clippy::type_complexity)]
    pub fn eig_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<StackedTensor<R, <D as FactorScalar>::Eig, S::Factor>>, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            let routes = StackOp::<R, D>::routes(&EigFull, &t.space)?;
            let payloads = S::stack_eig_full(EXEC, engines, t, &routes, &EigFull)?;
            let (mut factors, spectrum) = t.stacks((routes, payloads))?;
            Ok(Eig {
                d: spectrum.ok_or_else(missing_factor)?,
                v: factors.next().ok_or_else(missing_factor)?,
            })
        })
    }

    /// The truncated general eigendecomposition `t v = v d` of every member
    /// on one common bond, with the [`StackTruncation`] that decided it.
    ///
    /// Each member is decided alone, as by [`Tensor::eig_trunc`], and the
    /// common bond, its errors and the rank it can reach are
    /// [`Self::svd_trunc`]'s, with eigenpairs in place of singular triplets.
    /// A member's factors are its [`Self::eig_full`] restricted to
    /// `kept.selection`.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eig, GradedSpace, StackedTensor, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 3)])?;
    /// // Upper triangular, with the eigenvalues on the diagonal.
    /// let mut member = |values: [f64; 3]| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| match at[0].cmp(&at[1]) {
    ///         std::cmp::Ordering::Equal => values[at[0]],
    ///         std::cmp::Ordering::Less => 1.0,
    ///         std::cmp::Ordering::Greater => 0.0,
    ///     })
    /// };
    /// let stack = StackedTensor::pack(&[member([-4.0, 1.0, 2.0])?, member([1.0, 2.0, 5.0])?])?;
    ///
    /// let (Eig { d, .. }, kept) = stack.eig_trunc(engine, &[0], &[1], &Truncation::rank(1))?;
    /// // Alone, member 0 keeps -4 and member 1 keeps 5, the first and the last
    /// // state of the ascending order. The common bond has both.
    /// for (got, want) in d.diagview(engine)?[0].values.iter().zip([-4.0, 2.0, 1.0, 5.0]) {
    ///     assert!((got - Complex64::from(want)).norm() < 1e-12);
    /// }
    /// // The discarded eigenvalues: 1 of member 0 and 2 of member 1.
    /// assert!((kept.errors[0] - 1.0).abs() < 1e-12);
    /// assert!((kept.errors[1] - 2.0).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// [`Self::eig_full`]'s, one [`Self::diagview`] of `d`, one spectrum-sized
    /// decision per member, and one [`Self::restrict_leg`] of each factor.
    ///
    /// # CUDA storage
    ///
    /// Beyond [`Self::eig_full`] the transfers and launches of
    /// [`Self::svd_trunc`], for the complex `d` and the one factor `v`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eig_full`], and those of
    /// [`GradedSpace::find_truncated`] and [`Self::restrict_leg`] as
    /// [`BatchError::Operation`].
    #[allow(clippy::type_complexity)]
    pub fn eig_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<
        (
            Eig<StackedTensor<R, <D as FactorScalar>::Eig, S::Factor>>,
            StackTruncation<R>,
        ),
        BatchError,
    >
    where
        R::Mode: TypedTruncationDispatch<R>,
    {
        let Eig { d, v } = self.eig_full(cx, rows, cols)?;
        let (d, kept) = d.truncate_bond(cx, truncation)?;
        let [legs, ..] = bond_legs(v.space.space().nout(), &kept.selection);
        let v = v.restrict_leg(cx, &legs)?;
        Ok((Eig { d, v }, kept))
    }

    /// The general eigenvalues of every member, without eigenvectors:
    /// [`Tensor::eig_vals`] of member `i`, as `Complex64` at every payload
    /// scalar and in its order.
    ///
    /// One entry per coupled sector, in that method's order. As in
    /// [`Self::diagview`], its `values` hold every member's eigenvalues in
    /// member order: with `n = values.len() / self.len()`, member `i` has
    /// `values[i * n..(i + 1) * n]`.
    ///
    /// Leg roles are [`Self::eig_full`]'s. On the current split of a serial Host
    /// engine the values are the eager ones bit for bit. They agree with the
    /// `d` of [`Self::eig_full`] to rounding only: the solver takes another
    /// path without vectors.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, StackedTensor, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// // `[[0, -x], [x, 0]]`: eigenvalues `-ix` and `ix`.
    /// let mut member = |x: f64| {
    ///     Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         x * (at[0] as f64 - at[1] as f64)
    ///     })
    /// };
    /// let stack = StackedTensor::pack(&[member(1.0)?, member(3.0)?])?;
    ///
    /// let spectra = stack.eig_vals(engine, &[0], &[1])?;
    /// for (got, want) in spectra[0].values.iter().zip([-1.0, 1.0, -3.0, 3.0]) {
    ///     assert!((got - Complex64::new(0.0, want)).norm() < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// **Host**: one executor batch with one strided `[n, n, B]` input per
    /// nonempty coupled sector, and one allocation per sector
    /// for the result, whatever the member count `B`. No eigenvector is
    /// computed.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eig_full`] but for the eigenvectors.
    ///
    /// # CUDA storage
    ///
    /// [`Self::eig_full`]'s without its eigenvectors and their check.
    pub fn eig_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, Complex64>>, BatchError>
    {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            let routes = StackOp::<R, D>::routes(&EigVals, &t.space)?;
            let solved = S::stack_eig_vals(EXEC, engines, t, &routes)?;
            Ok(sector_spectra(&t.space, &routes, solved)?)
        })
    }
}

impl<R, D> StackOp<R, D> for EigFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    const NAME: &'static str = "eig_full";
    /// The gauge follows the normalization of the columns, in
    /// [`StackOp::settle`].
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Eig, FactorGauge::AsSolved);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Eig);
    type Factor = EigOf<D>;
    type Spectrum = EigOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        eigen_routes(source, DenseFactorization::Eig, EndomorphismFamily::EigFull)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        non_finite_eigenvalue(error)
    }

    fn settle(
        &self,
        shapes: &[[usize; 2]],
    ) -> impl FnMut(&mut Solved<'_, EigOf<D>, EigOf<D>>) -> Result<(), OperationError> + Send {
        let max_n = shapes.iter().map(|shape| shape[0]).max().unwrap_or(0);
        let mut scratch = EigenScratch::for_order(max_n);
        move |solved| {
            let [vectors, _] = &mut solved.payload;
            order_eig_sector(solved.spectra, vectors, &mut scratch)
        }
    }
}

impl<R, D> StackOp<R, D> for EigVals
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "eig_vals";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::EigVals, FactorGauge::AsSolved);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Eig);
    type Factor = EigOf<D>;
    type Spectrum = EigOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        require_endomorphism(source, EndomorphismFamily::EigVals)?;
        values_routes(source)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        non_finite_eigenvalue(error)
    }

    fn settle(
        &self,
        _: &[[usize; 2]],
    ) -> impl FnMut(&mut Solved<'_, EigOf<D>, EigOf<D>>) -> Result<(), OperationError> + Send {
        |solved| order_eig_values(solved.spectra)
    }
}
