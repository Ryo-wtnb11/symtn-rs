//! Stacked general eigendecompositions: complex factors and spectra whatever
//! the payload.

use super::eigh::{eigen_routes, non_finite_eigenvalue, require_endomorphism};
use super::factor::{missing_factor, StackOp, StackRoutes};
use super::routes::values_routes;
use super::values::{sector_spectra, stack_values_host};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::{AdvancedLinalgScalar, Eig, ExecContext};
use num_complex::Complex64;
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    op::{EigFull, EigVals},
    order_eig_sector, order_eig_values, EigenScratch, EndomorphismFamily, FactorFamily, Solved,
};

/// The scalar of a general eigendecomposition of a payload `D`.
type EigOf<D> = <D as FactorScalar>::Eig;

impl<R, D> StackedTensorMap<R, D>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Mode: TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
    EigOf<D>: TensorScalar,
{
    /// The general eigendecomposition `t v = v d` of every member: member `i`
    /// of `d` and `v` is [`TensorMap::eig_full`] of member `i`, complex for a
    /// real payload too, with its spaces, its order in each coupled sector and
    /// its unit 2-norm eigenvector columns and gauge. `d` is a dense stack;
    /// read its eigenvalues with [`Self::diagview`].
    ///
    /// `rows` and `cols` must be the members' current split (`0..nout` and
    /// `nout..rank`). On a serial engine the factors are the eager ones bit
    /// for bit.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{Eig, GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // `[[0, -x], [x, 0]]`: eigenvalues `-ix` and `ix`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         x * (at[0] as f64 - at[1] as f64)
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member(1.0)?, member(3.0)?])?;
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
    /// The solve of [`Self::eigh_full`] on Host with a general eigensolver;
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
    ///   converge or an eigenvector without a finite norm, and
    ///   [`Error::InvalidArgument`] for leg roles other than the current
    ///   split. As for [`Self::eigh_full`], the solver does not say which
    ///   member failed.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no general eigensolver, so the call does not
    /// compile.
    #[cfg_attr(
        feature = "cuda",
        doc = "
```compile_fail,E0599
use symtn::sector::U1FusionRule;
use symtn::{CudaEngine, CudaStorage, StackedTensorMap};
fn factor(
    cx: &mut CudaEngine,
    stack: &StackedTensorMap<U1FusionRule, f64, CudaStorage<f64>>,
) {
    let _ = stack.eig_full(cx, &[0], &[1]);
}
```"
    )]
    #[allow(clippy::type_complexity)]
    pub fn eig_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<StackedTensorMap<R, <D as FactorScalar>::Eig>>, BatchError> {
        let solved = self.solve_host(cx, rows, cols, &EigFull)?;
        let (mut factors, spectrum) = self.stacks(solved)?;
        Ok(Eig {
            d: spectrum.ok_or_else(missing_factor)?,
            v: factors.next().ok_or_else(missing_factor)?,
        })
    }

    /// The general eigenvalues of every member, without eigenvectors:
    /// [`TensorMap::eig_vals`] of member `i`, as `Complex64` at every payload
    /// scalar and in its order.
    ///
    /// One entry per coupled sector, in that method's order. As in
    /// [`Self::diagview`], its `values` hold every member's eigenvalues in
    /// member order: with `n = values.len() / self.len()`, member `i` has
    /// `values[i * n..(i + 1) * n]`.
    ///
    /// `rows` and `cols` must be the members' current split. On a serial
    /// engine the values are the eager ones bit for bit. They agree with the
    /// `d` of [`Self::eig_full`] to rounding only: the solver takes another
    /// path without vectors.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // `[[0, -x], [x, 0]]`: eigenvalues `-ix` and `ix`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         x * (at[0] as f64 - at[1] as f64)
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member(1.0)?, member(3.0)?])?;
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
    /// One executor batch with one strided `[n, n, B]` input per nonempty
    /// coupled sector, read in place, and one allocation per sector for the
    /// result, whatever the member count `B`. No eigenvector is computed.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eig_full`] but for the eigenvectors.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no general eigensolver, so the call does not
    /// compile.
    #[cfg_attr(
        feature = "cuda",
        doc = "
```compile_fail,E0599
use symtn::sector::U1FusionRule;
use symtn::{CudaEngine, CudaStorage, StackedTensorMap};
fn factor(
    cx: &mut CudaEngine,
    stack: &StackedTensorMap<U1FusionRule, f64, CudaStorage<f64>>,
) {
    let _ = stack.eig_vals(cx, &[0], &[1]);
}
```"
    )]
    pub fn eig_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, Complex64>>, BatchError>
    {
        let routes = self.routes(rows, cols, &EigVals)?;
        let publish = FactorScalar::widen_complex;
        let solved = stack_values_host(&mut cx.engines(), self, &routes, &EigVals, publish)?;
        Ok(sector_spectra(&self.space, &routes, solved)?)
    }
}

impl<R, D> StackOp<R, D> for EigFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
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
