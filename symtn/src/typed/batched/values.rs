//! The spectra of tensors and stacks without factors.

use super::factor::{missing_factor, solve_stack_host, StackOp, StackRoutes};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::RealSpectra;
use crate::typed::{ExecContext, ExecToken, EXEC};

/// One list per solved coupled sector, in the source's order: the values of
/// every member, one member after the other.
pub(super) type SolvedValues<V> = Vec<Vec<V>>;

/// The eigenvalues of Hermitian tensors and the singular values of tensors,
/// and of stacks of them, on one storage.
#[doc(hidden)]
pub trait SpectraExec<R, D>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// [`TensorMap::eigh_vals`].
    fn eigh_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, Error>;

    /// [`TensorMap::svd_vals`].
    fn svd_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, Error>;

    /// The spectra of `op` on every member of `source`, whose structure
    /// `routes` admitted.
    fn stack_values<O: StackOp<R, D, Spectrum = RealOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<SolvedValues<RealOf<D>>, BatchError>;
}

impl<R, D> SpectraExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    fn eigh_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, Error> {
        t.eigh_vals_host(engines, rows, cols, hermitian_tol)
    }

    fn svd_vals(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, Error> {
        t.svd_vals_host(engines, rows, cols)
    }

    fn stack_values<O: StackOp<R, D, Spectrum = RealOf<D>>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D>,
        routes: &StackRoutes<R>,
        op: &O,
    ) -> Result<SolvedValues<RealOf<D>>, BatchError> {
        stack_values_host(engines, source, routes, op, |value| value)
    }
}

/// The Host body of the values-only `op`, each value published by `publish`.
pub(super) fn stack_values_host<R, D, O, V>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D>,
    routes: &StackRoutes<R>,
    op: &O,
    publish: impl Fn(O::Spectrum) -> V + Sync,
) -> Result<SolvedValues<V>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: StackOp<R, D>,
    V: Send,
{
    let mut solved = Vec::with_capacity(routes.shapes.len());
    solve_stack_host(engines, source, routes, op, |_, block| {
        solved.push(block.spectra.iter().map(|&value| publish(value)).collect());
    })?;
    Ok(solved)
}

/// `solved` as the spectra of a tensor or stack on `space`: one entry per
/// coupled sector in label order, empty where nothing was solved.
pub(super) fn sector_spectra<R, V>(
    space: &BoundDynamicFusionMapSpace<R>,
    routes: &StackRoutes<R>,
    solved: SolvedValues<V>,
) -> Result<Vec<SectorSpectrum<R::Sector, V>>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    let mut solved = solved.into_iter();
    let regions = routes.source_regions.iter();
    let raw = regions
        .map(|region| {
            let values = match region.range().is_empty() {
                true => Vec::new(),
                false => solved.next().ok_or_else(missing_factor)?,
            };
            let sector = region.coupled();
            Ok(symtn_matrixalgebra::SectorSpectrum { sector, values })
        })
        .collect::<Result<_, Error>>()?;
    let mut spectra = crate::typed::inspection::labelled_spectra(space, raw)?;
    spectra.sort_by(|left, right| left.sector.cmp(&right.sector));
    Ok(spectra)
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorRootDispatch<R>,
    D: FactorScalar,
    S: SpectraExec<R, D>,
{
    /// The spectra of the values-only `op` on the matrix view `rows <- cols`,
    /// which must be the current split.
    pub(super) fn values<O: StackOp<R, D, Spectrum = RealOf<D>>>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<RealSpectra<R, D>, BatchError> {
        let routes = self.routes(rows, cols, op)?;
        let solved = S::stack_values(EXEC, &mut cx.engines(), self, &routes, op)?;
        Ok(sector_spectra(&self.space, &routes, solved)?)
    }
}
