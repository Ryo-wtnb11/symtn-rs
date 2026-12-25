use super::*;
use symtn_matrixalgebra::seam::FactorSpaceAuthority;

pub(in crate::typed) const INV_NOT_ISOMORPHIC: &str = "inv requires isomorphic codomain and domain";
pub(in crate::typed) const SOLVE_NOT_ISOMORPHIC: &str =
    "solve requires an isomorphic divisor codomain and domain";

/// Refuses a relative cutoff that [`TensorMap::pinv`] cannot apply.
pub(in crate::typed) fn admit_rcond(rcond: f64) -> Result<(), Error> {
    if rcond.is_finite() && rcond >= 0.0 {
        return Ok(());
    }
    Err(Error::InvalidArgument(
        "pinv rcond must be finite and non-negative".to_string(),
    ))
}

/// The mode's output space of `homspace` on the provider of `space`.
pub(in crate::typed) fn output_space<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    homspace: FusionTreeHomSpace,
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    <R::Mode as symtn_matrixalgebra::seam::FactorMode<R>>::authority(space)
        .output_space(homspace)
        .map_err(|error| R::Mode::map_root_error(EXEC, error))
}

/// TensorKit `cod ≅ dom` (`inv`, `\`), refused with `message`.
pub(in crate::typed) fn require_isomorphic<R>(
    space: &BoundDynamicFusionMapSpace<R>,
    message: &'static str,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    if <R::Mode as symtn_matrixalgebra::seam::FactorMode<R>>::authority(space)
        .isomorphic(space)
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?
    {
        return Ok(());
    }
    Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
        message,
    }))
}

/// `domain <- codomain` of `space`: the output space of a pseudo-inverse.
pub(in crate::typed) fn swapped_space<R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> Result<BoundDynamicFusionMapSpace<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    let homspace = space.space().homspace();
    output_space(
        space,
        FusionTreeHomSpace::new(homspace.domain().clone(), homspace.codomain().clone()),
    )
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R>,
    D: AdvancedLinalgScalar,
{
    /// The one body of the inverse. A lazy adjoint is redirected,
    /// `(A^H)^-1 = (A^-1)^H`; a compact diagonal inverts its entries
    /// (TensorKit `inv(::DiagonalTensorMap)`).
    pub(in crate::typed) fn factor_inv(&self, engines: &mut Engines<'_>) -> Result<Self, Error> {
        require_isomorphic(self.logical_space(), INV_NOT_ISOMORPHIC)?;
        self.factor_inv_admitted(engines)
    }

    /// The representation stage of [`Self::factor_inv`]. The redirect
    /// re-enters here rather than at the preflight: `A^H` and `A` are
    /// isomorphic together, so the parent needs no second check.
    fn factor_inv_admitted(&self, engines: &mut Engines<'_>) -> Result<Self, Error> {
        if matches!(&self.repr, TypedTensorRepr::Adjoint(_)) {
            const { assert!(redirects(FactorOp::Inv)) };
            return self.adjoint_of_parent(engines, |t, engines| t.factor_inv_admitted(engines));
        }
        if let Some(spectrum) = self.spectrum() {
            self.admit_compact(spectrum)?;
            return Ok(self.with_spectrum(inv_spectrum(spectrum)?));
        }
        let output = self.swapped_output_space()?;
        let (space, data) = self.dense_operand()?;
        let input = BoundDynamicTensorRef::try_new(space, &data).map_err(Error::from)?;
        let factor = symtn_matrixalgebra::seam::matrix_function(
            crate::typed::host_engine(engines),
            DenseStage,
            symtn_matrixalgebra::seam::op::Inv,
            symtn_matrixalgebra::seam::MatrixFunctionSource::Dense {
                input,
                output_space: output,
            },
        )
        .map_err(Error::from)?;
        Ok(wrap_factor(factor))
    }

    /// The one body of the pseudo-inverse: a lazy adjoint `A^H` is read
    /// through its parent's SVD, `(A^H)^+ = U S^+ Vh`; a compact diagonal
    /// inverts its retained entries.
    pub(in crate::typed) fn factor_pinv(
        &self,
        engines: &mut Engines<'_>,
        rcond: f64,
    ) -> Result<Self, Error> {
        // Ahead of every arm, so all of them answer alike: the dense arms of
        // the seam repeat this check for their own expert callers, but its
        // compact arm relies on this one, as on the compact admission below.
        // TensorKit's `pinv` has no space check.
        admit_rcond(rcond)?;
        // A lazy adjoint is never compact; the dense stage reads its parent.
        const {
            assert!(matches!(
                FactorOp::Pinv.adjoint_rule(),
                AdjointRule::AdjointSeam
            ))
        };
        let op = symtn_matrixalgebra::seam::op::Pinv {
            rcond,
            reciprocal: |value: D| value.recip_value(),
        };
        let operand;
        let source = if let Some(spectrum) = self.spectrum() {
            self.admit_compact(spectrum)?;
            symtn_matrixalgebra::seam::MatrixFunctionSource::Diagonal {
                space: self.logical_space(),
                spectrum,
            }
        } else {
            let output_space = self.swapped_output_space()?;
            match &self.repr {
                TypedTensorRepr::Adjoint(view) => {
                    symtn_matrixalgebra::seam::MatrixFunctionSource::AdjointOf {
                        parent: BoundDynamicTensorRef::try_new(
                            &view.parent.space,
                            view.parent_data(),
                        )
                        .map_err(Error::from)?,
                        output_space,
                    }
                }
                TypedTensorRepr::Owned(_) => {
                    operand = self.dense_operand()?;
                    symtn_matrixalgebra::seam::MatrixFunctionSource::Dense {
                        input: BoundDynamicTensorRef::try_new(operand.0, &operand.1)
                            .map_err(Error::from)?,
                        output_space,
                    }
                }
            }
        };
        let out = symtn_matrixalgebra::seam::matrix_function(
            crate::typed::host_engine(engines),
            DenseStage,
            op,
            source,
        )
        .map_err(Error::from)?;
        Self::factor_output(engines, out)
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: TensorScalar,
{
    /// `domain <- codomain`: the output of the inverse and pseudo-inverse.
    fn swapped_output_space(&self) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        swapped_space(self.logical_space())
    }

    /// The mode's output space of `homspace` on this tensor's provider: the
    /// space TensorKit's `similar(t, T, homspace)` allocates.
    pub(super) fn factor_output_space(
        &self,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        output_space(self.logical_space(), homspace)
    }

    /// The one admission of a compact diagonal's elementwise matrix
    /// functions (inv, pinv, exp, solve) in every fusion mode: the
    /// matrix-algebra bond admission without a value check.
    pub(super) fn admit_compact(
        &self,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    ) -> Result<(), Error> {
        symtn_matrixalgebra::seam::admit_compact_diagonal::<R::Mode, _, _>(
            self.logical_space(),
            spectrum,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))
    }
}
