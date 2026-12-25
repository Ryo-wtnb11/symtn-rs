use super::inverse::SOLVE_NOT_ISOMORPHIC;
use super::*;
use symtn_matrixalgebra::seam::FactorSpaceAuthority;

/// The space checks of `divisor \ rhs`, after that of the rule: equal
/// codomains, then an isomorphic divisor.
pub(in crate::typed) fn admit_solve<R>(
    divisor: &BoundDynamicFusionMapSpace<R>,
    rhs: &BoundDynamicFusionMapSpace<R>,
) -> Result<(), Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    if divisor.space().homspace().codomain() != rhs.space().homspace().codomain() {
        return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
            message: "solve requires equal divisor and right-hand-side codomains",
        }));
    }
    require_isomorphic(divisor, SOLVE_NOT_ISOMORPHIC)
}

/// `domain(divisor) <- domain(rhs)`, the space of `divisor \ rhs`.
pub(in crate::typed) fn solve_homspace<R>(
    divisor: &BoundDynamicFusionMapSpace<R>,
    rhs: &BoundDynamicFusionMapSpace<R>,
) -> FusionTreeHomSpace {
    FusionTreeHomSpace::new(
        divisor.space().homspace().domain().clone(),
        rhs.space().homspace().domain().clone(),
    )
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
{
    /// The one body of the exponential: a compact diagonal exponentiates its
    /// entries, everything else takes the dense route.
    pub(in crate::typed) fn factor_exp(&self, engines: &mut Engines<'_>) -> Result<Self, Error> {
        // TensorKit `exp!`: `domain == codomain` before anything else.
        symtn_matrixalgebra::seam::EndomorphismFamily::Exp
            .require_endomorphism(self.logical_space().space().homspace())
            .map_err(Error::from)?;
        // A lazy adjoint is never compact; the dense route materializes it.
        const {
            assert!(matches!(
                FactorOp::Exp.adjoint_rule(),
                AdjointRule::Materialize
            ))
        };
        if let Some(spectrum) = self.spectrum() {
            // Why the spectrum is exponentiated unconditionally while the
            // dense arm asks about hermiticity: the dense question picks an
            // algorithm (spectral or Padé), not a domain, and a diagonal is
            // already in its eigenbasis so neither answer would change what
            // happens here. TensorKit splits the same way.
            self.admit_compact(spectrum)?;
            return Ok(self.with_spectrum(exp_spectrum(spectrum)?));
        }
        let space = self.logical_space();
        let output = <R::Mode as symtn_matrixalgebra::seam::FactorMode<R>>::authority(space)
            .same_homspace_output(space)
            .map_err(|error| R::Mode::map_root_error(EXEC, error))?;
        let local = matches!(&self.repr, TypedTensorRepr::Adjoint(_))
            .then(|| self.materialized_tensor_uncached(engines))
            .transpose()?;
        let (space, data) = local.as_ref().unwrap_or(self).dense_operand()?;
        let input = BoundDynamicTensorRef::try_new(space, &data).map_err(Error::from)?;
        let factor = symtn_matrixalgebra::seam::matrix_function(
            crate::typed::host_engine(engines),
            DenseStage,
            symtn_matrixalgebra::seam::op::Exp,
            symtn_matrixalgebra::seam::MatrixFunctionSource::Dense {
                input,
                output_space: output,
            },
        )
        .map_err(Error::from)?;
        Ok(wrap_factor(factor))
    }

    /// The one body of `self \ rhs`, solved sector by sector without forming
    /// an inverse.
    ///
    /// One preflight in every mode: after the caller's
    /// [`Self::require_solve_operands`] (rule), codomain equality,
    /// the divisor's isomorphism, then the borrowed-view admission, before
    /// any representation work. The result is
    /// `domain(self) <- domain(rhs)`. A nonsingular compact divisor scales
    /// `rhs` by its reciprocal spectrum; every other divisor is solved
    /// densely into the final output.
    pub(in crate::typed) fn factor_solve(
        &self,
        engines: &mut Engines<'_>,
        rhs: &Self,
    ) -> Result<Self, Error> {
        admit_solve(self.logical_space(), rhs.logical_space())?;
        let Some(spectrum) = self.spectrum() else {
            // Only a compact divisor reads a lazy `rhs` in place; the dense
            // route materializes both operands.
            let output = self
                .factor_output_space(solve_homspace(self.logical_space(), rhs.logical_space()))?;
            return self.dense_solve(engines, rhs, output);
        };
        self.admit_compact(spectrum)?;
        reject_singular_compact_divisor(spectrum)?;
        self.compact_divisor_solve(rhs, spectrum)
    }

    /// The dense route of [`Self::factor_solve`]: both operands are
    /// materialized and bound inside the Host pool, then the one lease runs
    /// the sector solves into `output`.
    fn dense_solve(
        &self,
        engines: &mut Engines<'_>,
        rhs: &Self,
        output: BoundDynamicFusionMapSpace<R>,
    ) -> Result<Self, Error> {
        let mut materialize = |tensor: &Self| {
            matches!(&tensor.repr, TypedTensorRepr::Adjoint(_))
                .then(|| tensor.materialized_tensor_uncached(engines))
                .transpose()
        };
        let (divisor_local, rhs_local) = (materialize(self)?, materialize(rhs)?);
        let (divisor_space, divisor_data) =
            divisor_local.as_ref().unwrap_or(self).dense_operand()?;
        let (rhs_space, rhs_data) = rhs_local.as_ref().unwrap_or(rhs).dense_operand()?;
        let divisor =
            BoundDynamicTensorRef::try_new(divisor_space, &divisor_data).map_err(Error::from)?;
        let rhs = BoundDynamicTensorRef::try_new(rhs_space, &rhs_data).map_err(Error::from)?;
        let factor = symtn_matrixalgebra::seam::matrix_function(
            crate::typed::host_engine(engines),
            DenseStage,
            symtn_matrixalgebra::seam::op::Solve { rhs },
            symtn_matrixalgebra::seam::MatrixFunctionSource::Dense {
                input: divisor,
                output_space: output,
            },
        )
        .map_err(Error::from)?;
        Ok(wrap_factor(factor))
    }

    /// TensorKit `D \ t` on an admitted, nonsingular `DiagonalTensorMap`
    /// divisor: `D \ D'` divides the spectra and stays compact on `D`'s own
    /// space (`d1.domain`); any other `t` — dense, a mismatched compact
    /// payload or a (borrowed) lazy adjoint read in place — lands in the
    /// mode's output space with its leading (bond) axis scaled by the
    /// reciprocal spectrum, `O(Σ_c k_c m_c)` with no LU and no `Σ_c k_c²`
    /// divisor buffer.
    fn compact_divisor_solve(
        &self,
        rhs: &Self,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    ) -> Result<Self, Error> {
        let inverse = inv_spectrum(spectrum)?;
        if let Some(values) = rhs.spectrum() {
            if values.len() == inverse.len()
                && values.iter().zip(&inverse).all(|(value, inverse)| {
                    value.sector == inverse.sector && value.values.len() == inverse.values.len()
                })
            {
                let quotient = values
                    .iter()
                    .zip(&inverse)
                    .map(|(value, inverse)| symtn_matrixalgebra::SectorSpectrum {
                        sector: value.sector,
                        values: value
                            .values
                            .iter()
                            .zip(&inverse.values)
                            .map(|(&value, &inverse)| inverse * value)
                            .collect(),
                    })
                    .collect();
                return Ok(self.with_spectrum(quotient));
            }
        }
        let output =
            self.factor_output_space(solve_homspace(self.logical_space(), rhs.logical_space()))?;
        // The scaled payload is the result's own buffer: a dense `rhs` laid
        // out as the output is copied, anything else is read into it.
        let mut data = match &rhs.repr {
            TypedTensorRepr::Owned(body)
                if matches!(body.data.as_ref(), TypedData::Dense(_))
                    && body.space.space() == output.space() =>
            {
                body.materialized_dense_data().into_owned()
            }
            _ => {
                let (operand, source) = rhs.fusion_operand_and_data();
                symtn_tensors::oriented_fusion_add_owned(
                    output.space().structure(),
                    symtn_core::AllRegions,
                    operand,
                    &[(&source[..], symtn_core::AllRegions)],
                    operand,
                    &[(&source[..], symtn_core::AllRegions)],
                    D::from_real(1.0),
                    D::from_real(0.0),
                )
                .map_err(Error::from)?
            }
        };
        symtn_matrixalgebra::seam::scale_axis_by_spectrum_mapped(
            output.space(),
            &mut data,
            Some(0),
            &inverse,
            |value| value,
        )
        .map_err(Error::from)?;
        Ok(TensorMap {
            repr: owned_repr(TypedTensorBody::dense(output, data)),
        })
    }
}

impl<R: TypedSectorAdmission, D, S> TensorMap<R, D, S> {
    /// The operand checks of a solve, ahead of its operand shapes: the
    /// rule.
    pub(super) fn require_solve_operands(&self, rhs: &Self) -> Result<(), Error> {
        if self.logical_space().space().rule_identity()
            != rhs.logical_space().space().rule_identity()
        {
            return Err(Error::RuleMismatch);
        }
        Ok(())
    }
}
