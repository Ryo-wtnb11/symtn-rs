//! `PhaseEntryOp`: per coupled sector and bond column `j`, the entry of a
//! factor's payload at row `I_j`, where `I_j` is the row the factorization's
//! phase gauge made real non-negative in column `j` of the factor `V`
//! ([`symtn_dense::first_largest_row`], the rule of
//! `FactorGauge::LargestInLeft` and MatrixAlgebraKit 0.6.12
//! `gaugefix!(eigh_full!)`, `src/common/gauge.jl:38-43`). It gathers `X_{I_j
//! j}` onto the diagonal of a bond payload, or scatters a bond diagonal back
//! to those entries.
//!
//! It is what MatrixAlgebraKit's pushforward reads to keep a tangent of a
//! gauged factor gauged, `V[I]` and `ΔV[I]` (`src/pushforwards/eigh.jl:
//! 15-18`). `V` only chooses the rows: they are fixed wherever the first
//! largest entry of each column is unique, so the op is linear in `X` and
//! has no derivative toward `V`.

use num_complex::Complex64;

use super::factor::{regions, ByCoupled, FACTOR_FAMILY};
use super::spectral::{Kernel, Spectral, SpectralScaleOp};
use super::*;

pub(super) const PHASE_ENTRY_FAMILY: &str = "symtn.phase_entry.v1";

/// One coupled sector: the start and row count of the factor's block
/// (`rows × k`, column-major) and the start of the bond block (`k × k`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sector {
    factor: usize,
    rows: usize,
    bond: usize,
    k: usize,
}

/// `X_{I_j j} ↦ diagonal j` of the bond (gather) or back (scatter), inputs
/// `[V, X]`, with `V` a payload on `factor`.
#[derive(Clone, Debug)]
pub(super) struct PhaseEntryOp {
    factor: DynamicFusionMapSpace,
    bond: DynamicFusionMapSpace,
    sectors: Arc<[Sector]>,
    scatter: bool,
}

impl PhaseEntryOp {
    /// The gather from payloads on `factor` (`codomain ← bond`) to the
    /// diagonal of payloads on the endomorphism `bond`.
    pub(super) fn gather<R>(
        factor: &BoundDynamicFusionMapSpace<R>,
        bond: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<Self, Error> {
        let bond_regions = regions(bond)?;
        let bond_regions = ByCoupled::new(&bond_regions);
        let sectors = regions(factor)?
            .iter()
            .map(|region| {
                let partner = bond_regions
                    .get(region.coupled())
                    .filter(|b| b.rows() == region.cols() && b.cols() == region.cols())
                    .ok_or(Error::Internal(
                        "every factor sector has a square bond sector of its column count",
                    ))?;
                Ok(Sector {
                    factor: region.range().start,
                    rows: region.rows(),
                    bond: partner.range().start,
                    k: region.cols(),
                })
            })
            .collect::<Result<Arc<[Sector]>, Error>>()?;
        Ok(Self {
            factor: factor.space().clone(),
            bond: bond.space().clone(),
            sectors,
            scatter: false,
        })
    }

    /// The transpose: gather and scatter exchanged.
    fn transposed(&self) -> Self {
        Self {
            scatter: !self.scatter,
            ..self.clone()
        }
    }
}

/// `i diag(φ)` on `bond`, `φ_j = Im(δV_{I_j j} / V_{I_j j})` for the rows
/// `I_j` the phase gauge fixed in column `j` of the factor `V` on `factor`:
/// MatrixAlgebraKit's infinitesimal phases (`src/pushforwards/eigh.jl:
/// 15-17`, `src/pushforwards/svd.jl:63-65`), emitted for `operation`'s
/// rule `role` under `tol`. `φ_j` is formed as `δV_{I_j j}/V_{I_j j}` minus
/// its real part on the bond diagonal: `V_{I_j j}` is real at every point
/// of the gauged factor, so its real part is all the column factor reads,
/// and every derivative of it is real too.
pub(super) fn infinitesimal_phases<R, D>(
    builder: &mut SemanticProgramBuilder,
    runtime: &Runtime,
    [factor, bond]: [&BoundDynamicFusionMapSpace<R>; 2],
    operation: &'static str,
    tol: FactorizationAdTol,
    [v, delta_v]: [ProgramValue; 2],
    role: SemanticAdRuleRole,
) -> Result<ProgramValue, SemanticAdError>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let invariant = |error: Error| invariant(FACTOR_FAMILY, role, &error.to_string());
    let gather = PhaseEntryOp::gather(factor, bond).map_err(invariant)?;
    let entries = emit(builder, gather.clone(), &[v, delta_v])?;
    let largest = emit(builder, gather, &[v, v])?;
    let spectral = |spec| {
        SpectralScaleOp::new::<R, D>(runtime, bond, bond, spec, operation, tol).map_err(invariant)
    };
    let ratio = emit(
        builder,
        spectral(Spectral::plain(Kernel::Col))?,
        &[entries, largest],
    )?;
    let real = emit(builder, spectral(Spectral::diag_re())?, &[ratio])?;
    let difference = CombineOp {
        alpha: Complex64::ONE,
        beta: Some(-Complex64::ONE),
    };
    emit(builder, difference, &[ratio, real])
}

/// Records the gather of `x` onto the diagonal of payloads on `bond`, at the
/// rows `v` chooses.
#[cfg(test)]
pub(super) fn gather<R, D>(
    engines: &mut Engines<'_>,
    v: &TensorMap<R, D, Tracked>,
    x: &TensorMap<R, D, Tracked>,
    bond: &BoundDynamicFusionMapSpace<R>,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    D: TensorScalar,
{
    let op = PhaseEntryOp::gather(v.logical_space(), bond)?;
    let value = record(engines, Arc::new(op), &[payload(v)?, payload(x)?])?;
    Ok(x.published(bond.clone(), Tracked { value }))
}

impl SymtnOp for PhaseEntryOp {
    const FAMILY: &'static str = PHASE_ENTRY_FAMILY;

    fn arity(&self) -> usize {
        2
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        for space in [&self.factor, &self.bond] {
            hasher.write_usize(space.required_len());
            hasher.write_usize(space.nout());
        }
        hasher.write_u8(u8::from(self.scatter));
    }

    fn same(&self, other: &Self) -> bool {
        self.factor == other.factor && self.bond == other.bond && self.scatter == other.scatter
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        let space = if self.scatter {
            &self.factor
        } else {
            &self.bond
        };
        Ok((
            ctx.input_dtype(1)?,
            vec![SymDim::from(space.required_len())],
        ))
    }
}

extension_op!(PhaseEntryOp);

/// The executor of [`PhaseEntryOp`]: one pass over each column of `V`, and
/// one entry moved per column; every other output entry is zero.
pub(super) fn execute_phase_entry(
    op: &PhaseEntryOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [v, x] = exact(PHASE_ENTRY_FAMILY, inputs)?;
    with_dtype!(x.dtype(), PHASE_ENTRY_FAMILY, |D| {
        let (v, x) = (v.as_slice::<D>()?, x.as_slice::<D>()?);
        let len = if op.scatter {
            op.factor.required_len()
        } else {
            op.bond.required_len()
        };
        let mut out = vec![<D as FactorScalar>::from_complex64(Complex64::ZERO); len];
        for &Sector {
            factor,
            rows,
            bond,
            k,
        } in op.sectors.iter()
        {
            for j in 0..k {
                let column = &v[factor + j * rows..factor + (j + 1) * rows];
                let Some(i) =
                    symtn_dense::first_largest_row(column.iter().map(|z| z.widen_complex()))
                else {
                    continue;
                };
                let (entry, diagonal) = (factor + i + j * rows, bond + j * (k + 1));
                if op.scatter {
                    out[entry] = x[diagonal];
                } else {
                    out[diagonal] = x[entry];
                }
            }
        }
        payload_output(out)
    })
}

/// The rules of [`PhaseEntryOp`]: linear in `X`, so its tangent is the op on
/// `δX`, and its transpose the other direction on the cotangent. Gather and
/// scatter keep each entry in its coupled sector, so TensorKit's `dim(c)`
/// weights are equal on both sides and cancel. Toward `V` both are zero:
/// `V` only chooses the rows.
#[derive(Debug)]
pub(super) struct PhaseEntryRule;

impl SemanticLinearizeRule for PhaseEntryRule {
    fn family_id(&self) -> &'static str {
        PHASE_ENTRY_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<PhaseEntryOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        let tangent = match (request.active_outputs()[0], request.tangent_inputs()[1]) {
            (true, AdValue::Value(dx)) => AdValue::Value(emit(
                builder,
                op.clone(),
                &[request.primal_inputs()[0], dx],
            )?),
            _ => AdValue::Absent,
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for PhaseEntryRule {
    fn family_id(&self) -> &'static str {
        PHASE_ENTRY_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<PhaseEntryOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let cotangent = match (request.active_inputs()[1], request.cotangent_outputs()[0]) {
            (true, AdValue::Value(delta)) => AdValue::Value(emit(
                builder,
                op.transposed(),
                &[request.primal_input_value(0)?, delta],
            )?),
            _ => AdValue::Absent,
        };
        Ok(Box::new([AdValue::Absent, cotangent]))
    }
}
