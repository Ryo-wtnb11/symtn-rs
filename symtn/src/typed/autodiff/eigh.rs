//! Tracked `eigh_full`: the untracked Hermitian eigendecomposition, and
//! MatrixAlgebraKit's `eigh_pushforward!` and `eigh_pullback!` emitted as
//! tracked ops (`compose`, `combine` and the spectral and phase-entry
//! scales), so a derivative through it differentiates again.

use num_complex::Complex64;

use super::contract::ContractOp;
use super::factor::{
    check_payload, current_split, record_factor, session_tol, FactorKind, FactorMap,
    FactorOperation, FACTOR_FAMILY,
};
use super::phase::PhaseEntryOp;
use super::spectral::{Check, Kernel, Part, Spectral, SpectralScaleOp};
use super::*;

/// Records `eigh_full` of `t`'s current split as one factorization op: the factor
/// spaces are staged from the structure by the compact-factor plan the
/// untracked call builds them with, and the executor runs the untracked
/// decomposition. `d` is a dense tracked tensor (a tracked payload is
/// dense), the eigenvalues on its diagonal.
pub(super) fn record_eigh<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    hermitian_tol: HermitianTol,
) -> Result<Eigh<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    let tol = session_tol(engines)?;
    let source = t.logical_space();
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    // The untracked call's input checks, in its order, before anything is
    // recorded (the engine is admitted when the op records, after them):
    // the executor then fails only where the solver does.
    let family = symtn_matrixalgebra::seam::EndomorphismFamily::EighFull;
    family
        .require_endomorphism(source.space().homspace())
        .map_err(Error::from)?;
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(source)
        .map_err(map_error)?;
    symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(plan.source_regions(), family)
        .map_err(Error::from)?;
    check_payload(t, |data| {
        symtn_matrixalgebra::seam::require_finite_eigh_input(data)?;
        let regions = plan.source_regions();
        Ok(symtn_matrixalgebra::seam::validate_hermitian_regions(
            data,
            regions,
            hermitian_tol,
        )?)
    })?;
    let v_space = plan.left_space(source).map_err(Error::from)?;
    let d_space = plan.bond_space::<R::Mode, R>(source).map_err(map_error)?;
    let kind = EighKind { hermitian_tol };
    let [d, v] = record_factor(engines, t, [d_space, v_space], kind, tol)?;
    Ok(Eigh { d, v })
}

/// `eigh_full` under `hermitian_tol`: outputs `d` (dense) and `v`.
struct EighKind {
    hermitian_tol: HermitianTol,
}

impl<R, D> FactorKind<R, D> for EighKind
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn operation(&self) -> FactorOperation {
        FactorOperation::EighFull
    }

    fn same(&self, other: &Self) -> bool {
        self.hermitian_tol == other.hermitian_tol
    }

    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>> {
        let (rows, cols) = current_split(t);
        let Eigh { d, v } = t.eigh_full(&mut *engines, &rows, &cols, self.hermitian_tol)?;
        Ok(vec![d.materialize(engines)?, v])
    }

    /// MatrixAlgebraKit's `eigh_pushforward!` (`src/pushforwards/eigh.jl:
    /// 1-22`) on every coupled sector at once: with `K = V†·δA·V`,
    ///
    /// - `δD = diag(Re K)` (line 10);
    /// - `δV = V·(K ∘ F)`, `F_ij = 1/(λ_j − λ_i)` under the policy (lines
    ///   13-14), the gap factor checking `K`'s degenerate pairs as a
    ///   tangent's: a [`Caution`] under either policy, never a refusal
    ///   (forward mode cannot know whether the gauge-dependent part reaches
    ///   anything downstream);
    /// - for a complex payload, `δV ← δV − i V diag(φ)`, `φ_j = Im(δV_{I_j
    ///   j} / V_{I_j j})` (lines 15-18): `eigh_full` gauges each column's
    ///   first largest entry `V_{I_j j}` real non-negative
    ///   (`FactorGauge::LargestInLeft`, MatrixAlgebraKit's `gaugefix!`), so
    ///   its tangent stays real there and `δV` is the derivative of the
    ///   gauged `V`, not of another gauge.
    ///
    /// `φ_j` is formed as `δV_{I_j j}/V_{I_j j}` minus its real part on the
    /// bond diagonal: `V_{I_j j}` is real at every point of the gauged
    /// factor, so its real part is all the column factor reads, and every
    /// derivative of it is real too.
    ///
    /// Every factor keeps the source's coupled sectors, so TensorKit's
    /// `dim(c)` weights cancel and the rule applies blockwise, as TensorKit
    /// applies MatrixAlgebraKit's pullbacks (`src/factorizations/
    /// pullbacks.jl`, `foreachblock`; TensorKit 0.17.1 has no tensor-level
    /// pushforward of its own).
    fn linearize(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Option<Result<Vec<AdValue>, SemanticAdError>> {
        Some((|| {
            let mut tangents = vec![AdValue::Absent; 2];
            let (AdValue::Value(delta_a), [d, v], [d_active, v_active]) =
                (tangent, outputs, active)
            else {
                return Ok(tangents);
            };
            let ops = Ops::new(map, tol, SemanticAdRuleRole::Linearize)?;
            let av = emit(
                builder,
                ops.compose([Space::Source, Space::V], false),
                &[delta_a, *v],
            )?;
            let k = emit(
                builder,
                ops.compose([Space::VAdjoint, Space::V], true),
                &[*v, av],
            )?;
            if *d_active {
                tangents[0] = AdValue::Value(emit(builder, ops.diag_re()?, &[k])?);
            }
            if *v_active {
                let gap = ops.spectral(Spectral {
                    check: Check::Tangent,
                    ..Spectral::plain(Kernel::Diff)
                })?;
                let m = emit(builder, gap, &[k, *d])?;
                let mut delta_v =
                    emit(builder, ops.compose([Space::V, Space::D], false), &[*v, m])?;
                if !<D as ScalarOps>::CONJUGATION_IS_IDENTITY {
                    delta_v = ops.keep_gauge(builder, *v, delta_v)?;
                }
                tangents[1] = AdValue::Value(delta_v);
            }
            Ok(tangents)
        })())
    }

    /// MatrixAlgebraKit's `eigh_pullback!` (`src/pullbacks/eigh.jl:67-104`,
    /// with `check_and_prepare_eigh_cotangents`, lines 1-44) on every
    /// coupled sector at once, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:29-44`, `foreachblock`): `ΔA =
    /// V·(a(V†ΔV) ∘ F + diag(Re ΔD))·V†`, `a(x) = (x − x†)/2`, `F_ij =
    /// 1/(λ_j − λ_i)` under the policy. The gap factor judges the gauge
    /// residual of `a(V†ΔV)` on degenerate pairs (the diagonal phase
    /// included, lines 25-30) as a cotangent's: `Strict` refuses it,
    /// `Broadened` cautions. Every factor keeps the source's coupled
    /// sectors, so TensorKit's `dim(c)` weights are equal on the input and
    /// output sides and cancel: the blockwise rule is the adjoint in
    /// TensorKit's metric.
    ///
    /// Why no phase-gauge term: MatrixAlgebraKit's pullback has none. A
    /// cotangent the phase gauge could see has a nonzero diagonal of
    /// `a(V†ΔV)`, which the check refuses (`Strict`) or cautions
    /// (`Broadened`) as gauge-dependent.
    fn vjp(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Option<Result<ProgramValue, SemanticAdError>> {
        Some((|| {
            let ([d, v], [delta_d, delta_v]) = (outputs, cotangents) else {
                return Err(invariant(
                    SemanticAdRuleRole::PrimalVjp,
                    "eigh_full pulls back from d, v and their cotangents",
                ));
            };
            let ops = Ops::new(map, tol, SemanticAdRuleRole::PrimalVjp)?;
            let mut terms = Vec::new();
            if let AdValue::Value(delta_v) = delta_v {
                let x = emit(
                    builder,
                    ops.compose([Space::VAdjoint, Space::V], true),
                    &[*v, *delta_v],
                )?;
                let gap = ops.spectral(Spectral {
                    part: Part::AntiHermitian,
                    check: Check::Cotangent,
                    ..Spectral::plain(Kernel::Diff)
                })?;
                terms.push(emit(builder, gap, &[x, *d])?);
            }
            if let AdValue::Value(delta_d) = delta_d {
                terms.push(emit(builder, ops.diag_re()?, &[*delta_d])?);
            }
            let AdValue::Value(middle) = sum(builder, terms)? else {
                return Err(invariant(
                    SemanticAdRuleRole::PrimalVjp,
                    "eigh_full pulls back from a present cotangent",
                ));
            };
            let vm = emit(
                builder,
                ops.compose([Space::V, Space::D], false),
                &[*v, middle],
            )?;
            emit(
                builder,
                ops.compose([Space::V, Space::VAdjoint], false),
                &[vm, *v],
            )
        })())
    }
}

/// The spaces of `eigh_full`'s rules: the source `A`, the eigenvectors `V`
/// (as stored, or taken as their adjoint), and the eigenvalue bond `D`.
#[derive(Clone, Copy)]
enum Space {
    Source,
    V,
    VAdjoint,
    D,
}

/// What `eigh_full`'s rules build their ops from.
struct Ops<'a, R, D> {
    map: &'a FactorMap<R, D, EighKind>,
    tol: FactorizationAdTol,
    /// The rule building them, which a failure names.
    role: SemanticAdRuleRole,
}

impl<'a, R, D> Ops<'a, R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn new(
        map: &'a FactorMap<R, D, EighKind>,
        tol: FactorizationAdTol,
        role: SemanticAdRuleRole,
    ) -> Result<Self, SemanticAdError> {
        if map.outputs.len() != 2 {
            return Err(invariant(role, "eigh_full has the outputs d and v"));
        }
        Ok(Self { map, tol, role })
    }

    fn space(&self, space: Space) -> (&BoundDynamicFusionMapSpace<R>, bool) {
        match space {
            Space::Source => (&self.map.source, false),
            Space::V => (&self.map.outputs[1], false),
            Space::VAdjoint => (&self.map.outputs[1], true),
            Space::D => (&self.map.outputs[0], false),
        }
    }

    /// `compose` of payloads on `operands`, published on the bond when
    /// `onto_bond`, else on `V`'s space for a `V` on the left and on the
    /// source's for `V·V†`.
    fn compose(&self, operands: [Space; 2], onto_bond: bool) -> ContractOp {
        let target = match operands {
            _ if onto_bond => &self.map.outputs[0],
            [_, Space::VAdjoint] => &self.map.source,
            _ => &self.map.outputs[1],
        };
        ContractOp::compose::<R, D>(
            &self.map.runtime,
            operands.map(|operand| self.space(operand)),
            target,
        )
    }

    /// `spec` on the eigenvalue bond.
    fn spectral(&self, spec: Spectral) -> Result<SpectralScaleOp, SemanticAdError> {
        SpectralScaleOp::new::<R, D>(
            &self.map.runtime,
            &self.map.outputs[0],
            spec,
            FactorOperation::EighFull.name(),
            self.tol,
        )
        .map_err(|error| invariant(self.role, &error.to_string()))
    }

    fn diag_re(&self) -> Result<SpectralScaleOp, SemanticAdError> {
        self.spectral(Spectral::diag_re())
    }

    /// `δV − i V diag(φ)`, `φ_j = Im(δV_{I_j j}) / V_{I_j j}` for the rows
    /// `I_j` the phase gauge fixed: MatrixAlgebraKit's correction
    /// (`src/pushforwards/eigh.jl:15-18`).
    fn keep_gauge(
        &self,
        builder: &mut SemanticProgramBuilder,
        v: ProgramValue,
        delta_v: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let gather = PhaseEntryOp::gather(&self.map.outputs[1], &self.map.outputs[0])
            .map_err(|error| invariant(self.role, &error.to_string()))?;
        let entries = emit(builder, gather.clone(), &[v, delta_v])?;
        let largest = emit(builder, gather, &[v, v])?;
        let ratio = emit(
            builder,
            self.spectral(Spectral::plain(Kernel::Col))?,
            &[entries, largest],
        )?;
        let real = emit(builder, self.diag_re()?, &[ratio])?;
        let difference = CombineOp {
            alpha: Complex64::ONE,
            beta: Some(-Complex64::ONE),
        };
        let phases = emit(builder, difference.clone(), &[ratio, real])?;
        let rotation = emit(
            builder,
            self.compose([Space::V, Space::D], false),
            &[v, phases],
        )?;
        emit(builder, difference, &[delta_v, rotation])
    }
}

/// A typed failure while `eigh_full`'s rules build their ops.
fn invariant(role: SemanticAdRuleRole, message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: FACTOR_FAMILY,
        role,
        message: message.into(),
    }
}
