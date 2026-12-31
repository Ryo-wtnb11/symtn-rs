//! Tracked `eigh_full` and `eigh_trunc`: the untracked Hermitian
//! eigendecomposition, and MatrixAlgebraKit's `eigh_pushforward!` and
//! `eigh_pullback!` emitted as tracked ops (`compose`, `combine` and the
//! spectral, leg and phase-entry ones), so a derivative through either
//! differentiates again.
//!
//! The truncated decomposition records [`KeptOp`] with
//! the full one of the source's value and the kept set `W` of the bond.
//! Holding `W` and every eigenvector lets reverse mode run
//! `eigh_pullback!(.., ind)` (`src/pullbacks/eigh.jl:67-104`) on the kept
//! positions, as MatrixAlgebraKit's `eigh_trunc` rrule does
//! (`ext/MatrixAlgebraKitChainRulesCoreExt.jl:120-141`): `O(n² p)` for `p`
//! kept of a sector of order `n`, not `O(n³)`, whenever only the kept
//! factors carry a cotangent (every first-order pass); otherwise the
//! cotangents are summed on the whole bond and pulled back once. Why not
//! `eigh_trunc_pullback!` (lines 142-182): it reads the kept eigenvectors
//! alone and solves for the discarded ones iteratively, where the op has
//! them.

use super::contract::ContractOp;
use super::factor::{
    payload_spectrum, publish_spectrum, record_factor, session_tol, with_payload, FactorKind,
    FactorMap, FactorOperation, FACTOR_FAMILY,
};
use super::kept::{record_kept, CutLegs, Kept, KeptKind};
use super::leg::{leg_op, LegOp};
use super::phase::infinitesimal_phases;
use super::spectral::{Check, Kernel, Part, Spectral, SpectralScaleOp};
use super::*;
use crate::typed::factorize::bond_legs;
use symtn_matrixalgebra::seam::FactorSource;

/// Records `eigh_full` of `t`'s current split as one factorization op: the factor
/// spaces are staged from the structure by the compact-factor plan the
/// untracked call builds them with, and the executor runs the untracked
/// decomposition. `d` is a dense tracked tensor (a tracked payload is
/// dense), the eigenvalues on its diagonal, converted to the real dtype
/// ([`publish_spectrum`]).
#[allow(clippy::type_complexity)]
pub(super) fn record_eigh<R, D>(
    engines: &mut Engines<'_>,
    t: &Tensor<R, D, Tracked>,
    hermitian_tol: HermitianTol,
) -> Result<Eigh<Tensor<R, D, Tracked>, Tensor<R, RealOf<D>, Tracked>>, Error>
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
    with_payload(t, |data| {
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
    Ok(Eigh {
        d: publish_spectrum(engines, d)?,
        v,
    })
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
        space: &BoundDynamicFusionMapSpace<R>,
        source: FactorSource<'_, R, D>,
    ) -> Result<Vec<Tensor<R, D>>, Error> {
        let Eigh { d, v } = Tensor::eigh_full_of(engines, space, source, self.hermitian_tol)?;
        Ok(vec![payload_spectrum(engines, &d)?, v])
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
    /// `φ` is [`infinitesimal_phases`].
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
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        let mut tangents = vec![AdValue::Absent; 2];
        let (AdValue::Value(delta_a), [d, v], [d_active, v_active]) = (tangent, outputs, active)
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
            let mut delta_v = emit(builder, ops.compose([Space::V, Space::D], false), &[*v, m])?;
            if !<D as ScalarOps>::CONJUGATION_IS_IDENTITY {
                delta_v = ops.keep_gauge(builder, *v, delta_v)?;
            }
            tangents[1] = AdValue::Value(delta_v);
        }
        Ok(tangents)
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
    ) -> Result<ProgramValue, SemanticAdError> {
        let ([d, v], [delta_d, delta_v]) = (outputs, cotangents) else {
            return Err(invariant(
                FACTOR_FAMILY,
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
            terms.push(emit(builder, ops.gap()?, &[x, *d])?);
        }
        if let AdValue::Value(delta_d) = delta_d {
            terms.push(emit(builder, ops.diag_re()?, &[*delta_d])?);
        }
        let AdValue::Value(middle) = sum(builder, terms)? else {
            return Err(invariant(
                FACTOR_FAMILY,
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
    }
}

/// Records tracked `eigh_trunc` of `t`: [`KeptOp`] on
/// `t` and its untracked decomposition `full`, `[d, v]` (computed under
/// `hermitian_tol`), cut to `selection` of the bond, under the session's
/// tolerances `tol`. Returns the kept factors.
#[allow(clippy::type_complexity)]
pub(super) fn record_trunc<R, D>(
    engines: &mut Engines<'_>,
    t: &Tensor<R, D, Tracked>,
    hermitian_tol: HermitianTol,
    full: [Tensor<R, D>; 2],
    selection: &LegSelection<R>,
    tol: FactorizationAdTol,
) -> Result<Eigh<Tensor<R, D, Tracked>, Tensor<R, RealOf<D>, Tracked>>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    let kind = EighKind { hermitian_tol };
    let [d, v] = record_kept(engines, t, kind, full, selection, tol)?;
    let d = publish_spectrum(engines, d)?;
    Ok(Eigh { d, v })
}

impl<R, D> KeptKind<R, D> for EighKind
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn bond_legs(nout: usize, selection: &LegSelection<R>) -> Vec<CutLegs<'_, R>> {
        let [v, d, _] = bond_legs(nout, selection);
        vec![d, v]
    }

    /// MatrixAlgebraKit's `eigh_pullback!(ΔA, A, DV, ΔDV, ind)`
    /// (`src/pullbacks/eigh.jl:67-104`, with
    /// `check_and_prepare_eigh_cotangents`, lines 1-44) on every coupled
    /// sector, `ind` the kept set `W`. The full rule's middle factor `N =
    /// a(V†ΔV) ∘ F + diag(Re ΔD)` is Hermitian and vanishes outside the rows
    /// and columns `W`, so `N = M + M†` with `M` its columns `W`, the entries
    /// in the rows `W` halved (they are in both), and
    ///
    /// `ΔA = Q + Q†`, `Q = V M V_W†`:
    ///
    /// three products of extent `n² p` with `V†ΔV_W`, for a sector of order
    /// `n` and `p` kept. MatrixAlgebraKit applies the two blocks `N[:, W]`
    /// and `N[W, W̄]` one after the other instead, two products more. With a
    /// cotangent of `D` alone `ΔA = (V_W diag(Re ΔD)) V_W†` is one product.
    ///
    /// Why `N` is formed on the whole bond, `O(n²)` elementwise: its gap
    /// factor is the full rule's own op on the zero-filled `V†ΔV_W`, so a
    /// degenerate pair, one across the cut included, is judged as the full
    /// rule judges it.
    fn vjp_kept(
        &self,
        map: &FactorMap<R, D, Self>,
        kept: &Kept<R>,
        builder: &mut SemanticProgramBuilder,
        full: &[ProgramValue],
        cut: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError> {
        if kept.complement.is_none() {
            // The kept factors are the whole ones, on the same layout.
            return self.vjp(map, builder, full, cotangents, tol);
        }
        let ops = Ops::new(map, tol, SemanticAdRuleRole::PrimalVjp)?;
        let (&[d, v], &[_, v_w], &[delta_d, delta_v], [d_w_space, v_w_space]) =
            (full, cut, cotangents, &kept.factors[..])
        else {
            return Err(ops.fail("eigh_trunc pulls back from d, v and their cotangents"));
        };
        let (bond, v_space) = (&map.outputs[0], &map.outputs[1]);
        let times_v_w =
            ContractOp::compose::<R, D>([(v_w_space, false), (v_w_space, true)], &map.source);
        let delta_d = match delta_d {
            AdValue::Value(delta_d) => {
                let diag = ops.spectral_on(d_w_space, d_w_space, Spectral::diag_re())?;
                Some(emit(builder, diag, &[delta_d])?)
            }
            AdValue::Absent => None,
        };
        let delta_v = match (delta_v, delta_d) {
            (AdValue::Value(delta_v), _) => delta_v,
            (AdValue::Absent, Some(delta_d)) => {
                let columns = Spectral::plain(Kernel::ColValue);
                let columns = ops.spectral_on(v_w_space, d_w_space, columns)?;
                let scaled = emit(builder, columns, &[v_w, delta_d])?;
                return emit(builder, times_v_w, &[scaled, v_w]);
            }
            (AdValue::Absent, None) => {
                return Err(ops.fail("eigh_trunc pulls back from a present cotangent"));
            }
        };
        let w = &kept.selection;
        let (into_bond, x_space) = ops.leg(bond, &[(1, w)], true)?;
        let product = ContractOp::compose::<R, D>([(v_space, true), (v_w_space, false)], &x_space);
        let x = emit(builder, product, &[v, delta_v])?;
        let x = emit(builder, into_bond, &[x])?;
        let n = emit(builder, ops.gap()?, &[x, d])?;
        let n_w = emit(builder, ops.leg(bond, &[(1, w)], false)?.0, &[n])?;
        // `½ (diag(Re ΔD) − N[W, W])` added to the rows `W` of `N[:, W]`.
        let rows_w = [(0, w)];
        let n_ww = emit(builder, ops.leg(&x_space, &rows_w, false)?.0, &[n_w])?;
        let halves = match delta_d {
            Some(delta_d) => emit(builder, combine(-0.5, Some(0.5)), &[n_ww, delta_d])?,
            None => emit(builder, combine(-0.5, None), &[n_ww])?,
        };
        let halves = emit(builder, ops.leg(&x_space, &rows_w, true)?.0, &[halves])?;
        let m = emit(builder, combine(1.0, Some(1.0)), &[n_w, halves])?;
        let product = ContractOp::compose::<R, D>([(v_space, false), (&x_space, false)], v_w_space);
        let vm = emit(builder, product, &[v, m])?;
        let q = emit(builder, times_v_w, &[vm, v_w])?;
        let adjoint = AdjointOp {
            parent: map.source.space().clone(),
            adjoint: map.source.space().clone(),
        };
        let q_adjoint = emit(builder, adjoint, &[q])?;
        emit(builder, combine(1.0, Some(1.0)), &[q, q_adjoint])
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
            return Err(invariant(
                FACTOR_FAMILY,
                role,
                "eigh_full has the outputs d and v",
            ));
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
        ContractOp::compose::<R, D>(operands.map(|operand| self.space(operand)), target)
    }

    /// `spec` on the eigenvalue bond.
    fn spectral(&self, spec: Spectral) -> Result<SpectralScaleOp, SemanticAdError> {
        self.spectral_on(&self.map.outputs[0], &self.map.outputs[0], spec)
    }

    /// `spec` of a payload on `on`, with the spectrum on `bond`.
    fn spectral_on(
        &self,
        on: &BoundDynamicFusionMapSpace<R>,
        bond: &BoundDynamicFusionMapSpace<R>,
        spec: Spectral,
    ) -> Result<SpectralScaleOp, SemanticAdError> {
        SpectralScaleOp::new::<R, D>(on, bond, spec, FactorOperation::EighFull.name(), self.tol)
            .map_err(|error| self.fail(&error.to_string()))
    }

    /// `a(X) ∘ F` of `X = V†ΔV`, its degenerate pairs judged as a
    /// cotangent's.
    fn gap(&self) -> Result<SpectralScaleOp, SemanticAdError> {
        self.spectral(Spectral {
            part: Part::AntiHermitian,
            check: Check::Cotangent,
            ..Spectral::plain(Kernel::Diff)
        })
    }

    /// The restriction of `legs` of a payload on `parent` (or, when
    /// `embed`, the embedding back onto it), and the restricted space.
    fn leg(
        &self,
        parent: &BoundDynamicFusionMapSpace<R>,
        legs: &[(usize, &LegSelection<R>)],
        embed: bool,
    ) -> Result<(LegOp, BoundDynamicFusionMapSpace<R>), SemanticAdError>
    where
        R::Mode: TypedTensorRootDispatch<R>,
    {
        leg_op::<R, D>(parent, legs, embed).map_err(|error| self.fail(&error.to_string()))
    }

    fn fail(&self, message: &str) -> SemanticAdError {
        invariant(FACTOR_FAMILY, self.role, message)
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
        let phases = infinitesimal_phases::<R, D>(
            builder,
            [&self.map.outputs[1], &self.map.outputs[0]],
            FactorOperation::EighFull.name(),
            self.tol,
            [v, delta_v],
            self.role,
        )?;
        let rotation = emit(
            builder,
            self.compose([Space::V, Space::D], false),
            &[v, phases],
        )?;
        let difference = combine(1.0, Some(-1.0));
        emit(builder, difference, &[delta_v, rotation])
    }
}
