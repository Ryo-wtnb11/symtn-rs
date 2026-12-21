//! Tracked `left_polar` and `right_polar`: the untracked polar kernel, which
//! also returns the eigendecomposition `P = Vᴴᴴ S Vᴴ` of its `P` from the
//! SVD it computes, and MatrixAlgebraKit's polar pushforward and pullback
//! (MatrixAlgebraKit 0.6.12 `src/pushforwards/polar.jl:1-25`,
//! `src/pullbacks/polar.jl:7-59`) emitted as tracked ops (`compose`,
//! `combine`, `adjoint` and [`SylvesterOp`]), so a derivative through it
//! differentiates again.
//!
//! The factorization op has four outputs, `[W, P, Vᴴ, S]` (right polar
//! `[P, Wᴴ, Uᴴ, S]`, `Uᴴ` the eigenbasis of its `P`); the facade publishes
//! the first two. The hidden pair carries no tangent and receives no
//! cotangent: [`SylvesterOp`] reads it as `P`'s eigenbasis and
//! differentiates toward `P`.
//!
//! Right polar is the left rule on the adjoint problem, `A = P Wᴴ` ⇔ `Aᴴ =
//! (Wᴴ)ᴴ P`: the source's tangent and `Wᴴ`'s cotangent are adjoined into the
//! problem, its `W` is read through the product's adjoint flag, and the
//! results are adjoined back. `P` and its eigenbasis are the problem's own.

use super::contract::ContractOp;
use super::factor::{
    check_payload, record_factor, session_tol, FactorKind, FactorMap, FactorOperation,
    FACTOR_FAMILY,
};
use super::spectral::Check;
use super::triangular::combine;
use super::*;

mod sylvester;
use sylvester::eigenbasis_derivative;
#[cfg(test)]
pub(super) use sylvester::sylvester;
pub(super) use sylvester::Solve;
pub(super) use sylvester::{execute_sylvester, SylvesterOp, SylvesterRule, SYLVESTER_FAMILY};

/// Records `left_polar` (or, with `right`, `right_polar`) of `t`'s current
/// split as one factorization op, after the untracked call's admission in
/// its order (every coupled sector in the direction, then a finite input);
/// the engine is admitted when the op records. Returns the published `[w,
/// p]` (`[p, wh]`).
pub(super) fn record_polar<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    right: bool,
) -> Result<[TensorMap<R, D, Tracked>; 2], FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    let tol = session_tol(engines)?;
    let source = t.logical_space();
    let [w_space, p_space] =
        symtn_matrixalgebra::seam::polar_factor_spaces::<R::Mode, R>(source, right)
            .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
    check_payload(t, |data| {
        Ok(symtn_matrixalgebra::seam::require_finite_factor_input(
            data,
            symtn_matrixalgebra::seam::FactorFamily::Polar,
        )?)
    })?;
    // The rules add `W`'s products to payloads on the source's space.
    if w_space.space() != source.space() {
        return Err(Error::Internal("a tracked polar source has its hom space's layout").into());
    }
    let outputs = if right {
        [p_space.clone(), w_space, p_space.clone(), p_space]
    } else {
        [w_space, p_space.clone(), p_space.clone(), p_space]
    };
    let [first, second, _, _] = record_factor(engines, t, outputs, PolarKind { right }, tol)?;
    Ok([first, second])
}

/// `left_polar` (`right_polar` when `right`): outputs `[w, p, vh, s]`
/// (`[p, wh, vh, s]`).
struct PolarKind {
    right: bool,
}

impl<R, D> FactorKind<R, D> for PolarKind
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn operation(&self) -> FactorOperation {
        if self.right {
            FactorOperation::RightPolar
        } else {
            FactorOperation::LeftPolar
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.right == other.right
    }

    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>> {
        Ok(t.polar_eigenbasis(engines, self.right)?.into())
    }

    /// MatrixAlgebraKit's `left_polar_pushforward!`
    /// (`src/pushforwards/polar.jl:1-12`) per coupled sector, regrouped:
    /// with `K = Wᴴ δA`,
    ///
    /// - `δP = Gram(K)`, the solve of `P δP + δP P = P K + Kᴴ P`, the
    ///   derivative of `P² = AᴴA` (MatrixAlgebraKit's lines 4, 5 and 10,
    ///   `K − sylvester(K − Kᴴ) P`, have the same entries);
    /// - `δW = (δA − W δP) P⁻¹`, from `δA = δW P + W δP` (its lines 6-9
    ///   with `δP` substituted).
    ///
    /// Products: `Wᴴ·δA` and, when `W`'s tangent is asked for, `W·δP`; the
    /// solves run in `P`'s eigenbasis ([`SylvesterOp`]), where
    /// MatrixAlgebraKit runs two Schur decompositions and an inverse.
    ///
    /// In a rank-deficient sector `P` is not differentiable along a
    /// rank-raising tangent: the solves drop `K`'s block past the rank on
    /// both sides (`Gram`) and the columns of `(δA − WδP) V` past it
    /// (`Inverse`), and each records a [`Caution`] for what it drops, under
    /// either policy. A tangent of `P` alone on a tall block does not see
    /// the part of `δA V` past the rank outside `W`'s range, which also
    /// raises the rank; it is returned without a caution, as a tangent of
    /// `svd_compact`'s `s` alone is.
    fn linearize(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        let mut tangents = vec![AdValue::Absent; 4];
        let AdValue::Value(delta_a) = tangent else {
            return Ok(tangents);
        };
        let ops = Ops::new(self, map, tol, outputs, SemanticAdRuleRole::Linearize)?;
        let (w_active, p_active) = (active[ops.w_slot()], active[ops.p_slot()]);
        if !w_active && !p_active {
            return Ok(tangents);
        }
        let delta_a = ops.to_problem(builder, Space::A, delta_a)?;
        let k = emit(
            builder,
            ops.compose([(Space::W, true), (Space::A, false)], Space::P),
            &[ops.w, delta_a],
        )?;
        let delta_p = ops.solve(builder, Space::P, Solve::Gram, Check::Tangent, k)?;
        if p_active {
            tangents[ops.p_slot()] = AdValue::Value(delta_p);
        }
        if w_active {
            let w_delta_p = emit(
                builder,
                ops.compose([(Space::W, false), (Space::P, false)], Space::A),
                &[ops.w, delta_p],
            )?;
            let b = emit(builder, combine(1.0, Some(-1.0)), &[delta_a, w_delta_p])?;
            let delta_w = ops.solve(builder, Space::A, Solve::Inverse, Check::Tangent, b)?;
            tangents[ops.w_slot()] = AdValue::Value(ops.to_factorization(builder, delta_w)?);
        }
        Ok(tangents)
    }

    /// MatrixAlgebraKit's `left_polar_pullback!` (`src/pullbacks/polar.jl:
    /// 7-29`) per coupled sector, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:1-13`), regrouped as the transpose
    /// of [`Self::linearize`]: `R = ΔW P⁻¹`, `E = ΔP − Wᴴ R`, `ΔA = R + W
    /// GramT(E)`, `GramT` the transpose of `Gram`. In `P`'s eigenbasis
    /// MatrixAlgebraKit's `C + ΔP` (lines 13-20, `M = WᴴΔW − ΔP P`, `C =
    /// sylvester(P, P, M − Mᴴ)`) is `GramT(ΔP − WᴴR)` entry by entry, and
    /// its lines 22-27 are `R − W Wᴴ R`. `GramT` takes the Hermitian part of
    /// its input itself (MatrixAlgebraKit's line 13).
    ///
    /// In a rank-deficient sector the cotangent on `W`'s columns past the
    /// rank (`ΔW V` there, dropped by the inverse) and on `P`'s block past
    /// the rank on both sides (`h(Vᴴ E V)` there, dropped by `GramT`) are
    /// gauge-dependent: `Strict` refuses either, `Broadened` cautions. Both
    /// are judged on the accumulated cotangents this rule receives. One part
    /// of a loss's gradient there is not visible in any cotangent: for `Re
    /// inner(C, W P) = Re inner(C, A)` on a block with more rows than
    /// columns, `ΔW = C P` and `ΔP = Wᴴ C` carry nothing of `(1 − W Wᴴ) C
    /// V_n`, so the gradient misses `(1 − W Wᴴ) C V_n V_nᴴ` with no caution
    /// when `C` has no component on `W V_n × V_n` (the forward rule's blind
    /// spot, mirrored); `svd_compact` and MatrixAlgebraKit share it.
    fn vjp(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError> {
        let role = SemanticAdRuleRole::PrimalVjp;
        let ops = Ops::new(self, map, tol, outputs, role)?;
        if cotangents.len() != 4 {
            return Err(invariant(FACTOR_FAMILY, role, "a polar has four outputs"));
        }
        if cotangents[2..]
            .iter()
            .any(|c| matches!(c, AdValue::Value(_)))
        {
            return Err(eigenbasis_derivative(FACTOR_FAMILY, role));
        }
        let value = |slot: usize| match cotangents[slot] {
            AdValue::Value(value) => Some(value),
            AdValue::Absent => None,
        };
        let delta_w = match value(ops.w_slot()) {
            Some(delta) => Some(ops.to_problem(builder, Space::W, delta)?),
            None => None,
        };
        let r = match delta_w {
            Some(delta) => {
                Some(ops.solve(builder, Space::A, Solve::Inverse, Check::Cotangent, delta)?)
            }
            None => None,
        };
        let w_r = match r {
            Some(r) => Some(emit(
                builder,
                ops.compose([(Space::W, true), (Space::A, false)], Space::P),
                &[ops.w, r],
            )?),
            None => None,
        };
        let e = match (value(ops.p_slot()), w_r) {
            (Some(delta_p), Some(w_r)) => emit(builder, combine(1.0, Some(-1.0)), &[delta_p, w_r])?,
            (Some(delta_p), None) => delta_p,
            (None, Some(w_r)) => emit(builder, combine(-1.0, None), &[w_r])?,
            (None, None) => {
                return Err(invariant(
                    FACTOR_FAMILY,
                    role,
                    "a polar pulls back from a present cotangent",
                ))
            }
        };
        let g = ops.solve(builder, Space::P, Solve::GramT, Check::Cotangent, e)?;
        let w_g = emit(
            builder,
            ops.compose([(Space::W, false), (Space::P, false)], Space::A),
            &[ops.w, g],
        )?;
        let delta_a = match r {
            Some(r) => emit(builder, combine(1.0, Some(1.0)), &[r, w_g])?,
            None => w_g,
        };
        ops.to_source(builder, delta_a)
    }
}

/// The spaces of the left polar problem the rules solve: `A` (the source,
/// or its adjoint for right polar, also `W`'s), `P`, and `W` as a `compose`
/// operand read from the factor the factorization returned (`Wᴴ`'s adjoint
/// for right polar, taken by the operand flag).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Space {
    A,
    P,
    W,
}

/// What the polar rules build their ops from.
struct Ops<'a, R, D> {
    map: &'a FactorMap<R, D, PolarKind>,
    right: bool,
    /// The problem's `A` space.
    a: BoundDynamicFusionMapSpace<R>,
    /// The returned isometry, `P`, `Vᴴ` and `S`.
    w: ProgramValue,
    p: ProgramValue,
    vh: ProgramValue,
    s: ProgramValue,
    tol: FactorizationAdTol,
    role: SemanticAdRuleRole,
}

impl<'a, R, D> Ops<'a, R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn new(
        kind: &PolarKind,
        map: &'a FactorMap<R, D, PolarKind>,
        tol: FactorizationAdTol,
        outputs: &[ProgramValue],
        role: SemanticAdRuleRole,
    ) -> Result<Self, SemanticAdError> {
        let (&[first, second, vh, s], 4) = (outputs, map.outputs.len()) else {
            return Err(invariant(FACTOR_FAMILY, role, "a polar has four outputs"));
        };
        let a = if kind.right {
            let adjoint = <R::Mode as TypedAdjointSpace<R>>::lazy_adjoint(EXEC, &map.source)
                .map_err(|error| invariant(FACTOR_FAMILY, role, &error.to_string()))?;
            adjoint.logical().clone()
        } else {
            map.source.clone()
        };
        let (w, p) = if kind.right {
            (second, first)
        } else {
            (first, second)
        };
        Ok(Self {
            map,
            right: kind.right,
            a,
            w,
            p,
            vh,
            s,
            tol,
            role,
        })
    }

    fn w_slot(&self) -> usize {
        usize::from(self.right)
    }

    fn p_slot(&self) -> usize {
        usize::from(!self.right)
    }

    fn space(&self, space: Space) -> &BoundDynamicFusionMapSpace<R> {
        match space {
            Space::A => &self.a,
            Space::P => &self.map.outputs[self.p_slot()],
            Space::W => &self.map.outputs[self.w_slot()],
        }
    }

    /// `compose` of payloads on `operands` (each taken as its adjoint where
    /// flagged), published on `target`; [`Space::W`] reads the returned
    /// isometry, adjoined for right polar.
    fn compose(&self, operands: [(Space, bool); 2], target: Space) -> ContractOp {
        let operand = |(space, adjoint): (Space, bool)| {
            (
                self.space(space),
                adjoint != (space == Space::W && self.right),
            )
        };
        ContractOp::compose::<R, D>(&self.map.runtime, operands.map(operand), self.space(target))
    }

    /// The materialized adjoint from `from` onto `to`.
    fn adjoint(
        &self,
        from: &BoundDynamicFusionMapSpace<R>,
        to: &BoundDynamicFusionMapSpace<R>,
    ) -> AdjointOp {
        AdjointOp {
            parent: from.space().clone(),
            adjoint: to.space().clone(),
        }
    }

    /// A tangent of the source ([`Space::A`]) or a cotangent of the
    /// returned isometry ([`Space::W`]) as the problem's, on `A`'s space.
    fn to_problem(
        &self,
        builder: &mut SemanticProgramBuilder,
        space: Space,
        value: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if !self.right {
            return Ok(value);
        }
        let own = match space {
            Space::W => self.space(Space::W),
            _ => &self.map.source,
        };
        emit(builder, self.adjoint(own, &self.a), &[value])
    }

    /// The problem's tangent of `W` as the returned isometry's.
    fn to_factorization(
        &self,
        builder: &mut SemanticProgramBuilder,
        value: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if !self.right {
            return Ok(value);
        }
        emit(
            builder,
            self.adjoint(&self.a, self.space(Space::W)),
            &[value],
        )
    }

    /// The problem's cotangent of `A` as the source's.
    fn to_source(
        &self,
        builder: &mut SemanticProgramBuilder,
        value: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if !self.right {
            return Ok(value);
        }
        emit(builder, self.adjoint(&self.a, &self.map.source), &[value])
    }

    /// `solve` of `x`, a payload on `on`, in `P`'s eigenbasis.
    fn solve(
        &self,
        builder: &mut SemanticProgramBuilder,
        on: Space,
        solve: Solve,
        check: Check,
        x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let operation = if self.right {
            FactorOperation::RightPolar
        } else {
            FactorOperation::LeftPolar
        };
        let op = SylvesterOp::new::<R, D>(
            &self.map.runtime,
            self.space(on),
            self.space(Space::P),
            solve,
            check,
            operation.name(),
            self.tol,
        )
        .map_err(|error| invariant(FACTOR_FAMILY, self.role, &error.to_string()))?;
        emit(builder, op, &[x, self.p, self.vh, self.s])
    }
}
