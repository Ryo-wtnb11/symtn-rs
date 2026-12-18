//! Tracked `qr_compact` and `lq_compact`: the untracked compact
//! factorization, and MatrixAlgebraKit's `qr_pushforward!` and
//! `qr_pullback!` (`lq_*` as QR of the adjoint) emitted as tracked ops
//! (`compose`, `combine`, [`TriangularSolveOp`] and [`RankMaskOp`]), so a
//! derivative through it differentiates again.
//!
//! symtn's compact QR (LQ) gauges the diagonal of `R` (`L`) real
//! non-negative (`FactorGauge::PositiveDiagonal`, MatrixAlgebraKit's
//! `positive = true`), the gauge both MatrixAlgebraKit rules assume: the real
//! diagonal of their middle factor `M` is that gauge's condition, and there
//! is no other phase correction.

use std::marker::PhantomData;

use super::contract::ContractOp;
use super::factor::{
    check_payload, current_split, invariant, record_factor, session_tol, FactorKind, FactorMap,
    FactorOperation,
};
use super::spectral::Check;
use super::triangular::{combine, Mask, RankMaskOp, TriangularSolveOp};
use super::*;

/// Records `qr_compact` (or, with `lq`, `lq_compact`) of `t`'s current
/// split as one factorization op: the untracked call's input checks
/// (finite input, then the compact-factor plan that stages both factor
/// spaces), and an executor that runs the untracked factorization; the
/// engine is admitted when the op records, after these checks. Returns
/// `[q, r]` (`[l, q]`).
pub(super) fn record_qr<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    lq: bool,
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
    check_payload(t, |data| {
        let family = if lq {
            symtn_matrixalgebra::seam::FactorFamily::Lq
        } else {
            symtn_matrixalgebra::seam::FactorFamily::Qr
        };
        Ok(symtn_matrixalgebra::seam::require_finite_factor_input(
            data, family,
        )?)
    })?;
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(source)
        .map_err(map_error)?;
    let outputs = [
        plan.left_space(source).map_err(Error::from)?,
        plan.right_space(source).map_err(Error::from)?,
    ];
    let bond_space = plan.bond_space::<R::Mode, R>(source).map_err(map_error)?;
    Ok(record_factor(
        engines,
        t,
        outputs,
        QrKind { bond_space, lq },
        tol,
    )?)
}

/// `qr_compact` (`lq_compact` when `lq`): outputs the left factor (`q`,
/// `l`) and the right one (`r`, `q`); `bond_space` is `W ← W` of their
/// bond.
struct QrKind<R> {
    bond_space: BoundDynamicFusionMapSpace<R>,
    lq: bool,
}

impl<R, D> FactorKind<R, D> for QrKind<R>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn operation(&self) -> FactorOperation {
        if self.lq {
            FactorOperation::LqCompact
        } else {
            FactorOperation::QrCompact
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.lq == other.lq && self.bond_space.space() == other.bond_space.space()
    }

    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>> {
        let (rows, cols) = current_split(t);
        Ok(if self.lq {
            let Lq { l, q } = t.lq_compact(engines, &rows, &cols)?;
            vec![l, q]
        } else {
            let Qr { q, r } = t.qr_compact(engines, &rows, &cols)?;
            vec![q, r]
        })
    }

    /// MatrixAlgebraKit's `qr_pushforward!` (`src/pushforwards/qr.jl:
    /// 16-57`) on every coupled sector at once. With `p` the sector's rank
    /// (MatrixAlgebraKit's `qr_rank`), `R₁₁`, `R₁₂` the first `p` rows of `R`
    /// split at column `p`, and the solve with their unit completion `R̂ = [R₁₁
    /// R₁₂; 0 1]` ([`TriangularSolveOp`]) `𝒴 = δA R̂⁻¹ = [δQ̃, δA₂ − δQ̃ R₁₂]`,
    /// `δQ̃ = δA₁ R₁₁⁻¹` (line 36), and `𝒱 = Qᴴ 𝒴`, whose first `p` columns are
    /// `X = Qᴴ δQ̃`:
    ///
    /// - `M = triu(X + Xᴴ)` inside `p × p` with the diagonal halved
    ///   ([`Mask::HermT`], lines 37-40);
    /// - `δQ = δQ̃ − Q M` (line 42), zero past the rank;
    /// - `δR = M R + 𝒱₁₂` on the first `p` rows: `M R₁₁` on the first `p`
    ///   columns (line 41) and `M R₁₂ + Q₁ᴴ(δA₂ − δQ̃ R₁₂)` past them,
    ///   MatrixAlgebraKit's `δR₁₂ = Q₁ᴴ δA₂ − (Q₁ᴴ δQ₁) R₁₂` (lines 43-44)
    ///   with `Q₁ᴴ δQ₁ = X − M`.
    ///
    /// Products: `Qᴴ 𝒴`, `M·R` and `Q·M`, and the solve: MatrixAlgebraKit's
    /// three and its solve, and the product `δQ̃ R₁₂` of its three more when
    /// `R` has columns past the rank (it forms `Q₁ᴴ δQ₁` twice).
    ///
    /// In a rank-deficient sector the rule, as MatrixAlgebraKit's, follows
    /// the tangent only where the factors are differentiable: it drops the
    /// rank-raising part of `𝒴₂`, `(1 − Q₁Q₁ᴴ) 𝒴₂` (so `δQ R + Q δR = δA −
    /// [0, (1 − Q₁Q₁ᴴ) 𝒴₂]`), and sets the tangent of `Q`'s columns past the
    /// rank to zero, against the part `Q₂ᴴ δQ₁` of `δQ₁` along them, which
    /// orthonormality ties to it. The Hermitian completion observes `𝒴` and
    /// `Q` and cautions both parts ([`RankMaskOp::observing`]) under either
    /// policy, never refusing, as for `svd_compact`.
    ///
    /// LQ is QR of the adjoint (`A = L Q` is `Aᴴ = Qᴴ Lᴴ`): MatrixAlgebraKit's
    /// `lq_pushforward!` (`src/pushforwards/lq.jl:17-64`) is the QR rule
    /// mirrored term by term, so the tangents are the QR rule's on `Aᴴ`,
    /// `Qᴴ` and `Lᴴ`, adjoined back. Every factor keeps the source's coupled
    /// sectors, so TensorKit's `dim(c)` weights cancel and the rule applies
    /// blockwise.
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
        let (AdValue::Value(delta_a), [left, right]) = (tangent, outputs) else {
            return Ok(tangents);
        };
        let ops = Ops::new(self, map, tol, SemanticAdRuleRole::Linearize)?;
        let [q_active, r_active] = ops.problem([active[0], active[1]]);
        if !q_active && !r_active {
            return Ok(tangents);
        }
        let [q, r] = ops.factors(builder, [*left, *right])?;
        let delta_a = ops.to_problem(builder, Space::A, delta_a)?;
        let y = emit(
            builder,
            ops.solve(false, false, Check::None)?,
            &[delta_a, r],
        )?;
        let v = emit(
            builder,
            ops.compose([(Space::Factor, true), (Space::A, false)], Space::R),
            &[q, y],
        )?;
        let completion = ops
            .mask(Space::R, Space::Bond, Mask::HermT, Check::Tangent)?
            .observing(ops.space(Space::A), ops.factor())
            .map_err(|error| invariant(SemanticAdRuleRole::Linearize, &error.to_string()))?;
        let m = emit(builder, completion, &[v, r, y, q])?;
        let mut problem = [AdValue::Absent; 2];
        if q_active {
            let delta_q = emit(
                builder,
                ops.mask(Space::A, Space::Q, Mask::Cols, Check::None)?,
                &[y, r],
            )?;
            let qm = emit(
                builder,
                ops.compose([(Space::Factor, false), (Space::Bond, false)], Space::Q),
                &[q, m],
            )?;
            problem[0] = AdValue::Value(emit(builder, combine(1.0, Some(-1.0)), &[delta_q, qm])?);
        }
        if r_active {
            let mr = emit(
                builder,
                ops.compose([(Space::Bond, false), (Space::R, false)], Space::R),
                &[m, r],
            )?;
            let wide = emit(
                builder,
                ops.mask(Space::R, Space::R, Mask::Wide, Check::None)?,
                &[v, r],
            )?;
            problem[1] = AdValue::Value(emit(builder, combine(1.0, Some(1.0)), &[mr, wide])?);
        }
        for (slot, value) in ops.problem(problem).into_iter().enumerate() {
            if let AdValue::Value(value) = value {
                let space = ops.output_space(slot);
                tangents[slot] = AdValue::Value(ops.to_factorization(builder, space, value)?);
            }
        }
        Ok(tangents)
    }

    /// MatrixAlgebraKit's `qr_pullback!` (`src/pullbacks/qr.jl:73-120`,
    /// with `check_and_prepare_qr_cotangents`, lines 4-53) on every coupled
    /// sector, as TensorKit applies it blockwise (`src/factorizations/
    /// pullbacks.jl:1-13`, `foreachblock`). With `P = [triu(ΔR₁₁) ΔR₁₂]` the
    /// first `p` rows of `ΔR` ([`Mask::Upper`]), `𝒲 = P Rᴴ` and `𝒩 = Qᴴ ΔQ`,
    /// `M = Herm(𝒲 − 𝒩)` the Hermitian completion of the upper triangle
    /// inside `p × p` with a real diagonal ([`Mask::Herm`]), and `Z = [M
    /// ΔR₁₂]` on `R`'s space:
    ///
    /// `ΔA = (Q Z + [ΔQ₁ 0]) R̂⁻ᴴ`, `R̂ = [R₁₁ R₁₂; 0 1]` ([`TriangularSolveOp`]).
    ///
    /// It is MatrixAlgebraKit's: inside `p × p`, `𝒲 = ΔR₁₁R₁₁ᴴ + ΔR₁₂R₁₂ᴴ` and
    /// `𝒩 = Q₁ᴴΔQ₁`, so `M` is its `M` (lines 102-112, which completes
    /// `ΔR₁₁R₁₁ᴴ − Q₁ᴴ(ΔQ₁ − Q₁ΔR₁₂R₁₂ᴴ)`); and with `B = Q Z + [ΔQ₁ 0] =
    /// [ΔQ₁ + Q₁M, Q₁ΔR₁₂]`, `B R̂⁻ᴴ` is `[(B₁ − B₂R₁₂ᴴ) R₁₁⁻ᴴ, B₂] = [(ΔQ₁ −
    /// Q₁ΔR₁₂R₁₂ᴴ + Q₁M) R₁₁⁻ᴴ, Q₁ΔR₁₂]` (lines 95-98, 113-118). Products:
    /// `P·Rᴴ`, `Qᴴ·ΔQ`, `Q·Z`, and in the solve `B₂ R₁₂ᴴ` when `R` has columns
    /// past the rank: MatrixAlgebraKit's three, and its three more there
    /// (`ΔR₁₂R₁₂ᴴ`, `Q₁·(…)` and `Q₁ΔR₁₂`) as one.
    ///
    /// The cotangent past the rank is the gauge part (lines 24-25, 34-44):
    /// the columns of `ΔQ` from `p` (checked by the solve, which drops them)
    /// and the upper triangle of `ΔR`'s rows from `p` (checked by the
    /// triangle mask); `Strict` refuses it, `Broadened` cautions. LQ is the QR
    /// rule on the adjoint factors and cotangents, its result adjoined back,
    /// as MatrixAlgebraKit's `lq_pullback!` (`src/pullbacks/lq.jl:3-114`)
    /// mirrors `qr_pullback!` term by term. Every factor keeps the source's
    /// coupled sectors, so TensorKit's `dim(c)` weights cancel: the
    /// blockwise rule is the adjoint in TensorKit's metric.
    fn vjp(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Option<Result<ProgramValue, SemanticAdError>> {
        Some((|| {
            let ([left, right], [delta_left, delta_right]) = (outputs, cotangents) else {
                return Err(invariant(
                    SemanticAdRuleRole::PrimalVjp,
                    "qr_compact pulls back from both factors and their cotangents",
                ));
            };
            let ops = Ops::new(self, map, tol, SemanticAdRuleRole::PrimalVjp)?;
            let [q, r] = ops.factors(builder, [*left, *right])?;
            let mut problem = [None; 2];
            for (slot, value) in ops
                .problem([*delta_left, *delta_right])
                .into_iter()
                .enumerate()
            {
                if let AdValue::Value(value) = value {
                    let space = [Space::Q, Space::R][slot];
                    problem[slot] = Some(ops.to_problem(builder, space, value)?);
                }
            }
            let [delta_q, delta_r] = problem;
            let p = match delta_r {
                Some(delta_r) => Some(emit(
                    builder,
                    ops.mask(Space::R, Space::R, Mask::Upper, Check::Cotangent)?,
                    &[delta_r, r],
                )?),
                None => None,
            };
            let w = match p {
                Some(p) => Some(emit(
                    builder,
                    ops.compose([(Space::R, false), (Space::R, true)], Space::Bond),
                    &[p, r],
                )?),
                None => None,
            };
            let n = match delta_q {
                Some(delta_q) => Some(emit(
                    builder,
                    ops.compose([(Space::Factor, true), (Space::Q, false)], Space::Bond),
                    &[q, delta_q],
                )?),
                None => None,
            };
            let difference = match (w, n) {
                (Some(w), Some(n)) => emit(builder, combine(1.0, Some(-1.0)), &[w, n])?,
                (Some(w), None) => w,
                (None, Some(n)) => emit(builder, combine(-1.0, None), &[n])?,
                (None, None) => {
                    return Err(invariant(
                        SemanticAdRuleRole::PrimalVjp,
                        "qr_compact pulls back from a present cotangent",
                    ))
                }
            };
            let herm = ops.mask(Space::Bond, Space::R, Mask::Herm, Check::None)?;
            let z = match p {
                Some(p) => emit(builder, herm.with_wide(), &[difference, r, p])?,
                None => emit(builder, herm, &[difference, r])?,
            };
            let qz = emit(
                builder,
                ops.compose([(Space::Factor, false), (Space::R, false)], Space::A),
                &[q, z],
            )?;
            let delta_a = match delta_q {
                Some(delta_q) => emit(
                    builder,
                    ops.solve(true, true, Check::Cotangent)?,
                    &[qz, r, delta_q],
                )?,
                None => emit(builder, ops.solve(true, false, Check::None)?, &[qz, r])?,
            };
            ops.to_factorization(builder, Space::A, delta_a)
        })())
    }
}

/// The spaces of the QR problem the rules solve: `A`, `Q`, `R` and the
/// bond. For LQ they are the adjoints `Aᴴ`, `Qᴴ` and `Lᴴ`. `Factor` is the
/// problem's `Q` as a `compose` operand read from the factor the
/// factorization returned: `Q` itself, and for LQ that factor's adjoint,
/// taken by the contraction's operand flag rather than materialized.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Space {
    A,
    Q,
    R,
    Bond,
    Factor,
}

/// What `qr_compact`'s and `lq_compact`'s rules build their ops from: the
/// QR problem's spaces, and for LQ the factorization's own, which the
/// adjoints map from and to.
struct Ops<'a, R, D> {
    map: &'a FactorMap<R, D, QrKind<R>>,
    lq: bool,
    /// `A`, `Q`, `R` and the bond of the QR problem.
    spaces: [BoundDynamicFusionMapSpace<R>; 4],
    tol: FactorizationAdTol,
    role: SemanticAdRuleRole,
    dtype: PhantomData<fn() -> D>,
}

impl<'a, R, D> Ops<'a, R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn new(
        kind: &QrKind<R>,
        map: &'a FactorMap<R, D, QrKind<R>>,
        tol: FactorizationAdTol,
        role: SemanticAdRuleRole,
    ) -> Result<Self, SemanticAdError> {
        let [left, right] = &map.outputs[..] else {
            return Err(invariant(role, "qr_compact has two factors"));
        };
        let spaces = if kind.lq {
            let adjoint = |space| Self::adjoint_space(space, role);
            [
                adjoint(&map.source)?,
                adjoint(right)?,
                adjoint(left)?,
                kind.bond_space.clone(),
            ]
        } else {
            [
                map.source.clone(),
                left.clone(),
                right.clone(),
                kind.bond_space.clone(),
            ]
        };
        Ok(Self {
            map,
            lq: kind.lq,
            spaces,
            tol,
            role,
            dtype: PhantomData,
        })
    }

    fn adjoint_space(
        space: &BoundDynamicFusionMapSpace<R>,
        role: SemanticAdRuleRole,
    ) -> Result<BoundDynamicFusionMapSpace<R>, SemanticAdError> {
        let adjoint = <R::Mode as TypedAdjointSpace<R>>::lazy_adjoint(EXEC, space)
            .map_err(|error| invariant(role, &error.to_string()))?;
        Ok(adjoint.logical().clone())
    }

    fn space(&self, space: Space) -> &BoundDynamicFusionMapSpace<R> {
        match space {
            Space::Factor => &self.spaces[Space::Q as usize],
            _ => &self.spaces[space as usize],
        }
    }

    /// The pair `[q, r]` of the QR problem from the pair in the
    /// factorization's output order (`[l, q]` for LQ).
    fn problem<T>(&self, [left, right]: [T; 2]) -> [T; 2] {
        if self.lq {
            [right, left]
        } else {
            [left, right]
        }
    }

    /// The factorization's space of output `slot`.
    fn output_space(&self, slot: usize) -> Space {
        match (self.lq, slot) {
            (false, 0) | (true, 1) => Space::Q,
            _ => Space::R,
        }
    }

    /// The materialized adjoint between the factorization's space of
    /// `space` and the problem's, toward the problem when `into`.
    fn adjoint(&self, space: Space, into: bool) -> AdjointOp {
        let own = match space {
            Space::A => &self.map.source,
            Space::Q => &self.map.outputs[1],
            _ => &self.map.outputs[0],
        };
        let (own, problem) = (own.space().clone(), self.space(space).space().clone());
        if into {
            AdjointOp {
                parent: own,
                adjoint: problem,
            }
        } else {
            AdjointOp {
                parent: problem,
                adjoint: own,
            }
        }
    }

    /// `value` on the factorization's `space` as a value of the problem.
    fn to_problem(
        &self,
        builder: &mut SemanticProgramBuilder,
        space: Space,
        value: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if !self.lq {
            return Ok(value);
        }
        emit(builder, self.adjoint(space, true), &[value])
    }

    /// A value of the problem on `space` as the factorization's.
    fn to_factorization(
        &self,
        builder: &mut SemanticProgramBuilder,
        space: Space,
        value: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if !self.lq {
            return Ok(value);
        }
        emit(builder, self.adjoint(space, false), &[value])
    }

    /// The factor `q` as returned (read through [`Space::Factor`]) and the
    /// problem's `r` from the factorization's outputs. `r` is materialized
    /// for LQ: the solve reads `R₁₁` and `R₁₂` in place.
    fn factors(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: [ProgramValue; 2],
    ) -> Result<[ProgramValue; 2], SemanticAdError> {
        let [q, r] = self.problem(outputs);
        Ok([q, self.to_problem(builder, Space::R, r)?])
    }

    /// The space of the factor `q` as returned and whether the problem's `Q`
    /// is its adjoint: [`Space::Factor`]'s reading.
    fn factor(&self) -> (&BoundDynamicFusionMapSpace<R>, bool) {
        if self.lq {
            (&self.map.outputs[1], true)
        } else {
            (self.space(Space::Q), false)
        }
    }

    /// `compose` of payloads on `operands` (each taken as its adjoint where
    /// flagged), published on `target`.
    fn compose(&self, operands: [(Space, bool); 2], target: Space) -> ContractOp {
        let operand = |(space, adjoint): (Space, bool)| match space {
            Space::Factor => {
                let (factor, flipped) = self.factor();
                (factor, adjoint != flipped)
            }
            _ => (self.space(space), adjoint),
        };
        ContractOp::compose::<R, D>(&self.map.runtime, operands.map(operand), self.space(target))
    }

    /// The solve on `A`'s space, adjoint or plain, with an addend on `Q`'s
    /// when `addend`.
    fn solve(
        &self,
        adjoint: bool,
        addend: bool,
        check: Check,
    ) -> Result<TriangularSolveOp, SemanticAdError> {
        TriangularSolveOp::new::<R, D>(
            &self.map.runtime,
            [Space::Q, Space::A, Space::R].map(|space| self.space(space)),
            adjoint,
            addend,
            check,
            self.operation(),
            self.tol,
        )
        .map_err(|error| invariant(self.role, &error.to_string()))
    }

    /// `mask` of a payload on `from` onto `to`.
    fn mask(
        &self,
        from: Space,
        to: Space,
        mask: Mask,
        check: Check,
    ) -> Result<RankMaskOp, SemanticAdError> {
        RankMaskOp::new(
            self.space(from),
            self.space(to),
            self.space(Space::R),
            mask,
            check,
            self.operation(),
            self.tol,
        )
        .map_err(|error| invariant(self.role, &error.to_string()))
    }

    fn operation(&self) -> &'static str {
        if self.lq {
            FactorOperation::LqCompact.name()
        } else {
            FactorOperation::QrCompact.name()
        }
    }
}
