//! Tracked `svd_compact` and `svd_trunc`: the untracked compact SVD, and
//! MatrixAlgebraKit's `svd_pushforward!` and `svd_pullback!` emitted as
//! tracked ops, so a derivative through either differentiates again.
//!
//! The truncated SVD records [`KeptSvdOp`]: the compact SVD of the source's
//! value cut to the kept set `W` of the bond, whose rules differentiate it
//! from the source as `svd_compact`'s do. The selection is
//! decided on the detached spectrum and is not differentiated, as
//! MatrixAlgebraKit's `svd_trunc` rrule keeps `ind` in its pullback closure
//! (`ext/MatrixAlgebraKitChainRulesCoreExt.jl:194-214`). Holding `W` in the
//! op lets reverse mode run `svd_pullback!(.., ind)` (`src/pullbacks/svd.jl:
//! 126-181`) on the kept positions: a truncation to `p` of `k` bond
//! positions costs `O(m n p + (m + n) k p)`, not `O(m n k)`, whenever only
//! the kept factors carry a cotangent (every first-order pass); otherwise
//! the cotangents are summed on the whole bond and pulled back once. The three-call
//! composition `svd_compact` → `find_truncated` → `restrict_leg` still
//! differentiates correctly, but its reverse mode is the compact rule on
//! zero-filled cotangents, `O(m n k)`.
//!
//! In forward mode the truncated SVD is the pushforward of the compact one
//! followed by the restriction, which costs `O(m n k)`: MatrixAlgebraKit has
//! no truncated pushforward (`src/pushforwards/svd.jl:72-74`), and the
//! tangent of the compact factors is dense, so `O(m n k)` is its parity.

use std::marker::PhantomData;

use num_complex::Complex64;

use super::contract::ContractOp;
use super::factor::{
    check_payload, current_split, hash_tol, invariant, record_factor, regions, session_tol,
    FactorKind, FactorMap, FactorOperation,
};
use super::leg::{leg_op, LegOp};
use super::phase::infinitesimal_phases;
use super::spectral::{Check, Kernel, Part, Spectral, SpectralScaleOp, Term};
use super::triangular::combine;
use super::*;

pub(super) const KEPT_SVD_FAMILY: &str = "symtn.kept_svd.v1";

/// Records `svd_compact` of `t`'s current split as one factorization op:
/// the untracked call's input checks (finite input, then the
/// compact-factor plan, whose bond and factor spaces the untracked call
/// publishes), and an executor that runs the untracked decomposition; the
/// engine is admitted when the op records, after these checks. `s` is a dense
/// tracked tensor (a tracked payload is dense), the singular values on its
/// diagonal.
pub(super) fn record_svd<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
) -> Result<Svd<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    let tol = session_tol(engines)?;
    let source = t.logical_space();
    check_payload(t, |data| {
        let family = symtn_matrixalgebra::seam::FactorFamily::Svd;
        Ok(symtn_matrixalgebra::seam::require_finite_factor_input(
            data, family,
        )?)
    })?;
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(source)
        .map_err(map_error)?;
    let outputs = [
        plan.left_space(source).map_err(Error::from)?,
        plan.bond_space::<R::Mode, R>(source).map_err(map_error)?,
        plan.right_space(source).map_err(Error::from)?,
    ];
    let [u, s, vh] = record_factor(engines, t, outputs, SvdKind, tol)?;
    Ok(Svd { u, s, vh })
}

/// `svd_compact`: outputs `u`, `s` (dense) and `vh`.
struct SvdKind;

impl<R, D> FactorKind<R, D> for SvdKind
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn operation(&self) -> FactorOperation {
        FactorOperation::SvdCompact
    }

    fn same(&self, _: &Self) -> bool {
        true
    }

    fn factorize(
        &self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
    ) -> Result<Vec<TensorMap<R, D>>, FacadeError<R>> {
        let (rows, cols) = current_split(t);
        let Svd { u, s, vh } = t.svd_compact(&mut *engines, &rows, &cols)?;
        Ok(vec![u, s.materialize(engines)?, vh])
    }

    /// MatrixAlgebraKit's `svd_pushforward!` (`src/pushforwards/svd.jl:
    /// 1-70`) on every coupled sector at once. With `r` the sector's rank
    /// (the values at least `rank_atol`), `𝒦 = Uᴴ δA V` on the whole compact
    /// bond, its block inside the rank `K` ([`Kernel::BelowRank`]) and
    /// `h(·)`, `a(·)` the Hermitian and anti-Hermitian parts:
    ///
    /// - `δS = diag(Re K)` (lines 22-26), zero past the rank;
    /// - `H = h(K) ∘ F`, `F_ij = 1/(σ_j − σ_i)` under the policy, and `A =
    ///   a(K) ∘ G`, `G_ij = inv_safe(σ_j + σ_i)` (lines 27-28);
    /// - `δU = U (H + A + L − Lᴴ) + (1 − UUᴴ) δA V ∘ 1/σ_j` and `δVᴴ = (H −
    ///   A + Nᴴ − N)ᴴ Vᴴ + 1/σ_i ∘ Uᴴ δA (1 − VVᴴ)`, with `L` the block of `𝒦`
    ///   in the rows past the rank and the columns inside it scaled by
    ///   `1/σ_j` ([`Kernel::ToRank`]) and `N` the transposed block scaled by
    ///   `1/σ_i` ([`Kernel::FromRank`]).
    ///
    /// That is MatrixAlgebraKit's sequence regrouped by `UᴴU = 1` (lines
    /// 30-58): its complement `(1 − U₁U₁ᴴ) δA V₁ / σ` is the part outside
    /// `U`, plus `U L` along the columns past the rank; and its gauge term
    /// `δU₂ = −U₁ (δU₁ᴴ U₂)` is `−U Lᴴ`, since `δU₁ᴴ U₂` reads only the
    /// complement, whose overlap with `U₂` is `Lᴴ` (likewise `δV₂ᴴ = −Nᴴ
    /// Vᴴ`). The products fold into one `U·X` and one `Xᴴ·Vᴴ`, so the
    /// pushforward runs MatrixAlgebraKit's GEMMs and no more. The terms
    /// outside `U` (`Vᴴ`) are emitted only when a block has more rows
    /// (columns) than the bond, and the column (row) factor is zero on any
    /// other block: MatrixAlgebraKit's `if m > r` (`n > r`) read from the
    /// shapes, where `1 − UUᴴ` vanishes and the term would be rounding over
    /// `σ`. Only the block of `𝒦` past the rank on both sides is dropped.
    ///
    /// For a complex payload, `δU ← δU − i U diag(φ)` and `δVᴴ ← δVᴴ + i
    /// diag(φ) Vᴴ`, `φ_j = Im(δU_{I_j j} / U_{I_j j})` for the columns
    /// inside the rank (lines 60-66): `svd_compact` gauges each `U`
    /// column's first largest entry `U_{I_j j}` real non-negative and
    /// scales the `Vᴴ` row by the same phase (`FactorGauge::LargestInLeft`,
    /// MatrixAlgebraKit's `gaugefix!(svd_compact!)`), so the tangents are
    /// those of the gauged factors. MatrixAlgebraKit applies it only when
    /// both `ΔU` and `ΔVᴴ` are requested, having no `δU₁` otherwise; here
    /// `δU` is formed whenever `Vᴴ`'s tangent is, because the gauged `Vᴴ`
    /// moves with `U`'s phases. The phases fold into `Vᴴ`'s product; `U`'s
    /// need `δU` first, so they scale its columns in one elementwise pass
    /// ([`Kernel::ColValue`]), as MatrixAlgebraKit's broadcast does.
    ///
    /// The rank mask checks `𝒦` as a tangent's when a singular vector's
    /// tangent is asked for: a degenerate pair of its Hermitian part inside
    /// the rank, or an entry in a row or column past it (a rank-deficient
    /// sector's vectors past the rank are a gauge), records a [`Caution`]
    /// under either policy and is never refused (forward mode cannot know
    /// whether the gauge-dependent part reaches anything downstream). A
    /// tangent of `s` alone is zero past the rank and is not checked, as
    /// for `eigh_full`.
    ///
    /// Every factor keeps the source's coupled sectors, so TensorKit's
    /// `dim(c)` weights cancel and the rule applies blockwise.
    fn linearize(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        let mut tangents = vec![AdValue::Absent; 3];
        let (AdValue::Value(delta_a), &[u, s, vh], &[u_active, s_active, vh_active]) =
            (tangent, outputs, active)
        else {
            return Ok(tangents);
        };
        let ops = Ops::new(map, tol)?;
        let vectors = u_active || vh_active;
        let complex = !<D as ScalarOps>::CONJUGATION_IS_IDENTITY;
        let u_side = u_active || (vh_active && complex);
        // `𝒦` from whichever of `δA V` and `Uᴴ δA` a complement needs
        // anyway, so each `m n k` product runs at most once.
        let u_outside = u_side && ops.outside(Space::U)?;
        let vh_outside = vh_active && ops.outside(Space::Vh)?;
        let ua = if vh_outside {
            Some(emit(
                builder,
                ops.compose([(Space::U, true), (Space::Source, false)], Space::Vh),
                &[u, delta_a],
            )?)
        } else {
            None
        };
        let av = match ua {
            Some(_) if !u_outside => None,
            _ => Some(emit(
                builder,
                ops.compose([(Space::Source, false), (Space::Vh, true)], Space::U),
                &[delta_a, vh],
            )?),
        };
        let full = match (av, ua) {
            (Some(av), _) => emit(
                builder,
                ops.compose([(Space::U, true), (Space::U, false)], Space::S),
                &[u, av],
            )?,
            (None, Some(ua)) => emit(
                builder,
                ops.compose([(Space::Vh, false), (Space::Vh, true)], Space::S),
                &[ua, vh],
            )?,
            (None, None) => {
                return Err(invariant(
                    SemanticAdRuleRole::Linearize,
                    "svd_compact's pushforward forms δA V or Uᴴ δA",
                ))
            }
        };
        let mask = Spectral {
            check: if vectors { Check::Tangent } else { Check::None },
            ..Spectral::plain(Kernel::BelowRank)
        };
        let k = emit(builder, ops.spectral(Space::S, mask)?, &[full, s])?;
        if s_active {
            let diag = ops.spectral(Space::S, Spectral::diag_re())?;
            tangents[1] = AdValue::Value(emit(builder, diag, &[k])?);
        }
        if !vectors {
            return Ok(tangents);
        }
        let part = |kernel, part| Spectral {
            part,
            ..Spectral::plain(kernel)
        };
        let h = emit(
            builder,
            ops.spectral(Space::S, part(Kernel::Diff, Part::Hermitian))?,
            &[k, s],
        )?;
        let a = emit(
            builder,
            ops.spectral(Space::S, part(Kernel::Sum, Part::AntiHermitian))?,
            &[k, s],
        )?;
        // `B − Bᴴ` for `B = kernel(𝒦)`.
        let skew = |builder: &mut SemanticProgramBuilder, kernel| {
            let block = emit(
                builder,
                ops.spectral(Space::S, Spectral::plain(kernel))?,
                &[full, s],
            )?;
            let adjoint = emit(builder, ops.adjoint_on_bond()?, &[block])?;
            emit(builder, combine(1.0, Some(-1.0)), &[block, adjoint])
        };
        let delta_u = if u_side {
            let middle = emit(builder, combine(1.0, Some(1.0)), &[h, a])?;
            let past = skew(builder, Kernel::ToRank)?;
            let middle = emit(builder, combine(1.0, Some(1.0)), &[middle, past])?;
            let mut delta_u = emit(builder, ops.u_times(), &[u, middle])?;
            if let (true, Some(av)) = (u_outside, av) {
                let uk = emit(builder, ops.u_times(), &[u, full])?;
                let rest = emit(builder, combine(1.0, Some(-1.0)), &[av, uk])?;
                let scaled = emit(
                    builder,
                    ops.spectral(Space::U, Spectral::plain(Kernel::RankCol))?,
                    &[rest, s],
                )?;
                delta_u = emit(builder, combine(1.0, Some(1.0)), &[delta_u, scaled])?;
            }
            Some(delta_u)
        } else {
            None
        };
        let phases = match (complex, delta_u) {
            (true, Some(delta_u)) => {
                let phases = infinitesimal_phases::<R, D>(
                    builder,
                    &map.runtime,
                    [&map.outputs[0], &map.outputs[1]],
                    FactorOperation::SvdCompact.name(),
                    tol,
                    [u, delta_u],
                    SemanticAdRuleRole::Linearize,
                )?;
                let inside = ops.spectral(Space::S, Spectral::plain(Kernel::BelowRank))?;
                Some(emit(builder, inside, &[phases, s])?)
            }
            _ => None,
        };
        if let (true, Some(delta_u)) = (u_active, delta_u) {
            tangents[0] = AdValue::Value(match phases {
                // `δU − i U diag(φ)`, `U`'s columns scaled by the real
                // `φ = −i·(i diag(φ))` in one pass.
                Some(phases) => {
                    let real = CombineOp {
                        alpha: -Complex64::i(),
                        beta: None,
                    };
                    let phi = emit(builder, real, &[phases])?;
                    let scale = ops.spectral(Space::U, Spectral::plain(Kernel::ColValue))?;
                    let rotation = emit(builder, scale, &[u, phi])?;
                    let corrected = CombineOp {
                        alpha: Complex64::ONE,
                        beta: Some(-Complex64::i()),
                    };
                    emit(builder, corrected, &[delta_u, rotation])?
                }
                None => delta_u,
            });
        }
        if vh_active {
            let middle = emit(builder, combine(1.0, Some(-1.0)), &[h, a])?;
            let past = skew(builder, Kernel::FromRank)?;
            let mut middle = emit(builder, combine(1.0, Some(-1.0)), &[middle, past])?;
            if let Some(phases) = phases {
                middle = emit(builder, combine(1.0, Some(-1.0)), &[middle, phases])?;
            }
            let mut delta_vh = emit(builder, ops.times_vh(true), &[middle, vh])?;
            if let Some(ua) = ua {
                let kv = emit(builder, ops.times_vh(false), &[full, vh])?;
                let rest = emit(builder, combine(1.0, Some(-1.0)), &[ua, kv])?;
                let scaled = emit(
                    builder,
                    ops.spectral(Space::Vh, Spectral::plain(Kernel::RankRow))?,
                    &[rest, s],
                )?;
                delta_vh = emit(builder, combine(1.0, Some(1.0)), &[delta_vh, scaled])?;
            }
            tangents[2] = AdValue::Value(delta_vh);
        }
        Ok(tangents)
    }

    /// MatrixAlgebraKit's `svd_pullback!` (`src/pullbacks/svd.jl:126-181`,
    /// `ind = Colon()`) on every coupled sector, as TensorKit applies it
    /// blockwise (`src/factorizations/pullbacks.jl:27-44`): [`Pullback::vjp`]
    /// with the kept set the whole bond.
    fn vjp(
        &self,
        map: &FactorMap<R, D, Self>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError> {
        let (&[u, s, vh], &[delta_u, delta_s, delta_vh], [u_space, s_space, vh_space]) =
            (outputs, cotangents, &map.outputs[..])
        else {
            return Err(invariant(
                SemanticAdRuleRole::PrimalVjp,
                "svd_compact pulls back from u, s, vh and their cotangents",
            ));
        };
        let pullback = Pullback::<R, D> {
            runtime: &map.runtime,
            source: &map.source,
            compact: [u_space, s_space, vh_space],
            kept: None,
            tol,
            dtype: PhantomData,
        };
        pullback.vjp(
            builder,
            [u, s, vh],
            [u, s, vh],
            [delta_u, delta_s, delta_vh],
        )
    }
}

/// The spaces of `svd_compact`'s rules: the source `A`, `U`, the bond `S`
/// and `Vᴴ`.
#[derive(Clone, Copy)]
enum Space {
    Source,
    U,
    S,
    Vh,
}

/// What `svd_compact`'s rules build their ops from.
struct Ops<'a, R, D> {
    map: &'a FactorMap<R, D, SvdKind>,
    tol: FactorizationAdTol,
}

impl<'a, R, D> Ops<'a, R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: FactorizationScalar,
{
    fn new(
        map: &'a FactorMap<R, D, SvdKind>,
        tol: FactorizationAdTol,
    ) -> Result<Self, SemanticAdError> {
        if map.outputs.len() != 3 {
            return Err(invariant(
                SemanticAdRuleRole::Linearize,
                "svd_compact has the outputs u, s and vh",
            ));
        }
        Ok(Self { map, tol })
    }

    fn space(&self, space: Space) -> &BoundDynamicFusionMapSpace<R> {
        match space {
            Space::Source => &self.map.source,
            Space::U => &self.map.outputs[0],
            Space::S => &self.map.outputs[1],
            Space::Vh => &self.map.outputs[2],
        }
    }

    /// `compose` of payloads on `operands` (each taken as its adjoint where
    /// flagged), published on `target`.
    fn compose(&self, operands: [(Space, bool); 2], target: Space) -> ContractOp {
        ContractOp::compose::<R, D>(
            &self.map.runtime,
            operands.map(|(space, adjoint)| (self.space(space), adjoint)),
            self.space(target),
        )
    }

    /// `U·X` for `X` on the bond.
    fn u_times(&self) -> ContractOp {
        self.compose([(Space::U, false), (Space::S, false)], Space::U)
    }

    /// Whether some block of `U` (`Vᴴ`) has more rows (columns) than the
    /// bond: a part of `δA V` (`Uᴴ δA`) outside `U` (`V`).
    fn outside(&self, space: Space) -> Result<bool, SemanticAdError> {
        let blocks = regions(self.space(space))
            .map_err(|error| invariant(SemanticAdRuleRole::Linearize, &error.to_string()))?;
        Ok(blocks.iter().any(|block| match space {
            Space::Vh => block.cols() > block.rows(),
            _ => block.rows() > block.cols(),
        }))
    }

    /// The adjoint of a payload on the bond, on the bond: the compact bond
    /// is the nondual coupled-sector leg, its own adjoint.
    fn adjoint_on_bond(&self) -> Result<AdjointOp, SemanticAdError> {
        let fail = |message: &str| invariant(SemanticAdRuleRole::Linearize, message);
        let bond = self.space(Space::S);
        let adjoint = <R::Mode as TypedAdjointSpace<R>>::lazy_adjoint(EXEC, bond)
            .map_err(|error| fail(&error.to_string()))?;
        if adjoint.logical().space() != bond.space() {
            return Err(fail("the svd_compact bond is its own adjoint"));
        }
        Ok(AdjointOp {
            parent: adjoint.parent().space().clone(),
            adjoint: adjoint.logical().space().clone(),
        })
    }

    /// `X·Vᴴ`, or `Xᴴ·Vᴴ` when `adjoint`, for `X` on the bond.
    fn times_vh(&self, adjoint: bool) -> ContractOp {
        self.compose([(Space::S, adjoint), (Space::Vh, false)], Space::Vh)
    }

    /// `spec` of a payload on `on` with the singular values as spectrum.
    fn spectral(&self, on: Space, spec: Spectral) -> Result<SpectralScaleOp, SemanticAdError> {
        SpectralScaleOp::new::<R, D>(
            &self.map.runtime,
            self.space(on),
            self.space(Space::S),
            spec,
            FactorOperation::SvdCompact.name(),
            self.tol,
        )
        .map_err(|error| invariant(SemanticAdRuleRole::Linearize, &error.to_string()))
    }
}

/// A kept set `W` of the compact bond: the selection, its complement `W̄`
/// (absent when `W` is the whole bond), and the spaces of the three kept
/// factors `U_W`, `S_W` and `Vᴴ_W`.
struct Kept<R> {
    selection: LegSelection<R>,
    complement: Option<LegSelection<R>>,
    factors: [BoundDynamicFusionMapSpace<R>; 3],
}

/// The legs of `U`, `S` and `Vᴴ` (in that order) a selection of the bond
/// restricts: `U`'s domain, both of `S`'s, `Vᴴ`'s codomain.
fn bond_legs<'a, R>(
    u: &BoundDynamicFusionMapSpace<R>,
    selection: &'a LegSelection<R>,
) -> [Vec<(usize, &'a LegSelection<R>)>; 3] {
    [
        vec![(u.space().nout(), selection)],
        vec![(0, selection), (1, selection)],
        vec![(0, selection)],
    ]
}

/// The positions of `selection`'s parent leg it does not keep, or `None`
/// when it keeps all of them.
fn complement<R>(selection: &LegSelection<R>) -> Result<Option<LegSelection<R>>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    let leg = selection.parent().leg();
    let mut entries = Vec::new();
    for (&sector, &degeneracy) in leg.sectors().iter().zip(leg.degeneracies()) {
        let mut mask = vec![true; degeneracy];
        if let Ok(index) = selection
            .entries
            .binary_search_by_key(&sector, |(id, _)| *id)
        {
            for position in selection.entries[index].1.iter().cloned().flatten() {
                mask[position] = false;
            }
        }
        let runs = crate::typed::space::kept_runs(&mask);
        if !runs.is_empty() {
            entries.push((sector, runs));
        }
    }
    if entries.is_empty() {
        return Ok(None);
    }
    LegSelection::from_runs(selection.parent(), entries)
        .map(Some)
        .map_err(|_| Error::Internal("the complement of a bond selection is a selection"))
}

/// Records tracked `svd_trunc` of `t`: [`KeptSvdOp`] on `t` and its
/// untracked compact SVD `compact` (which enters as constants), cut to
/// `selection` of the bond. Returns the kept factors.
pub(super) fn record_trunc<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    compact: Svd<TensorMap<R, D>>,
    selection: &LegSelection<R>,
) -> Result<Svd<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    let tol = session_tol(engines)?;
    let Svd { u, s, vh } = compact;
    let factors = [u, s, vh];
    let spaces = factors
        .each_ref()
        .map(|factor| factor.logical_space().clone());
    let legs = bond_legs(&spaces[0], selection);
    let mut kept = Vec::with_capacity(3);
    for (space, legs) in spaces.iter().zip(&legs) {
        kept.push(crate::typed::space::restricted_space(space, legs)?);
    }
    let kept: [_; 3] = kept
        .try_into()
        .map_err(|_| Error::Internal("an SVD has three factors"))?;
    let source = payload(t)?;
    let mut inputs = vec![source.clone()];
    // The owned compact factors move into the constants, uncopied.
    for factor in factors {
        let data = into_dense_payload(factor)?;
        let tensor = Tensor::from_vec_col_major(vec![data.len()], data).map_err(ad_error)?;
        inputs.push(
            Arc::clone(source.runtime())
                .with_eager_session(ad_engine(engines)?, |session| session.constant_from(tensor))
                .map_err(ad_error)?,
        );
    }
    let map = KeptMap::<R, D> {
        compact: FactorMap::new(
            t.runtime.clone(),
            t.logical_space().clone(),
            spaces.to_vec(),
            SvdKind,
        ),
        kept: Kept {
            selection: selection.clone(),
            complement: complement(selection)?,
            factors: kept.clone(),
        },
    };
    let op = KeptSvdOp {
        map: Arc::new(map),
        tol,
    };
    let inputs: Vec<&EagerTensor> = inputs.iter().collect();
    let values = record_all(engines, Arc::new(op), &inputs)?;
    let [u, s, vh]: [_; 3] = kept
        .into_iter()
        .zip(values)
        .map(|(space, value)| t.published(space, Tracked { value }))
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| Error::Internal("the truncated SVD returns three kept factors"))?;
    Ok(Svd { u, s, vh })
}

/// `[A, U, S, Vᴴ] → [U_W, S_W, Vᴴ_W, U, S, Vᴴ]`: the compact SVD of `A`
/// (`U`, `S`, `Vᴴ`, computed from `A`'s value and entering as constants)
/// cut to a static kept set `W` of the bond, the compact factors returned
/// too, erased over the rule and payload dtype it was recorded with. The op
/// is the truncated SVD of `A` as a function of `A` alone: its rules
/// differentiate the compact factors as `svd_compact`'s do, so the tangent
/// and the cotangent rules are each other's transpose, and only the kept
/// factors are returned to the caller.
#[derive(Clone, Debug)]
pub(super) struct KeptSvdOp {
    map: Arc<dyn KeptPayload>,
    tol: FactorizationAdTol,
}

/// What [`KeptSvdOp`] needs of its rule-typed map.
trait KeptPayload: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    /// The payload lengths of the kept factors, then of the compact ones.
    fn output_lens(&self) -> [usize; 6];

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn KeptPayload) -> bool;

    /// The kept factors cut from the compact `factors`, then copies of
    /// those.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        factors: [&TensorRead<'_>; 3],
    ) -> tenferro_tensor::Result<Vec<Tensor>>;

    /// The tangent of each output (absent where `active` is false) from
    /// the source's `tangent`, with `outputs` the op's six outputs.
    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError>;

    /// The source's cotangent from the six outputs and their cotangents.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: [ProgramValue; 6],
        cotangents: [AdValue; 6],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError>;
}

struct KeptMap<R, D> {
    /// `svd_compact` of the source: its spaces and rules.
    compact: FactorMap<R, D, SvdKind>,
    kept: Kept<R>,
}

impl<R, D> std::fmt::Debug for KeptMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptMap")
            .field("selection", &self.kept.selection)
            .finish_non_exhaustive()
    }
}

impl<R, D> KeptMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    /// The restriction of compact factor `slot` to the kept set, or the
    /// embedding of its kept factor back.
    fn leg(&self, slot: usize, embed: bool) -> Result<LegOp, SemanticAdError> {
        let legs = bond_legs(&self.compact.outputs[0], &self.kept.selection);
        leg_op::<R, D>(
            &self.compact.runtime,
            &self.compact.outputs[slot],
            &legs[slot],
            embed,
        )
        .map(|(op, _)| op)
        .map_err(|error| invariant_of(SemanticAdRuleRole::PrimalVjp, &error.to_string()))
    }
}

impl<R, D> KeptPayload for KeptMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_lens(&self) -> [usize; 6] {
        let len = |space: &BoundDynamicFusionMapSpace<R>| space.space().required_len();
        let (kept, compact) = (&self.kept.factors, &self.compact.outputs);
        [
            len(&kept[0]),
            len(&kept[1]),
            len(&kept[2]),
            len(&compact[0]),
            len(&compact[1]),
            len(&compact[2]),
        ]
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.compact.source.space().required_len());
        for len in self.output_lens() {
            hasher.write_usize(len);
        }
        std::hash::Hash::hash(&self.kept.selection.entries, &mut HasherRef(hasher));
    }

    fn same(&self, other: &dyn KeptPayload) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.compact.runtime.same_runtime(&other.compact.runtime)
                && self.compact.source.space() == other.compact.source.space()
                && self
                    .compact
                    .outputs
                    .iter()
                    .zip(&other.compact.outputs)
                    .all(|(lhs, rhs)| lhs.space() == rhs.space())
                && self.kept.selection.parent() == other.kept.selection.parent()
                && self.kept.selection.entries == other.kept.selection.entries
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        factors: [&TensorRead<'_>; 3],
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let compact = &self.compact.outputs;
        let legs = bond_legs(&compact[0], &self.kept.selection);
        let mut outputs = Vec::with_capacity(6);
        for (((input, space), legs), staged) in factors
            .iter()
            .zip(compact)
            .zip(&legs)
            .zip(&self.kept.factors)
        {
            let factor = host::<R, D>(
                &self.compact.runtime,
                space,
                input.as_slice::<D>()?.to_vec(),
            );
            let kept = factor.restrict_leg(&mut Engines::single(&mut *engine), legs);
            outputs.extend(finish(KEPT_SVD_FAMILY, kept, staged)?);
        }
        for input in factors {
            outputs.extend(payload_output(input.as_slice::<D>()?.to_vec())?);
        }
        Ok(outputs)
    }

    /// `svd_compact`'s pushforward from `δA` on the compact outputs, then
    /// restricted for the kept ones.
    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        let mut tangents = vec![AdValue::Absent; 6];
        let (&[_, _, _, u, s, vh], &[k0, k1, k2, c0, c1, c2]) = (outputs, active) else {
            return Err(invariant_of(
                SemanticAdRuleRole::Linearize,
                "the truncated SVD has six outputs",
            ));
        };
        let needed = [k0 || c0, k1 || c1, k2 || c2];
        let compact = <SvdKind as FactorKind<R, D>>::linearize(
            &SvdKind,
            &self.compact,
            builder,
            &[u, s, vh],
            &needed,
            tangent,
            tol,
        )?;
        for (slot, tangent) in compact.into_iter().enumerate() {
            let AdValue::Value(tangent) = tangent else {
                continue;
            };
            if active[slot] {
                let restrict = self.leg(slot, false)?;
                tangents[slot] = AdValue::Value(emit(builder, restrict, &[tangent])?);
            }
            if active[slot + 3] {
                tangents[slot + 3] = AdValue::Value(tangent);
            }
        }
        Ok(tangents)
    }

    /// `svd_pullback!(.., W)` on the kept positions when only the kept
    /// factors carry a cotangent (every first-order pass: the caller holds
    /// only those); otherwise the kept cotangents embedded and added to the
    /// compact ones, pulled back once by `svd_compact`'s rule, so its checks
    /// judge the whole cotangent.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: [ProgramValue; 6],
        cotangents: [AdValue; 6],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError> {
        let [u_w, s_w, vh_w, u, s, vh] = outputs;
        let [ku, ks, kvh, cu, cs, cvh] = cotangents;
        let [u_space, s_space, vh_space] = &self.compact.outputs[..] else {
            return Err(invariant_of(
                SemanticAdRuleRole::PrimalVjp,
                "svd_compact has the outputs u, s and vh",
            ));
        };
        if [cu, cs, cvh]
            .iter()
            .all(|cotangent| matches!(cotangent, AdValue::Absent))
        {
            let pullback = Pullback::<R, D> {
                runtime: &self.compact.runtime,
                source: &self.compact.source,
                compact: [u_space, s_space, vh_space],
                kept: Some(&self.kept),
                tol,
                dtype: PhantomData,
            };
            return pullback.vjp(builder, [u, s, vh], [u_w, s_w, vh_w], [ku, ks, kvh]);
        }
        let mut total = [AdValue::Absent; 3];
        for (slot, (kept, compact)) in [ku, ks, kvh].into_iter().zip([cu, cs, cvh]).enumerate() {
            let mut terms = Vec::new();
            if let AdValue::Value(kept) = kept {
                terms.push(emit(builder, self.leg(slot, true)?, &[kept])?);
            }
            if let AdValue::Value(compact) = compact {
                terms.push(compact);
            }
            total[slot] = sum(builder, terms)?;
        }
        <SvdKind as FactorKind<R, D>>::vjp(
            &SvdKind,
            &self.compact,
            builder,
            &[u, s, vh],
            &total,
            tol,
        )
    }
}

impl ExtensionOp for KeptSvdOp {
    fn family_id(&self) -> &'static str {
        KEPT_SVD_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        self.map.key(hasher);
        hash_tol(hasher, self.tol);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.map.same(&*other.map) && self.tol == other.tol)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        4
    }

    fn output_count(&self) -> usize {
        6
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        Ok(self
            .map
            .output_lens()
            .into_iter()
            .map(|len| (dtype, vec![SymDim::from(len)]))
            .collect())
    }
}

/// The executor of [`KeptSvdOp`]: the untracked restriction of the compact
/// factors and fresh copies of them, which may lease its context from the
/// engine's store.
pub(super) fn execute_kept_svd(
    op: &KeptSvdOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [_, u, s, vh] = exact(KEPT_SVD_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.execute(engine, [u, s, vh])
    })
}

/// A typed failure while [`KeptSvdRule`] builds its ops.
fn invariant_of(role: SemanticAdRuleRole, message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: KEPT_SVD_FAMILY,
        role,
        message: message.into(),
    }
}

/// The rules of [`KeptSvdOp`]: `svd_compact`'s pushforward and pullback of
/// `A`, the kept factors' tangents restricted from the compact ones and
/// their cotangents embedded into them, with the pullback run on the kept
/// positions alone when nothing else carries a cotangent.
#[derive(Debug)]
pub(super) struct KeptSvdRule;

impl KeptSvdRule {
    fn op(op: &dyn ExtensionOp, role: SemanticAdRuleRole) -> Result<&KeptSvdOp, SemanticAdError> {
        op.as_any()
            .downcast_ref::<KeptSvdOp>()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: KEPT_SVD_FAMILY,
                role,
                message: "symtn rule received another family's payload".into(),
            })
    }
}

impl SemanticLinearizeRule for KeptSvdRule {
    fn family_id(&self) -> &'static str {
        KEPT_SVD_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = Self::op(request.op(), SemanticAdRuleRole::Linearize)?;
        let tangents = op.map.linearize(
            builder,
            request.primal_outputs(),
            request.active_outputs(),
            request.tangent_inputs()[0],
            op.tol,
        )?;
        Ok(SemanticLinearizeResult::new(tangents, []))
    }
}

impl SemanticPrimalVjpRule for KeptSvdRule {
    fn family_id(&self) -> &'static str {
        KEPT_SVD_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_outputs()
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = Self::op(request.op(), SemanticAdRuleRole::PrimalVjp)?;
        let mut result = vec![AdValue::Absent; 4];
        let cotangents: [AdValue; 6] = request.cotangent_outputs().try_into().map_err(|_| {
            invariant_of(
                SemanticAdRuleRole::PrimalVjp,
                "the truncated SVD has six outputs",
            )
        })?;
        if !request.active_inputs()[0]
            || cotangents
                .iter()
                .all(|cotangent| matches!(cotangent, AdValue::Absent))
        {
            return Ok(result.into_boxed_slice());
        }
        let mut outputs = [request.primal_output_value(0)?; 6];
        for (index, output) in outputs.iter_mut().enumerate().skip(1) {
            *output = request.primal_output_value(index)?;
        }
        result[0] = AdValue::Value(op.map.vjp(builder, outputs, cotangents, op.tol)?);
        Ok(result.into_boxed_slice())
    }
}

/// The spaces `svd_pullback!` builds its ops on: the source `A`, the
/// compact factors `U`, `S`, `Vᴴ`, and the kept set when it is not the
/// whole bond.
struct Pullback<'a, R, D> {
    runtime: &'a Runtime,
    source: &'a BoundDynamicFusionMapSpace<R>,
    compact: [&'a BoundDynamicFusionMapSpace<R>; 3],
    kept: Option<&'a Kept<R>>,
    tol: FactorizationAdTol,
    dtype: PhantomData<fn() -> D>,
}

impl<R, D> Pullback<'_, R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn fail(message: &str) -> SemanticAdError {
        invariant(SemanticAdRuleRole::PrimalVjp, message)
    }

    /// `compose` of payloads on `operands` (each taken as its adjoint where
    /// flagged), published on `target`.
    fn compose(
        &self,
        operands: [(&BoundDynamicFusionMapSpace<R>, bool); 2],
        target: &BoundDynamicFusionMapSpace<R>,
    ) -> ContractOp {
        ContractOp::compose::<R, D>(self.runtime, operands, target)
    }

    /// `spec` of a payload on `on`, with the spectrum on `bond`.
    fn spectral(
        &self,
        on: &BoundDynamicFusionMapSpace<R>,
        bond: &BoundDynamicFusionMapSpace<R>,
        spec: Spectral,
    ) -> Result<SpectralScaleOp, SemanticAdError> {
        SpectralScaleOp::new::<R, D>(
            self.runtime,
            on,
            bond,
            spec,
            FactorOperation::SvdCompact.name(),
            self.tol,
        )
        .map_err(|error| Self::fail(&error.to_string()))
    }

    /// The restriction of `legs` of a payload on `parent` (or, when
    /// `embed`, the embedding back onto it), and the restricted space.
    fn leg(
        &self,
        parent: &BoundDynamicFusionMapSpace<R>,
        legs: &[(usize, &LegSelection<R>)],
        embed: bool,
    ) -> Result<(LegOp, BoundDynamicFusionMapSpace<R>), SemanticAdError> {
        leg_op::<R, D>(self.runtime, parent, legs, embed)
            .map_err(|error| Self::fail(&error.to_string()))
    }

    /// MatrixAlgebraKit's `svd_pullback!(ΔA, A, USVᴴ, ΔUSVᴴ, ind)`
    /// (`src/pullbacks/svd.jl:126-181`, with `check_and_prepare_svd_cotangents`,
    /// lines 3-101) on every coupled sector, TensorKit's per-sector index set
    /// `ind` the kept set `W` (`src/factorizations/pullbacks.jl:27-44`), from
    /// the compact `factors`, the `kept` ones (the compact ones for `W` the
    /// whole bond) and their cotangents `ΔU_W`, `ΔS_W`, `ΔVᴴ_W`. Per sector,
    /// with `r` the rank (values at least `rank_atol`, `svd.jl:1, 137`),
    /// `a(·)` the anti-Hermitian part, `x = UᴴΔU_W` and `y' = ΔVᴴ_W V`
    /// (`k × p` and `p × k`, the adjoint of MatrixAlgebraKit's `VᴴΔV`, so
    /// `a(y) = −a(y')`) zero-filled onto the bond and masked to `r × r`:
    ///
    /// `N = a(x − y') ∘ F + a(x + y') ∘ G − x S⁺ − S⁺ y'`, `F_ij = 1/(σ_j −
    /// σ_i)` under the policy and `G_ij = inv_safe(σ_j + σ_i)` (lines 84-85),
    ///
    /// `ΔA = (U N[:, W] + ΔU_W S⁺_W + U_W diag(Re ΔS_W)) Vᴴ_W + U_W (N[W, W̄]
    /// Vᴴ_W̄ + S⁺_W ΔVᴴ_W)`
    ///
    /// with `S⁺` the inverse values inside the rank and zero past it. `N`
    /// vanishes outside the rows and columns `W`, so this is `U (N + diag(Re
    /// ΔS)) Vᴴ + ΔU S⁺ Vᴴ + U S⁺ ΔVᴴ` on the kept positions. The projected
    /// terms `(1 − U₁U₁ᴴ) ΔU S⁻¹ V₁ᴴ` and `U₁ S⁻¹ ΔVᴴ (1 − V₁V₁ᴴ)` (lines
    /// 47-48, 75, 172-179) are folded into `N` as `−x S⁺` and `−S⁺ y'`, so no
    /// product `U₁(UᴴΔU)` runs and no branch on the shape is needed; the
    /// `ΔS` term is a column scaling rather than part of `N`. Products:
    /// `x`, `y'`, `U N[:, W]`, the two outer ones and, for a proper kept set,
    /// `N[W, W̄] Vᴴ_W̄`: every product of extent `m n` runs over `W`, so a
    /// truncation to `p` of `k` costs `O(m n p + (m + n) k p)`. MatrixAlgebraKit
    /// has no phase-gauge term (the whole file); the diagonal of `a(x − y')`
    /// is checked instead. `N`'s four terms are one [`SpectralScaleOp`] sum,
    /// one pass over each sector's bond block, rather than an op per term.
    ///
    /// The op that drops a gauge-dependent cotangent component checks it,
    /// `Strict` refusing and `Broadened` cautioning: `ΔS_W` past the rank by
    /// its complex modulus (line 94), `ΔU_W`'s columns and `ΔVᴴ_W`'s rows
    /// past it (lines 34, 61), and `a(x − y')` on degenerate pairs inside
    /// it, its diagonal included (lines 87-88), emitted in that order so the
    /// first failing check is the same on every run. Every factor keeps the
    /// source's coupled sectors, so TensorKit's `dim(c)` weights cancel: the
    /// blockwise rule is the adjoint in TensorKit's metric.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        [u, s, vh]: [ProgramValue; 3],
        [u_w, s_w, vh_w]: [ProgramValue; 3],
        [delta_u, delta_s, delta_vh]: [AdValue; 3],
    ) -> Result<ProgramValue, SemanticAdError> {
        let [u_space, s_space, vh_space] = self.compact;
        let [u_w_space, s_w_space, vh_w_space] = match self.kept {
            Some(kept) => kept.factors.each_ref(),
            None => self.compact,
        };
        let present = |value: AdValue| match value {
            AdValue::Value(value) => Some(value),
            AdValue::Absent => None,
        };
        let (delta_u, delta_s, delta_vh) = (present(delta_u), present(delta_s), present(delta_vh));
        let checked = |kernel| Spectral {
            check: Check::Cotangent,
            ..Spectral::plain(kernel)
        };
        let vectors = delta_u.is_some() || delta_vh.is_some();
        // `diag(Re ΔS_W)` inside the rank; with a vector cotangent it joins
        // `N`, `U N + U dS = U (N + dS)`, so no pass runs on `U`'s size.
        let ds = match delta_s {
            Some(delta_s) => {
                let in_rank = self.spectral(s_w_space, s_w_space, checked(Kernel::RankDiagRe))?;
                Some(emit(builder, in_rank, &[delta_s, s_w])?)
            }
            None => None,
        };
        let u_ds = match ds {
            Some(ds) if !vectors => {
                let scale =
                    self.spectral(u_w_space, s_w_space, Spectral::plain(Kernel::ColValue))?;
                Some(emit(builder, scale, &[u_w, ds])?)
            }
            _ => None,
        };
        let p_u = match delta_u {
            Some(delta_u) => {
                let scale = self.spectral(u_w_space, s_w_space, checked(Kernel::InvCol))?;
                Some(emit(builder, scale, &[delta_u, s_w])?)
            }
            None => None,
        };
        let p_v = match delta_vh {
            Some(delta_vh) => {
                let scale = self.spectral(vh_w_space, s_w_space, checked(Kernel::InvRow))?;
                Some(emit(builder, scale, &[delta_vh, s_w])?)
            }
            None => None,
        };
        let (mut left, mut right) = (vec![], vec![]);
        if delta_u.is_some() || delta_vh.is_some() {
            let w = self.kept.map(|kept| &kept.selection);
            // `bond ← W` and `W ← bond`: where `x` and `y'` are formed.
            let (into_x, x_space) = match w {
                Some(w) => {
                    let (embed, space) = self.leg(s_space, &[(1, w)], true)?;
                    (Some(embed), space)
                }
                None => (None, s_space.clone()),
            };
            let (into_y, y_space) = match w {
                Some(w) => {
                    let (embed, space) = self.leg(s_space, &[(0, w)], true)?;
                    (Some(embed), space)
                }
                None => (None, s_space.clone()),
            };
            let onto_bond = |builder: &mut SemanticProgramBuilder,
                             value: ProgramValue,
                             embed: &Option<LegOp>|
             -> Result<ProgramValue, SemanticAdError> {
                match embed {
                    Some(embed) => emit(builder, embed.clone(), &[value]),
                    None => Ok(value),
                }
            };
            let mut blocks = Vec::new();
            if let Some(delta_u) = delta_u {
                let product = self.compose([(u_space, true), (u_w_space, false)], &x_space);
                let x = emit(builder, product, &[u, delta_u])?;
                blocks.push(onto_bond(builder, x, &into_x)?);
            }
            if let Some(delta_vh) = delta_vh {
                let product = self.compose([(vh_w_space, false), (vh_space, true)], &y_space);
                let y = emit(builder, product, &[delta_vh, vh])?;
                blocks.push(onto_bond(builder, y, &into_y)?);
            }
            // The operands `(block, c)` of `x` and `y'` among `blocks`.
            let (x, y) = match (delta_u.is_some(), delta_vh.is_some()) {
                (true, true) => (Some(0), Some(1)),
                (true, false) => (Some(0), None),
                (false, true) => (None, Some(0)),
                (false, false) => return Err(Self::fail("a singular vector has a cotangent")),
            };
            let operands = |cx: f64, cy: f64| {
                x.map(|x| (x, cx))
                    .into_iter()
                    .chain(y.map(|y| (y, cy)))
                    .collect::<Vec<_>>()
            };
            // `N`, masked to the rank, in one pass per sector.
            let ranked = |kernel, part, check| Spectral {
                part,
                check,
                ranked: true,
                ..Spectral::plain(kernel)
            };
            let mut terms = vec![
                Term {
                    spec: ranked(Kernel::Diff, Part::AntiHermitian, Check::Cotangent),
                    operands: operands(1.0, -1.0),
                },
                Term {
                    spec: ranked(Kernel::Sum, Part::AntiHermitian, Check::None),
                    operands: operands(1.0, 1.0),
                },
            ];
            if let Some(x) = x {
                terms.push(Term {
                    spec: ranked(Kernel::InvCol, Part::All, Check::None),
                    operands: vec![(x, -1.0)],
                });
            }
            if let Some(y) = y {
                terms.push(Term {
                    spec: ranked(Kernel::InvRow, Part::All, Check::None),
                    operands: vec![(y, -1.0)],
                });
            }
            if let Some(ds) = ds {
                let ds = match w {
                    Some(w) => emit(
                        builder,
                        self.leg(s_space, &[(0, w), (1, w)], true)?.0,
                        &[ds],
                    )?,
                    None => ds,
                };
                terms.push(Term {
                    spec: Spectral::plain(Kernel::RankDiagRe),
                    operands: vec![(blocks.len(), 1.0)],
                });
                blocks.push(ds);
            }
            let middle = SpectralScaleOp::sum::<R, D>(
                self.runtime,
                s_space,
                terms,
                blocks.len(),
                FactorOperation::SvdCompact.name(),
                self.tol,
            )
            .map_err(|error| Self::fail(&error.to_string()))?;
            blocks.push(s);
            let n = emit(builder, middle, &blocks)?;
            let n_w = match w {
                Some(w) => emit(builder, self.leg(s_space, &[(1, w)], false)?.0, &[n])?,
                None => n,
            };
            let product = self.compose([(u_space, false), (&x_space, false)], u_w_space);
            left.push(emit(builder, product, &[u, n_w])?);
            if let (Some(w), Some(complement)) =
                (w, self.kept.and_then(|kept| kept.complement.as_ref()))
            {
                let (cross, cross_space) = self.leg(s_space, &[(0, w), (1, complement)], false)?;
                let n_cross = emit(builder, cross, &[n])?;
                let (rest, rest_space) = self.leg(vh_space, &[(0, complement)], false)?;
                let vh_rest = emit(builder, rest, &[vh])?;
                let product =
                    self.compose([(&cross_space, false), (&rest_space, false)], vh_w_space);
                right.push(emit(builder, product, &[n_cross, vh_rest])?);
            }
        }
        left.extend(p_u.into_iter().chain(u_ds));
        right.extend(p_v);
        let outer = self.compose([(u_w_space, false), (vh_w_space, false)], self.source);
        let AdValue::Value(left) = sum(builder, left)? else {
            return Err(Self::fail(
                "svd_compact pulls back from a present cotangent",
            ));
        };
        let mut delta_a = vec![emit(builder, outer.clone(), &[left, vh_w])?];
        if let AdValue::Value(right) = sum(builder, right)? {
            delta_a.push(emit(builder, outer, &[u_w, right])?);
        }
        match sum(builder, delta_a)? {
            AdValue::Value(delta_a) => Ok(delta_a),
            AdValue::Absent => Err(Self::fail("svd_compact pulls back to A")),
        }
    }
}
