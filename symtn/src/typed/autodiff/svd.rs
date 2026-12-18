//! Tracked `svd_compact`: the untracked compact SVD, MatrixAlgebraKit's
//! `svd_pushforward!` emitted as tracked ops (so a tangent through it
//! differentiates again), and MatrixAlgebraKit's `svd_pullback!` applied to
//! every coupled sector in one fused pullback op ([`super::factor`]), whose
//! derivative is not derived: a derivative of a gradient through
//! `svd_compact` is refused as its second order.
//!
//! A truncated SVD is `svd_compact` → the detached spectrum → `find_truncated`
//! → `restrict_leg` on `u`, `s` and `vh`. The selection is discrete and not
//! differentiated, and the tracked `restrict_leg` pulls back by zero filling
//! the discarded columns, so the composed pullback is this rule fed with
//! cotangents that vanish off the kept indices: MatrixAlgebraKit's
//! `svd_pullback!(.., ind)` (`src/pullbacks/svd.jl:3-101`). The discarded
//! singular vectors still enter through the full compact `U`, `S` and `Vᴴ`
//! (the projector `U₁U₁ᴴ` and the gaps between kept and discarded values),
//! exactly as there. The rule finds the kept set from the cotangents' zero
//! columns and multiplies on it alone, so a truncation to `p` of `k` bond
//! positions costs `O(m n p)`, not `O(m n k)` (`svd.jl:152-159`).
//!
//! In forward mode the truncated SVD is the pushforward of the compact one
//! followed by `restrict_leg`'s, which costs `O(m n k)`: MatrixAlgebraKit has
//! no truncated pushforward (`src/pushforwards/svd.jl:72-74`), and the
//! tangent of the compact factors is dense, so `O(m n k)` is its parity.

use num_complex::Complex64;

use super::contract::ContractOp;
use super::factor::{
    anti_hermitian, check_payload, current_split, diagonal, diagonal_entries, inv_safe, invariant,
    record_factor, regions, session_tol, FactorKind, FactorMap, FactorOperation, Finding, Sectors,
};
use super::phase::infinitesimal_phases;
use super::spectral::{Check, Kernel, Part, Spectral, SpectralScaleOp};
use super::*;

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

/// One coupled sector of the bond: its rank `r` (the values at least
/// `rank_atol`, MatrixAlgebraKit `svd_rank`, `src/pullbacks/svd.jl:1`),
/// `S⁺` (`1/σ_i` below `r`, zero from it on), and its findings.
struct Sector {
    rank: usize,
    inverse: Vec<f64>,
    /// The kept set `W`: whether a position carries a cotangent.
    kept: Vec<bool>,
    finding: Finding,
}

/// MatrixAlgebraKit `check_and_prepare_svd_cotangents`
/// (`src/pullbacks/svd.jl:3-101`) with `ind = Colon()` on one sector, for
/// `x = U†ΔU` and `y = VᴴΔVᴴ†` (column-major `k × k`): with `a(·)` the
/// anti-Hermitian part, on the leading `r × r` block
///
/// `M = (a(x) + a(y)) ∘ F + (a(x) − a(y)) ∘ G + diag(Re ΔS)`,
/// `F_ij = 1/(σ_j − σ_i)` under the policy, `G_ij = inv_safe(σ_j + σ_i)`
/// (`svd.jl:84-85, 93`), and returns `N = M − x S⁺ − S⁺ y†` there, zero
/// elsewhere, so that `ΔA = U (N Vᴴ + S⁺ ΔVᴴ) + ΔU S⁺ Vᴴ` is
/// `svd_pullback!` (`svd.jl:126-181`): the two projected terms
/// `(1 − U₁U₁ᴴ) ΔU S⁻¹ V₁ᴴ` and `U₁ S⁻¹ ΔVᴴ (1 − V₁V₁ᴴ)` (`svd.jl:47-48,
/// 75, 172-179`) are folded into `N`. The gauge residual is the largest
/// `|a(x) + a(y)|` on pairs with `|σ_j − σ_i| < degeneracy_atol`, the
/// diagonal phase included (`svd.jl:87-88`).
fn middle(
    x: &[Complex64],
    y: &[Complex64],
    values: &[f64],
    delta_s: Option<&[f64]>,
    sector: &mut Sector,
    tol: FactorizationAdTol,
) -> Vec<Complex64> {
    let (k, r) = (values.len(), sector.rank);
    let mut n = vec![Complex64::new(0.0, 0.0); k * k];
    for j in 0..r {
        for i in 0..r {
            let (ij, ji) = (i + j * k, j + i * k);
            let (a_x, a_y) = (anti_hermitian(x, k, i, j), anti_hermitian(y, k, i, j));
            let (sum, difference) = (a_x + a_y, a_x - a_y);
            let f = sector.finding.inverse_gap(values, (i, j), sum, tol);
            let g = inv_safe(values[j] + values[i], tol.degeneracy_atol);
            let mut m = sum * f + difference * g;
            if i == j {
                m += delta_s.map_or(0.0, |delta_s| delta_s[i]);
            }
            n[ij] = m - x[ij] * sector.inverse[j] - y[ji].conj() * sector.inverse[i];
        }
    }
    n
}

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
    ) -> Option<Result<Vec<AdValue>, SemanticAdError>> {
        Some((|| {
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
                emit(builder, combine(-1.0), &[block, adjoint])
            };
            let delta_u = if u_side {
                let middle = emit(builder, combine(1.0), &[h, a])?;
                let past = skew(builder, Kernel::ToRank)?;
                let middle = emit(builder, combine(1.0), &[middle, past])?;
                let mut delta_u = emit(builder, ops.u_times(), &[u, middle])?;
                if let (true, Some(av)) = (u_outside, av) {
                    let uk = emit(builder, ops.u_times(), &[u, full])?;
                    let rest = emit(builder, combine(-1.0), &[av, uk])?;
                    let scaled = emit(
                        builder,
                        ops.spectral(Space::U, Spectral::plain(Kernel::RankCol))?,
                        &[rest, s],
                    )?;
                    delta_u = emit(builder, combine(1.0), &[delta_u, scaled])?;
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
                let middle = emit(builder, combine(-1.0), &[h, a])?;
                let past = skew(builder, Kernel::FromRank)?;
                let mut middle = emit(builder, combine(-1.0), &[middle, past])?;
                if let Some(phases) = phases {
                    middle = emit(builder, combine(-1.0), &[middle, phases])?;
                }
                let mut delta_vh = emit(builder, ops.times_vh(true), &[middle, vh])?;
                if let Some(ua) = ua {
                    let kv = emit(builder, ops.times_vh(false), &[full, vh])?;
                    let rest = emit(builder, combine(-1.0), &[ua, kv])?;
                    let scaled = emit(
                        builder,
                        ops.spectral(Space::Vh, Spectral::plain(Kernel::RankRow))?,
                        &[rest, s],
                    )?;
                    delta_vh = emit(builder, combine(1.0), &[delta_vh, scaled])?;
                }
                tangents[2] = AdValue::Value(delta_vh);
            }
            Ok(tangents)
        })())
    }

    /// MatrixAlgebraKit's `svd_pullback!(.., ind)` (`src/pullbacks/svd.jl:
    /// 126-181`) on every coupled sector, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:27-44`, `foreachblock`), with the
    /// middle factor `N` from [`middle`] and `ind` the kept set `W` of each
    /// sector: the positions whose `ΔU` column, `ΔVᴴ` row or `ΔS` entry is
    /// not exactly zero (a cotangent that came through tracked
    /// `restrict_leg` is zero filled off the kept positions; an untruncated
    /// one usually keeps them all). `N` vanishes outside the rows and
    /// columns `W`, so with `W̄` the other positions below the rank,
    ///
    /// `ΔA = (U N[:, W] + ΔU_W S⁺_W) Vᴴ_W + U_W (N[W, W̄] Vᴴ_W̄ + S⁺_W ΔVᴴ_W)`,
    ///
    /// whose products (`U†ΔU_W`, `VᴴΔVᴴ_W†`, `U N[:, W]`, the two outer
    /// ones and `N[W, W̄] Vᴴ_W̄`) run as `compose` over all sectors at once
    /// and cost `O(m n p + (m + n) k p)` for `p = |W|` and compact bond `k`,
    /// MatrixAlgebraKit's `2p ≤ r` grouping (`svd.jl:152-159`) without the
    /// overlap it recomputes, so no branch on `p` is needed: at `p = k` it is
    /// the dense product. The discarded vectors still enter through `U`, `Vᴴ`
    /// and the gaps in `N`. Cotangents on the positions past a sector's rank
    /// are gauge-dependent (`svd.jl:34, 61, 94`) and count toward the
    /// residual. Every factor keeps the source's coupled sectors, so
    /// TensorKit's `dim(c)` weights cancel: the blockwise rule is the
    /// adjoint in TensorKit's metric.
    fn pullback(
        &self,
        map: &FactorMap<R, D, Self>,
        engines: &mut Engines<'_>,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = failure(FACTOR_PULLBACK_FAMILY);
        let ([u, s, vh], [delta_u, delta_s, delta_vh], [u_space, s_space, vh_space]) =
            (outputs, cotangents, &map.outputs[..])
        else {
            return Err(fail(
                &"svd_compact pulls back from u, s, vh and their cotangents",
            ));
        };
        let u = map.host(u_space, u)?;
        let vh = map.host(vh_space, vh)?;
        let s = s.as_slice::<D>()?;
        let delta_s = delta_s.map(|input| input.as_slice::<D>()).transpose()?;
        let delta_u = delta_u.map(|input| input.as_slice::<D>()).transpose()?;
        let delta_vh = delta_vh.map(|input| input.as_slice::<D>()).transpose()?;
        let nonzero = |value: &D| value.widen_complex() != Complex64::new(0.0, 0.0);
        let bond = regions(s_space).map_err(|error| fail(&error))?;
        let mut sectors = Vec::with_capacity(bond.len());
        for region in bond.iter() {
            let k = region.rows();
            let values = diagonal(s, region);
            let rank = values
                .iter()
                .take_while(|&&value| value >= tol.rank_atol)
                .count();
            let mut sector = Sector {
                rank,
                inverse: (0..k)
                    .map(|i| if i < rank { values[i].recip() } else { 0.0 })
                    .collect(),
                kept: vec![false; k],
                finding: Finding::new(),
            };
            if let Some(delta_s) = delta_s {
                for (i, value) in diagonal_entries(delta_s, region).enumerate() {
                    sector.kept[i] |= nonzero(value);
                    // `ΔS` past the rank is gauge, by its complex magnitude
                    // (`maximum(abs, ΔS[J₂])`, `svd.jl:94`).
                    if i >= rank {
                        let magnitude = value.widen_complex().norm();
                        sector.finding.gauge_residual =
                            sector.finding.gauge_residual.max(magnitude);
                    }
                }
            }
            sectors.push((region.coupled(), sector));
        }
        let mut sectors = Sectors::new(sectors);
        // The kept set: an exact scan of the `ΔU` columns and `ΔVᴴ` rows,
        // `O(m k + k n)`. Zero entries contribute nothing to any product or
        // residual, so the rule restricted to `W` is the rule.
        if let Some(delta_u) = delta_u {
            for region in regions(u_space).map_err(|error| fail(&error))?.iter() {
                let sector = sectors.of(region).map_err(|error| fail(&error))?;
                let m = region.rows().max(1);
                for (j, column) in delta_u[region.range()].chunks(m).enumerate() {
                    sector.kept[j] |= column.iter().any(nonzero);
                }
            }
        }
        if let Some(delta_vh) = delta_vh {
            for region in regions(vh_space).map_err(|error| fail(&error))?.iter() {
                let sector = sectors.of(region).map_err(|error| fail(&error))?;
                let k = region.rows();
                for (index, value) in delta_vh[region.range()].iter().enumerate() {
                    sector.kept[index % k] |= nonzero(value);
                }
            }
        }
        if sectors
            .iter()
            .all(|(_, sector)| !sector.kept.contains(&true))
        {
            return payload_output(vec![D::zero(); map.source.space().required_len()]);
        }
        let leg = u
            .domain()
            .pop()
            .ok_or_else(|| fail(&"svd_compact's u has its bond as domain"))?;
        let select = |keep: &dyn Fn(&Sector, usize) -> bool| -> tenferro_tensor::Result<_> {
            let mut entries = Vec::new();
            for (coupled, sector) in sectors.iter() {
                let mask: Vec<bool> = (0..sector.kept.len()).map(|j| keep(sector, j)).collect();
                let runs = crate::typed::space::kept_runs(&mask);
                if !runs.is_empty() {
                    entries.push((coupled, runs));
                }
            }
            let empty = entries.is_empty();
            LegSelection::from_runs(&leg, entries)
                .map(|selection| (!empty).then_some(selection))
                .map_err(|error| fail(&error))
        };
        // The compact bond is nondual with one sector per coupled sector
        // (`compact_bond_leg`), so its sector ids are the coupled ones.
        if leg.is_dual()
            || sectors
                .iter()
                .any(|(coupled, sector)| leg.leg().degeneracy(coupled) != Some(sector.kept.len()))
        {
            return Err(fail(
                &"the svd_compact bond is the nondual coupled-sector leg",
            ));
        }
        let kept = select(&|sector, j| sector.kept[j])?
            .ok_or_else(|| fail(&"a nonzero cotangent keeps a position"))?;
        let others = select(&|sector, j| j < sector.rank && !sector.kept[j])?;
        let restrict =
            |engines: &mut Engines<'_>, t: &TensorMap<R, D>, legs: &[(usize, &LegSelection<R>)]| {
                t.restrict_leg(engines, legs).map_err(|error| fail(&error))
            };
        let bond_axis = u.codomain_rank();
        let u_kept = restrict(engines, &u, &[(bond_axis, &kept)])?;
        let vh_kept = restrict(engines, &vh, &[(0, &kept)])?;
        let delta_u = match delta_u {
            Some(data) => Some(restrict(
                engines,
                &host(&map.runtime, u_space, data.to_vec()),
                &[(bond_axis, &kept)],
            )?),
            None => None,
        };
        let delta_vh = match delta_vh {
            Some(data) => Some(restrict(
                engines,
                &host(&map.runtime, vh_space, data.to_vec()),
                &[(0, &kept)],
            )?),
            None => None,
        };
        // `x = U†ΔU` and `y = VᴴΔVᴴ†` on the bond, computed on the columns
        // `W` and zero filled back, or zero there.
        let zero = || host(&map.runtime, s_space, vec![D::zero(); s.len()]);
        let x = match &delta_u {
            Some(delta_u) => u
                .adjoint(&mut *engines)
                .and_then(|u_adjoint| u_adjoint.compose(&mut *engines, delta_u))
                .and_then(|x| x.embed_leg(&mut *engines, 1, &kept))
                .map_err(|error| fail(&error))?,
            None => zero(),
        };
        let y = match &delta_vh {
            Some(delta_vh) => delta_vh
                .adjoint(&mut *engines)
                .and_then(|adjoint| vh.compose(&mut *engines, &adjoint))
                .and_then(|y| y.embed_leg(&mut *engines, 1, &kept))
                .map_err(|error| fail(&error))?,
            None => zero(),
        };
        if x.logical_space().space() != s_space.space()
            || y.logical_space().space() != s_space.space()
        {
            return Err(fail(&"U†ΔU and VᴴΔVᴴ† live on the singular-value bond"));
        }
        let (x_data, y_data) = (
            x.dense_data().map_err(|error| fail(&error))?,
            y.dense_data().map_err(|error| fail(&error))?,
        );
        let mut n_data = vec![D::zero(); s.len()];
        for region in bond.iter() {
            let range = region.range();
            let widen = |data: &[D]| -> Vec<Complex64> {
                data[range.clone()]
                    .iter()
                    .map(|x| x.widen_complex())
                    .collect()
            };
            let sector = sectors.of(region).map_err(|error| fail(&error))?;
            let n = middle(
                &widen(x_data),
                &widen(y_data),
                &diagonal(s, region),
                delta_s.map(|delta_s| diagonal(delta_s, region)).as_deref(),
                sector,
                tol,
            );
            for (slot, value) in n_data[range].iter_mut().zip(n) {
                *slot = <D as FactorScalar>::from_complex64(value);
            }
        }
        // `ΔU_W S⁺_W` and `S⁺_W ΔVᴴ_W`: the kept columns (rows) in order;
        // those past the rank are the gauge. Each region resolves its sector
        // and kept positions once.
        let kept_of = |sector: &Sector| -> Vec<usize> {
            (0..sector.kept.len()).filter(|&j| sector.kept[j]).collect()
        };
        let delta_u = match delta_u {
            Some(delta_u) => {
                let mut data = delta_u.dense_data().map_err(|error| fail(&error))?.to_vec();
                for region in regions(delta_u.logical_space())
                    .map_err(|error| fail(&error))?
                    .iter()
                {
                    let sector = sectors.of(region).map_err(|error| fail(&error))?;
                    let positions = kept_of(sector);
                    if region.cols() != positions.len() {
                        return Err(fail(&"ΔU_W has one column per kept position"));
                    }
                    let m = region.rows().max(1);
                    for (column, &j) in data[region.range()].chunks_mut(m).zip(&positions) {
                        if j >= sector.rank {
                            sector.finding.gauge_residual =
                                column.iter().fold(sector.finding.gauge_residual, |max, v| {
                                    max.max(v.widen_complex().norm())
                                });
                        }
                        let scale = D::from_real(sector.inverse[j]);
                        for value in column {
                            *value = *value * scale;
                        }
                    }
                }
                Some(delta_u.with_data(data))
            }
            None => None,
        };
        let delta_vh = match delta_vh {
            Some(delta_vh) => {
                let mut data = delta_vh
                    .dense_data()
                    .map_err(|error| fail(&error))?
                    .to_vec();
                for region in regions(delta_vh.logical_space())
                    .map_err(|error| fail(&error))?
                    .iter()
                {
                    let sector = sectors.of(region).map_err(|error| fail(&error))?;
                    let positions = kept_of(sector);
                    if region.rows() != positions.len() {
                        return Err(fail(&"ΔVᴴ_W has one row per kept position"));
                    }
                    for column in data[region.range()].chunks_mut(positions.len().max(1)) {
                        for (value, &j) in column.iter_mut().zip(&positions) {
                            if j >= sector.rank {
                                sector.finding.gauge_residual = sector
                                    .finding
                                    .gauge_residual
                                    .max(value.widen_complex().norm());
                            }
                            *value = *value * D::from_real(sector.inverse[j]);
                        }
                    }
                }
                Some(delta_vh.with_data(data))
            }
            None => None,
        };
        for (coupled, sector) in sectors.iter() {
            sector
                .finding
                .judge(FACTOR_PULLBACK_FAMILY, "svd_compact", coupled, tol, log)?;
        }
        let one = D::from_real(1.0);
        let n = host(&map.runtime, s_space, n_data);
        let n_kept = restrict(engines, &n, &[(1, &kept)])?;
        let mut left = u
            .compose(&mut *engines, &n_kept)
            .map_err(|error| fail(&error))?;
        if let Some(delta_u) = &delta_u {
            left = left
                .axpby(&mut *engines, one, delta_u, one)
                .map_err(|error| fail(&error))?;
        }
        let mut delta_a = left
            .compose(&mut *engines, &vh_kept)
            .map_err(|error| fail(&error))?;
        let mut right = match &others {
            Some(others) => {
                let n_cross = restrict(engines, &n, &[(0, &kept), (1, others)])?;
                let vh_others = restrict(engines, &vh, &[(0, others)])?;
                Some(
                    n_cross
                        .compose(&mut *engines, &vh_others)
                        .map_err(|error| fail(&error))?,
                )
            }
            None => None,
        };
        if let Some(delta_vh) = delta_vh {
            right = Some(match right {
                Some(right) => right
                    .axpby(&mut *engines, one, &delta_vh, one)
                    .map_err(|error| fail(&error))?,
                None => delta_vh,
            });
        }
        if let Some(right) = right {
            let term = u_kept
                .compose(&mut *engines, &right)
                .map_err(|error| fail(&error))?;
            delta_a = delta_a
                .axpby(&mut *engines, one, &term, one)
                .map_err(|error| fail(&error))?;
        }
        finish(FACTOR_PULLBACK_FAMILY, Ok::<_, Error>(delta_a), &map.source)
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

/// `x + beta y`.
fn combine(beta: f64) -> CombineOp {
    CombineOp {
        alpha: Complex64::ONE,
        beta: Some(Complex64::new(beta, 0.0)),
    }
}
