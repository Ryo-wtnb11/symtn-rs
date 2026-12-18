//! Tracked `svd_compact`: the untracked compact SVD, and MatrixAlgebraKit's
//! `svd_pullback!` applied to every coupled sector in one pullback op
//! ([`super::factor`]).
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

use num_complex::Complex64;

use super::factor::{
    forward_failure, host, inv_safe, inverse_gap, pullback_failure, record_factor, regions,
    session_tol, Finding, PayloadFactor,
};
use super::*;
use crate::sector::SectorId;

/// Records `svd_compact` of `t`'s current split as one factorization op:
/// the untracked call's admission (finite input, then the compact-factor
/// plan, whose bond and factor spaces the untracked call publishes), and
/// an executor that runs the untracked decomposition. `s` is a dense
/// tracked tensor (a tracked payload is dense), the singular values on its
/// diagonal.
pub(super) fn record_svd<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
) -> Result<Svd<TensorMap<R, D, Tracked>>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    admit_host_engine(engines)?;
    let tol = session_tol(engines)?;
    let source = t.logical_space().clone();
    {
        let value = payload(t)?;
        let guard = value.value().map_err(ad_error)?;
        let data = guard.as_slice::<D>().map_err(ad_error)?;
        symtn_matrixalgebra::seam::require_finite_factor_input(
            data,
            symtn_matrixalgebra::seam::FactorFamily::Svd,
        )
        .map_err(Error::from)?;
    }
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(&source)
        .map_err(map_error)?;
    let u_space = plan.left_space(&source).map_err(Error::from)?;
    let s_space = plan.bond_space::<R::Mode, R>(&source).map_err(map_error)?;
    let vh_space = plan.right_space(&source).map_err(Error::from)?;
    let map = SvdMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        u_space: u_space.clone(),
        s_space: s_space.clone(),
        vh_space: vh_space.clone(),
        dtype: std::marker::PhantomData,
    };
    let [u, s, vh] = record_factor(engines, payload(t)?, Arc::new(map), tol)?;
    Ok(Svd {
        u: t.published(u_space, Tracked { value: u }),
        s: t.published(s_space, Tracked { value: s }),
        vh: t.published(vh_space, Tracked { value: vh }),
    })
}

/// `svd_compact` of a payload on `source`, publishing `u`, `s` (dense) and
/// `vh` on their spaces.
struct SvdMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    u_space: BoundDynamicFusionMapSpace<R>,
    s_space: BoundDynamicFusionMapSpace<R>,
    vh_space: BoundDynamicFusionMapSpace<R>,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for SvdMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SvdMap").finish_non_exhaustive()
    }
}

/// One coupled sector of the bond: its singular values, its rank `r` (the
/// values at least `rank_atol`, MatrixAlgebraKit `svd_rank`,
/// `src/pullbacks/svd.jl:1`), `S⁺` (`1/σ_i` below `r`, zero from it on),
/// and its findings.
struct Sector {
    coupled: SectorId,
    rank: usize,
    inverse: Vec<f64>,
    /// The kept set `W`: whether a position carries a cotangent.
    kept: Vec<bool>,
    finding: Finding,
}

/// The sector of `sectors` (sorted by coupled sector) that `region` belongs
/// to.
fn sector_of<'a>(
    sectors: &'a mut [Sector],
    region: &symtn_core::CoupledSectorRegion,
) -> tenferro_tensor::Result<&'a mut Sector> {
    let index = sectors
        .binary_search_by_key(&region.coupled(), |sector| sector.coupled)
        .map_err(|_| pullback_failure(&"every svd factor sector is a bond sector"))?;
    Ok(&mut sectors[index])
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
            let a_x = (x[ij] - x[ji].conj()) * 0.5;
            let a_y = (y[ij] - y[ji].conj()) * 0.5;
            let (sum, difference) = (a_x + a_y, a_x - a_y);
            let gap = values[j] - values[i];
            let finding = &mut sector.finding;
            if i != j {
                finding.smallest_gap = finding.smallest_gap.min(gap.abs());
            }
            if gap.abs() < tol.degeneracy_atol {
                finding.gauge_residual = finding.gauge_residual.max(sum.norm());
            }
            let (f, material) = inverse_gap(gap, sum.norm(), tol);
            finding.broadened_materially |= material;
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

impl<R, D> PayloadFactor for SvdMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn operation(&self) -> &'static str {
        "svd_compact"
    }

    fn output_lens(&self) -> Vec<usize> {
        vec![
            self.u_space.space().required_len(),
            self.s_space.space().required_len(),
            self.vh_space.space().required_len(),
        ]
    }

    fn source_len(&self) -> usize {
        self.source.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(1);
        for len in self.output_lens() {
            hasher.write_usize(len);
        }
        hasher.write_usize(self.source_len());
        hasher.write_usize(self.source.space().nout());
    }

    fn same(&self, other: &dyn PayloadFactor) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.source.space() == other.source.space()
                && self.u_space.space() == other.u_space.space()
                && self.s_space.space() == other.s_space.space()
                && self.vh_space.space() == other.vh_space.space()
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = forward_failure;
        let engines = &mut Engines::single(engine);
        let t = host(&self.runtime, &self.source, input.as_slice::<D>()?);
        let nout = self.source.space().nout();
        let rows: Vec<usize> = (0..nout).collect();
        let cols: Vec<usize> = (nout..self.source.space().rank()).collect();
        let Svd { u, s, vh } = t
            .svd_compact(&mut *engines, &rows, &cols)
            .map_err(|error| fail(&error))?;
        let s = s.materialize(&mut *engines).map_err(|error| fail(&error))?;
        if u.logical_space().space() != self.u_space.space()
            || s.logical_space().space() != self.s_space.space()
            || vh.logical_space().space() != self.vh_space.space()
        {
            return Err(fail(
                &"svd_compact published other factor spaces than it staged",
            ));
        }
        let mut outputs = Vec::with_capacity(3);
        for factor in [u, s, vh] {
            outputs.extend(payload_output(
                into_dense_payload(factor).map_err(|error| fail(&error))?,
            )?);
        }
        Ok(outputs)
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
        engine: &mut dyn tenferro_tensor::Engine,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = pullback_failure;
        let engines = &mut Engines::single(engine);
        let ([u, s, vh], [delta_u, delta_s, delta_vh]) = (outputs, cotangents) else {
            return Err(fail(
                &"svd_compact pulls back from u, s, vh and their cotangents",
            ));
        };
        let u = host(&self.runtime, &self.u_space, u.as_slice::<D>()?);
        let vh = host(&self.runtime, &self.vh_space, vh.as_slice::<D>()?);
        let s = s.as_slice::<D>()?;
        let delta_s = delta_s.map(|input| input.as_slice::<D>()).transpose()?;
        let delta_u = delta_u.map(|input| input.as_slice::<D>()).transpose()?;
        let delta_vh = delta_vh.map(|input| input.as_slice::<D>()).transpose()?;
        let nonzero = |value: &D| value.widen_complex() != Complex64::new(0.0, 0.0);
        let bond = regions(&self.s_space).map_err(|error| fail(&error))?;
        let diagonal = |values: &[D], region: &symtn_core::CoupledSectorRegion| -> Vec<f64> {
            let (start, k) = (region.range().start, region.rows());
            (0..k)
                .map(|i| values[start + i * (k + 1)].widen_complex().re)
                .collect()
        };
        let mut sectors = Vec::with_capacity(bond.len());
        for region in bond.iter() {
            let (start, k) = (region.range().start, region.rows());
            let values = diagonal(s, region);
            let rank = values
                .iter()
                .take_while(|&&value| value >= tol.rank_atol)
                .count();
            let mut sector = Sector {
                coupled: region.coupled(),
                rank,
                inverse: (0..k)
                    .map(|i| if i < rank { values[i].recip() } else { 0.0 })
                    .collect(),
                kept: vec![false; k],
                finding: Finding::new(),
            };
            if let Some(delta_s) = delta_s {
                for i in 0..k {
                    let value = &delta_s[start + i * (k + 1)];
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
            sectors.push(sector);
        }
        sectors.sort_by_key(|sector| sector.coupled);
        // The kept set: an exact scan of the `ΔU` columns and `ΔVᴴ` rows,
        // `O(m k + k n)`. Zero entries contribute nothing to any product or
        // residual, so the rule restricted to `W` is the rule.
        if let Some(delta_u) = delta_u {
            for region in regions(&self.u_space).map_err(|error| fail(&error))?.iter() {
                let sector = sector_of(&mut sectors, region)?;
                let m = region.rows().max(1);
                for (j, column) in delta_u[region.range()].chunks(m).enumerate() {
                    sector.kept[j] |= column.iter().any(nonzero);
                }
            }
        }
        if let Some(delta_vh) = delta_vh {
            for region in regions(&self.vh_space)
                .map_err(|error| fail(&error))?
                .iter()
            {
                let sector = sector_of(&mut sectors, region)?;
                let k = region.rows();
                for (index, value) in delta_vh[region.range()].iter().enumerate() {
                    sector.kept[index % k] |= nonzero(value);
                }
            }
        }
        let zero_gradient = || {
            payload_output(
                into_dense_payload(host(
                    &self.runtime,
                    &self.source,
                    &vec![D::zero(); self.source_len()],
                ))
                .map_err(|error| fail(&error))?,
            )
        };
        if sectors.iter().all(|sector| !sector.kept.contains(&true)) {
            return zero_gradient();
        }
        let leg = u
            .domain()
            .pop()
            .ok_or_else(|| fail(&"svd_compact's u has its bond as domain"))?;
        let select = |keep: &dyn Fn(&Sector, usize) -> bool| -> tenferro_tensor::Result<_> {
            let mut entries = Vec::new();
            for sector in &sectors {
                let mask: Vec<bool> = (0..sector.kept.len()).map(|j| keep(sector, j)).collect();
                let runs = crate::typed::space::kept_runs(&mask);
                if !runs.is_empty() {
                    entries.push((sector.coupled, runs));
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
                .any(|sector| leg.leg().degeneracy(sector.coupled) != Some(sector.kept.len()))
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
                &host(&self.runtime, &self.u_space, data),
                &[(bond_axis, &kept)],
            )?),
            None => None,
        };
        let delta_vh = match delta_vh {
            Some(data) => Some(restrict(
                engines,
                &host(&self.runtime, &self.vh_space, data),
                &[(0, &kept)],
            )?),
            None => None,
        };
        // `x = U†ΔU` and `y = VᴴΔVᴴ†` on the bond, computed on the columns
        // `W` and zero filled back, or zero there.
        let zero = || host(&self.runtime, &self.s_space, &vec![D::zero(); s.len()]);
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
        if x.logical_space().space() != self.s_space.space()
            || y.logical_space().space() != self.s_space.space()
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
            let sector = sector_of(&mut sectors, region)?;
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
                    let sector = sector_of(&mut sectors, region)?;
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
                Some(host(&self.runtime, delta_u.logical_space(), &data))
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
                    let sector = sector_of(&mut sectors, region)?;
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
                Some(host(&self.runtime, delta_vh.logical_space(), &data))
            }
            None => None,
        };
        for sector in &sectors {
            sector
                .finding
                .judge("svd_compact", sector.coupled, tol, log)?;
        }
        let one = D::from_real(1.0);
        let n = host(&self.runtime, &self.s_space, &n_data);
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
        if delta_a.logical_space().space() != self.source.space() {
            return Err(fail(&"the svd_compact pullback lands on the source space"));
        }
        payload_output(into_dense_payload(delta_a).map_err(|error| fail(&error))?)
    }
}
