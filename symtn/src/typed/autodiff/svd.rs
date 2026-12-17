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
//! exactly as there; `antihermitian_columns!` (`src/common/pullbacks.jl:89`)
//! only skips the zero columns.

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
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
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
/// values at least `degeneracy_atol`, MatrixAlgebraKit `svd_rank`,
/// `src/pullbacks/svd.jl:1`), `S⁺` (`1/σ_i` below `r`, zero from it on),
/// and its findings.
struct Sector {
    coupled: SectorId,
    rank: usize,
    inverse: Vec<f64>,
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
    R::Mode: FusionMode<R> + TypedTensorContractDispatch<R, D>,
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

    /// MatrixAlgebraKit's `svd_pullback!` (`src/pullbacks/svd.jl:126-181`)
    /// on every coupled sector, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:27-44`, `foreachblock`), with the
    /// middle factor from [`middle`]. The products `U†ΔU`, `VᴴΔVᴴ†`,
    /// `N Vᴴ`, `U (…)` and `(ΔU S⁺) Vᴴ` run as `compose` over all sectors
    /// at once; `S⁺` scales columns of `ΔU` and rows of `ΔVᴴ` in place.
    /// Cotangents on the columns past a sector's rank (`ΔU`, `ΔVᴴ`, `ΔS`)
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
        let mut delta_u = match delta_u {
            Some(input) => Some(input.as_slice::<D>()?.to_vec()),
            None => None,
        };
        let mut delta_vh = match delta_vh {
            Some(input) => Some(input.as_slice::<D>()?.to_vec()),
            None => None,
        };
        // `x = U†ΔU` and `y = VᴴΔVᴴ†` on the bond, or zero there.
        let zero = || host(&self.runtime, &self.s_space, &vec![D::zero(); s.len()]);
        let x = match &delta_u {
            Some(delta_u) => u
                .adjoint(&mut *engines)
                .and_then(|u_adjoint| {
                    u_adjoint.compose(&mut *engines, &host(&self.runtime, &self.u_space, delta_u))
                })
                .map_err(|error| fail(&error))?,
            None => zero(),
        };
        let y = match &delta_vh {
            Some(delta_vh) => host(&self.runtime, &self.vh_space, delta_vh)
                .adjoint(&mut *engines)
                .and_then(|adjoint| vh.compose(&mut *engines, &adjoint))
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
        let bond = regions(&self.s_space).map_err(|error| fail(&error))?;
        let mut sectors = Vec::with_capacity(bond.len());
        let mut n_data = vec![D::zero(); s.len()];
        for region in bond.iter() {
            let (range, k) = (region.range(), region.rows());
            let diagonal = |values: &[D]| -> Vec<f64> {
                (0..k)
                    .map(|i| values[range.start + i * (k + 1)].widen_complex().re)
                    .collect()
            };
            let values = diagonal(s);
            let rank = values
                .iter()
                .take_while(|&&value| value >= tol.degeneracy_atol)
                .count();
            let mut sector = Sector {
                coupled: region.coupled(),
                rank,
                inverse: (0..k)
                    .map(|i| if i < rank { values[i].recip() } else { 0.0 })
                    .collect(),
                finding: Finding::new(),
            };
            // `ΔS` past the rank is gauge, by its complex magnitude
            // (`maximum(abs, ΔS[J₂])`, `svd.jl:94`).
            if let Some(delta_s) = delta_s {
                for i in rank..k {
                    let value = delta_s[range.start + i * (k + 1)].widen_complex().norm();
                    sector.finding.gauge_residual = sector.finding.gauge_residual.max(value);
                }
            }
            let widen = |data: &[D]| -> Vec<Complex64> {
                data[range.clone()]
                    .iter()
                    .map(|x| x.widen_complex())
                    .collect()
            };
            let n = middle(
                &widen(x_data),
                &widen(y_data),
                &values,
                delta_s.map(diagonal).as_deref(),
                &mut sector,
                tol,
            );
            for (slot, value) in n_data[range].iter_mut().zip(n) {
                *slot = <D as FactorScalar>::from_complex64(value);
            }
            sectors.push(sector);
        }
        sectors.sort_by_key(|sector| sector.coupled);
        // `ΔU S⁺`: columns of `ΔU`; the columns past the rank are the gauge.
        if let Some(delta_u) = &mut delta_u {
            for region in regions(&self.u_space).map_err(|error| fail(&error))?.iter() {
                let sector = sector_of(&mut sectors, region)?;
                let m = region.rows();
                for (j, column) in delta_u[region.range()].chunks_mut(m.max(1)).enumerate() {
                    if j >= sector.rank {
                        sector.finding.gauge_residual =
                            column.iter().fold(sector.finding.gauge_residual, |max, v| {
                                max.max(v.widen_complex().norm())
                            });
                    }
                    for value in column {
                        *value = *value * D::from_real(sector.inverse[j]);
                    }
                }
            }
        }
        // `S⁺ ΔVᴴ`: rows of `ΔVᴴ`; the rows past the rank are the gauge.
        if let Some(delta_vh) = &mut delta_vh {
            for region in regions(&self.vh_space)
                .map_err(|error| fail(&error))?
                .iter()
            {
                let sector = sector_of(&mut sectors, region)?;
                let k = region.rows();
                for (index, value) in delta_vh[region.range()].iter_mut().enumerate() {
                    let j = index % k;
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
        for sector in &sectors {
            sector
                .finding
                .judge("svd_compact", sector.coupled, tol, log)?;
        }
        let n = host(&self.runtime, &self.s_space, &n_data);
        let mut inner = n
            .compose(&mut *engines, &vh)
            .map_err(|error| fail(&error))?;
        if let Some(delta_vh) = &delta_vh {
            inner = inner
                .axpby(
                    &mut *engines,
                    D::from_real(1.0),
                    &host(&self.runtime, &self.vh_space, delta_vh),
                    D::from_real(1.0),
                )
                .map_err(|error| fail(&error))?;
        }
        let mut delta_a = u
            .compose(&mut *engines, &inner)
            .map_err(|error| fail(&error))?;
        if let Some(delta_u) = &delta_u {
            let projected = host(&self.runtime, &self.u_space, delta_u)
                .compose(&mut *engines, &vh)
                .map_err(|error| fail(&error))?;
            delta_a = delta_a
                .axpby(
                    &mut *engines,
                    D::from_real(1.0),
                    &projected,
                    D::from_real(1.0),
                )
                .map_err(|error| fail(&error))?;
        }
        if delta_a.logical_space().space() != self.source.space() {
            return Err(fail(&"the svd_compact pullback lands on the source space"));
        }
        payload_output(into_dense_payload(delta_a).map_err(|error| fail(&error))?)
    }
}
