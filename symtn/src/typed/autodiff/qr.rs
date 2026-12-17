//! Tracked `qr_compact` and `lq_compact`: the untracked compact
//! factorization, and MatrixAlgebraKit's `qr_pullback!` (`lq_pullback!`)
//! applied to every coupled sector in one pullback op
//! ([`super::factor`]).

use num_complex::Complex64;

use super::factor::{
    forward_failure, host, pullback_failure, record_factor, regions, session_tol, Finding,
    PayloadFactor,
};
use super::*;
use symtn_dense::{DenseView, DenseViewMut};
use symtn_matrixalgebra::seam::ExecutorLease;

/// Records `qr_compact` (or, with `lq`, `lq_compact`) of `t`'s current
/// split as one factorization op: the untracked call's admission (finite
/// input, then the compact-factor plan that stages both factor spaces), and
/// an executor that runs the untracked factorization. Returns `[q, r]`
/// (`[l, q]`).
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
    admit_host_engine(engines)?;
    let tol = session_tol(engines)?;
    let source = t.logical_space().clone();
    {
        let value = payload(t)?;
        let guard = value.value().map_err(ad_error)?;
        let data = guard.as_slice::<D>().map_err(ad_error)?;
        let family = if lq {
            symtn_matrixalgebra::seam::FactorFamily::Lq
        } else {
            symtn_matrixalgebra::seam::FactorFamily::Qr
        };
        symtn_matrixalgebra::seam::require_finite_factor_input(data, family)
            .map_err(Error::from)?;
    }
    let map_error = |error| R::Mode::map_factor_error(EXEC, error);
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<R::Mode, R>(&source)
        .map_err(map_error)?;
    let left_space = plan.left_space(&source).map_err(Error::from)?;
    let right_space = plan.right_space(&source).map_err(Error::from)?;
    let bond_space = plan.bond_space::<R::Mode, R>(&source).map_err(map_error)?;
    let map = QrMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        left_space: left_space.clone(),
        right_space: right_space.clone(),
        bond_space,
        lq,
        dtype: std::marker::PhantomData,
    };
    let [left, right] = record_factor(engines, payload(t)?, Arc::new(map), tol)?;
    Ok([
        t.published(left_space, Tracked { value: left }),
        t.published(right_space, Tracked { value: right }),
    ])
}

/// `qr_compact` (`lq_compact` when `lq`) of a payload on `source`,
/// publishing the left factor (`q`, `l`) on `left_space` and the right one
/// (`r`, `q`) on `right_space`; `bond_space` is `W ← W` of their bond.
struct QrMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    left_space: BoundDynamicFusionMapSpace<R>,
    right_space: BoundDynamicFusionMapSpace<R>,
    bond_space: BoundDynamicFusionMapSpace<R>,
    lq: bool,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for QrMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QrMap")
            .field("lq", &self.lq)
            .finish_non_exhaustive()
    }
}

/// The sector of `sectors` (sorted by coupled sector) `region` belongs to.
fn sector_of<'a>(
    sectors: &'a mut [Sector],
    region: &symtn_core::CoupledSectorRegion,
) -> Result<&'a mut Sector, Error> {
    let index = sectors
        .binary_search_by_key(&region.coupled(), |sector| sector.coupled)
        .map_err(|_| Error::Internal("every qr factor sector is an R sector"))?;
    Ok(&mut sectors[index])
}

/// One coupled sector of `R` (`k × n`): its rank `p`, the last pivot
/// `|R_ii|` at or above `degeneracy_atol` (MatrixAlgebraKit `qr_rank`,
/// `src/pullbacks/qr.jl:1-2`), and its gauge residual.
struct Sector {
    coupled: crate::sector::SectorId,
    rank: usize,
    gauge: f64,
}

/// MatrixAlgebraKit's `qr_pullback!` (`src/pullbacks/qr.jl:73-120`, with
/// `check_and_prepare_qr_cotangents`, `qr.jl:4-53`) on every coupled sector
/// of `A = Q R` at once. Per sector, with rank `p`, `Q₁` the first `p`
/// columns of `Q` and `R₁₁`, `R₁₂` the first `p` rows of `R` split at
/// column `p`, MatrixAlgebraKit computes
/// `ΔQ₁' = ΔQ₁ − Q₁ (ΔR₁₂R₁₂ᴴ)`, `ΔA₂ = Q₁ ΔR₁₂`,
/// `M = herm_upper(triu(ΔR₁₁) R₁₁ᴴ − Q₁ᴴΔQ₁')` with a real diagonal, and
/// `ΔA₁ = (ΔQ₁' + Q₁ M) R₁₁⁻ᴴ`. With `Q₁ᴴQ₁ = 1` this is
/// `ΔA₁ = (ΔQ₁ + Q₁ N) R₁₁⁻ᴴ` for `N = M − G`, `M` the completion of
/// `T + G − X`, where `X = QᴴΔQ`, `T = ΔR̃₁ Rᴴ` and `G = ΔR̃₂ Rᴴ` with
/// `ΔR̃₁ = triu(ΔR₁₁)` and `ΔR̃₂ = ΔR₁₂` masked out of `ΔR`. So the rule is
/// the composes `QᴴΔQ`, `ΔR̃₁Rᴴ`, `ΔR̃₂Rᴴ`, `Q N`, `Q ΔR̃₂` over all sectors
/// (each skipped when its cotangent is absent, `G` and `QΔR̃₂` when no
/// sector has `n > p`), `p × p` elementwise work per sector, and one batch
/// of right triangular solves on the executor.
///
/// The cotangent on the columns of `Q` past `p` and on the upper triangle
/// of `R₂₂` (rows from `p`) is the gauge part (`qr.jl:24-25, 34-44`). Every
/// factor keeps the source's coupled sectors, so TensorKit's `dim(c)`
/// weights cancel: the blockwise rule is the adjoint in TensorKit's metric.
/// Returns `ΔA`'s blocks, keyed by coupled sector (`m × n` column-major),
/// and each sector's gauge residual.
#[allow(clippy::type_complexity)]
fn qr_rule<R, D>(
    engines: &mut Engines<'_>,
    runtime: &Runtime,
    bond: &BoundDynamicFusionMapSpace<R>,
    [q, r]: [&TensorMap<R, D>; 2],
    [delta_q, delta_r]: [Option<&TensorMap<R, D>>; 2],
    tol: FactorizationAdTol,
) -> Result<(Vec<(crate::sector::SectorId, Vec<D>)>, Vec<Sector>), FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    let r_data = r.dense_data()?;
    let r_regions = regions(r.logical_space())?;
    let mut sectors: Vec<Sector> = r_regions
        .iter()
        .map(|region| {
            let k = region.rows();
            let rank = (0..k)
                .rev()
                .find(|&i| {
                    r_data[region.range().start + i * (k + 1)]
                        .widen_complex()
                        .norm()
                        >= tol.degeneracy_atol
                })
                .map_or(0, |i| i + 1);
            Sector {
                coupled: region.coupled(),
                rank,
                gauge: 0.0,
            }
        })
        .collect();
    sectors.sort_by_key(|sector| sector.coupled);
    let wide = r_regions
        .iter()
        .any(|region| region.cols() > sector_rank(&sectors, region));
    let r_adjoint = r.adjoint(&mut *engines)?;
    // `ΔR̃₁ = triu(ΔR₁₁)`, `ΔR̃₂ = ΔR₁₂`; the rest of rows from `p` is gauge.
    let (mut t, mut g, mut q_r2) = (None, None, None);
    if let Some(delta_r) = delta_r {
        let data = delta_r.dense_data()?;
        let (mut first, mut second) = (vec![D::zero(); data.len()], vec![D::zero(); data.len()]);
        for region in r_regions.iter() {
            let sector = sector_of(&mut sectors, region)?;
            let (start, k, p) = (region.range().start, region.rows(), sector.rank);
            for j in 0..region.cols() {
                for i in 0..k {
                    let at = start + i + j * k;
                    match (i < p, j < p) {
                        (true, true) if j >= i => first[at] = data[at],
                        (true, false) => second[at] = data[at],
                        (false, _) if j >= i => {
                            sector.gauge = sector.gauge.max(data[at].widen_complex().norm())
                        }
                        _ => {}
                    }
                }
            }
        }
        t = Some(host(runtime, r.logical_space(), &first).compose(&mut *engines, &r_adjoint)?);
        if wide {
            let second = host(runtime, r.logical_space(), &second);
            g = Some(second.compose(&mut *engines, &r_adjoint)?);
            q_r2 = Some(q.compose(&mut *engines, &second)?);
        }
    }
    // `ΔQ` with the columns past `p` (the gauge part) zeroed, and `QᴴΔQ`.
    let q_regions = regions(q.logical_space())?;
    let (mut x, mut delta_q1) = (None, None);
    if let Some(delta_q) = delta_q {
        let mut data = delta_q.dense_data()?.to_vec();
        for region in q_regions.iter() {
            let sector = sector_of(&mut sectors, region)?;
            let m = region.rows();
            for (j, column) in data[region.range()].chunks_mut(m.max(1)).enumerate() {
                if j >= sector.rank {
                    for value in column {
                        sector.gauge = sector.gauge.max(value.widen_complex().norm());
                        *value = D::zero();
                    }
                }
            }
        }
        let masked = host(runtime, q.logical_space(), &data);
        x = Some(q.adjoint(&mut *engines)?.compose(&mut *engines, &masked)?);
        delta_q1 = Some(masked);
    }
    for product in [&t, &g, &x].into_iter().flatten() {
        if product.logical_space().space() != bond.space() {
            return Err(Error::Internal("the qr pullback's bond products live on the bond").into());
        }
    }
    // `N = M − G` per sector, `M` the Hermitian completion of the upper
    // triangle of `T + G − X` with a real diagonal (`qr.jl:102-112`).
    let (t_data, g_data, x_data) = (dense_of(&t)?, dense_of(&g)?, dense_of(&x)?);
    let mut n_data = vec![D::zero(); bond.space().required_len()];
    for region in regions(bond)?.iter() {
        let p = sector_rank(&sectors, region);
        let (start, k) = (region.range().start, region.rows());
        let at = |data: Option<&[D]>, i: usize, j: usize| {
            data.map_or(Complex64::new(0.0, 0.0), |data| {
                data[start + i + j * k].widen_complex()
            })
        };
        for b in 0..p {
            for a in 0..=b {
                let mut m = at(t_data, a, b) + at(g_data, a, b) - at(x_data, a, b);
                if a == b {
                    m = Complex64::new(m.re, 0.0);
                }
                n_data[start + a + b * k] =
                    <D as FactorScalar>::from_complex64(m - at(g_data, a, b));
                n_data[start + b + a * k] =
                    <D as FactorScalar>::from_complex64(m.conj() - at(g_data, b, a));
            }
        }
    }
    // `B = ΔQ₁ + Q N`: its first `p` columns are `ΔQ₁' + Q₁M`.
    let mut b = q.compose(&mut *engines, &host(runtime, bond, &n_data))?;
    if let Some(delta_q1) = &delta_q1 {
        b = b.axpby(
            &mut *engines,
            D::from_real(1.0),
            delta_q1,
            D::from_real(1.0),
        )?;
    }
    let b_data = b.dense_data()?;
    // `ΔA₁ = B₁ R₁₁⁻ᴴ`: `X R₁₁ᴴ = B₁`, one right solve per sector.
    let q_r2_data = q_r2.as_ref().map(|t| t.dense_data()).transpose()?;
    let q_r2_regions = q_r2
        .as_ref()
        .map(|t| regions(t.logical_space()))
        .transpose()?;
    let mut blocks = Vec::with_capacity(r_regions.len());
    let mut pivots = Vec::with_capacity(r_regions.len());
    for r_region in r_regions.iter() {
        let p = sector_rank(&sectors, r_region);
        let Some(q_region) = q_regions
            .iter()
            .find(|region| region.coupled() == r_region.coupled())
        else {
            return Err(Error::Internal("every R sector is a Q sector").into());
        };
        let (m, n, k) = (q_region.rows(), r_region.cols(), r_region.rows());
        let mut block = vec![D::zero(); m * n];
        if let (Some(data), Some(regions)) = (q_r2_data, &q_r2_regions) {
            if let Some(region) = regions
                .iter()
                .find(|region| region.coupled() == r_region.coupled())
            {
                block.copy_from_slice(&data[region.range()]);
            }
        }
        let start = r_region.range().start;
        blocks.push((r_region.coupled(), block));
        pivots.push(Pivot {
            r_start: start,
            b_start: q_region.range().start,
            square: [p, p],
            square_strides: [1, k],
            shape: [m, p],
            strides: [1, m],
        });
    }
    {
        let mut a = Vec::with_capacity(pivots.len());
        let mut rhs = Vec::with_capacity(pivots.len());
        let mut out = Vec::with_capacity(pivots.len());
        for (pivot, (_, block)) in pivots.iter().zip(blocks.iter_mut()) {
            let [m, p] = pivot.shape;
            if m == 0 || p == 0 {
                continue;
            }
            a.push(D::dense_read(
                DenseView::new(r_data, &pivot.square, &pivot.square_strides, pivot.r_start)
                    .map_err(OperationError::Dense)?,
            ));
            rhs.push(D::dense_read(
                DenseView::new(
                    &b_data[pivot.b_start..pivot.b_start + m * p],
                    &pivot.shape,
                    &pivot.strides,
                    0,
                )
                .map_err(OperationError::Dense)?,
            ));
            out.push(D::dense_write(
                DenseViewMut::new(&mut block[..m * p], &pivot.shape, &pivot.strides, 0)
                    .map_err(OperationError::Dense)?,
            ));
        }
        if !a.is_empty() {
            let engine = crate::typed::host_engine(engines);
            super::super::factorize::RuntimeDense(runtime)
                .run(|executor| executor.triangular_solve_batch_into(engine, &a, &rhs, &mut out))
                .map_err(OperationError::Dense)?;
        }
    }
    Ok((blocks, sectors))
}

/// The payload of a product that was computed.
fn dense_of<R, D: TensorScalar>(tensor: &Option<TensorMap<R, D>>) -> Result<Option<&[D]>, Error> {
    tensor.as_ref().map(|t| t.dense_data()).transpose()
}

/// One sector's right solve `X R₁₁ᴴ = B₁`: the offsets of `R`'s and `B`'s
/// blocks (`R₁₁` read in place, its column stride `k`), and the extents.
struct Pivot {
    r_start: usize,
    b_start: usize,
    square: [usize; 2],
    square_strides: [usize; 2],
    shape: [usize; 2],
    strides: [usize; 2],
}

/// The rank of `region`'s sector in `sectors` (sorted by coupled sector).
fn sector_rank(sectors: &[Sector], region: &symtn_core::CoupledSectorRegion) -> usize {
    sectors
        .binary_search_by_key(&region.coupled(), |sector| sector.coupled)
        .map_or(0, |index| sectors[index].rank)
}
impl<R, D> PayloadFactor for QrMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: FusionMode<R>
        + TypedAdjointSpace<R>
        + TypedTensorTransformDispatch<R, D>
        + TypedTensorContractDispatch<R, D>,
    D: FactorizationScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn operation(&self) -> &'static str {
        if self.lq {
            "lq_compact"
        } else {
            "qr_compact"
        }
    }

    fn output_lens(&self) -> Vec<usize> {
        vec![
            self.left_space.space().required_len(),
            self.right_space.space().required_len(),
        ]
    }

    fn source_len(&self) -> usize {
        self.source.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(2 + u8::from(self.lq));
        for len in self.output_lens() {
            hasher.write_usize(len);
        }
        hasher.write_usize(self.source_len());
        hasher.write_usize(self.source.space().nout());
    }

    fn same(&self, other: &dyn PayloadFactor) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.lq == other.lq
                && self.source.space() == other.source.space()
                && self.left_space.space() == other.left_space.space()
                && self.right_space.space() == other.right_space.space()
                && self.bond_space.space() == other.bond_space.space()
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
        let (left, right) = if self.lq {
            let Lq { l, q } = t
                .lq_compact(&mut *engines, &rows, &cols)
                .map_err(|error| fail(&error))?;
            (l, q)
        } else {
            let Qr { q, r } = t
                .qr_compact(&mut *engines, &rows, &cols)
                .map_err(|error| fail(&error))?;
            (q, r)
        };
        if left.logical_space().space() != self.left_space.space()
            || right.logical_space().space() != self.right_space.space()
        {
            return Err(fail(
                &"qr_compact published other factor spaces than it staged",
            ));
        }
        let mut outputs = payload_output(into_dense_payload(left).map_err(|error| fail(&error))?)?;
        outputs.extend(payload_output(
            into_dense_payload(right).map_err(|error| fail(&error))?,
        )?);
        Ok(outputs)
    }

    /// MatrixAlgebraKit's `qr_pullback!` (`src/pullbacks/qr.jl:73-120`) on
    /// every coupled sector, as TensorKit applies it blockwise
    /// (`src/factorizations/pullbacks.jl:1-13`, `foreachblock`), by
    /// [`qr_rule`]. LQ is QR of the adjoint (`A = L Q` is `Aᴴ = Qᴴ Lᴴ`):
    /// MatrixAlgebraKit's `lq_pullback!` (`src/pullbacks/lq.jl:3-114`) is
    /// `qr_pullback!` mirrored term by term, so the LQ pullback is the QR
    /// rule on the adjoint factors and cotangents, its blocks adjoined back,
    /// with the same rank (`lq_rank = qr_rank` on `diag L`, `lq.jl:1`) and
    /// the mirrored gauge part (rows of `Q` past the rank, the lower triangle
    /// of `L₂₂`).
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
        let ([left, right], [delta_left, delta_right]) = (outputs, cotangents) else {
            return Err(fail(
                &"qr_compact pulls back from both factors and their cotangents",
            ));
        };
        let on = |space: &BoundDynamicFusionMapSpace<R>, input: &TensorRead<'_>| {
            input
                .as_slice::<D>()
                .map(|data| host(&self.runtime, space, data))
        };
        let left = on(&self.left_space, left)?;
        let right = on(&self.right_space, right)?;
        let delta_left = delta_left
            .map(|input| on(&self.left_space, input))
            .transpose()?;
        let delta_right = delta_right
            .map(|input| on(&self.right_space, input))
            .transpose()?;
        let (blocks, sectors) = if self.lq {
            let mut adjoint = |t: &TensorMap<R, D>| {
                let adjoint = t.adjoint(&mut *engines).map_err(|error| fail(&error))?;
                adjoint
                    .materialize(&mut *engines)
                    .map_err(|error| fail(&error))
            };
            let (q, r) = (adjoint(&right)?, adjoint(&left)?);
            let delta_q = delta_right.as_ref().map(&mut adjoint).transpose()?;
            let delta_r = delta_left.as_ref().map(&mut adjoint).transpose()?;
            qr_rule(
                engines,
                &self.runtime,
                &self.bond_space,
                [&q, &r],
                [delta_q.as_ref(), delta_r.as_ref()],
                tol,
            )
        } else {
            qr_rule(
                engines,
                &self.runtime,
                &self.bond_space,
                [&left, &right],
                [delta_left.as_ref(), delta_right.as_ref()],
                tol,
            )
        }
        .map_err(|error| fail(&error))?;
        for sector in &sectors {
            Finding {
                gauge_residual: sector.gauge,
                ..Finding::new()
            }
            .judge(self.operation(), sector.coupled, tol, log)?;
        }
        // Each sector's block of `ΔA` (of `ΔAᴴ` for LQ: adjoined in place).
        let mut delta_a = vec![D::zero(); self.source_len()];
        for region in regions(&self.source).map_err(|error| fail(&error))?.iter() {
            let Some((_, block)) = blocks
                .iter()
                .find(|(coupled, _)| *coupled == region.coupled())
            else {
                continue;
            };
            let (start, rows, cols) = (region.range().start, region.rows(), region.cols());
            if self.lq {
                for j in 0..cols {
                    for i in 0..rows {
                        delta_a[start + i + j * rows] = <D as FactorScalar>::from_complex64(
                            block[j + i * cols].widen_complex().conj(),
                        );
                    }
                }
            } else {
                delta_a[region.range()].copy_from_slice(block);
            }
        }
        payload_output(delta_a)
    }
}
