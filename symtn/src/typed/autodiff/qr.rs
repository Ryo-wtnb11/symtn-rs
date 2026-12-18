//! Tracked `qr_compact` and `lq_compact`: the untracked compact
//! factorization, and MatrixAlgebraKit's `qr_pullback!` (`lq_pullback!`)
//! applied to every coupled sector in one pullback op
//! ([`super::factor`]).

use num_complex::Complex64;

use super::factor::{
    check_payload, current_split, diagonal_entries, record_factor, regions, session_tol,
    FactorKind, FactorMap, FactorOperation, Finding, Sectors,
};
use super::*;
use symtn_dense::{DenseView, DenseViewMut};
use symtn_matrixalgebra::seam::ExecutorLease;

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

/// One coupled sector of `R` (`k × n`): its rank `p`, the last pivot
/// `|R_ii|` at or above `rank_atol` (MatrixAlgebraKit `qr_rank`,
/// `src/pullbacks/qr.jl:1-2`), and its gauge residual.
struct Sector {
    rank: usize,
    finding: Finding,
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
/// and each sector's rank and gauge residual.
#[allow(clippy::type_complexity)]
fn qr_rule<R, D>(
    engines: &mut Engines<'_>,
    runtime: &Runtime,
    bond: &BoundDynamicFusionMapSpace<R>,
    [q, r]: [&TensorMap<R, D>; 2],
    [delta_q, delta_r]: [Option<&TensorMap<R, D>>; 2],
    tol: FactorizationAdTol,
) -> Result<(Sectors<Vec<D>>, Sectors<Sector>), FacadeError<R>>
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
    let mut sectors = Sectors::new(
        r_regions
            .iter()
            .map(|region| {
                let rank = diagonal_entries(r_data, region)
                    .rposition(|pivot| pivot.widen_complex().norm() >= tol.rank_atol)
                    .map_or(0, |i| i + 1);
                let finding = Finding::new();
                (region.coupled(), Sector { rank, finding })
            })
            .collect(),
    );
    let rank_of = |sectors: &Sectors<Sector>, region: &symtn_core::CoupledSectorRegion| {
        sectors
            .get(region.coupled())
            .map_or(0, |sector| sector.rank)
    };
    let wide = r_regions
        .iter()
        .any(|region| region.cols() > rank_of(&sectors, region));
    let r_adjoint = r.adjoint(&mut *engines)?;
    // `ΔR̃₁ = triu(ΔR₁₁)`, `ΔR̃₂ = ΔR₁₂`; the rest of rows from `p` is gauge.
    let (mut t, mut g, mut q_r2) = (None, None, None);
    if let Some(delta_r) = delta_r {
        let data = delta_r.dense_data()?;
        let (mut first, mut second) = (vec![D::zero(); data.len()], vec![D::zero(); data.len()]);
        for region in r_regions.iter() {
            let sector = sectors.of(region)?;
            let gauge = &mut sector.finding.gauge_residual;
            let (start, k, p) = (region.range().start, region.rows(), sector.rank);
            for j in 0..region.cols() {
                for i in 0..k {
                    let at = start + i + j * k;
                    match (i < p, j < p) {
                        (true, true) if j >= i => first[at] = data[at],
                        (true, false) => second[at] = data[at],
                        (false, _) if j >= i => *gauge = gauge.max(data[at].widen_complex().norm()),
                        _ => {}
                    }
                }
            }
        }
        t = Some(r.with_data(first).compose(&mut *engines, &r_adjoint)?);
        if wide {
            let second = r.with_data(second);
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
            let sector = sectors.of(region)?;
            let m = region.rows();
            for (j, column) in data[region.range()].chunks_mut(m.max(1)).enumerate() {
                if j >= sector.rank {
                    for value in column {
                        let gauge = &mut sector.finding.gauge_residual;
                        *gauge = gauge.max(value.widen_complex().norm());
                        *value = D::zero();
                    }
                }
            }
        }
        let masked = q.with_data(data);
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
    let (t_data, g_data, x_data) = (
        t.as_ref().map(|t| t.dense_data()).transpose()?,
        g.as_ref().map(|g| g.dense_data()).transpose()?,
        x.as_ref().map(|x| x.dense_data()).transpose()?,
    );
    let mut n_data = vec![D::zero(); bond.space().required_len()];
    for region in regions(bond)?.iter() {
        let p = rank_of(&sectors, region);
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
    let mut b = q.compose(&mut *engines, &host(runtime, bond, n_data))?;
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
    let q_r2_regions = q_r2_regions.as_deref().map(by_sector);
    let q_regions = by_sector(&q_regions);
    let mut blocks = Vec::with_capacity(r_regions.len());
    let mut pivots = Vec::with_capacity(r_regions.len());
    for r_region in r_regions.iter() {
        let p = rank_of(&sectors, r_region);
        let Some(q_region) = q_regions.get(r_region.coupled()) else {
            return Err(Error::Internal("every R sector is a Q sector").into());
        };
        let (m, n, k) = (q_region.rows(), r_region.cols(), r_region.rows());
        let mut block = vec![D::zero(); m * n];
        if let (Some(data), Some(regions)) = (q_r2_data, &q_r2_regions) {
            if let Some(region) = regions.get(r_region.coupled()) {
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
    Ok((Sectors::new(blocks), sectors))
}

/// `regions` by coupled sector.
fn by_sector(
    regions: &[symtn_core::CoupledSectorRegion],
) -> Sectors<&symtn_core::CoupledSectorRegion> {
    Sectors::new(
        regions
            .iter()
            .map(|region| (region.coupled(), region))
            .collect(),
    )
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
        map: &FactorMap<R, D, Self>,
        engines: &mut Engines<'_>,
        outputs: &[TensorRead<'_>],
        cotangents: &[Option<&TensorRead<'_>>],
        tol: FactorizationAdTol,
        log: &LogHandle,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = failure(FACTOR_PULLBACK_FAMILY);
        let ([left, right], [delta_left, delta_right], [left_space, right_space]) =
            (outputs, cotangents, &map.outputs[..])
        else {
            return Err(fail(
                &"qr_compact pulls back from both factors and their cotangents",
            ));
        };
        let left = map.host(left_space, left)?;
        let right = map.host(right_space, right)?;
        let delta_left = delta_left
            .map(|input| map.host(left_space, input))
            .transpose()?;
        let delta_right = delta_right
            .map(|input| map.host(right_space, input))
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
                &map.runtime,
                &self.bond_space,
                [&q, &r],
                [delta_q.as_ref(), delta_r.as_ref()],
                tol,
            )
        } else {
            qr_rule(
                engines,
                &map.runtime,
                &self.bond_space,
                [&left, &right],
                [delta_left.as_ref(), delta_right.as_ref()],
                tol,
            )
        }
        .map_err(|error| fail(&error))?;
        let operation = FactorKind::<R, D>::operation(self).name();
        for (coupled, sector) in sectors.iter() {
            sector
                .finding
                .judge(FACTOR_PULLBACK_FAMILY, operation, coupled, tol, log)?;
        }
        // Each sector's block of `ΔA` (of `ΔAᴴ` for LQ: adjoined in place).
        let mut delta_a = vec![D::zero(); map.source.space().required_len()];
        for region in regions(&map.source).map_err(|error| fail(&error))?.iter() {
            let Some(block) = blocks.get(region.coupled()) else {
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
