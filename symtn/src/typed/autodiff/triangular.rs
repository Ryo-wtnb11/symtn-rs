//! The tracked ops `qr_compact`'s derivative rules are made of, besides
//! `compose` and `combine`: [`TriangularSolveOp`], the right triangular solve
//! with a QR factor `R` inside its rank, and [`RankMaskOp`], the triangle
//! masks and the Hermitian completion inside that rank. Both read the rank
//! `p` from `R` on the data, per coupled sector, as MatrixAlgebraKit's
//! `qr_rank` (MatrixAlgebraKit 0.6.12 `src/pullbacks/qr.jl:1-2`): one past
//! the last diagonal entry of `R` of modulus at least `rank_atol`. The rank
//! is piecewise constant in `R`, so it carries no derivative, as the cut of
//! `inv_safe` carries none for the spectral factors.
//!
//! Both families are closed under differentiation: their rules emit only
//! themselves, `compose` and `combine`, which have rules of their own. Every
//! block keeps its coupled sector, so TensorKit's `dim(c)` weights are equal
//! on the input and output sides and cancel: each rule is derived blockwise
//! in the metric `Re tr(A† B)`.

use num_complex::Complex64;
use symtn_dense::{DenseView, DenseViewMut, MatrixOp};
use symtn_matrixalgebra::seam::ExecutorLease;
use symtn_operations::DenseBlockScalar;

use super::contract::ContractOp;
use super::factor::{hash_tol, regions, Finding};
use super::spectral::Check;
use super::*;

pub(super) const TRIANGULAR_SOLVE_FAMILY: &str = "symtn.triangular_solve.v1";
pub(super) const RANK_MASK_FAMILY: &str = "symtn.rank_mask.v1";

/// One coupled sector's block of a payload: `rows × cols` column-major from
/// `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    start: usize,
    rows: usize,
    cols: usize,
}

impl Block {
    fn of(region: &symtn_core::CoupledSectorRegion) -> Self {
        Self {
            start: region.range().start,
            rows: region.rows(),
            cols: region.cols(),
        }
    }

    fn at(&self, i: usize, j: usize) -> usize {
        self.start + i + j * self.rows
    }

    /// The rank `p` of a block of `R`: one past the last diagonal entry of
    /// modulus at least `rank_atol`, zero when there is none.
    fn rank<D: TensorScalar>(&self, r: &[D], rank_atol: f64) -> usize {
        (0..self.rows.min(self.cols))
            .rev()
            .find(|&i| r[self.at(i, i)].widen_complex().norm() >= rank_atol)
            .map_or(0, |i| i + 1)
    }
}

/// Per coupled sector, its block in each of `N` spaces.
type SectorBlocks<const N: usize> = Arc<[(crate::sector::SectorId, [Block; N])]>;

/// The blocks of `spaces` of every coupled sector all of them have.
fn sectors_of<R, const N: usize>(
    spaces: [&BoundDynamicFusionMapSpace<R>; N],
) -> Result<SectorBlocks<N>, Error> {
    let all = spaces
        .iter()
        .map(|space| regions(space))
        .collect::<Result<Vec<_>, _>>()?;
    let mut sectors = Vec::new();
    for region in all[N - 1].iter() {
        let coupled = region.coupled();
        let blocks: Option<Vec<Block>> = all
            .iter()
            .map(|regions| {
                regions
                    .iter()
                    .find(|b| b.coupled() == coupled)
                    .map(Block::of)
            })
            .collect();
        if let Some(blocks) = blocks {
            let blocks: [Block; N] = blocks
                .try_into()
                .map_err(|_| Error::Internal("one block per space"))?;
            sectors.push((coupled, blocks));
        }
    }
    Ok(sectors.into())
}

/// The log a checked op of `family` judges into: the running derivative
/// call's, without which a refusal or caution would be lost, so the op does
/// not run.
fn checked_log(family: &'static str, check: Check) -> tenferro_tensor::Result<Option<LogHandle>> {
    match check {
        Check::None => Ok(None),
        Check::Cotangent | Check::RankedCotangent | Check::Tangent => {
            active_log().map(Some).ok_or_else(|| {
                failure(family)(&"a checked op runs only inside AdSession::grad, vjp or jvp")
            })
        }
    }
}

/// Judges `finding` of `sector` into `log` as `check` asks: a cotangent's
/// refused under `Strict` and cautioned under `Broadened`, a tangent's
/// cautioned under either.
fn judge(
    family: &'static str,
    log: &LogHandle,
    check: Check,
    finding: &Finding,
    operation: &'static str,
    sector: crate::sector::SectorId,
    tol: FactorizationAdTol,
) -> tenferro_tensor::Result<()> {
    match check {
        Check::Cotangent | Check::RankedCotangent => {
            finding.judge(family, operation, sector, tol, log)
        }
        Check::Tangent => {
            finding.caution(operation, sector, tol, log);
            Ok(())
        }
        Check::None => Ok(()),
    }
}

/// `alpha·x`, or `alpha·x + beta·y`, with real coefficients.
pub(super) fn combine(alpha: f64, beta: Option<f64>) -> CombineOp {
    CombineOp {
        alpha: Complex64::new(alpha, 0.0),
        beta: beta.map(|beta| Complex64::new(beta, 0.0)),
    }
}

/// The ops a [`TriangularSolveOp`]'s rules emit, with `W` the wide space
/// (the solve's, `R`'s `n` columns), `N` the narrow one (`R`'s `k` rows as
/// columns) and `R` the factor's: `Y·U` (`N × R → W`), `Y·Uᴴ` (`W × Rᴴ → N`)
/// and `Gᴴ·Y` (`Nᴴ × W → R`), the triangle mask that makes `U` of a tangent
/// or cotangent of `R`, and the first-`p`-columns masks `W → N` and back.
#[derive(Debug)]
struct SolveRules {
    narrow_r: ContractOp,
    wide_r_adjoint: ContractOp,
    narrow_adjoint_wide: ContractOp,
    upper: RankMaskOp,
    to_narrow: RankMaskOp,
    to_wide: RankMaskOp,
}

impl SolveRules {
    fn key(&self, hasher: &mut dyn Hasher) {
        for product in [
            &self.narrow_r,
            &self.wide_r_adjoint,
            &self.narrow_adjoint_wide,
        ] {
            SymtnOp::key(product, hasher);
        }
        for mask in [&self.upper, &self.to_narrow, &self.to_wide] {
            SymtnOp::key(mask, hasher);
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.narrow_r.same(&other.narrow_r)
            && self.wide_r_adjoint.same(&other.wide_r_adjoint)
            && self.narrow_adjoint_wide.same(&other.narrow_adjoint_wide)
            && self.upper.same(&other.upper)
            && self.to_narrow.same(&other.to_narrow)
            && self.to_wide.same(&other.to_wide)
    }
}

/// Per coupled sector with rank `p`, the right solve with the unit
/// completion `R̂ = [R₁₁ R₁₂; 0 1]` (`n × n`) of the first `p` rows of `R`
/// (only `R₁₁`'s upper triangle read), on a wide space whose blocks have
/// `R`'s `n` columns (the source `A`):
///
/// - plain, inputs `[X, R]`: `Y = X R̂⁻¹`, so `Y₁ = X₁ R₁₁⁻¹` and `Y₂ = X₂ −
///   Y₁ R₁₂`;
/// - adjoint, inputs `[X, R]` or `[X, R, C]`: `Y = (X + [C₁ 0]) R̂⁻ᴴ`, so with
///   `B = X + [C₁ 0]`, `Y₁ = (B₁ − B₂ R₁₂ᴴ) R₁₁⁻ᴴ` and `Y₂ = B₂`; `C` is on
///   the narrow space whose blocks have `R`'s `k` rows as columns (`Q`'s),
///   and `C₁` its first `p` columns.
///
/// `X₁`, `X₂` are the first `p` columns and the rest. This is the solve
/// MatrixAlgebraKit's QR rules make with `R₁₁` and the products with `R₁₂`
/// they make around it (`src/pushforwards/qr.jl:36, 45-46`,
/// `src/pullbacks/qr.jl:94-118`), as one map.
#[derive(Clone, Debug)]
pub(super) struct TriangularSolveOp {
    runtime: Runtime,
    /// Per sector: the narrow, wide and `R` blocks.
    sectors: SectorBlocks<3>,
    len: usize,
    rules: Arc<SolveRules>,
    adjoint: bool,
    /// Whether the adjoint solve takes `C`.
    addend: bool,
    check: Check,
    operation: &'static str,
    tol: FactorizationAdTol,
}

impl TriangularSolveOp {
    /// The solve on payloads on `wide` of `runtime`'s tensors with scalar
    /// `D`, `C` on `narrow` (adjoint with `addend` only), `R` on `r`, for the
    /// factorization `operation` under `tol`. `check` is [`Check::Cotangent`]
    /// only with `C`: its columns past the rank, which the solve drops, are
    /// then the gauge part of a cotangent of `Q` (MatrixAlgebraKit
    /// `src/pullbacks/qr.jl:34-36`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<R, D>(
        runtime: &Runtime,
        [narrow, wide, r]: [&BoundDynamicFusionMapSpace<R>; 3],
        adjoint: bool,
        addend: bool,
        check: Check,
        operation: &'static str,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        if (addend && !adjoint)
            || !matches!(check, Check::None | Check::Cotangent)
            || (check == Check::Cotangent && !addend)
        {
            return Err(Error::Internal(
                "only the adjoint solve takes an addend, and only its addend is checked",
            ));
        }
        let sectors = sectors_of([narrow, wide, r])?;
        if sectors
            .iter()
            .any(|(_, [n, w, r])| n.rows != w.rows || n.cols != r.rows || w.cols != r.cols)
        {
            return Err(Error::Internal(
                "a triangular solve's blocks have R's rows and columns",
            ));
        }
        let compose = |operands: [(&BoundDynamicFusionMapSpace<R>, bool); 2], target| {
            ContractOp::compose::<R, D>(runtime, operands, target)
        };
        let mask =
            |space, out, mask| RankMaskOp::new(space, out, r, mask, Check::None, operation, tol);
        let rules = SolveRules {
            narrow_r: compose([(narrow, false), (r, false)], wide),
            wide_r_adjoint: compose([(wide, false), (r, true)], narrow),
            narrow_adjoint_wide: compose([(narrow, true), (wide, false)], r),
            upper: mask(r, r, Mask::Upper)?,
            to_narrow: mask(wide, narrow, Mask::Cols)?,
            to_wide: mask(narrow, wide, Mask::Cols)?,
        };
        Ok(Self {
            runtime: runtime.clone(),
            sectors,
            len: wide.space().required_len(),
            rules: Arc::new(rules),
            adjoint,
            addend,
            check,
            operation,
            tol,
        })
    }

    /// The other direction, unchecked, with an addend when `addend`.
    fn transposed(&self, addend: bool) -> Self {
        Self {
            adjoint: !self.adjoint,
            addend,
            check: Check::None,
            ..self.clone()
        }
    }

    fn unchecked(&self, addend: bool) -> Self {
        Self {
            addend,
            check: Check::None,
            ..self.clone()
        }
    }
}

/// Records the solve of `x` (plus `c`, adjoint only) with `R` = `r` on `x`'s
/// space, `C` on `narrow`, for tests of the op itself.
#[cfg(test)]
pub(super) fn triangular_solve<R, D>(
    engines: &mut Engines<'_>,
    [x, r]: [&TensorMap<R, D, Tracked>; 2],
    c: Option<&TensorMap<R, D, Tracked>>,
    narrow: &BoundDynamicFusionMapSpace<R>,
    adjoint: bool,
    tol: FactorizationAdTol,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let wide = x.logical_space();
    let op = TriangularSolveOp::new::<R, D>(
        &x.runtime,
        [narrow, wide, r.logical_space()],
        adjoint,
        c.is_some(),
        Check::None,
        "qr_compact",
        tol,
    )?;
    let mut inputs = vec![payload(x)?, payload(r)?];
    if let Some(c) = c {
        inputs.push(payload(c)?);
    }
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(x.published(wide.clone(), Tracked { value }))
}

impl SymtnOp for TriangularSolveOp {
    const FAMILY: &'static str = TRIANGULAR_SOLVE_FAMILY;

    fn arity(&self) -> usize {
        2 + usize::from(self.addend)
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.rules.key(hasher);
        hasher.write_u8(u8::from(self.adjoint));
        hasher.write_u8(u8::from(self.addend));
        std::hash::Hash::hash(&self.check, &mut HasherRef(hasher));
        hasher.write(self.operation.as_bytes());
        hash_tol(hasher, self.tol);
    }

    fn same(&self, other: &Self) -> bool {
        self.rules.same(&other.rules)
            && self.adjoint == other.adjoint
            && self.addend == other.addend
            && self.check == other.check
            && self.operation == other.operation
            && self.tol == other.tol
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((ctx.input_dtype(0)?, vec![SymDim::from(self.len)]))
    }
}

extension_op!(TriangularSolveOp);

/// One sector's triangular solve: the offsets of `R`'s block (`R₁₁` read in
/// place, its column stride `k`), of the right-hand side and of the
/// destination block, and the extents.
struct System {
    r: usize,
    rhs: usize,
    block: usize,
    square: [usize; 2],
    square_strides: [usize; 2],
    shape: [usize; 2],
    strides: [usize; 2],
}

/// One sector's product with `R₁₂`, `R`'s block of its first `p` rows from
/// column `p`: the offset of the left factor in its buffer (`rows × p` for
/// the plain solve, `rows × (n − p)` for the adjoint one, column-major) and
/// the extents.
struct Wide {
    lhs: usize,
    rows: usize,
    p: usize,
    rest: usize,
    r: Block,
}

/// `lhs · R₁₂` (plain) or `lhs · R₁₂ᴴ` (adjoint) of every sector in `wide`,
/// each sector's product (`rows × (n − p)` or `rows × p`) after the
/// previous one's, one `dot_general` per sector with every operand view
/// over its own block alone.
///
/// Why not one `matmul_batch_axpby_into` with `α = −1, β = 1` into the
/// destination: its operands are flat views over whole buffers, and on
/// wide U(1) blocks (`n = 32`, `Complex64`) that batch took 6.5 ms of a
/// 25 ms gradient where these products take well under one (measured on
/// the Mac, `autodiff_overhead`); a view into the full payload per sector
/// cost the same.
fn wide_products<D: TensorScalar + DenseBlockScalar>(
    engine: &mut dyn tenferro_tensor::Engine,
    runtime: &Runtime,
    (lhs, r): (&[D], &[D]),
    wide: &[Wide],
    adjoint: bool,
) -> Result<Vec<D>, symtn_dense::DenseError> {
    let zero = <D as FactorScalar>::from_complex64(Complex64::ZERO);
    let cols = |item: &Wide| if adjoint { item.p } else { item.rest };
    let mut products = vec![zero; wide.iter().map(|item| item.rows * cols(item)).sum()];
    let config = if adjoint {
        symtn_dense::DenseDotConfig::new(vec![1], vec![1], Vec::new(), Vec::new())
            .with_conjugation(false, true)
    } else {
        symtn_dense::DenseDotConfig::matmul()
    };
    let mut start = 0;
    for item in wide {
        let (contracted, out_cols) = if adjoint {
            (item.rest, item.p)
        } else {
            (item.p, item.rest)
        };
        let (lhs_shape, lhs_strides) = ([item.rows, contracted], [1, item.rows]);
        let (r_shape, r_strides) = ([item.p, item.rest], [1, item.r.rows]);
        let (dst_shape, dst_strides) = ([item.rows, out_cols], [1, item.rows]);
        let r_start = item.r.at(0, item.p);
        let r_end = item.r.at(item.p - 1, item.p + item.rest - 1) + 1;
        let lhs = D::dense_read(DenseView::new(
            &lhs[item.lhs..item.lhs + item.rows * contracted],
            &lhs_shape,
            &lhs_strides,
            0,
        )?);
        let rhs = D::dense_read(DenseView::new(&r[r_start..r_end], &r_shape, &r_strides, 0)?);
        let len = item.rows * out_cols;
        let dst = D::dense_write(DenseViewMut::new(
            &mut products[start..start + len],
            &dst_shape,
            &dst_strides,
            0,
        )?);
        super::super::factorize::RuntimeDense(runtime)
            .run(|executor| executor.dot_general_into(engine, dst, lhs, rhs, &config))?;
        start += len;
    }
    Ok(products)
}

/// The sectors with a product with `R₁₂` (positive rank, rows, and columns
/// past the rank), the left factor of each at `lhs(wide, p)`.
fn wide_of(
    sectors: &[(crate::sector::SectorId, [Block; 3])],
    ranks: &[usize],
    lhs: impl Fn(Block, usize) -> usize,
) -> Vec<Wide> {
    sectors
        .iter()
        .zip(ranks)
        .filter(|((_, [_, wide, _]), p)| **p > 0 && wide.rows > 0 && wide.cols > **p)
        .map(|(&(_, [_, wide, r]), &p)| Wide {
            lhs: lhs(wide, p),
            rows: wide.rows,
            p,
            rest: wide.cols - p,
            r,
        })
        .collect()
}

/// The executor of [`TriangularSolveOp`]: one product with `R₁₂` per sector
/// with columns past its rank ([`wide_products`]), subtracted from the
/// right-hand side (adjoint) or from `X₂` (plain), and one batch of
/// triangular solves with `R₁₁`. The adjoint solve gathers its right-hand
/// side `B₁` per sector into its own buffer: the solve seam reads `b` and
/// writes `x` through distinct slices, and `Y` starts as `X`.
pub(super) fn execute_triangular_solve(
    op: &TriangularSolveOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let fail = failure(TRIANGULAR_SOLVE_FAMILY);
    if inputs.len() != op.arity() {
        return Err(tenferro_tensor::Error::invalid_argument(
            TRIANGULAR_SOLVE_FAMILY,
            "inputs",
            "the block, R, and the addend of an adjoint solve that takes one",
        ));
    }
    let log = checked_log(TRIANGULAR_SOLVE_FAMILY, op.check)?;
    with_dtype!(inputs[0].dtype(), TRIANGULAR_SOLVE_FAMILY, |D| {
        let (x, r) = (inputs[0].as_slice::<D>()?, inputs[1].as_slice::<D>()?);
        let c = inputs.get(2).map(|c| c.as_slice::<D>()).transpose()?;
        let zero = <D as FactorScalar>::from_complex64(Complex64::ZERO);
        // `Y` starts as `X`: past the rank the adjoint solve's `Y₂ = B₂ =
        // X₂`, and the plain solve's `Y₂ = X₂ − Y₁ R₁₂` is formed in place.
        // The first `p` columns are solved over: from `X₁` (plain) or from
        // `B₁ = X₁ + C₁ − X₂ R₁₂ᴴ` (adjoint), gathered per sector into
        // `first`.
        let mut out = x.to_vec();
        let mut ranks = Vec::with_capacity(op.sectors.len());
        let mut first = Vec::new();
        let dense = || super::super::factorize::RuntimeDense(&op.runtime);
        for &(coupled, [narrow, wide, r_block]) in op.sectors.iter() {
            let p = r_block.rank(r, op.tol.rank_atol);
            ranks.push(p);
            if !op.adjoint {
                continue;
            }
            let columns = wide.start..wide.start + wide.rows * p;
            first.extend_from_slice(&x[columns]);
            let Some(c) = c else {
                continue;
            };
            let start = first.len() - wide.rows * p;
            for j in 0..p {
                for i in 0..wide.rows {
                    let at = start + i + j * wide.rows;
                    first[at] += c[narrow.at(i, j)];
                }
            }
            if let Some(log) = &log {
                let mut finding = Finding::new();
                for j in p..narrow.cols {
                    for i in 0..narrow.rows {
                        let value = c[narrow.at(i, j)].widen_complex().norm();
                        finding.gauge_residual = finding.gauge_residual.max(value);
                    }
                }
                judge(
                    TRIANGULAR_SOLVE_FAMILY,
                    log,
                    op.check,
                    &finding,
                    op.operation,
                    coupled,
                    op.tol,
                )?;
            }
        }
        // Each sector's offset in `first`.
        let offsets: Vec<usize> = op
            .sectors
            .iter()
            .zip(&ranks)
            .scan(0, |offset, (&(_, [_, wide, _]), &p)| {
                let at = *offset;
                *offset += wide.rows * p;
                Some(at)
            })
            .collect();
        if op.adjoint {
            // `B₁ −= X₂ R₁₂ᴴ`.
            let wide = wide_of(&op.sectors, &ranks, |wide, p| wide.at(0, p));
            let products = wide_products(engine, &op.runtime, (x, r), &wide, true)
                .map_err(|error| fail(&error))?;
            let mut products = products.into_iter();
            for (&(_, [_, block, _]), (&p, &offset)) in
                op.sectors.iter().zip(ranks.iter().zip(&offsets))
            {
                if p > 0 && block.rows > 0 && block.cols > p {
                    for slot in &mut first[offset..offset + block.rows * p] {
                        *slot -= products.next().unwrap_or(zero);
                    }
                }
            }
        }
        let systems: Vec<System> = op
            .sectors
            .iter()
            .zip(ranks.iter().zip(&offsets))
            .filter(|((_, [_, wide, _]), (p, _))| **p > 0 && wide.rows > 0)
            .map(|(&(_, [_, wide, r_block]), (&p, &offset))| System {
                r: r_block.start,
                rhs: if op.adjoint { offset } else { wide.start },
                block: wide.start,
                square: [p, p],
                square_strides: [1, r_block.rows],
                shape: [wide.rows, p],
                strides: [1, wide.rows],
            })
            .collect();
        {
            let source: &[D] = if op.adjoint { &first } else { x };
            let mut ordered: Vec<&System> = systems.iter().collect();
            ordered.sort_by_key(|system| system.block);
            let (mut a, mut rhs, mut dst) = (Vec::new(), Vec::new(), Vec::new());
            let (mut rest, mut consumed) = (&mut out[..], 0);
            for system in ordered {
                let len = system.shape[0] * system.shape[1];
                let (_, tail) = std::mem::take(&mut rest).split_at_mut(system.block - consumed);
                let (block, tail) = tail.split_at_mut(len);
                (rest, consumed) = (tail, system.block + len);
                // Each view over its block alone, not the whole payload.
                let p = system.square[0];
                let square = &r[system.r..system.r + (p - 1) * system.square_strides[1] + p];
                a.push(D::dense_read(
                    DenseView::new(square, &system.square, &system.square_strides, 0)
                        .map_err(|error| fail(&error))?,
                ));
                rhs.push(D::dense_read(
                    DenseView::new(
                        &source[system.rhs..system.rhs + len],
                        &system.shape,
                        &system.strides,
                        0,
                    )
                    .map_err(|error| fail(&error))?,
                ));
                dst.push(D::dense_write(
                    DenseViewMut::new(block, &system.shape, &system.strides, 0)
                        .map_err(|error| fail(&error))?,
                ));
            }
            if !a.is_empty() {
                let solve = if op.adjoint {
                    MatrixOp::Adjoint
                } else {
                    MatrixOp::Identity
                };
                dense()
                    .run(|executor| {
                        executor.triangular_solve_batch_into(engine, solve, &a, &rhs, &mut dst)
                    })
                    .map_err(|error| fail(&error))?;
            }
        }
        if !op.adjoint {
            // `Y₂ = X₂ − Y₁ R₁₂`, `out` holding `X₂` there.
            let wide = wide_of(&op.sectors, &ranks, |wide, _| wide.start);
            let products = wide_products(engine, &op.runtime, (&out, r), &wide, false)
                .map_err(|error| fail(&error))?;
            let mut products = products.into_iter();
            for item in &wide {
                let start = item.lhs + item.rows * item.p;
                for slot in &mut out[start..start + item.rows * item.rest] {
                    *slot -= products.next().unwrap_or(zero);
                }
            }
        }
        payload_output(out)
    })
}

/// The rules of [`TriangularSolveOp`], with `S` the op, `Sᵀ` its transpose
/// in `X` (the other direction), `Y` its output, `U = [triu(δR₁₁) δR₁₂]`
/// the first `p` rows of `δR` ([`Mask::Upper`]: the solve reads `R̂`, whose
/// only entries that vary are these), `[·]_N` the first `p` columns of a
/// wide block on the narrow space and `[·]_W` back. From `δ(R̂⁻¹) = −R̂⁻¹ δR̂
/// R̂⁻¹` with `δR̂ = [U; 0]`, and `Y·δR̂ = [Y]_N·U` since `U`'s rows past `p`
/// vanish:
///
/// - plain, `Y = X R̂⁻¹`: tangent `S(δX − [Y]_N·U)`; transpose `G = Sᵀ(Δ)`
///   toward `X` and `−triu([Y]_Nᴴ·G)` toward `R`, since `Re⟨Δ, S([Y]_N·U)⟩ =
///   Re⟨[Y]_Nᴴ·Sᵀ(Δ), U⟩`;
/// - adjoint, `Y = (X + [C]_W) R̂⁻ᴴ`: tangent `S(δX, δC − Y·Uᴴ)` (`Y·δR̂ᴴ =
///   [Y·Uᴴ]_W`); transpose `Sᵀ(Δ)` toward `X`, `G = [Sᵀ(Δ)]_N` toward `C`,
///   and `−triu(Gᴴ·Y)` toward `R`, since `Re⟨G, Y·Uᴴ⟩ = Re tr(Gᴴ Y Uᴴ) =
///   Re⟨Gᴴ·Y, U⟩`.
///
/// The solve itself appears again in each, so the family is closed under
/// differentiation with `compose`, `combine` and [`RankMaskOp`].
#[derive(Debug)]
pub(super) struct TriangularSolveRule;

impl SemanticLinearizeRule for TriangularSolveRule {
    fn family_id(&self) -> &'static str {
        TRIANGULAR_SOLVE_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<TriangularSolveOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let primal = request.primal_inputs();
        let tangents = request.tangent_inputs();
        let value = |slot: usize| match tangents.get(slot) {
            Some(&AdValue::Value(value)) => Some(value),
            _ => None,
        };
        let rules = &op.rules;
        let correction = match value(1) {
            Some(dr) => {
                let u = emit(builder, rules.upper.clone(), &[dr, primal[1]])?;
                let y = request.primal_outputs()[0];
                Some(if op.adjoint {
                    emit(builder, rules.wide_r_adjoint.clone(), &[y, u])?
                } else {
                    let narrow = emit(builder, rules.to_narrow.clone(), &[y, primal[1]])?;
                    emit(builder, rules.narrow_r.clone(), &[narrow, u])?
                })
            }
            None => None,
        };
        let subtract = |builder: &mut SemanticProgramBuilder, lhs: Option<ProgramValue>| match (
            lhs, correction,
        ) {
            (Some(lhs), Some(correction)) => {
                emit(builder, combine(1.0, Some(-1.0)), &[lhs, correction]).map(Some)
            }
            (None, Some(correction)) => emit(builder, combine(-1.0, None), &[correction]).map(Some),
            (lhs, None) => Ok(lhs),
        };
        let (x, c) = if op.adjoint {
            (value(0), subtract(builder, value(2))?)
        } else {
            (subtract(builder, value(0))?, None)
        };
        let x = match (x, c) {
            (Some(x), _) => x,
            // Only an addend: it enters through the first columns alone.
            (None, Some(c)) => {
                let tangent = emit(builder, rules.to_wide.clone(), &[c, primal[1]])?;
                let solved = emit(builder, op.unchecked(false), &[tangent, primal[1]])?;
                return Ok(SemanticLinearizeResult::new([AdValue::Value(solved)], []));
            }
            (None, None) => return Ok(SemanticLinearizeResult::new([AdValue::Absent], [])),
        };
        let mut inputs = vec![x, primal[1]];
        inputs.extend(c);
        let tangent = emit(builder, op.unchecked(c.is_some()), &inputs)?;
        Ok(SemanticLinearizeResult::new([AdValue::Value(tangent)], []))
    }
}

impl SemanticLinearTransposeRule for TriangularSolveRule {
    fn family_id(&self) -> &'static str {
        TRIANGULAR_SOLVE_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs().with_output(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op =
            rule_payload::<TriangularSolveOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let mut result = vec![AdValue::Absent; op.arity()];
        let AdValue::Value(delta) = request.cotangent_outputs()[0] else {
            return Ok(result.into_boxed_slice());
        };
        let rules = &op.rules;
        let r = request.primal_input_value(1)?;
        let solved = emit(builder, op.transposed(false), &[delta, r])?;
        if request.active_inputs()[0] {
            result[0] = AdValue::Value(solved);
        }
        let toward_r = request.active_inputs()[1];
        let toward_c = op.addend && request.active_inputs()[2];
        if !toward_r && !toward_c {
            return Ok(result.into_boxed_slice());
        }
        let y = request.primal_output_value(0)?;
        let product = if op.adjoint {
            let g = emit(builder, rules.to_narrow.clone(), &[solved, r])?;
            if toward_c {
                result[2] = AdValue::Value(g);
            }
            if !toward_r {
                return Ok(result.into_boxed_slice());
            }
            emit(builder, rules.narrow_adjoint_wide.clone(), &[g, y])?
        } else {
            let narrow = emit(builder, rules.to_narrow.clone(), &[y, r])?;
            emit(
                builder,
                rules.narrow_adjoint_wide.clone(),
                &[narrow, solved],
            )?
        };
        let upper = emit(builder, rules.upper.clone(), &[product, r])?;
        result[1] = AdValue::Value(emit(builder, combine(-1.0, None), &[upper])?);
        Ok(result.into_boxed_slice())
    }
}

/// What a [`RankMaskOp`] keeps of a block, with `p` the sector's rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Mask {
    /// On `R`'s space: the entries `(i, j)` with `i < p` and `j ≥ i`, the
    /// upper triangle of the first `p` rows, `[triu(X₁₁) X₁₂]`
    /// (MatrixAlgebraKit's `UpperTriangular(ΔR₁₁)` and `ΔR₁₂`,
    /// `src/pullbacks/qr.jl:31-33`). A projection, its own transpose.
    Upper,
    /// On `R`'s space: the entries with `i < p ≤ j`, `X₁₂`. A projection.
    Wide,
    /// Between spaces of equal rows: the first `p` columns, the rest zero.
    /// The two directions are each other's transpose.
    Cols,
    /// From the bond to `R`'s space: inside `p × p`, the Hermitian
    /// completion of the upper triangle with a real diagonal, `X_ij` for `i
    /// < j`, `conj(X_ji)` for `i > j`, `Re X_ii` (`src/pullbacks/
    /// qr.jl:107-112`); with a second input on `R`'s space, plus its
    /// [`Self::Wide`] part.
    Herm,
    /// From `R`'s space (or the bond) to the bond: inside `p × p`, `X_ij +
    /// conj(X_ji)` for `i < j`, `Re X_ii`, zero below the diagonal:
    /// `triu(X + Xᴴ)` with the diagonal halved (`src/pushforwards/qr.jl:
    /// 39-42`). With `Re⟨Δ, Herm(X)⟩ = Σ_{i<j} Re(conj(Δ_ij) X_ij + Δ_ji
    /// X_ij) + Σ_i Re Δ_ii Re X_ii`, it is [`Self::Herm`]'s transpose in its
    /// first input, and `Herm` its.
    HermT,
}

/// The checked [`Mask::HermT`]'s observed inputs, `𝒴` and the factor `Q`:
/// their spaces, whether `Q` is read as the adjoint of the stored factor
/// (LQ's), and each sector's blocks.
#[derive(Clone, Debug)]
struct Observed {
    spaces: [DynamicFusionMapSpace; 2],
    q_adjoint: bool,
    blocks: Arc<[[Block; 2]]>,
}

/// [`Mask`] of a payload on one space onto another, inside the rank read
/// from `R`: inputs `[X, R]`, `[X, R, X₂]` for [`Mask::Herm`] with a second
/// input, and `[X, R, 𝒴, Q]` for the checked [`Mask::HermT`], which reads
/// `𝒴` and `Q` only to judge the tangent.
#[derive(Clone, Debug)]
pub(super) struct RankMaskOp {
    spaces: [DynamicFusionMapSpace; 3],
    /// Per sector: the input, output and `R` blocks.
    sectors: SectorBlocks<3>,
    mask: Mask,
    /// Whether [`Mask::Herm`] takes its second input.
    wide: bool,
    /// The checked [`Mask::HermT`]'s `𝒴` and `Q`.
    observed: Option<Observed>,
    check: Check,
    operation: &'static str,
    tol: FactorizationAdTol,
}

impl RankMaskOp {
    /// `mask` of payloads on `space` onto `out`, with `R` on `r`, for the
    /// factorization `operation` under `tol`. `check` is [`Check::Cotangent`]
    /// only on [`Mask::Upper`], whose dropped entries `(i, j)` with `i ≥ p`
    /// and `j ≥ i` are then the gauge part of a cotangent of `R`
    /// (`src/pullbacks/qr.jl:37-44`), and [`Check::Tangent`] only on
    /// [`Mask::HermT`] of `𝒱 = Qᴴ 𝒴` observing `𝒴` ([`Self::observing`]).
    pub(super) fn new<R>(
        space: &BoundDynamicFusionMapSpace<R>,
        out: &BoundDynamicFusionMapSpace<R>,
        r: &BoundDynamicFusionMapSpace<R>,
        mask: Mask,
        check: Check,
        operation: &'static str,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error> {
        let checks = match check {
            Check::None => true,
            Check::Cotangent => mask == Mask::Upper,
            Check::Tangent => mask == Mask::HermT,
            Check::RankedCotangent => false,
        };
        if !checks {
            return Err(Error::Internal(
                "the triangle mask checks a cotangent, the forward completion a tangent",
            ));
        }
        let sectors = sectors_of([space, out, r])?;
        if sectors.iter().any(|(_, [x, y, _])| x.rows != y.rows) {
            return Err(Error::Internal("a rank mask keeps the rows"));
        }
        Ok(Self {
            spaces: [space, out, r].map(|space| space.space().clone()),
            sectors,
            mask,
            wide: false,
            observed: None,
            check,
            operation,
            tol,
        })
    }

    /// [`Mask::Herm`] with the second input `X₂` on the output space.
    pub(super) fn with_wide(self) -> Self {
        Self { wide: true, ..self }
    }

    /// The checked [`Mask::HermT`] of `𝒱 = Qᴴ 𝒴`, `𝒴 = δA R̂⁻¹` on `y`, with
    /// `𝒴` and the factor `Q` on `q` (read as its adjoint when `q_adjoint`)
    /// as third and fourth inputs. In a rank-deficient sector (`p < k`) the
    /// tangent has two parts the pushforward does not follow, where the
    /// factors are not differentiable, and the larger of them is cautioned:
    ///
    /// - the rank-raising part of `𝒴`'s columns past the rank, `(1 −
    ///   Q₁Q₁ᴴ) 𝒴₂`, which it drops (`Q₁ᴴ 𝒴₂` alone enters `δR₁₂`), by its
    ///   largest column norm `‖𝒴_j − Q₁ 𝒱_{1:p, j}‖`, formed directly: a
    ///   difference of squared norms would cancel to rounding over `gauge_atol`
    ///   for a large tangent inside `span Q₁`;
    /// - the part of `δQ₁` along `Q`'s columns past the rank, `𝒱_ij = Q₂ᴴ 𝒴₁`
    ///   for `i ≥ p`, `j < p`: orthonormality ties it to `Q₁ᴴ δQ₂ = −𝒴₁ᴴ Q₂`,
    ///   and the pushforward sets `δQ₂` to zero.
    ///
    /// Both read only rank-deficient sectors, so a full-rank sector costs
    /// nothing more.
    pub(super) fn observing<R>(
        mut self,
        y: &BoundDynamicFusionMapSpace<R>,
        (q, q_adjoint): (&BoundDynamicFusionMapSpace<R>, bool),
    ) -> Result<Self, Error> {
        if (self.mask, self.check) != (Mask::HermT, Check::Tangent) {
            return Err(Error::Internal(
                "only the checked forward completion observes",
            ));
        }
        let (y_blocks, q_blocks) = (regions(y)?, regions(q)?);
        let find = |blocks: &[symtn_core::CoupledSectorRegion], coupled| {
            blocks
                .iter()
                .find(|b| b.coupled() == coupled)
                .map(Block::of)
        };
        let blocks = self
            .sectors
            .iter()
            .map(|&(coupled, [input, _, _])| {
                find(&y_blocks, coupled)
                    .zip(find(&q_blocks, coupled))
                    .filter(|(y, q)| {
                        // `Q` (as read) is `m × k`, `𝒴` is `m × n`, `𝒱` is `k × n`.
                        let (m, k) = if q_adjoint {
                            (q.cols, q.rows)
                        } else {
                            (q.rows, q.cols)
                        };
                        y.cols == input.cols && y.rows == m && k == input.rows
                    })
                    .map(|(y, q)| [y, q])
                    .ok_or(Error::Internal(
                        "every sector of the completion has its 𝒴 and Q blocks",
                    ))
            })
            .collect::<Result<Arc<[_]>, Error>>()?;
        self.observed = Some(Observed {
            spaces: [y.space().clone(), q.space().clone()],
            q_adjoint,
            blocks,
        });
        Ok(self)
    }

    /// The transpose toward input `slot`: `mask` from the output space back
    /// to input `slot`'s, unchecked.
    fn transposed(&self, slot: usize) -> Self {
        let (mask, swap) = match (self.mask, slot) {
            (Mask::Upper | Mask::Wide, _) => (self.mask, false),
            (Mask::Herm, 1) => (Mask::Wide, false),
            (Mask::Cols, _) => (Mask::Cols, true),
            (Mask::Herm, _) => (Mask::HermT, true),
            (Mask::HermT, _) => (Mask::Herm, true),
        };
        let mut op = Self {
            mask,
            wide: false,
            observed: None,
            check: Check::None,
            ..self.clone()
        };
        if swap {
            op.spaces.swap(0, 1);
            op.sectors = op
                .sectors
                .iter()
                .map(|&(coupled, [x, y, r])| (coupled, [y, x, r]))
                .collect();
        } else if mask == Mask::Wide {
            // The output space onto itself.
            op.spaces[0] = op.spaces[1].clone();
            op.sectors = op
                .sectors
                .iter()
                .map(|&(coupled, [_, y, r])| (coupled, [y, y, r]))
                .collect();
        }
        op
    }

    fn arity(&self) -> usize {
        2 + usize::from(self.wide) + 2 * usize::from(self.observed.is_some())
    }

    /// The op on tangents or cotangents: unchecked, observing nothing.
    fn unchecked(&self, wide: bool) -> Self {
        Self {
            wide,
            observed: None,
            check: Check::None,
            ..self.clone()
        }
    }
}

impl SymtnOp for RankMaskOp {
    const FAMILY: &'static str = RANK_MASK_FAMILY;

    fn arity(&self) -> usize {
        RankMaskOp::arity(self)
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        for space in &self.spaces {
            hasher.write_usize(space.required_len());
            hasher.write_usize(space.nout());
        }
        std::hash::Hash::hash(
            &(
                self.mask,
                self.wide,
                self.observed.as_ref().map(|observed| observed.q_adjoint),
                self.check,
            ),
            &mut HasherRef(hasher),
        );
        hasher.write(self.operation.as_bytes());
        hash_tol(hasher, self.tol);
    }

    fn same(&self, other: &Self) -> bool {
        self.spaces == other.spaces
            && self.mask == other.mask
            && self.wide == other.wide
            && self
                .observed
                .as_ref()
                .map(|observed| (&observed.spaces, observed.q_adjoint))
                == other
                    .observed
                    .as_ref()
                    .map(|observed| (&observed.spaces, observed.q_adjoint))
            && self.check == other.check
            && self.operation == other.operation
            && self.tol == other.tol
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((
            ctx.input_dtype(0)?,
            vec![SymDim::from(self.spaces[1].required_len())],
        ))
    }
}

extension_op!(RankMaskOp);

/// The executor of [`RankMaskOp`]: one pass over every sector's output
/// block.
pub(super) fn execute_rank_mask(
    op: &RankMaskOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != op.arity() {
        return Err(tenferro_tensor::Error::invalid_argument(
            RANK_MASK_FAMILY,
            "inputs",
            "the block, R, and the second or observed block of a mask that takes one",
        ));
    }
    let log = checked_log(RANK_MASK_FAMILY, op.check)?;
    with_dtype!(inputs[0].dtype(), RANK_MASK_FAMILY, |D| {
        let (x, r) = (inputs[0].as_slice::<D>()?, inputs[1].as_slice::<D>()?);
        let third = inputs.get(2).map(|x| x.as_slice::<D>()).transpose()?;
        let fourth = inputs.get(3).map(|x| x.as_slice::<D>()).transpose()?;
        let second = third.filter(|_| op.wide);
        let zero = <D as FactorScalar>::from_complex64(Complex64::ZERO);
        let mut out = vec![zero; op.spaces[1].required_len()];
        for (index, &(coupled, [input, output, r_block])) in op.sectors.iter().enumerate() {
            let p = r_block.rank(r, op.tol.rank_atol);
            let at = |i: usize, j: usize| x[input.at(i, j)].widen_complex();
            for j in 0..output.cols {
                for i in 0..output.rows {
                    let value = match op.mask {
                        Mask::Upper if i < p && j >= i => at(i, j),
                        Mask::Wide if i < p && j >= p => at(i, j),
                        Mask::Cols if j < p && j < input.cols => at(i, j),
                        Mask::Herm if i < p && j >= p => match second {
                            Some(second) => second[output.at(i, j)].widen_complex(),
                            None => continue,
                        },
                        _ if i >= p || j >= p => continue,
                        Mask::Herm if i < j => at(i, j),
                        Mask::Herm if i > j => at(j, i).conj(),
                        Mask::HermT if i < j => at(i, j) + at(j, i).conj(),
                        Mask::Herm | Mask::HermT if i == j => Complex64::new(at(i, i).re, 0.0),
                        _ => continue,
                    };
                    out[output.at(i, j)] = <D as FactorScalar>::from_complex64(value);
                }
            }
            if let Some(log) = &log {
                let mut finding = Finding::new();
                match (op.check, &op.observed, third.zip(fourth)) {
                    (Check::Tangent, Some(observed), Some((y, q))) => {
                        let blocks = observed.blocks.get(index).copied();
                        if let Some([y_block, q_block]) = blocks.filter(|_| p < input.rows) {
                            // `Q_il` as read, `m × k`.
                            let q_at = |i: usize, l: usize| {
                                if observed.q_adjoint {
                                    q[q_block.at(l, i)].widen_complex().conj()
                                } else {
                                    q[q_block.at(i, l)].widen_complex()
                                }
                            };
                            let mut largest = 0.0_f64;
                            // `δQ₁` along `Q`'s columns past the rank.
                            for j in 0..p {
                                for i in p..input.rows {
                                    largest = largest.max(at(i, j).norm());
                                }
                            }
                            // `(1 − Q₁Q₁ᴴ) 𝒴₂`, column by column.
                            for j in p..input.cols {
                                let square: f64 = (0..y_block.rows)
                                    .map(|i| {
                                        let kept: Complex64 =
                                            (0..p).map(|l| q_at(i, l) * at(l, j)).sum();
                                        (y[y_block.at(i, j)].widen_complex() - kept).norm_sqr()
                                    })
                                    .sum();
                                largest = largest.max(square.sqrt());
                            }
                            finding.gauge_residual = largest;
                        }
                    }
                    _ => {
                        // The upper triangle of `ΔR`'s rows past the rank.
                        for j in 0..input.cols {
                            for i in p..input.rows.min(j + 1) {
                                let value = at(i, j).norm();
                                finding.gauge_residual = finding.gauge_residual.max(value);
                            }
                        }
                    }
                }
                judge(
                    RANK_MASK_FAMILY,
                    log,
                    op.check,
                    &finding,
                    op.operation,
                    coupled,
                    op.tol,
                )?;
            }
        }
        payload_output(out)
    })
}

/// The rules of [`RankMaskOp`]: linear in its blocks, so its tangent is the
/// op on their tangents, and its transpose toward each block
/// [`RankMaskOp::transposed`] of the cotangent. Toward `R` both are zero:
/// `R` only sets the rank.
#[derive(Debug)]
pub(super) struct RankMaskRule;

impl SemanticLinearizeRule for RankMaskRule {
    fn family_id(&self) -> &'static str {
        RANK_MASK_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<RankMaskOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let (tangents, r) = (request.tangent_inputs(), request.primal_inputs()[1]);
        // The observed `𝒴` of a checked completion is read only to judge it.
        let second = tangents.get(2).copied().filter(|_| op.wide);
        let tangent = match (tangents[0], second) {
            (AdValue::Value(dx), Some(AdValue::Value(dw))) => {
                emit(builder, op.unchecked(true), &[dx, r, dw])?
            }
            (AdValue::Value(dx), _) => emit(builder, op.unchecked(false), &[dx, r])?,
            (AdValue::Absent, Some(AdValue::Value(dw))) => {
                emit(builder, op.transposed(1), &[dw, r])?
            }
            _ => return Ok(SemanticLinearizeResult::new([AdValue::Absent], [])),
        };
        Ok(SemanticLinearizeResult::new([AdValue::Value(tangent)], []))
    }
}

impl SemanticLinearTransposeRule for RankMaskRule {
    fn family_id(&self) -> &'static str {
        RANK_MASK_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(1)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<RankMaskOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let mut result = vec![AdValue::Absent; op.arity()];
        let AdValue::Value(delta) = request.cotangent_outputs()[0] else {
            return Ok(result.into_boxed_slice());
        };
        let r = request.primal_input_value(1)?;
        for slot in [0, 2] {
            let input = slot == 0 || op.wide;
            if input && slot < op.arity() && request.active_inputs()[slot] {
                let transposed = op.transposed(usize::from(slot == 2));
                result[slot] = AdValue::Value(emit(builder, transposed, &[delta, r])?);
            }
        }
        Ok(result.into_boxed_slice())
    }
}
