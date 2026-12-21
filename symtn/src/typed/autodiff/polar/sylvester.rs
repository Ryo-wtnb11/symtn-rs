//! `SylvesterOp`: per coupled sector, the solve of the polar factor `P`'s
//! Sylvester equation `P Y + Y P = C` (or `Y P = X`) in `P`'s eigenbasis,
//! the one equation MatrixAlgebraKit's polar rules solve (MatrixAlgebraKit
//! 0.6.12 `src/common/pullbacks.jl:15` `_sylvester(P, P, ·)`, and `ΔW / P`,
//! `src/pullbacks/polar.jl:22`, `src/pushforwards/polar.jl:6`).
//!
//! With `P = V diag(σ) Vᴴ` and `X' = Vᴴ X V`, `g_ij = [σ_i ≥ rank_atol or
//! σ_j ≥ rank_atol] / (σ_i + σ_j)`, the output `Y = V N Vᴴ` has
//!
//! - [`Solve::Plain`]: `N_ij = g_ij X'_ij` (`P Y + Y P = X`);
//! - [`Solve::Gram`]: `N_ij = g_ij (σ_i X'_ij + σ_j conj(X'_ji))`
//!   (`P Y + Y P = P X + Xᴴ P`);
//! - [`Solve::GramT`]: `N_ij = g_ij σ_i (X'_ij + conj(X'_ji))`
//!   (`P Y + Y P = P (X + Xᴴ)`), the transpose of `Gram`;
//! - [`Solve::Inverse`]: `Y = (X V) diag([σ_j ≥ rank_atol] / σ_j) Vᴴ =
//!   X P⁺` (`Y P = X` on `P`'s range), `X` on a space whose blocks have
//!   `P`'s order as columns;
//! - [`Solve::Kernel`]: `Y = (X V) diag([σ_j < rank_atol]) Vᴴ = X Π`, `Π`
//!   the projector onto `P`'s kernel, likewise.
//!
//! With the cut, the first three are the solves of `P Y + Y P = C − Π C Π`
//! with `Π Y Π = 0`; for `Gram` and `GramT`, `Π C Π = 0` identically.
//!
//! The op takes `[X, P, Vᴴ, S]`, `(Vᴴ, S)` the eigendecomposition of `P`
//! that the polar factorization computed with it (`S` dense, `σ` on its
//! diagonal), and reads `X`, `Vᴴ` and `S`. Its output is a function of
//! `(X, P)` alone, so its rules differentiate toward `X` and `P` and carry
//! nothing toward `Vᴴ` and `S`. Why not differentiate the eigenbasis (as
//! [`super::super::spectral::SpectralScaleOp`] differentiates its
//! spectrum): the eigenvectors of `P` are not differentiable at equal
//! eigenvalues, where `P`'s Sylvester solve is; the isometry input every
//! polar loop starts from has all of them equal.
//!
//! The family is closed under differentiation: its rules emit only itself,
//! `compose`, `combine` and `adjoint`. Every block keeps its coupled sector,
//! so TensorKit's `dim(c)` weights cancel and each rule is derived
//! blockwise in the metric `Re tr(A† B)`.

use num_complex::Complex64;
use symtn_dense::{DenseView, DenseViewMut};
use symtn_matrixalgebra::seam::ExecutorLease;
use symtn_operations::DenseBlockScalar;

use super::super::contract::ContractOp;
use super::super::factor::{hash_tol, regions, ByCoupled, Finding};
use super::super::spectral::Check;
use super::super::triangular::combine;
use super::super::*;

pub(in crate::typed::autodiff) const SYLVESTER_FAMILY: &str = "symtn.sylvester.v1";

/// Which solve a [`SylvesterOp`] runs (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::typed::autodiff) enum Solve {
    Plain,
    Gram,
    GramT,
    Inverse,
    /// `Y = X Π`, `Π = V diag([σ_j < rank_atol]) Vᴴ` the projector onto
    /// `P`'s kernel: what the rules toward `P` of a rank-deficient sector
    /// need, never a polar rule's own solve.
    Kernel,
}

impl Solve {
    /// Whether `X` is on `P`'s space (`Inverse` and `Kernel` act on `X`'s
    /// columns alone, so `X` may have any number of rows).
    fn square(self) -> bool {
        !matches!(self, Self::Inverse | Self::Kernel)
    }

    /// The solve of the transpose in `X`: `Plain`, `Inverse` and `Kernel`
    /// are self-adjoint, `Gram` and `GramT` each other's transpose.
    fn transposed(self) -> Self {
        match self {
            Self::Gram => Self::GramT,
            Self::GramT => Self::Gram,
            other => other,
        }
    }
}

/// One coupled sector: `X`'s block (`rows × cols` from `x`) and `P`'s (`n ×
/// n` from `p`, `n = cols`), shared by `Vᴴ` and `S`.
#[derive(Clone, Copy, Debug)]
struct Block {
    coupled: crate::sector::SectorId,
    x: usize,
    rows: usize,
    cols: usize,
    p: usize,
}

/// The products and adjoint the rules emit, with `X` the op's input and
/// output space and `P` the factor's: `P·X → X`, `X·P → X`, `Xᴴ·P → X`,
/// `X·Xᴴ → P`, `Xᴴ·X → P` and `X·X → P`, and `Xᴴ` on `X`'s space. An
/// [`Solve::Inverse`] or [`Solve::Kernel`] op, on a rectangular `X`, has
/// only `X·P` and `Xᴴ·X`.
#[derive(Debug)]
struct Products {
    x_p: ContractOp,
    xh_x: ContractOp,
    /// `[P·X, Xᴴ·P, X·Xᴴ, X·X]` and the adjoint, on `X = P`'s space only.
    square: Option<([ContractOp; 4], AdjointOp)>,
}

impl Products {
    fn key(&self, hasher: &mut dyn Hasher) {
        SymtnOp::key(&self.x_p, hasher);
        SymtnOp::key(&self.xh_x, hasher);
        hasher.write_u8(u8::from(self.square.is_some()));
        if let Some((products, adjoint)) = &self.square {
            for product in products {
                SymtnOp::key(product, hasher);
            }
            SymtnOp::key(adjoint, hasher);
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.x_p.same(&other.x_p)
            && self.xh_x.same(&other.xh_x)
            && match (&self.square, &other.square) {
                (Some((lhs, lhs_adjoint)), Some((rhs, rhs_adjoint))) => {
                    lhs.iter().zip(rhs).all(|(lhs, rhs)| lhs.same(rhs))
                        && lhs_adjoint.same(rhs_adjoint)
                }
                (None, None) => true,
                _ => false,
            }
    }

    /// The square products, which every solve but `Inverse` has.
    fn square(&self) -> Result<&([ContractOp; 4], AdjointOp), SemanticAdError> {
        self.square
            .as_ref()
            .ok_or_else(|| rule_error("a square Sylvester solve has the square products"))
    }
}

/// `solve` of a payload `X` given `P`'s eigendecomposition, for the
/// factorization `operation` under `tol` (see the module documentation).
#[derive(Clone, Debug)]
pub(in crate::typed::autodiff) struct SylvesterOp {
    runtime: Runtime,
    blocks: Arc<[Block]>,
    len: usize,
    products: Arc<Products>,
    solve: Solve,
    check: Check,
    operation: &'static str,
    tol: FactorizationAdTol,
}

impl SylvesterOp {
    /// `solve` on payloads on `x` of `runtime`'s tensors with scalar `D`,
    /// `P`, `Vᴴ` and `S` on `p`. Every solve but `Inverse` and `Kernel` has
    /// `x = p`; those need each block of `x` to have its sector's `P` order
    /// as columns. The caller guarantees that the `Vᴴ` and `S` it passes are
    /// the eigendecomposition of the `P` it passes: only the polar rules
    /// construct this op.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<R, D>(
        runtime: &Runtime,
        x: &BoundDynamicFusionMapSpace<R>,
        p: &BoundDynamicFusionMapSpace<R>,
        solve: Solve,
        check: Check,
        operation: &'static str,
        tol: FactorizationAdTol,
    ) -> Result<Self, Error>
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
        D: TensorScalar,
    {
        let square = solve.square();
        if square && x.space() != p.space() {
            return Err(Error::Internal(
                "a square Sylvester solve reads X on P's space",
            ));
        }
        let p_regions = regions(p)?;
        let p_regions = ByCoupled::new(&p_regions);
        let mut blocks = Vec::new();
        for region in regions(x)?.iter() {
            let Some(partner) = p_regions.get(region.coupled()) else {
                if region.range().is_empty() {
                    continue;
                }
                return Err(Error::Internal("every block of a Sylvester solve has P's"));
            };
            if partner.rows() != partner.cols() || partner.rows() != region.cols() {
                return Err(Error::Internal(
                    "a Sylvester solve's blocks have P's order as columns",
                ));
            }
            blocks.push(Block {
                coupled: region.coupled(),
                x: region.range().start,
                rows: region.rows(),
                cols: region.cols(),
                p: partner.range().start,
            });
        }
        let compose = |operands: [(&BoundDynamicFusionMapSpace<R>, bool); 2], target| {
            ContractOp::compose::<R, D>(runtime, operands, target)
        };
        let square = if square {
            let adjoint = <R::Mode as TypedAdjointSpace<R>>::lazy_adjoint(EXEC, x)
                .map_err(|error| Error::Autodiff(error.to_string()))?;
            if adjoint.logical().space() != x.space() {
                return Err(Error::Internal("P's space is its own adjoint"));
            }
            let adjoint = AdjointOp {
                parent: adjoint.parent().space().clone(),
                adjoint: adjoint.logical().space().clone(),
            };
            Some((
                [
                    compose([(p, false), (x, false)], x),
                    compose([(x, true), (p, false)], x),
                    compose([(x, false), (x, true)], p),
                    compose([(x, false), (x, false)], p),
                ],
                adjoint,
            ))
        } else {
            None
        };
        let products = Products {
            x_p: compose([(x, false), (p, false)], x),
            xh_x: compose([(x, true), (x, false)], p),
            square,
        };
        Ok(Self {
            runtime: runtime.clone(),
            blocks: blocks.into(),
            len: x.space().required_len(),
            products: Arc::new(products),
            solve,
            check,
            operation,
            tol,
        })
    }

    /// This op's `solve`, unchecked: what its rules emit.
    fn with(&self, solve: Solve) -> Self {
        Self {
            solve,
            check: Check::None,
            ..self.clone()
        }
    }
}

impl SymtnOp for SylvesterOp {
    const FAMILY: &'static str = SYLVESTER_FAMILY;

    fn arity(&self) -> usize {
        4
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.products.key(hasher);
        std::hash::Hash::hash(&self.solve, &mut HasherRef(hasher));
        std::hash::Hash::hash(&self.check, &mut HasherRef(hasher));
        hasher.write(self.operation.as_bytes());
        hash_tol(hasher, self.tol);
    }

    fn same(&self, other: &Self) -> bool {
        self.runtime.same_runtime(&other.runtime)
            && self.products.same(&other.products)
            && self.solve == other.solve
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

extension_op!(SylvesterOp);

/// The four flag combinations of [`product`], by `2 a_adjoint + b_adjoint`.
fn product_configs() -> [symtn_dense::DenseDotConfig; 4] {
    [(false, false), (false, true), (true, false), (true, true)].map(|(a, b)| {
        symtn_dense::DenseDotConfig::new(
            vec![usize::from(!a)],
            vec![usize::from(b)],
            Vec::new(),
            Vec::new(),
        )
        .with_conjugation(a, b)
    })
}

/// `op(a) · op(b)` into `dst` for column-major blocks `a` (`[rows, cols]`)
/// and `b`, `op` the adjoint where flagged, one `dot_general` with every
/// operand view over its own block; `dst` (zero on entry) is left as it is
/// when the product is empty.
fn product<D: TensorScalar + DenseBlockScalar>(
    engine: &mut dyn tenferro_tensor::Engine,
    executor: &mut (dyn symtn_dense::DenseExecutor + Send),
    configs: &[symtn_dense::DenseDotConfig; 4],
    (a, [a_rows, a_cols], a_adjoint): (&[D], [usize; 2], bool),
    (b, [b_rows, b_cols], b_adjoint): (&[D], [usize; 2], bool),
    dst: &mut [D],
) -> Result<(), symtn_dense::DenseError> {
    let (rows, inner) = if a_adjoint {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let cols = if b_adjoint { b_rows } else { b_cols };
    if rows == 0 || cols == 0 || inner == 0 {
        return Ok(());
    }
    let config = &configs[2 * usize::from(a_adjoint) + usize::from(b_adjoint)];
    let (a_shape, a_strides) = ([a_rows, a_cols], [1, a_rows]);
    let (b_shape, b_strides) = ([b_rows, b_cols], [1, b_rows]);
    let (dst_shape, dst_strides) = ([rows, cols], [1, rows]);
    let lhs = D::dense_read(DenseView::new(a, &a_shape, &a_strides, 0)?);
    let rhs = D::dense_read(DenseView::new(b, &b_shape, &b_strides, 0)?);
    let dst = D::dense_write(DenseViewMut::new(dst, &dst_shape, &dst_strides, 0)?);
    executor.dot_general_into(engine, dst, lhs, rhs, config)
}

/// The executor of [`SylvesterOp`]: per sector `Vᴴ·X`, `·V`, one elementwise
/// pass, `V·N` and `·Vᴴ` (`Inverse`, `Kernel`: `X·V`, a column scale and
/// `·Vᴴ`), `V` read as `Vᴴ`'s adjoint by the product's conjugation flag, on
/// one dense lease. `P` is not read. A checked op measures the component
/// its solve drops past the rank (on entries it reads) and judges it per
/// sector: a cotangent's refused under `Strict` and cautioned under
/// `Broadened`, a tangent's cautioned.
pub(in crate::typed::autodiff) fn execute_sylvester(
    op: &SylvesterOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let fail = failure(SYLVESTER_FAMILY);
    let [x, _, vh, s] = exact(SYLVESTER_FAMILY, inputs)?;
    // A refusal or caution belongs to the session whose derivative call
    // runs; outside one it would be lost, so a checked op does not run.
    let log = match op.check {
        Check::None => None,
        Check::Cotangent | Check::Tangent => Some(active_log().ok_or_else(|| {
            fail(&"a checked Sylvester solve runs only inside AdSession::grad, vjp or jvp")
        })?),
    };
    let configs = product_configs();
    super::super::super::factorize::RuntimeDense(&op.runtime).run(|executor| {
        with_dtype!(x.dtype(), SYLVESTER_FAMILY, |D| {
            let (x, vh, s) = (x.as_slice::<D>()?, vh.as_slice::<D>()?, s.as_slice::<D>()?);
            let zero = <D as FactorScalar>::from_complex64(Complex64::ZERO);
            let mut out = vec![zero; op.len];
            // Scratch: `X·V` (`Inverse`, `Kernel`), or `Vᴴ·X` then `N`, and
            // `X'` then `V·N`.
            let square = op.solve.square();
            let mut first = vec![zero; op.len];
            let mut second = vec![zero; if square { op.len } else { 0 }];
            let mut sigma = Vec::new();
            macro_rules! gemm {
                ($a:expr, $b:expr, $dst:expr) => {
                    product(engine, &mut *executor, &configs, $a, $b, $dst)
                        .map_err(|error| fail(&error))?
                };
            }
            let atol = op.tol.rank_atol;
            for &Block {
                coupled,
                x: start,
                rows,
                cols: n,
                p,
            } in op.blocks.iter()
            {
                sigma.clear();
                sigma.extend((0..n).map(|i| s[p + i * (n + 1)].widen_complex().re));
                let (vh, x) = (&vh[p..p + n * n], &x[start..start + rows * n]);
                let range = start..start + rows * n;
                let (first, out) = (&mut first[range.clone()], &mut out[range.clone()]);
                let mut residual = 0.0_f64;
                let checked = log.is_some();
                if !square {
                    let kernel = op.solve == Solve::Kernel;
                    // `X Π` is exactly zero on a full-rank sector; `S` carries
                    // no derivative, so skipping its products changes no rule.
                    if kernel && sigma.iter().all(|&value| value >= atol) {
                        continue;
                    }
                    gemm!((x, [rows, n], false), (vh, [n, n], true), first);
                    for (j, column) in first.chunks_mut(rows.max(1)).enumerate().take(n) {
                        let inside = sigma[j] >= atol;
                        if inside && !kernel {
                            let scale = <D as FactorScalar>::from_real(sigma[j].recip());
                            column.iter_mut().for_each(|value| *value *= scale);
                            continue;
                        }
                        if !inside && kernel {
                            continue;
                        }
                        if checked && !kernel {
                            for value in column.iter() {
                                residual = residual.max(value.widen_complex().norm());
                            }
                        }
                        column.iter_mut().for_each(|value| *value = zero);
                    }
                    gemm!((first, [rows, n], false), (vh, [n, n], false), out);
                } else {
                    let second = &mut second[range];
                    gemm!((vh, [n, n], false), (x, [n, n], false), first);
                    gemm!((first, [n, n], false), (vh, [n, n], true), second);
                    for j in 0..n {
                        for i in 0..n {
                            let at = i + j * n;
                            let (value, mirror) = (second[at], second[j + i * n].adjoint());
                            let (left, right) = (sigma[i], sigma[j]);
                            if left < atol && right < atol {
                                if checked {
                                    let dropped = match op.solve {
                                        Solve::GramT => (value + mirror).widen_complex() * 0.5,
                                        _ => value.widen_complex(),
                                    };
                                    residual = residual.max(dropped.norm());
                                }
                                first[at] = zero;
                                continue;
                            }
                            let sum = left + right;
                            let g = if sum > 0.0 { sum.recip() } else { 0.0 };
                            let real = |x: f64| <D as FactorScalar>::from_real(x);
                            first[at] = match op.solve {
                                Solve::Plain => value * real(g),
                                Solve::Gram => value * real(g * left) + mirror * real(g * right),
                                _ => (value + mirror) * real(g * left),
                            };
                        }
                    }
                    gemm!((vh, [n, n], true), (first, [n, n], false), second);
                    gemm!((second, [n, n], false), (vh, [n, n], false), out);
                }
                if let Some(log) = &log {
                    let mut finding = Finding::new();
                    finding.gauge_residual = residual;
                    match op.check {
                        Check::Cotangent => {
                            finding.judge(SYLVESTER_FAMILY, op.operation, coupled, op.tol, log)?
                        }
                        Check::Tangent => finding.caution(op.operation, coupled, op.tol, log),
                        Check::None => {}
                    }
                }
            }
            payload_output(out)
        })
    })
}

/// A derivative toward or from the hidden eigenbasis `(Vᴴ, S)` of a polar
/// factor, which only `P` carries: an invariant violation of `family`'s
/// rule `role`, recorded on the running call's log as [`Error::Internal`].
pub(super) fn eigenbasis_derivative(
    family_id: &'static str,
    role: SemanticAdRuleRole,
) -> SemanticAdError {
    const MESSAGE: &str = "a polar factor's eigenbasis carries no derivative";
    if let Some(log) = active_log() {
        log.fail(Error::Internal(MESSAGE));
    }
    SemanticAdError::Invariant {
        family_id,
        role,
        message: MESSAGE.into(),
    }
}

/// Records `solve` of `x` with `P` = `p` and its eigendecomposition `(vh,
/// s)`, for tests of the op itself.
#[cfg(test)]
pub(in crate::typed::autodiff) fn sylvester<R, D>(
    engines: &mut Engines<'_>,
    [x, p, vh, s]: [&TensorMap<R, D, Tracked>; 4],
    solve: Solve,
    tol: FactorizationAdTol,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
{
    let op = SylvesterOp::new::<R, D>(
        &x.runtime,
        x.logical_space(),
        p.logical_space(),
        solve,
        Check::None,
        "left_polar",
        tol,
    )?;
    let inputs = [payload(x)?, payload(p)?, payload(vh)?, payload(s)?];
    let value = record(engines, Arc::new(op), &inputs)?;
    Ok(x.published(x.logical_space().clone(), Tracked { value }))
}

/// A typed failure while this family's rules build their ops.
fn rule_error(message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: SYLVESTER_FAMILY,
        role: SemanticAdRuleRole::Linearize,
        message: message.into(),
    }
}

/// The rules of [`SylvesterOp`], with `S` the op, `Y` its output, `δP` a
/// tangent of `P`, `Λ` a cotangent of `Y`, `P⁺ = Inverse`, `Π = Kernel`, and
/// `P⁺·`, `Π·` from the left through the adjoint on `P`'s space. Toward `X`
/// the tangent is `S(δX)` and the cotangent `Sᵀ(Λ)` ([`Solve::transposed`]).
/// Toward `P` they differentiate the solve on the manifold of `P`'s rank,
/// where the cut stays put but `P`'s kernel moves, `δΠ = −(P⁺ δP Π + Π δP
/// P⁺)` and `δP⁺ = −P⁺ δP P⁺ + P⁺² δP Π + Π δP P⁺²` (MatrixAlgebraKit has
/// no second-order rule to follow, and no rank cut):
///
/// | Solve | tangent toward `P` |
/// |---|---|
/// | `Plain` | `Plain(−δP Y − Y δP + P⁺ δP Π X Π + Π X Π δP P⁺) + 𝒩` |
/// | `Gram` | `Plain(δP D + Dᴴ δP) + 𝒩`, `D = X − Y` |
/// | `GramT` | `Plain(δP E − Y δP) + 𝒩`, `E = X + Xᴴ − Y` |
/// | `Inverse` | `−Y δP P⁺ + Y P⁺ δP Π + X Π δP P⁺²` |
/// | `Kernel` | `−X P⁺ δP Π − X Π δP P⁺` |
///
/// with `𝒩 = Π (δP P⁺ Y + Y P⁺ δP) Π` the motion of `Y`'s zero block on
/// `P`'s kernel, which vanishes with a full-rank sector. `Gram`'s `Y` is
/// Hermitian, which its row uses (`Xᴴ − Y = Dᴴ`). The cotangent toward `P`
/// of each term `F(A δP B)`, `F` self-adjoint, is `Aᴴ F(Λ) Bᴴ`. The rules
/// are derived for a rank-preserving `δP` (`Π δP Π = 0`), the only kind
/// the polar rules supply (`Gram`'s tangent of `P` is zero on that block);
/// along a component there, which would raise the rank, the solve is not
/// differentiable. Nothing flows toward `Vᴴ` or `S`:
/// a tangent of either is an invariant violation, since the op is a
/// function of `(X, P)`. Every term is this op, `compose`, `combine` or
/// `adjoint`, so the family is closed under differentiation.
#[derive(Debug)]
pub(in crate::typed::autodiff) struct SylvesterRule;

/// What the rules of one [`SylvesterOp`] emit, with `P`'s `[P, Vᴴ, S]`.
struct Emit<'a> {
    op: &'a SylvesterOp,
    eigen: [ProgramValue; 3],
}

impl Emit<'_> {
    /// `solve` of `x`, unchecked.
    fn solve(
        &self,
        builder: &mut SemanticProgramBuilder,
        solve: Solve,
        x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let [p, vh, s] = self.eigen;
        emit(builder, self.op.with(solve), &[x, p, vh, s])
    }

    /// `Σ c_k x_k`.
    fn sum(
        &self,
        builder: &mut SemanticProgramBuilder,
        terms: &[(f64, ProgramValue)],
    ) -> Result<ProgramValue, SemanticAdError> {
        let (mut total, rest) = match terms {
            [(c, x)] => return emit(builder, combine(*c, None), &[*x]),
            [(a, x), (b, y), rest @ ..] => (emit(builder, combine(*a, Some(*b)), &[*x, *y])?, rest),
            [] => return Err(rule_error("a sum has a term")),
        };
        for &(c, x) in rest {
            total = emit(builder, combine(1.0, Some(c)), &[total, x])?;
        }
        Ok(total)
    }

    fn product(
        &self,
        builder: &mut SemanticProgramBuilder,
        product: &ContractOp,
        operands: [ProgramValue; 2],
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, product.clone(), &operands)
    }

    fn adjoint(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let (_, adjoint) = self.op.products.square()?;
        emit(builder, adjoint.clone(), &[x])
    }

    /// `P⁺ x` on `P`'s space.
    fn inverse_left(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let xh = self.adjoint(builder, x)?;
        let solved = self.solve(builder, Solve::Inverse, xh)?;
        self.adjoint(builder, solved)
    }

    /// `Π x Π` on `P`'s space.
    fn kernel_block(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let right = self.solve(builder, Solve::Kernel, x)?;
        let flipped = self.adjoint(builder, right)?;
        let both = self.solve(builder, Solve::Kernel, flipped)?;
        self.adjoint(builder, both)
    }

    /// `X + Xᴴ − Y` (`GramT`) or `X − Y` (`Gram`).
    fn residual(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
        y: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if self.op.solve != Solve::GramT {
            return self.sum(builder, &[(1.0, x), (-1.0, y)]);
        }
        let xh = self.adjoint(builder, x)?;
        self.sum(builder, &[(1.0, x), (1.0, xh), (-1.0, y)])
    }

    /// The tangent toward `P` along `dp` (see [`SylvesterRule`]).
    fn toward_p(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
        y: ProgramValue,
        dp: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let products = &self.op.products;
        let x_p = &products.x_p;
        match self.op.solve {
            Solve::Inverse => {
                let y_dp = self.product(builder, x_p, [y, dp])?;
                let first = self.solve(builder, Solve::Inverse, y_dp)?;
                let yi = self.solve(builder, Solve::Inverse, y)?;
                let yi_dp = self.product(builder, x_p, [yi, dp])?;
                let second = self.solve(builder, Solve::Kernel, yi_dp)?;
                let xk = self.solve(builder, Solve::Kernel, x)?;
                let xk_dp = self.product(builder, x_p, [xk, dp])?;
                let once = self.solve(builder, Solve::Inverse, xk_dp)?;
                let third = self.solve(builder, Solve::Inverse, once)?;
                self.sum(builder, &[(-1.0, first), (1.0, second), (1.0, third)])
            }
            Solve::Kernel => {
                let xi = self.solve(builder, Solve::Inverse, x)?;
                let xi_dp = self.product(builder, x_p, [xi, dp])?;
                let first = self.solve(builder, Solve::Kernel, xi_dp)?;
                let y_dp = self.product(builder, x_p, [y, dp])?;
                let second = self.solve(builder, Solve::Inverse, y_dp)?;
                self.sum(builder, &[(-1.0, first), (-1.0, second)])
            }
            solve => {
                let ([p_x, xh_p, ..], _) = products.square()?;
                let terms = match solve {
                    Solve::Plain => {
                        let left = self.product(builder, p_x, [dp, y])?;
                        let right = self.product(builder, x_p, [y, dp])?;
                        let block = self.kernel_block(builder, x)?;
                        let dp_block = self.product(builder, p_x, [dp, block])?;
                        let moved_left = self.inverse_left(builder, dp_block)?;
                        let block_dp = self.product(builder, x_p, [block, dp])?;
                        let moved_right = self.solve(builder, Solve::Inverse, block_dp)?;
                        vec![
                            (-1.0, left),
                            (-1.0, right),
                            (1.0, moved_left),
                            (1.0, moved_right),
                        ]
                    }
                    Solve::Gram => {
                        let d = self.residual(builder, x, y)?;
                        let left = self.product(builder, p_x, [dp, d])?;
                        let right = self.product(builder, xh_p, [d, dp])?;
                        vec![(1.0, left), (1.0, right)]
                    }
                    _ => {
                        let e = self.residual(builder, x, y)?;
                        let left = self.product(builder, p_x, [dp, e])?;
                        let right = self.product(builder, x_p, [y, dp])?;
                        vec![(1.0, left), (-1.0, right)]
                    }
                };
                let summed = self.sum(builder, &terms)?;
                let solved = self.solve(builder, Solve::Plain, summed)?;
                let yl = self.inverse_left(builder, y)?;
                let dp_yl = self.product(builder, p_x, [dp, yl])?;
                let yr = self.solve(builder, Solve::Inverse, y)?;
                let yr_dp = self.product(builder, x_p, [yr, dp])?;
                let moved = self.sum(builder, &[(1.0, dp_yl), (1.0, yr_dp)])?;
                let block = self.kernel_block(builder, moved)?;
                self.sum(builder, &[(1.0, solved), (1.0, block)])
            }
        }
    }

    /// The cotangent toward `P` of `lambda` (see [`SylvesterRule`]).
    fn toward_p_transposed(
        &self,
        builder: &mut SemanticProgramBuilder,
        x: ProgramValue,
        y: ProgramValue,
        lambda: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let products = &self.op.products;
        let xh_x = &products.xh_x;
        match self.op.solve {
            Solve::Inverse => {
                let li = self.solve(builder, Solve::Inverse, lambda)?;
                let first = self.product(builder, xh_x, [y, li])?;
                let yi = self.solve(builder, Solve::Inverse, y)?;
                let lk = self.solve(builder, Solve::Kernel, lambda)?;
                let second = self.product(builder, xh_x, [yi, lk])?;
                let xk = self.solve(builder, Solve::Kernel, x)?;
                let lii = self.solve(builder, Solve::Inverse, li)?;
                let third = self.product(builder, xh_x, [xk, lii])?;
                self.sum(builder, &[(-1.0, first), (1.0, second), (1.0, third)])
            }
            Solve::Kernel => {
                let xi = self.solve(builder, Solve::Inverse, x)?;
                let lk = self.solve(builder, Solve::Kernel, lambda)?;
                let first = self.product(builder, xh_x, [xi, lk])?;
                let li = self.solve(builder, Solve::Inverse, lambda)?;
                let second = self.product(builder, xh_x, [y, li])?;
                self.sum(builder, &[(-1.0, first), (-1.0, second)])
            }
            solve => {
                let ([_, _, x_xh, x_x], _) = products.square()?;
                let z = self.solve(builder, Solve::Plain, lambda)?;
                let mut terms = match solve {
                    Solve::Gram => {
                        let d = self.residual(builder, x, y)?;
                        let left = self.product(builder, x_xh, [z, d])?;
                        let right = self.product(builder, x_x, [d, z])?;
                        vec![(1.0, left), (1.0, right)]
                    }
                    Solve::GramT => {
                        let e = self.residual(builder, x, y)?;
                        let left = self.product(builder, x_xh, [z, e])?;
                        let right = self.product(builder, xh_x, [y, z])?;
                        vec![(1.0, left), (-1.0, right)]
                    }
                    _ => {
                        let left = self.product(builder, x_xh, [z, y])?;
                        let right = self.product(builder, xh_x, [y, z])?;
                        let block = self.kernel_block(builder, x)?;
                        let z_block = self.product(builder, x_xh, [z, block])?;
                        let moved_left = self.inverse_left(builder, z_block)?;
                        let block_z = self.product(builder, xh_x, [block, z])?;
                        let moved_right = self.solve(builder, Solve::Inverse, block_z)?;
                        vec![
                            (-1.0, left),
                            (-1.0, right),
                            (1.0, moved_left),
                            (1.0, moved_right),
                        ]
                    }
                };
                let w = self.kernel_block(builder, lambda)?;
                let yl = self.inverse_left(builder, y)?;
                terms.push((1.0, self.product(builder, x_xh, [w, yl])?));
                let yr = self.solve(builder, Solve::Inverse, y)?;
                terms.push((1.0, self.product(builder, xh_x, [yr, w])?));
                self.sum(builder, &terms)
            }
        }
    }
}

impl SemanticLinearizeRule for SylvesterRule {
    fn family_id(&self) -> &'static str {
        SYLVESTER_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<SylvesterOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let tangents = request.tangent_inputs();
        if tangents[2..]
            .iter()
            .any(|tangent| matches!(tangent, AdValue::Value(_)))
        {
            return Err(eigenbasis_derivative(
                SYLVESTER_FAMILY,
                SemanticAdRuleRole::Linearize,
            ));
        }
        let primal = request.primal_inputs();
        let rules = Emit {
            op,
            eigen: [primal[1], primal[2], primal[3]],
        };
        let mut terms = Vec::new();
        if let AdValue::Value(dx) = tangents[0] {
            terms.push(rules.solve(builder, op.solve, dx)?);
        }
        if let AdValue::Value(dp) = tangents[1] {
            let y = request.primal_outputs()[0];
            terms.push(rules.toward_p(builder, primal[0], y, dp)?);
        }
        Ok(SemanticLinearizeResult::new([sum(builder, terms)?], []))
    }
}

impl SemanticLinearTransposeRule for SylvesterRule {
    fn family_id(&self) -> &'static str {
        SYLVESTER_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs().with_output(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<SylvesterOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let mut result = vec![AdValue::Absent; 4];
        let AdValue::Value(lambda) = request.cotangent_outputs()[0] else {
            return Ok(result.into_boxed_slice());
        };
        let active = request.active_inputs();
        let [p, vh, s] = [1, 2, 3].map(|slot| request.primal_input_value(slot));
        let rules = Emit {
            op,
            eigen: [p?, vh?, s?],
        };
        if active[0] {
            result[0] = AdValue::Value(rules.solve(builder, op.solve.transposed(), lambda)?);
        }
        if active[1] {
            let x = request.primal_input_value(0)?;
            let y = request.primal_output_value(0)?;
            result[1] = AdValue::Value(rules.toward_p_transposed(builder, x, y, lambda)?);
        }
        Ok(result.into_boxed_slice())
    }
}
