//! Tracked tensors: reverse- and forward-mode automatic differentiation on
//! tenferro's eager AD (feature `autodiff`).
//!
//! A tracked tensor keeps its symtn structure and holds its reduced-block
//! payload as one rank-1 tenferro eager value. Each tracked operation is a
//! tenferro extension op whose executor calls the operation's untracked Host
//! kernel, so a tracked and an untracked call compute the same values; symtn
//! owns every derivative rule.
//!
//! **Cotangent convention.** Cotangents and gradients of a tracked tensor are
//! TensorKit's: `dL = Re inner(Δ, δx)` with the dimension-weighted
//! [`TensorMap::inner`], `Σ_c dim(c) · Σ conj(Δ_c) δx_c`. On the flat payload
//! that is `W Δ` in tenferro's Euclidean metric, `W = diag(dim(c))`, so every
//! rule here is written in the TensorKit metric and a rule that crosses to a
//! tenferro scalar (`inner`, and a payload scaled by a tracked scalar) carries
//! `W` itself. No rule applies a core tenferro operation to a payload whose
//! transpose would need `W`: a payload is scaled by a tracked scalar only
//! through `symtn.scale_by.v1`, whose transpose toward the scalar is the
//! weighted `inner`.
//!
//! **One engine id per runtime.** tenferro installs one extension module per
//! family, bound to one engine id, so an [`AdRuntime`] serves the engines of
//! the first id it sees and refuses any other.

use std::any::Any;
use std::hash::Hasher;
use std::sync::Mutex;

use tenferro_ad::extension::{apply_eager, ExtensionOp};
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
    SemanticPrimalVjpRequest, SemanticPrimalVjpRule,
};
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, ProgramValue, SemanticProgramBuilder};
use tenferro_runtime::{DType, DimExpr, EngineId, ExecutionEngine, SymDim, Tensor, TensorRead};

use super::linear_ops::host_combine;
use super::numeric::{for_each_trace_diagonal, weighted_trace};
use super::reduction_ops::{host_dense_norm, host_weighted_inner, rank0_value, run_cached_dim};
use super::storage::sealed;
use super::*;

const COMBINE_FAMILY: &str = "symtn.combine.v1";
const INNER_FAMILY: &str = "symtn.inner.v1";
const SCALE_BY_FAMILY: &str = "symtn.scale_by.v1";
const ADJOINT_FAMILY: &str = "symtn.adjoint.v1";
const NORM_FAMILY: &str = "symtn.norm.v1";
const TR_FAMILY: &str = "symtn.tr.v1";
const TRACE_IDENTITY_FAMILY: &str = "symtn.trace_identity.v1";
const SCALAR_FAMILY: &str = "symtn.scalar.v1";
const TREE_TRANSFORM_FAMILY: &str = "symtn.tree_transform.v1";
const SCALE_BLOCKS_FAMILY: &str = "symtn.scale_blocks.v1";

/// Owns the eager AD engine and symtn's derivative rules; tracked tensors
/// are made and differentiated in its [`AdSession`]s.
///
/// Cotangents and gradients follow TensorKit's dimension-weighted inner
/// product ([`TensorMap::inner`]), so a gradient is the TensorKit gradient
/// for every category.
///
/// ```
/// use std::sync::Arc;
/// use symtn::sector::{U1FusionRule, U1Irrep};
/// use symtn::typed::{AdRuntime, Error, GradedSpace, Runtime, TensorMap};
///
/// let engine = &mut symtn::typed::CpuEngine::serial();
/// let runtime = Runtime::new();
/// let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)])?;
/// let x: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, &runtime, [&v], [&v], 1)?;
/// let ad = AdRuntime::new()?;
/// let grad = ad.session(engine, |s| {
///     let tracked = s.variable(&x)?;
///     let y = tracked.scale(s, 3.0)?;
///     let loss = y.inner(s, &y)?;
///     let grad = s.grad(&loss, &tracked)?; // tracked: it differentiates again
///     s.value(&grad)
/// })?;
/// // d/dx <3x, 3x> = 18 x
/// let expected = x.scale(engine, 18.0)?;
/// for (g, e) in grad.dense_data()?.iter().zip(expected.dense_data()?) {
///     assert!((g - e).abs() < 1e-12);
/// }
/// # Ok::<(), Error>(())
/// ```
pub struct AdRuntime {
    eager: Arc<EagerRuntime>,
    /// The engine kind the extension modules are installed for.
    installed: Mutex<Option<EngineId>>,
}

impl std::fmt::Debug for AdRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdRuntime").finish_non_exhaustive()
    }
}

impl AdRuntime {
    /// A runtime with symtn's derivative rules registered.
    ///
    /// # Errors
    ///
    /// [`Error::Autodiff`] when tenferro refuses the rules or the runtime.
    pub fn new() -> Result<Self, Error> {
        let rules = rules().map_err(ad_error)?;
        let Ok(ad) = AdContext::builder()
            .with_semantic_extension_rules(rules)
            .map_err(ad_error)?
            .build();
        Ok(Self {
            eager: EagerRuntime::with_ad_context(&ad).map_err(ad_error)?,
            installed: Mutex::new(None),
        })
    }

    /// Runs `f` in a session on `engine`: every tracked operation of `f`
    /// takes the session as its execution context, and untracked operands
    /// in it run on `engine`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `engine`'s runtime engine id differs
    /// from the one this runtime first ran on (one engine id per
    /// `AdRuntime`); [`Error::Autodiff`] when the engine cannot run tracked
    /// operations; and `f`'s own error.
    pub fn session<T, E: From<Error>>(
        &self,
        engine: &mut CpuEngine,
        f: impl FnOnce(&mut AdSession<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        self.install(engine)?;
        f(&mut AdSession {
            runtime: self,
            engine,
            state: SessionState::default(),
        })
    }

    /// Installs the extension modules for `engine`'s kind once.
    fn install(&self, engine: &mut CpuEngine) -> Result<(), Error> {
        let id = ExecutionEngine::target(&*engine).engine_id().clone();
        let mut installed = self
            .installed
            .lock()
            .map_err(|_| Error::Internal("the AD module lock is poisoned"))?;
        match installed.as_ref() {
            Some(current) if *current == id => return Ok(()),
            // Why refuse: installing for a second id replaces the module of
            // the first, which would silently stop serving its engines.
            Some(_) => {
                return Err(Error::InvalidArgument(
                    "an AdRuntime serves one engine id; this engine has another, so use \
                     another AdRuntime for it"
                        .into(),
                ))
            }
            None => {}
        }
        self.eager
            .with_eager_session(engine, |_| Ok::<_, tenferro_ad::Error>(()))
            .map_err(ad_error)?;
        install_modules(&self.eager, &id)?;
        *installed = Some(id);
        Ok(())
    }
}

/// One engine borrowed for tracked computation ([`AdRuntime::session`]).
///
/// It is an [`ExecContext`]: tracked operations record through it, and
/// untracked ones run on its engine.
pub struct AdSession<'a> {
    runtime: &'a AdRuntime,
    engine: &'a mut CpuEngine,
    state: SessionState,
}

/// What a session's tracked operations read and record beyond their
/// payloads: the factorization tolerances set on it, and the log its
/// pullbacks write.
#[derive(Debug, Default)]
pub(crate) struct SessionState {
    factorization_tol: Option<FactorizationAdTol>,
    log: Arc<Mutex<AdLog>>,
}

/// The session's record of what its pullbacks reported: the cautions, and
/// the typed error of the last failed executor, which tenferro carries
/// only as text.
#[derive(Debug, Default)]
struct AdLog {
    cautions: Vec<Caution>,
    failure: Option<Error>,
}

impl AdLog {
    /// Records `caution`, merged with the one already kept for its
    /// operation and sector so a session keeps at most one per pair, the
    /// worst: the larger gauge residual, the smaller gap, and the `ε` of the
    /// record with the larger residual (the later one on a tie).
    fn caution(&mut self, caution: Caution) {
        let Some(kept) = self
            .cautions
            .iter_mut()
            .find(|kept| (kept.operation, kept.sector) == (caution.operation, caution.sector))
        else {
            self.cautions.push(caution);
            return;
        };
        if caution.gauge_residual >= kept.gauge_residual {
            kept.gauge_residual = caution.gauge_residual;
            kept.epsilon = caution.epsilon;
        }
        kept.smallest_gap = kept.smallest_gap.min(caution.smallest_gap);
    }
}

/// A shared handle on a session's [`AdLog`].
#[derive(Clone, Debug, Default)]
struct LogHandle(Arc<Mutex<AdLog>>);

// Why the log reaches executors and rules through the running thread and
// not through the ops: tenferro caches a derivative program per
// `EagerRuntime` (one per `AdRuntime`, shared by its sessions), keyed by op
// equality, so a log inside an op would be the first session's in every
// later session that hits the cache. Keying the ops by session would
// defeat that cache instead. tenferro runs a CPU engine's extension
// executors and rules synchronously on the thread of the `grad`, `vjp` or
// `jvp` call, which installs its session's log for exactly that call.
thread_local! {
    static ACTIVE_LOG: std::cell::RefCell<Option<LogHandle>> =
        const { std::cell::RefCell::new(None) };
}

/// The log of the session whose derivative call is running on this
/// thread, if any.
fn active_log() -> Option<LogHandle> {
    ACTIVE_LOG.with(|active| active.borrow().clone())
}

/// Restores the previously active log when a derivative call ends, on
/// return and on unwind.
struct Activation(Option<LogHandle>);

impl Drop for Activation {
    fn drop(&mut self) {
        let previous = self.0.take();
        ACTIVE_LOG.with(|active| *active.borrow_mut() = previous);
    }
}

impl LogHandle {
    fn with<T>(&self, f: impl FnOnce(&mut AdLog) -> T) -> T {
        // A poisoned log still holds every entry written before the panic.
        f(&mut self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// Makes this the active log until the returned guard drops.
    fn activate(&self) -> Activation {
        Activation(ACTIVE_LOG.with(|active| active.replace(Some(self.clone()))))
    }

    /// Records `error` as the reason of the failure tenferro is about to
    /// report as text.
    fn fail(&self, error: Error) {
        self.with(|log| log.failure = Some(error));
    }

    /// `error` as the typed error an executor recorded for it, if any.
    fn take(&self, error: impl std::fmt::Display) -> Error {
        self.with(|log| log.failure.take())
            .unwrap_or_else(|| ad_error(error))
    }
}

/// The tolerances of a factorization pullback, which a session needs before
/// it records a tracked factorization ([`AdSession::set_factorization_tol`]).
/// Every field is required; there is no default.
///
/// They follow MatrixAlgebraKit's pullbacks, which keep the rank and the
/// degeneracy tolerances as independent keywords (`rank_atol`,
/// `degeneracy_atol`, `src/pullbacks/svd.jl:126-131`): a singular value or a
/// diagonal `|R_ii|` (`|L_ii|`) below `rank_atol` counts as zero
/// (`svd_rank`, `svd.jl:1`; `qr_rank`, `qr.jl:1-2`; `lq_rank`, `lq.jl:1`), eigenvalues
/// or singular values `λ_i`, `λ_j` with `|λ_i − λ_j| < degeneracy_atol` are
/// degenerate, and the gauge-dependent part of a cotangent is its largest
/// magnitude along the gauge directions, compared against `gauge_atol`
/// (MatrixAlgebraKit `src/pullbacks/eigh.jl:25-30`, `svd.jl:87-98`, which
/// only warn): for `eigh_full`, the anti-Hermitian part of `V†ΔV` on
/// degenerate pairs, the diagonal phase included; for `svd_compact`, that of
/// `U†ΔU + VᴴΔVᴴ†`, and every cotangent component on a singular value or
/// vector past the rank; for `qr_compact` (`lq_compact`), every component on
/// the columns (rows) of `Q` past the rank and on the trailing triangle of
/// `R` (`L`), `qr.jl:24-44`, `lq.jl:24-45`; for `left_polar`
/// (`right_polar`), every component on the columns of `W V` (rows of `Uᴴ
/// Wᴴ`) past the rank and the Hermitian part of `P`'s block past the rank on
/// both sides in `P`'s eigenbasis, where MatrixAlgebraKit has no rank cut
/// (`src/pullbacks/polar.jl`); on a block of a left polar with more rows
/// than columns (right polar: more columns), a gradient's part `(1 − W Wᴴ)
/// C V_n V_nᴴ` outside `W`'s range is in no cotangent and is neither
/// refused nor cautioned, as the forward mode's part of `δA` outside `W`'s
/// range is not for a tangent of `p` alone. `policy` decides what a
/// degenerate pair does; polar has no gap term, so it only labels a polar
/// caution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FactorizationAdTol {
    /// The gap below which two eigenvalues or singular values are
    /// degenerate, and the cutoff of `svd_compact`'s `1/(σ_i + σ_j)`
    /// (MatrixAlgebraKit `degeneracy_atol`, `src/pullbacks/svd.jl:84-88`,
    /// `eigh.jl:26, 32`); finite and positive. As in MatrixAlgebraKit, a
    /// pair inside the rank with `σ_i + σ_j < degeneracy_atol` (possible only
    /// when `rank_atol < degeneracy_atol / 2`) loses the anti-Hermitian part
    /// of its tangent or cotangent through that cut, with no caution; set
    /// `rank_atol ≥ degeneracy_atol / 2` to exclude it.
    pub degeneracy_atol: f64,
    /// The singular value (`svd_compact`, and the polar decompositions'
    /// eigenvalues of `P`) or triangular pivot `|R_ii|` (`qr_compact`),
    /// `|L_ii|` (`lq_compact`) below which one counts as zero, which sets
    /// the rank (MatrixAlgebraKit `rank_atol`, `src/pullbacks/svd.jl:137`,
    /// `qr.jl:82`, `lq.jl:82`); finite and positive. The polar rules divide
    /// by `σ_i + σ_j` unless both values are past the rank, and by `σ_j`
    /// only inside it. When it is below `degeneracy_atol`, a pair inside the rank with
    /// `σ_i + σ_j < degeneracy_atol` silently loses its `1/(σ_i + σ_j)`
    /// term, exactly as MatrixAlgebraKit's `inv_safe` cut does (`svd.jl:85`).
    /// [`TensorMap::diagonal_pow`] takes a negative power, and every
    /// derivative factor `x^(p−k)` with `p − k < 0`, of a value with `|x| <
    /// rank_atol` as zero: TensorKit's elementwise `pinv` rule with this
    /// absolute tolerance alone, not `pinv(d; atol)`'s `max(atol, √eps · n ·
    /// max|d|)`.
    pub rank_atol: f64,
    /// The largest gauge-dependent cotangent component accepted; finite and
    /// non-negative.
    pub gauge_atol: f64,
    /// What a degenerate or nearly degenerate pair does.
    pub policy: DegeneracyPolicy,
}

/// How a factorization pullback treats the inverse gaps `1/(λ_j − λ_i)`
/// between eigenvalues or singular values.
///
/// Neither policy recovers what an exactly degenerate subspace hides: inside
/// such a block only the diagonal `Re ΔS` (`Re ΔD`) and, for `svd_compact`,
/// the anti-Hermitian `1/(σ_i + σ_j)` term survive, so a gauge-invariant
/// loss that rebuilds `A` through the block (`Re⟨C, U S Vᴴ⟩`,
/// `Re⟨C, V D Vᴴ⟩`) loses the Hermitian off-diagonal part of its cotangent
/// there, exactly as in MatrixAlgebraKit, and no gauge check detects it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DegeneracyPolicy {
    /// MatrixAlgebraKit's hard cutoff: a degenerate pair's factor is zero
    /// (`inv_safe`, `src/common/safemethods.jl:20`), and a cotangent whose
    /// gauge-dependent part exceeds `gauge_atol` is refused with
    /// [`Error::GaugeDependentCotangent`].
    Strict,
    /// Lorentzian broadening `1/x → x/(x² + ε)` of every inverse gap, after
    /// Liao, Liu, Wang and Xiang, "Differentiable Programming Tensor
    /// Networks", arXiv:1903.09650. No cotangent is refused; a pullback
    /// that the broadening changed materially records a [`Caution`]
    /// ([`AdSession::cautions`]). `epsilon` is finite and positive.
    Broadened {
        /// The broadening `ε`, in squared eigenvalue (singular value) units.
        epsilon: f64,
    },
}

impl FactorizationAdTol {
    fn check(self) -> Result<Self, Error> {
        let epsilon_ok = match self.policy {
            DegeneracyPolicy::Strict => true,
            DegeneracyPolicy::Broadened { epsilon } => epsilon.is_finite() && epsilon > 0.0,
        };
        if !(self.degeneracy_atol.is_finite() && self.degeneracy_atol > 0.0)
            || !(self.rank_atol.is_finite() && self.rank_atol > 0.0)
            || !(self.gauge_atol.is_finite() && self.gauge_atol >= 0.0)
            || !epsilon_ok
        {
            return Err(Error::InvalidArgument(
                "factorization AD tolerances: degeneracy_atol, rank_atol and epsilon must be \
                 finite and positive, gauge_atol finite and non-negative"
                    .into(),
            ));
        }
        Ok(self)
    }
}

/// A pullback that [`DegeneracyPolicy::Broadened`] changed materially, as
/// [`AdSession::cautions`] reports it: a gradient through it is the
/// broadened one, not the exact (or the refused) one.
///
/// It is recorded for a coupled sector when the cotangent's
/// gauge-dependent part exceeds `gauge_atol` (the case
/// [`DegeneracyPolicy::Strict`] refuses), or when the broadening changes the
/// factor of a present term materially: for a pair with gap `x` at least
/// `degeneracy_atol` whose anti-Hermitian cotangent component exceeds
/// `gauge_atol` (the noise floor of the gauge check), the broadened factor
/// `x/(x² + ε)` differs from `1/x` by more than one part in a million,
/// `ε/(x² + ε) > 1e-6`. The criterion is relative, so it does not depend on
/// the scale of the spectrum or of the cotangent. Repeated records of one
/// operation and sector merge into the worst ([`AdSession::cautions`]).
///
/// A tangent through `eigh_full` ([`AdSession::jvp`]) is judged the same
/// way under either policy, its component on a degenerate pair standing for
/// the cotangent's (the diagonal, the eigenvalue's own tangent, excluded),
/// and is cautioned, never refused: forward mode cannot know whether that
/// gauge-dependent part reaches anything downstream. Under
/// [`DegeneracyPolicy::Strict`] its `epsilon` is zero. Only the tangent of
/// the eigenvectors is judged: a `jvp` of a quantity that reads `d` alone
/// through a degenerate pair records nothing, and its `δd = diag(Re V†δA
/// V)` depends on the basis chosen inside the degenerate block, exactly as
/// MatrixAlgebraKit's pushforward and the reverse mode (whose cotangent on
/// `d` alone is never gauge-dependent) give it. A tangent through
/// `svd_compact` is judged likewise when it reaches `u` or `vh`: with `K =
/// U†δA V`, the Hermitian part of `K` on a degenerate pair inside the rank,
/// and every entry of `K` in a row or column past the rank, are its
/// gauge-dependent part. A rank-deficient sector's singular vectors past
/// the rank are a gauge (the pushforward drops only the block of `K` past
/// the rank on both sides and reads the mixed blocks, but those depend on
/// the vectors the decomposition chose), so such a sector is cautioned. A
/// tangent of `s` alone is zero past the rank and is not cautioned. A
/// tangent through `svd_trunc` reaching its kept set `W` alone is judged on
/// the gauge that reaches `W`'s vectors: a degenerate pair inside the rank
/// with an index in `W`, and an entry past the rank whose index past it is
/// in `W`; a mixed entry whose index inside the rank is in `W` enters `W`'s
/// tangent only through the projector onto all the vectors past the rank,
/// which no basis choice there changes. A
/// tangent through `qr_compact` or `lq_compact` is judged on a
/// rank-deficient sector, where the factors are not differentiable: with
/// `𝒴 = δA R̂⁻¹`, the pushforward drops the rank-raising part of `𝒴`'s
/// columns past the rank (the part outside the span of `Q`'s columns inside
/// it), and it sets the tangent of `Q`'s columns past the rank to zero
/// against the part of the tangent of `Q`'s columns inside it along them
/// (rows of `Q` for LQ); the larger, as a column norm or an entry, is the
/// caution's `gauge_residual`. A tangent through `left_polar` or
/// `right_polar` is judged on a rank-deficient sector, where `P` is not
/// differentiable along a tangent that raises the rank: with `K = Wᴴ δA`
/// and `V` the eigenvectors of `P`, `P`'s tangent drops the block of `Vᴴ K
/// V` past the rank on both sides, and `W`'s drops the columns of `(δA −
/// W δP) V` past it; the largest entry dropped is the caution's
/// `gauge_residual`. A tangent of `p` alone on a block with more rows than
/// columns (left polar) does not see the part of `δA` outside `W`'s range
/// that also raises the rank, and records nothing for it, as a tangent of
/// `svd_compact`'s `s` alone records nothing. A tangent or cotangent
/// through [`TensorMap::diagonal_pow`] is judged on the values where its
/// first derivative `p x^(p−1)` is cut (`p < 1`, `|x| < rank_atol`): the
/// largest `|Re δ_ii|` there is the `gauge_residual`, `smallest_gap` is
/// infinite, and a tangent is cautioned while a cotangent is judged as
/// above. A cut that first appears at a higher derivative (`1 < p < 2`, not
/// an integer, at second order) is not judged.
#[derive(Clone, Debug, PartialEq)]
pub struct Caution {
    /// The factorization, e.g. `"eigh_full"`, or `"diagonal_pow"`.
    pub operation: &'static str,
    /// The coupled sector.
    pub sector: crate::sector::SectorId,
    /// The smallest gap `|λ_i − λ_j|`, `i ≠ j`, of the sector's spectrum
    /// (for `svd_compact`, among the values at or above the rank cutoff;
    /// infinite when there is no pair, and for `qr_compact`, `lq_compact`,
    /// `left_polar` and `right_polar`, whose rules have no gap term).
    pub smallest_gap: f64,
    /// The broadening `ε` that was applied (zero under `Strict`).
    pub epsilon: f64,
    /// The gauge-dependent part of the cotangent (or tangent), as
    /// [`Error::GaugeDependentCotangent`] would report it.
    pub gauge_residual: f64,
}

impl std::fmt::Debug for AdSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdSession").finish_non_exhaustive()
    }
}

impl ExecContext for AdSession<'_> {
    fn engines(&mut self) -> Engines<'_> {
        Engines::ad(&mut *self.engine, &self.state)
    }
}

/// The storage of a tracked tensor: its reduced-block payload as one eager
/// value of an [`AdRuntime`].
///
/// `TensorMap<R, D, Tracked>` supports [`TensorMap::scale`] (by a payload
/// scalar or a tracked [`AdScalar`]),
/// [`TensorMap::axpby`], [`TensorMap::adjoint`] (recorded materialized, not
/// as a lazy view), and the scalar-valued [`TensorMap::inner`],
/// [`TensorMap::norm`] (`p = 2`), [`TensorMap::tr`] and
/// [`TensorMap::scalar`], which return an [`AdScalar`], and
/// [`TensorMap::normalize`] (`p = 2`), the payload scaled by the tracked
/// reciprocal of its norm. The tree transforms [`TensorMap::permute`],
/// [`TensorMap::braid`], [`TensorMap::transpose`] and
/// [`TensorMap::repartition`] run the untracked transform and pull back
/// through the inverse transform, TensorKit's rule, which is their adjoint
/// for the unitary categories symtn admits; [`TensorMap::twist`] and
/// [`TensorMap::flip`] pull back through their inverse, the conjugate
/// factors. [`TensorMap::contract`] and [`TensorMap::compose`] run the
/// untracked contraction and pull back through TensorKit's rule: the output
/// cotangent contracted against the twisted adjoint of the other operand
/// (`compose`: `Δ·B†` and `A†·Δ`). [`TensorMap::trace_pairs`] runs the
/// untracked trace and pulls back through TensorKit's rule: the output
/// cotangent tensored with the twisted identity on the traced pairs.
/// [`TensorMap::restrict_leg`] and [`TensorMap::embed_leg`] run the
/// untracked kernels and pull back through each other, their adjoint in
/// TensorKit's metric (both keep every block's coupled sector).
/// [`TensorMap::eigh_full`] runs the untracked decomposition, returns a
/// dense `d`, and differentiates by MatrixAlgebraKit's `eigh_pushforward!`
/// and `eigh_pullback!` per coupled sector under the session's
/// [`FactorizationAdTol`]; a forward-mode tangent through a degenerate pair
/// records a [`Caution`] under either policy and is never refused.
/// [`TensorMap::svd_compact`] runs the untracked decomposition, returns a
/// dense `s`, and differentiates by MatrixAlgebraKit's `svd_pushforward!`
/// and `svd_pullback!` per coupled sector under the same tolerances; a
/// forward-mode tangent through a degenerate pair or a rank-deficient
/// sector records a [`Caution`] and is never refused. A
/// truncated SVD ([`TensorMap::svd_trunc`], which records exactly this) is
/// the composition `svd_compact`, the detached spectrum
/// (`AdSession::value` of `s`, then [`TensorMap::diagview`]),
/// [`GradedSpace::find_truncated`] and [`TensorMap::restrict_leg`] on `u`,
/// `s` and `vh`, for every [`Truncation`]: the selection is not
/// differentiated, and the composed pullback is MatrixAlgebraKit's with the
/// kept indices `ind`, costing `O(m n p)` for `p` kept of `k` bond
/// positions; in forward mode it is the compact pushforward followed by
/// `restrict_leg`'s, `O(m n k)` (MatrixAlgebraKit has no truncated
/// pushforward, and the compact factors' tangent is dense).
/// [`TensorMap::qr_compact`] and [`TensorMap::lq_compact`] run the
/// untracked factorization and differentiate by MatrixAlgebraKit's
/// `qr_pushforward!` and `qr_pullback!` (`lq_*`) per coupled sector under
/// the same tolerances; a forward-mode tangent through a rank-deficient
/// sector records a [`Caution`] and is never refused.
/// [`TensorMap::left_polar`] and [`TensorMap::right_polar`] run the
/// untracked kernel, which also keeps `P`'s eigenbasis from its SVD, and
/// differentiate by MatrixAlgebraKit's polar pushforward and pullback per
/// coupled sector, solving `P`'s Sylvester equations in that eigenbasis
/// (no Schur decomposition, no inverse), under the same tolerances; a
/// rank-deficient sector's cotangent on `W`'s columns or on `P`'s block
/// past the rank is gauge-dependent, and a forward-mode tangent through
/// such a sector records a [`Caution`] and is never refused.
/// [`TensorMap::diagonal_pow`] raises a real diagonal factor (`s`, `d`) to
/// a real power elementwise, its own tracked operation (the Host
/// counterpart is [`TensorMap::map_diagonal`] of a compact diagonal); a
/// negative power of a value below `rank_atol` is zero, and a derivative
/// through it is judged like a factorization's. Every other
/// operation of the families it shares with Host storage returns
/// [`Error::UnsupportedAutodiff`]: [`TensorMap::zeros_like`],
/// [`TensorMap::norm`] with `p != 2`, [`TensorMap::planar_contract`] (no
/// TensorKit rule), and [`TensorMap::axpby_into`], the transforms into a
/// destination ([`TensorMap::permute_into`] and its twins),
/// [`TensorMap::contract_into`] and [`TensorMap::trace_pairs_into`], whose
/// in-place destination contract an immutable eager value cannot keep (it
/// would silently allocate a new value instead). The other families do not
/// exist for it.
///
/// Derivatives are tracked, so they differentiate again: [`AdSession::jvp`]
/// of [`AdSession::grad`] is a Hessian-vector product, and `grad` of a
/// gradient's scalar or `jvp` of a `jvp` reach any order, through every
/// operation above, `eigh_full`, `svd_compact`, `svd_trunc`, `qr_compact`,
/// `lq_compact`, `left_polar`, `right_polar` and `diagonal_pow` included.
#[derive(Debug)]
pub struct Tracked {
    value: EagerTensor,
}

/// A scalar computed from tracked tensors, as [`TensorMap::inner`],
/// [`TensorMap::norm`], [`TensorMap::tr`] and [`TensorMap::scalar`] return
/// it on [`Tracked`] storage, or a parameter from
/// [`AdSession::scalar_variable`]; [`AdSession::grad`], [`AdSession::vjp`]
/// and [`AdSession::jvp`] differentiate it, and [`AdSession::value`] reads
/// it. It is the payload dtype, except `norm`, which is `f64` like the untracked norm.
///
/// Its arithmetic ([`Self::add`], [`Self::sub`], [`Self::mul`],
/// [`Self::div`], [`Self::neg`], [`Self::recip`], [`Self::ln`],
/// [`Self::exp`]) records tenferro's scalar operations, so a loss composed
/// from several scalars differentiates by composition. A rank-0 value has the unit sector alone, whose dimension is
/// 1, so tenferro's flat metric is TensorKit's there. Each operation takes the
/// session like every tracked operation, so it is a method rather than a
/// `std::ops` operator: an operator has no execution context to run on. The
/// right operand is another `AdScalar` or a plain scalar; a plain left
/// operand is written with the method of the inverse (`c - a` is
/// `a.neg(s)?.add(s, c)`, `c / a` is `a.recip(s)?.mul(s, c)`). The result is
/// complex when either operand is, and double precision when either is.
#[derive(Debug)]
pub struct AdScalar {
    value: EagerTensor,
}

mod operand {
    use super::{AdScalar, DType, EagerTensor, Tensor};

    /// How an operand enters [`AdScalar`] arithmetic.
    pub trait Sealed {
        /// The operand's eager value: a tracked scalar's own, or a plain
        /// scalar as a rank-0 constant.
        fn eager(
            self,
            session: &mut tenferro_ad::EagerSession<'_>,
        ) -> tenferro_ad::Result<EagerTensor>;
    }

    impl Sealed for &AdScalar {
        fn eager(self, _: &mut tenferro_ad::EagerSession<'_>) -> tenferro_ad::Result<EagerTensor> {
            Ok(self.value.clone())
        }
    }

    macro_rules! plain {
        ($($t:ty),*) => {$(
            impl Sealed for $t {
                fn eager(
                    self,
                    session: &mut tenferro_ad::EagerSession<'_>,
                ) -> tenferro_ad::Result<EagerTensor> {
                    session.constant_from(Tensor::from_vec_col_major(Vec::new(), vec![self])?)
                }
            }
            impl super::AdOperand for $t {}
        )*};
    }
    plain!(f32, f64, num_complex::Complex32, num_complex::Complex64);

    /// The dtype both operands of a binary operation are widened to.
    pub(super) fn join(lhs: DType, rhs: DType) -> DType {
        let complex = |dtype| matches!(dtype, DType::C32 | DType::C64);
        let double = |dtype| matches!(dtype, DType::F64 | DType::C64);
        match (complex(lhs) || complex(rhs), double(lhs) || double(rhs)) {
            (false, false) => DType::F32,
            (false, true) => DType::F64,
            (true, false) => DType::C32,
            (true, true) => DType::C64,
        }
    }
}

/// The right operand of [`AdScalar`] arithmetic: `&AdScalar`, or a plain
/// `f32`, `f64`, `Complex32` or `Complex64`, which enters as a constant.
pub trait AdOperand: operand::Sealed {}

impl AdOperand for &AdScalar {}

impl AdScalar {
    /// `self + rhs`.
    ///
    /// An unsuffixed float literal is `f64` and widens an `f32` scalar to
    /// `f64`, so `f32` code writes `0.5_f32`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `cx` is not an [`AdSession`];
    /// [`Error::Autodiff`] when tenferro refuses the operation (operands of
    /// another [`AdRuntime`]).
    pub fn add(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rhs: impl AdOperand,
    ) -> Result<AdScalar, Error> {
        self.binary(cx, rhs, |s, a, b| s.add(a, b))
    }

    /// `self - rhs`.
    ///
    /// An unsuffixed float literal is `f64` and widens an `f32` scalar to
    /// `f64`, so `f32` code writes `0.5_f32`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn sub(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rhs: impl AdOperand,
    ) -> Result<AdScalar, Error> {
        self.binary(cx, rhs, |s, a, b| s.sub(a, b))
    }

    /// `self · rhs`.
    ///
    /// An unsuffixed float literal is `f64` and widens an `f32` scalar to
    /// `f64`, so `f32` code writes `0.5_f32`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn mul(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rhs: impl AdOperand,
    ) -> Result<AdScalar, Error> {
        self.binary(cx, rhs, |s, a, b| s.mul(a, b))
    }

    /// `self / rhs`, IEEE division: a zero `rhs` gives an infinite or NaN
    /// value, as `f64` division does.
    ///
    /// An unsuffixed float literal is `f64` and widens an `f32` scalar to
    /// `f64`, so `f32` code writes `0.5_f32`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn div(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rhs: impl AdOperand,
    ) -> Result<AdScalar, Error> {
        self.binary(cx, rhs, |s, a, b| s.div(a, b))
    }

    /// `-self`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn neg(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<AdScalar, Error> {
        self.unary(cx, |s, a| s.neg(a))
    }

    /// `1 / self`, as `f64::recip`: IEEE division of one by `self`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn recip(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<AdScalar, Error> {
        self.unary(cx, |s, a| {
            let one = scalar_constant(s, a.dtype(), 1.0)?;
            s.div(&one, a)
        })
    }

    /// The natural logarithm. A complex scalar takes the principal branch;
    /// a real one is refused below zero, as Julia's `log` throws a
    /// `DomainError` there, rather than giving NaN. `ln(0)` is `-inf`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a negative real scalar; otherwise as
    /// [`Self::add`].
    pub fn ln(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<AdScalar, Error> {
        let real = matches!(self.value.dtype(), DType::F32 | DType::F64);
        if real && self.read()?.re < 0.0 {
            return Err(Error::InvalidArgument(
                "ln of a negative real scalar; a complex scalar takes the principal branch".into(),
            ));
        }
        self.unary(cx, |s, a| s.log(a))
    }

    /// The value, widened to `Complex64`.
    fn read(&self) -> Result<num_complex::Complex64, Error> {
        fn one<D: TensorScalar>(
            guard: &tenferro_ad::ValueGuard<'_>,
        ) -> Result<num_complex::Complex64, Error> {
            match guard.as_slice::<D>().map_err(ad_error)? {
                [value] => Ok(value.widen_complex()),
                _ => Err(Error::Internal("a tracked scalar holds one value")),
            }
        }
        let guard = self.value.value().map_err(ad_error)?;
        match self.value.dtype() {
            DType::F32 => one::<f32>(&guard),
            DType::F64 => one::<f64>(&guard),
            DType::C32 => one::<num_complex::Complex32>(&guard),
            _ => one::<num_complex::Complex64>(&guard),
        }
    }

    /// `e^self`, as `f64::exp`.
    ///
    /// # Errors
    ///
    /// As [`Self::add`].
    pub fn exp(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<AdScalar, Error> {
        self.unary(cx, |s, a| s.exp(a))
    }

    /// `f(self)` recorded on `cx`'s session.
    fn unary(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        f: impl FnOnce(
            &mut tenferro_ad::EagerSession<'_>,
            &EagerTensor,
        ) -> tenferro_ad::Result<EagerTensor>,
    ) -> Result<AdScalar, Error> {
        let engines = &mut cx.engines();
        let value = Arc::clone(self.value.runtime())
            .with_eager_session(ad_engine(engines)?, |s| f(s, &self.value))
            .map_err(ad_error)?;
        Ok(AdScalar { value })
    }

    /// `f(self, rhs)` on operands widened to their joint dtype.
    fn binary(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rhs: impl AdOperand,
        f: impl FnOnce(
            &mut tenferro_ad::EagerSession<'_>,
            &EagerTensor,
            &EagerTensor,
        ) -> tenferro_ad::Result<EagerTensor>,
    ) -> Result<AdScalar, Error> {
        self.unary(cx, |s, lhs| {
            let rhs = operand::Sealed::eager(rhs, s)?;
            let to = operand::join(lhs.dtype(), rhs.dtype());
            let convert = tenferro_ad::EagerSession::convert;
            let lhs = retyped(s, lhs, to, convert)?;
            let rhs = retyped(s, &rhs, to, convert)?;
            f(s, &lhs, &rhs)
        })
    }
}

/// `value` as `to` through `conversion`, recording no op when it already is.
fn retyped<'s>(
    session: &mut tenferro_ad::EagerSession<'s>,
    value: &EagerTensor,
    to: DType,
    conversion: impl FnOnce(
        &mut tenferro_ad::EagerSession<'s>,
        &EagerTensor,
        DType,
    ) -> tenferro_ad::Result<EagerTensor>,
) -> tenferro_ad::Result<EagerTensor> {
    if value.dtype() == to {
        return Ok(value.clone());
    }
    conversion(session, value, to)
}

/// The rank-0 constant `value` of `dtype`.
fn scalar_constant(
    session: &mut tenferro_ad::EagerSession<'_>,
    dtype: DType,
    value: f64,
) -> tenferro_ad::Result<EagerTensor> {
    let tensor = match dtype {
        DType::F32 => Tensor::from_vec_col_major(Vec::new(), vec![value as f32]),
        DType::C32 => Tensor::from_vec_col_major(
            Vec::new(),
            vec![num_complex::Complex32::new(value as f32, 0.0)],
        ),
        DType::C64 => {
            Tensor::from_vec_col_major(Vec::new(), vec![num_complex::Complex64::new(value, 0.0)])
        }
        _ => Tensor::from_vec_col_major(Vec::new(), vec![value]),
    }?;
    session.constant_from(tensor)
}

/// Tracked `normalize`: the payload scaled by the reciprocal of its tracked
/// norm through `symtn.scale_by.v1`, so the derivative is the composition of
/// the norm, `recip` and scale-by rules (TensorKit has no `normalize` rule
/// and differentiates `scale(t, inv(norm(t)))` the same way). A zero norm is
/// refused as on the Host.
impl<R, D> ScaleByInverse<R, D, Tracked> for AdScalar
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    fn scale_by_inverse(
        self,
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Tracked>,
    ) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>> {
        let norm = {
            let guard = self.value.value().map_err(ad_error)?;
            match guard.as_slice::<f64>().map_err(ad_error)? {
                [norm] => *norm,
                _ => return Err(Error::Internal("a tracked norm is one f64").into()),
            }
        };
        super::reduction_ops::inverse_norm(norm)?;
        let factor = self.recip(&mut *engines)?;
        scaled_by(engines, t, &factor)
    }
}

/// [`TensorMap::scale`] by a tracked scalar: the payload scaled through
/// `symtn.scale_by.v1`, whose rules differentiate toward both.
impl<R, D> ScaleFactor<R, D, Tracked> for &AdScalar
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    fn scale_tensor(
        self,
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Tracked>,
    ) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>> {
        let complex = |dtype| matches!(dtype, DType::C32 | DType::C64);
        if complex(self.value.dtype()) && !complex(payload(t)?.dtype()) {
            return Err(Error::InvalidArgument(
                "a complex tracked factor cannot scale a real tensor".into(),
            )
            .into());
        }
        scaled_by(engines, t, self)
    }
}

/// `factor · t` through `symtn.scale_by.v1`, `factor` cast to the payload
/// dtype. A cast, not a checked convert: an `f32` payload rounds an `f64`
/// factor once, exactly as the untracked `normalize` rounds its reciprocal.
fn scaled_by<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    factor: &AdScalar,
) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let x = payload(t)?;
    let factor = Arc::clone(factor.value.runtime())
        .with_eager_session(ad_engine(engines)?, |s| {
            retyped(s, &factor.value, x.dtype(), tenferro_ad::EagerSession::cast)
        })
        .map_err(ad_error)?;
    let op = ScaleByOp(Weighted::of(t.logical_space(), false)?);
    let value = record(engines, Arc::new(op), &[x, &factor])?;
    Ok(t.published(t.logical_space().clone(), Tracked { value }))
}

impl<D> TensorStorage<D> for Tracked {
    fn len(&self) -> usize {
        self.value.shape().iter().product()
    }

    fn placement(&self) -> Placement {
        Placement::Host
    }
}

impl super::tensor_repr::network_payload_sealed::Sealed for Tracked {}

/// A network never keeps a tracked step result for reuse (its workspace
/// refuses tracked storage), so these answer only the network's metering.
impl<D: 'static> super::tensor_repr::NetworkPayloadStorage<D> for Tracked {
    type BlockResidency = ();

    fn network_retained_bytes(&self) -> usize {
        TensorStorage::<D>::len(self).saturating_mul(std::mem::size_of::<D>())
    }

    fn block_residency(&self) {}

    fn block_residency_bytes(_: &()) -> usize {
        0
    }
}

/// The admission `Network::contract` decides before its plan lookup for
/// tracked operands: the execution context is the [`AdSession`] every step
/// records on, on an engine that runs Host kernels.
pub(super) fn admit_tracked_engine(engines: &mut Engines<'_>) -> Result<(), Error> {
    ad_engine(engines)?;
    admit_host_engine(engines)
}

impl sealed::Sealed for Tracked {
    fn finish_adjoint<R, D>(
        engines: &mut Engines<'_>,
        view: TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let TypedTensorRepr::Adjoint(lazy) = &view.repr else {
            return Ok(view);
        };
        let TypedData::Dense(parent) = lazy.parent.data.as_ref() else {
            return Err(Error::Internal("a tracked tensor is dense"));
        };
        let op = AdjointOp::of(&lazy.adjoint);
        let value = record(engines, Arc::new(op), &[&parent.value])?;
        Ok(TensorMap {
            runtime: view.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                lazy.logical_space().clone(),
                Tracked { value },
            )),
        })
    }
}

impl<R, D: 'static> TypedStorage<R, D> for Tracked {
    fn as_host(_: ExecToken, _: &TensorMap<R, D, Self>) -> Option<&TensorMap<R, D>> {
        None
    }

    fn as_host_mut(_: ExecToken, _: &mut TensorMap<R, D, Self>) -> Option<&mut TensorMap<R, D>> {
        None
    }

    fn from_host(_: ExecToken, _: TensorMap<R, D>) -> Result<TensorMap<R, D, Self>, Error> {
        Err(Error::Internal("a tracked tensor has no compact arm"))
    }
}

impl<R, D: TensorScalar> ElementwiseExec<R, D> for Tracked {
    fn zeros(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        Err(unsupported("zeros_like"))
    }

    fn combine(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        alpha: D,
        y: Option<(&TensorMap<R, D, Self>, D)>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let op = CombineOp {
            alpha: alpha.widen_complex(),
            beta: y.map(|(_, beta)| beta.widen_complex()),
        };
        let value = match y {
            Some((y, _)) => record(engines, Arc::new(op), &[payload(x)?, payload(y)?])?,
            None => record(engines, Arc::new(op), &[payload(x)?])?,
        };
        Ok(x.published(x.logical_space().clone(), Tracked { value }))
    }

    fn axpby_into(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
        _: &mut TensorMap<R, D, Self>,
        _: D,
        _: D,
    ) -> Result<(), Error> {
        Err(unsupported("axpby_into"))
    }
}

impl<R, D> ReduceExec<R, D> for Tracked
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    type Norm = AdScalar;
    type Inner = AdScalar;

    fn host_norm(_: ExecToken, _: f64) -> Result<AdScalar, Error> {
        Err(Error::Internal("a tracked tensor has no compact arm"))
    }

    fn host_inner(_: ExecToken, _: D) -> Result<AdScalar, Error> {
        Err(Error::Internal("a tracked tensor has no compact arm"))
    }

    fn dense_norm(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        p: f64,
    ) -> Result<AdScalar, FacadeError<R>> {
        // TensorKit's norm rule is for `p = 2` only.
        if p != 2.0 {
            return Err(unsupported("norm with p != 2").into());
        }
        // Every weight: the norm's out-of-range rescue pass reads `dim(c)`
        // for unique fusion too, as the untracked norm does.
        let op = NormOp(Weighted::of(t.logical_space(), true)?);
        let value = record(engines, Arc::new(op), &[payload(t)?])?;
        Ok(AdScalar { value })
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<AdScalar, FacadeError<R>> {
        let op = InnerOp(Weighted::of(x.logical_space(), false)?);
        let value = record(engines, Arc::new(op), &[payload(x)?, payload(y)?])?;
        Ok(AdScalar { value })
    }
}

impl<R, D> ScalarExec<R, D> for Tracked
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    fn dense_tr(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<AdScalar, FacadeError<R>> {
        // `tr` reads `dim(c)` for unique fusion too, as the untracked one.
        let op = TrOp(Weighted::of(t.logical_space(), true)?);
        let value = record(engines, Arc::new(op), &[payload(t)?])?;
        Ok(AdScalar { value })
    }

    fn dense_scalar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<AdScalar, Error> {
        let value = record(engines, Arc::new(ScalarOp), &[payload(t)?])?;
        Ok(AdScalar { value })
    }
}

impl<R, D> TransformExec<R, D> for Tracked
where
    R: Send + Sync,
    D: TensorScalar,
{
    fn replay_owned<C: Copy + Send + Sync + 'static>(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: TreeReplay<'_, D, C>,
        _: &TensorMap<R, D, Self>,
        _: D,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        Err(Error::Internal("a tracked transform is recorded, never replayed in place").into())
    }

    fn replay_into<C: Copy + Send + Sync + 'static>(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: TreeReplay<'_, D, C>,
        _: TransformIntoSource<'_, D, Self, C>,
        _: &mut Self,
        _: D,
        _: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        Err(unsupported("permute_into, braid_into, transpose_into and repartition_into").into())
    }

    fn record_transform(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        operation: &TreeTransformOperation,
    ) -> Option<Result<TensorMap<R, D, Self>, FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedTensorTransformDispatch<R, D>,
        D: TensorScalar,
    {
        Some(record_tree_transform(engines, t, operation))
    }
}

/// Records `operation` of `t` as [`TransformOp`]: the result space is the
/// one the untracked transform publishes, staged from the same plan cache,
/// and the executor re-stages it from the plan cache and replays it on its
/// input.
fn record_tree_transform<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    operation: &TreeTransformOperation,
) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTransformDispatch<R, D>,
    D: TensorScalar,
{
    let source = t.logical_space().clone();
    let (target, _) = <R::Mode as TypedTensorTransformDispatch<R, D>>::transform_payload(
        EXEC, engines, &source, None, operation,
    )?;
    let map = TreeTransformMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        target: target.clone(),
        operation: operation.clone(),
        dtype: std::marker::PhantomData,
    };
    let value = record_map(engines, map, payload(t)?)?;
    Ok(t.published(target, Tracked { value }))
}

impl<R, D: TensorScalar> TwistExec<R, D> for Tracked {
    fn scale_blocks<C: TwistCoefficient<D>>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        factor_of: &dyn Fn(&BlockKey) -> C,
        _: &'static str,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        record_scale_blocks(engines, t, t.logical_space().clone(), &|key| {
            super::block_layout::non_identity(factor_of(key))
        })
    }
}

impl<R, D: TensorScalar> FlipExec<R, D> for Tracked {
    fn scale_blocks_onto(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        space: BoundDynamicFusionMapSpace<R>,
        factor_of: &dyn Fn(&BlockKey) -> Option<D>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        record_scale_blocks(engines, t, space, factor_of)
    }
}

/// Records the per-block scaling of `twist` and `flip` as
/// [`ScaleBlocksOp`]: `factor_of` is read once per block of `space` here,
/// so the executor applies exactly the factors the untracked kernel would.
fn record_scale_blocks<R, D: TensorScalar>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    space: BoundDynamicFusionMapSpace<R>,
    factor_of: &dyn Fn(&BlockKey) -> Option<D>,
) -> Result<TensorMap<R, D, Tracked>, Error> {
    let op = scale_blocks_op(t.logical_space().space(), space.space(), factor_of)?;
    let value = record(engines, Arc::new(op), &[payload(t)?])?;
    Ok(t.published(space, Tracked { value }))
}

/// The [`ScaleBlocksOp`] from `source` onto `target` applying
/// `factor_of(key)` to each block of `target`.
fn scale_blocks_op<D: TensorScalar>(
    source: &DynamicFusionMapSpace,
    target: &DynamicFusionMapSpace,
    factor_of: &dyn Fn(&BlockKey) -> Option<D>,
) -> Result<ScaleBlocksOp, Error> {
    let structure = target.structure();
    let factors = (0..structure.block_count())
        .map(|index| {
            let block = structure.block(index).map_err(Error::from)?;
            Ok(factor_of(block.key()).map(|factor| factor.widen_complex()))
        })
        .collect::<Result<Arc<[_]>, Error>>()?;
    Ok(ScaleBlocksOp {
        source: source.clone(),
        target: target.clone(),
        factors,
    })
}

/// The untracked `twist` of `legs` on `space` as a [`ScaleBlocksOp`] with
/// the same factors, from the same staged θ, `None` when every factor is
/// one.
fn twist_op<R, D>(
    space: &BoundDynamicFusionMapSpace<R>,
    legs: &[usize],
) -> Result<Option<ScaleBlocksOp>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorTwistDispatch<R, D>,
    D: TensorScalar,
{
    let Some(theta) = super::twist_flip::staged_theta::<R, D>(space, legs)? else {
        return Ok(None);
    };
    let factor = super::twist_flip::twist_block_factor(&theta, space.space().nout(), legs, false);
    let op = scale_blocks_op::<D>(space.space(), space.space(), &|key| {
        super::block_layout::non_identity(factor(key))
    })?;
    Ok(op.factors.iter().any(Option::is_some).then_some(op))
}

impl AdSession<'_> {
    /// Sets the tolerances of the factorization pullbacks recorded from now
    /// on; a tracked factorization is refused until they are set. Each
    /// recorded factorization keeps the tolerances it was recorded with.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] unless `degeneracy_atol`, `rank_atol` (and a
    /// broadened `epsilon`) are finite and positive and `gauge_atol` is finite and
    /// non-negative.
    pub fn set_factorization_tol(&mut self, tol: FactorizationAdTol) -> Result<(), Error> {
        self.state.factorization_tol = Some(tol.check()?);
        Ok(())
    }

    /// The [`Caution`]s this session's pullbacks recorded, in the order
    /// their (operation, sector) pairs first occurred.
    ///
    /// A session keeps one caution per operation and coupled sector, the
    /// worst it has seen: the largest gauge residual, the smallest gap, and
    /// the `ε` of the record with the largest residual (the latest on a
    /// tie). So a session that differentiates repeatedly (an optimization
    /// loop) holds at most one per pair, and a milder later pullback never
    /// hides a worse one. Reading does not clear them; they are dropped with
    /// the session.
    pub fn cautions(&self) -> Vec<Caution> {
        self.state.log().with(|log| log.cautions.clone())
    }

    /// A tracked copy of `t` that gradients are taken with respect to.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a compact diagonal or a lazy adjoint (call
    /// [`TensorMap::materialize`] first); [`Error::Autodiff`] when the AD
    /// engine refuses the payload.
    pub fn variable<R, D: TensorScalar>(
        &mut self,
        t: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D, Tracked>, Error> {
        self.track(t, true)
    }

    /// A tracked copy of `t` that carries no gradient: [`Self::grad`],
    /// [`Self::vjp`] and [`Self::jvp`] with respect to it are refused.
    ///
    /// # Errors
    ///
    /// As [`Self::variable`].
    pub fn constant<R, D: TensorScalar>(
        &mut self,
        t: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D, Tracked>, Error> {
        self.track(t, false)
    }

    fn track<R, D: TensorScalar>(
        &mut self,
        t: &TensorMap<R, D>,
        variable: bool,
    ) -> Result<TensorMap<R, D, Tracked>, Error> {
        let tensor = host_tensor(t.dense_data()?)?;
        let value = self
            .runtime
            .eager
            .with_eager_session(&mut *self.engine, |session| {
                if variable {
                    session.variable_from(tensor)
                } else {
                    session.constant_from(tensor)
                }
            })
            .map_err(ad_error)?;
        Ok(TensorMap {
            runtime: t.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                t.logical_space().clone(),
                Tracked { value },
            )),
        })
    }

    /// A tracked scalar parameter (a coupling or an inverse temperature)
    /// that derivatives are taken with respect to ([`Self::grad`],
    /// [`Self::jvp`]); it enters a loss through [`AdScalar`] arithmetic and
    /// [`TensorMap::scale`].
    ///
    /// # Errors
    ///
    /// [`Error::Autodiff`] when the AD engine refuses the value.
    pub fn scalar_variable<D: TensorScalar>(&mut self, x: D) -> Result<AdScalar, Error> {
        let tensor = Tensor::from_vec_col_major(Vec::new(), vec![x]).map_err(ad_error)?;
        let value = self
            .runtime
            .eager
            .with_eager_session(&mut *self.engine, |session| session.variable_from(tensor))
            .map_err(ad_error)?;
        Ok(AdScalar { value })
    }

    /// The untracked value of `t`: a tracked tensor's on the same spaces,
    /// or an [`AdScalar`]'s widened to `Complex64` (a real scalar has a zero
    /// imaginary part). It is how a derivative, which is itself tracked, is
    /// read.
    ///
    /// # Errors
    ///
    /// [`Error::Autodiff`] when the value cannot be read.
    pub fn value<T: AdTracked + ?Sized>(&self, t: &T) -> Result<T::Value, Error> {
        t.detach()
    }

    /// The gradient of `Re(loss)` with respect to `wrt`, a tracked tensor or
    /// a [`Self::scalar_variable`], in TensorKit's convention: `d Re(loss) =
    /// Re inner(grad, δwrt)` (for a scalar, `Re(conj(grad) δwrt)`).
    ///
    /// The gradient is tracked: it differentiates again ([`Self::jvp`] of it
    /// is a Hessian-vector product), and [`Self::value`] reads it. It is
    /// [`Self::vjp`] of `loss` with the cotangent one in `loss`'s dtype.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `wrt` carries no gradient (a constant,
    /// or computed only from constants); [`Error::GaugeDependentCotangent`]
    /// when a factorization pullback under [`DegeneracyPolicy::Strict`]
    /// receives a gauge-dependent cotangent; [`Error::UnsupportedAutodiff`]
    /// when a gradient through `svd_compact` is differentiated again;
    /// [`Error::Autodiff`] when `loss` does not depend on `wrt`, a rule is
    /// missing, or the tensors belong to another [`AdRuntime`].
    pub fn grad<W: AdTracked>(&mut self, loss: &AdScalar, wrt: &W) -> Result<W, Error> {
        let wrt_value = differentiable(wrt.eager()?)?;
        let grad = self.derivative(|session| session.grad(&loss.value, wrt_value))?;
        Ok(wrt.with_eager(grad))
    }

    /// The vector-Jacobian product: the cotangent of `wrt` given the
    /// cotangent of `out`, both in TensorKit's convention. `out` and `wrt`
    /// are each a tracked tensor or an [`AdScalar`]; a cotangent is an
    /// [`AdTangent`] of `out`. Tracked, as [`Self::grad`], and of `wrt`'s
    /// kind.
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`] or `SpaceMismatch` when a tensor
    /// `cotangent` is not on `out`'s runtime and space; [`Error::Autodiff`]
    /// when a scalar cotangent has another dtype than `out`; otherwise as
    /// [`Self::grad`].
    pub fn vjp<O: AdTracked + ?Sized, W: AdTracked>(
        &mut self,
        out: &O,
        wrt: &W,
        cotangent: &(impl AdTangent<O> + ?Sized),
    ) -> Result<W, Error> {
        let seed = cotangent.seed(out)?;
        let (out, wrt_value) = (out.eager()?, differentiable(wrt.eager()?)?);
        let result = self.derivative(|session| {
            let seed = session.constant_from(seed)?;
            session.vjp(out, wrt_value, &seed)
        })?;
        Ok(wrt.with_eager(result))
    }

    /// The Jacobian-vector product: the tangent of `out` given the tangent
    /// of `wrt`. `out` and `wrt` are each a tracked tensor or an
    /// [`AdScalar`] (a [`Self::scalar_variable`] as `wrt`); a tangent is an
    /// [`AdTangent`] of `wrt`. Tracked, as [`Self::grad`], and of `out`'s
    /// kind, so `jvp` of it is a second directional derivative.
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`] or `SpaceMismatch` when a tensor `tangent`
    /// is not on `wrt`'s runtime and space; [`Error::Autodiff`] when a
    /// scalar tangent has
    /// another dtype than `wrt`, or `wrt` is not a variable itself;
    /// otherwise as [`Self::grad`].
    pub fn jvp<O: AdTracked, W: AdTracked + ?Sized>(
        &mut self,
        out: &O,
        wrt: &W,
        tangent: &(impl AdTangent<W> + ?Sized),
    ) -> Result<O, Error> {
        Ok(out.with_eager(self.jvp_value(out.eager()?, wrt, tangent)?))
    }

    /// The tracked tangent of `out` along `tangent` of `wrt`.
    fn jvp_value<W: AdTracked + ?Sized>(
        &mut self,
        out: &EagerTensor,
        wrt: &W,
        tangent: &(impl AdTangent<W> + ?Sized),
    ) -> Result<EagerTensor, Error> {
        let seed = tangent.seed(wrt)?;
        let wrt = differentiable(wrt.eager()?)?;
        self.derivative(|session| {
            let seed = session.constant_from(seed)?;
            session.jvp(out, wrt, &seed)
        })
    }

    /// Runs one derivative call with this session's log active, so its
    /// executors' typed refusals and cautions reach the session.
    fn derivative(
        &mut self,
        f: impl FnOnce(&mut tenferro_ad::EagerSession<'_>) -> tenferro_ad::Result<EagerTensor>,
    ) -> Result<EagerTensor, Error> {
        let _active = self.state.log().activate();
        self.runtime
            .eager
            .with_eager_session(&mut *self.engine, f)
            .map_err(|error| self.state.log().take(error))
    }
}

/// `seed`'s payload, after the checks an elementwise operation makes against
/// `on`: runtime first, then space.
fn seed<R, D: TensorScalar>(
    on: &TensorMap<R, D, Tracked>,
    seed: &TensorMap<R, D>,
) -> Result<Tensor, Error> {
    if !on.runtime.same_runtime(&seed.runtime) {
        return Err(Error::RuntimeMismatch);
    }
    if on.logical_space().space() != seed.logical_space().space() {
        return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
            message: "the seed lives on another space or block layout",
        }));
    }
    host_tensor(seed.dense_data()?)
}

mod tracked {
    use super::{AdScalar, EagerTensor, Error, Tensor, TensorMap, TensorScalar, Tracked};

    /// A tracked value's eager value, and the same kind of value around
    /// another one (a derivative with respect to it).
    pub trait Sealed {
        fn eager(&self) -> Result<&EagerTensor, Error>;

        fn with_eager(&self, value: EagerTensor) -> Self
        where
            Self: Sized;

        fn detach(&self) -> Result<<Self as super::AdTracked>::Value, Error>
        where
            Self: super::AdTracked;
    }

    /// A tangent's payload, checked against the variable `W`.
    pub trait Tangent<W: ?Sized> {
        fn seed(&self, wrt: &W) -> Result<Tensor, Error>;
    }

    impl<R, D: TensorScalar> Sealed for TensorMap<R, D, Tracked> {
        fn eager(&self) -> Result<&EagerTensor, Error> {
            super::payload(self)
        }

        fn with_eager(&self, value: EagerTensor) -> Self {
            self.published(self.logical_space().clone(), Tracked { value })
        }

        fn detach(&self) -> Result<<Self as super::AdTracked>::Value, Error> {
            super::untracked(self, super::payload(self)?)
        }
    }

    impl<R, D: TensorScalar> super::AdTracked for TensorMap<R, D, Tracked> {
        type Value = TensorMap<R, D>;
    }

    impl<R, D: TensorScalar> Tangent<TensorMap<R, D, Tracked>> for TensorMap<R, D> {
        fn seed(&self, wrt: &TensorMap<R, D, Tracked>) -> Result<Tensor, Error> {
            super::seed(wrt, self)
        }
    }

    impl<R, D: TensorScalar> super::AdTangent<TensorMap<R, D, Tracked>> for TensorMap<R, D> {}

    impl Sealed for AdScalar {
        fn eager(&self) -> Result<&EagerTensor, Error> {
            Ok(&self.value)
        }

        fn with_eager(&self, value: EagerTensor) -> Self {
            AdScalar { value }
        }

        fn detach(&self) -> Result<<Self as super::AdTracked>::Value, Error> {
            self.read()
        }
    }

    impl super::AdTracked for AdScalar {
        type Value = num_complex::Complex64;
    }

    macro_rules! scalar_tangent {
        ($($t:ty),*) => {$(
            impl Tangent<AdScalar> for $t {
                fn seed(&self, _: &AdScalar) -> Result<Tensor, Error> {
                    Tensor::from_vec_col_major(Vec::new(), vec![*self]).map_err(super::ad_error)
                }
            }
            impl super::AdTangent<AdScalar> for $t {}
        )*};
    }
    scalar_tangent!(f32, f64, num_complex::Complex32, num_complex::Complex64);
}

/// A tracked value: a tracked tensor, or an [`AdScalar`]. Derivatives are
/// taken with respect to one ([`AdSession::grad`], [`AdSession::jvp`]) and
/// [`AdSession::value`] reads one as `Value`.
pub trait AdTracked: tracked::Sealed {
    /// The untracked value: a Host tensor on the same spaces, or the
    /// scalar widened to `Complex64`.
    type Value;
}

/// A tangent of the tracked value `W` in [`AdSession::jvp`]: a Host tensor
/// on a tracked tensor's space, or a plain `f32`, `f64`, `Complex32` or
/// `Complex64` of an [`AdScalar`] variable's dtype.
pub trait AdTangent<W: ?Sized>: tracked::Tangent<W> {}

impl SessionState {
    fn log(&self) -> LogHandle {
        LogHandle(Arc::clone(&self.log))
    }
}

/// [`Error::UnsupportedAutodiff`] for `operation`.
fn unsupported(operation: &'static str) -> Error {
    Error::UnsupportedAutodiff { operation }
}

fn ad_error(error: impl std::fmt::Display) -> Error {
    Error::Autodiff(error.to_string())
}

/// The eager value of an owned tracked tensor.
fn payload<R, D>(t: &TensorMap<R, D, Tracked>) -> Result<&EagerTensor, Error> {
    match &t.repr {
        TypedTensorRepr::Owned(body) => match body.data.as_ref() {
            TypedData::Dense(tracked) => Ok(&tracked.value),
            TypedData::Diagonal(_) => Err(Error::Internal("a tracked tensor is dense")),
        },
        TypedTensorRepr::Adjoint(_) => Err(Error::Internal("a tracked adjoint is recorded owned")),
    }
}

/// The eager value of `wrt`, refused when it carries no gradient.
fn differentiable(value: &EagerTensor) -> Result<&EagerTensor, Error> {
    if !value.tracks_grad() {
        return Err(Error::InvalidArgument(
            "wrt carries no gradient: it is a constant or computed only from constants".into(),
        ));
    }
    Ok(value)
}

/// The refusal of a tracked operation outside an [`AdSession`].
fn outside_session() -> Error {
    Error::InvalidArgument(
        "a tracked tensor runs only with its AdSession as the execution context".into(),
    )
}

/// The engine of the [`AdSession`] `engines` came from.
fn ad_engine<'e>(
    engines: &'e mut Engines<'_>,
) -> Result<&'e mut dyn tenferro_runtime::ExecutionEngine, Error> {
    engines.ad_engine().ok_or_else(outside_session)
}

/// Applies `op` to tracked payloads, recording it on the session's engine
/// once the engine is admitted to run its Host executor: every output.
fn record_all(
    engines: &mut Engines<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
) -> Result<Vec<EagerTensor>, Error> {
    admit_host_engine(engines)?;
    apply_eager(ad_engine(engines)?, op, inputs).map_err(ad_error)
}

/// [`record_all`] of a one-output op.
fn record(
    engines: &mut Engines<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
) -> Result<EagerTensor, Error> {
    record_all(engines, op, inputs)?
        .pop()
        .ok_or(Error::Internal("an extension op returns its one output"))
}

/// Records `map` of one payload in its family's [`MapOp`].
fn record_map<M: StructuralMap>(
    engines: &mut Engines<'_>,
    map: M,
    input: &EagerTensor,
) -> Result<EagerTensor, Error>
where
    MapOp<M::Family>: ExtensionOp,
{
    let op = MapOp::<M::Family>(Arc::new(map), std::marker::PhantomData);
    record(engines, Arc::new(op), &[input])
}

/// A rank-1 tenferro tensor holding a copy of `data`.
fn host_tensor<D: TensorScalar>(data: &[D]) -> Result<Tensor, Error> {
    Tensor::from_vec_col_major(vec![data.len()], data.to_vec()).map_err(ad_error)
}

/// The Host tensor on `runtime` and `space` holding `data`.
fn host<R, D>(
    runtime: &Runtime,
    space: &BoundDynamicFusionMapSpace<R>,
    data: Vec<D>,
) -> TensorMap<R, D> {
    TensorMap {
        runtime: runtime.clone(),
        repr: owned_repr(TypedTensorBody::dense(space.clone(), data)),
    }
}

/// The Host tensor on `like`'s runtime and logical space holding `value`.
fn untracked<R, D: TensorScalar>(
    like: &TensorMap<R, D, Tracked>,
    value: &EagerTensor,
) -> Result<TensorMap<R, D>, Error> {
    let guard = value.value().map_err(ad_error)?;
    let data = guard.as_slice::<D>().map_err(ad_error)?;
    if data.len() != like.logical_space().space().required_len() {
        return Err(Error::Internal("a tracked payload has its space's length"));
    }
    Ok(host(&like.runtime, like.logical_space(), data.to_vec()))
}

/// The layout a weighted reduction reads: the block structure, its codomain
/// arity and `dim(c)` per coupled sector.
#[derive(Clone, Debug)]
struct Weighted {
    structure: Arc<BlockStructure>,
    nout: usize,
    unique: bool,
    /// `dim(c)` per coupled sector, sorted by sector; empty when `unique`
    /// and the operation does not ask for them (`inner` never reads a
    /// unique-fusion weight; `tr` and the rescue pass of `norm` do).
    weights: Arc<[(SectorId, f64)]>,
}

impl Weighted {
    /// The layout of `space`, with `dim(c)` read for every coupled sector
    /// when `every`, else only for non-unique fusion.
    fn of<R>(space: &BoundDynamicFusionMapSpace<R>, every: bool) -> Result<Self, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedSpaceModeDispatch<R>,
    {
        let provider = space.provider();
        let structure = space.space().structure();
        let nout = space.space().nout();
        let unique = <R::Mode as TypedTensorModeDispatch<R>>::fusion_style(EXEC, provider)
            == symtn_core::FusionStyleKind::Unique;
        let mut weights = Vec::new();
        if every || !unique {
            let mut dim = run_cached_dim(provider);
            for region in super::numeric::sector_regions(structure, nout)?.iter() {
                weights.push((region.coupled(), dim(region.coupled())?));
            }
            weights.sort_by_key(|&(sector, _)| sector);
            weights.dedup_by_key(|&mut (sector, _)| sector);
        }
        Ok(Self {
            structure: structure.clone(),
            nout,
            unique,
            weights: weights.into(),
        })
    }

    fn weight_of(&self, sector: SectorId) -> Result<f64, Error> {
        self.weights
            .binary_search_by_key(&sector, |&(key, _)| key)
            .map(|index| self.weights[index].1)
            .map_err(|_| Error::Internal("every coupled sector has a weight"))
    }

    fn hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.structure.required_len());
        hasher.write_usize(self.nout);
        hasher.write_u8(u8::from(self.unique));
        for &(sector, weight) in self.weights.iter() {
            std::hash::Hash::hash(&sector, &mut HasherRef(hasher));
            hasher.write_u64(weight.to_bits());
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.nout == other.nout
            && self.unique == other.unique
            && self.structure == other.structure
            && self.weights.len() == other.weights.len()
            && self.weights.iter().zip(other.weights.iter()).all(
                |(&(lhs_sector, lhs), &(rhs_sector, rhs))| {
                    lhs_sector == rhs_sector && lhs.to_bits() == rhs.to_bits()
                },
            )
    }

    /// `Σ_c dim(c) · Σ conj(a_c) b_c` on `engine`: the untracked `inner`
    /// kernel.
    fn inner<D: TensorScalar>(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        lhs: &[D],
        rhs: &[D],
    ) -> Result<D, Error> {
        host_weighted_inner(
            engine,
            self.unique,
            &self.structure,
            self.nout,
            lhs,
            rhs,
            |sector| self.weight_of(sector),
        )
    }
}

/// One symtn extension op: its family, payload identity and output metadata.
/// `extension_op!` derives the [`ExtensionOp`] impl from it; every symtn op
/// is pure, has one output, and allocates it fresh.
trait SymtnOp: Clone + std::fmt::Debug + Send + Sync + 'static {
    const FAMILY: &'static str;

    fn arity(&self) -> usize {
        1
    }

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &Self) -> bool;

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)>;
}

macro_rules! extension_op {
    ($($op:ty),* $(,)?) => {$(
        impl ExtensionOp for $op {
            fn family_id(&self) -> &'static str {
                <$op as SymtnOp>::FAMILY
            }

            fn payload_hash(&self, hasher: &mut dyn Hasher) {
                SymtnOp::key(self, hasher);
            }

            fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
                other
                    .as_any()
                    .downcast_ref::<Self>()
                    .is_some_and(|other| SymtnOp::same(self, other))
            }

            fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
                Arc::new(self.clone())
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn input_count(&self) -> usize {
                SymtnOp::arity(self)
            }

            fn output_count(&self) -> usize {
                1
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
                Ok(vec![SymtnOp::output_meta(self, ctx)?])
            }
        }
    )*};
}

/// [`ExtensionOp`] for an op that runs a rule-typed `map` (`key`, `same`,
/// `output_lens`) under the tolerances `tol`, in family `$family` with
/// `$inputs` inputs; one output per map output, each a flat payload of the
/// first input's dtype.
macro_rules! map_extension_op {
    ($op:ty, $family:expr, $inputs:expr) => {
        impl ExtensionOp for $op {
            fn family_id(&self) -> &'static str {
                $family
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
                $inputs
            }

            fn output_count(&self) -> usize {
                self.map.output_lens().len()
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
    };
}

/// `alpha·x`, or `alpha·x + beta·y`, on flat payloads.
#[derive(Clone, Debug)]
struct CombineOp {
    /// The coefficients widened exactly from the payload dtype.
    alpha: num_complex::Complex64,
    beta: Option<num_complex::Complex64>,
}

/// `alpha·x`, or `alpha·x + beta·y`, with real coefficients.
fn combine(alpha: f64, beta: Option<f64>) -> CombineOp {
    CombineOp {
        alpha: num_complex::Complex64::new(alpha, 0.0),
        beta: beta.map(|beta| num_complex::Complex64::new(beta, 0.0)),
    }
}

/// `Σ_c dim(c) · Σ conj(a_c) b_c` of two flat payloads on one structure.
#[derive(Clone, Debug)]
struct InnerOp(Weighted);

/// `payload · scalar`: a flat payload scaled by a rank-0 tracked scalar.
/// It carries the payload's layout because its transpose toward the scalar
/// is the weighted inner product.
#[derive(Clone, Debug)]
struct ScaleByOp(Weighted);

/// The materialized adjoint: the payload on `parent` written as the payload
/// on its adjoint space `adjoint`, every block conjugate-transposed.
#[derive(Clone, Debug)]
struct AdjointOp {
    parent: DynamicFusionMapSpace,
    adjoint: DynamicFusionMapSpace,
}

impl AdjointOp {
    /// The materialized adjoint of a lazy adjoint's parent onto its space.
    fn of<R>(lazy: &symtn_tensors::LazyAdjointSpace<R>) -> Self {
        Self {
            parent: lazy.parent().space().clone(),
            adjoint: lazy.logical().space().clone(),
        }
    }
}

/// `norm(x, 2)`, an `f64` like the untracked norm for every payload dtype.
#[derive(Clone, Debug)]
struct NormOp(Weighted);

/// `tr(x) = Σ_c dim(c) · tr(x_c)` of an endomorphism's payload.
#[derive(Clone, Debug)]
struct TrOp(Weighted);

/// `s · id` on an endomorphism's layout, from a rank-0 `s`: the transpose
/// of [`TrOp`].
#[derive(Clone, Debug)]
struct TraceIdentityOp(Weighted);

/// The value of a rank-0 tensor's payload.
#[derive(Clone, Debug)]
struct ScalarOp;

/// A structural linear map of one payload ([`StructuralMap`]) recorded in
/// family `F`, erased over the rule and payload dtype it was recorded with.
#[derive(Clone, Debug)]
struct MapOp<F>(Arc<dyn PayloadTransform>, std::marker::PhantomData<F>);

/// The family of a [`MapOp`].
trait MapFamily: Clone + std::fmt::Debug + Send + Sync + 'static {
    const FAMILY: &'static str;
}

/// The tree transforms (`permute`, `braid`, `transpose`, `repartition`).
#[derive(Clone, Debug)]
struct TreeTransform;

impl MapFamily for TreeTransform {
    const FAMILY: &'static str = TREE_TRANSFORM_FAMILY;
}

type TransformOp = MapOp<TreeTransform>;

/// A rule-typed structural linear map of one payload, from `input_space` to
/// `output_space`: the untracked kernel on a borrowed payload, and its
/// adjoint in TensorKit's metric, a map of the same family.
trait StructuralMap: std::fmt::Debug + Send + Sync + Sized + 'static {
    type Family: MapFamily;
    type Rule: TypedSectorAdmission<Mode: TypedTensorModeDispatch<Self::Rule>>;
    type Scalar: TensorScalar;

    fn runtime(&self) -> &Runtime;

    fn input_space(&self) -> &BoundDynamicFusionMapSpace<Self::Rule>;

    fn output_space(&self) -> &BoundDynamicFusionMapSpace<Self::Rule>;

    /// The untracked map of `input`, a payload on [`Self::input_space`],
    /// as a payload on [`Self::output_space`].
    fn apply(
        &self,
        engines: &mut Engines<'_>,
        input: &[Self::Scalar],
    ) -> Result<Vec<Self::Scalar>, FacadeError<Self::Rule>>;

    fn key(&self, hasher: &mut dyn Hasher);

    /// Equality on every field but the runtime.
    fn same(&self, other: &Self) -> bool;

    fn adjoint(&self) -> Self;
}

/// What [`MapOp`] needs of its [`StructuralMap`], with the rule and dtype
/// erased.
trait PayloadTransform: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn output_len(&self) -> usize;

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn PayloadTransform) -> bool;

    /// The untracked map of `input`.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;

    fn adjoint(&self) -> Arc<dyn PayloadTransform>;
}

impl<M: StructuralMap> PayloadTransform for M {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_len(&self) -> usize {
        self.output_space().space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        StructuralMap::key(self, hasher);
    }

    fn same(&self, other: &dyn PayloadTransform) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime().same_runtime(other.runtime()) && StructuralMap::same(self, other)
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = failure(M::Family::FAMILY);
        let input = input.as_slice::<M::Scalar>()?;
        if input.len() != self.input_space().space().required_len() {
            return Err(fail(&"a structural map's input has its space's length"));
        }
        let output = self
            .apply(&mut Engines::single(engine), input)
            .map_err(|error| fail(&error))?;
        payload_output(output)
    }

    fn adjoint(&self) -> Arc<dyn PayloadTransform> {
        Arc::new(StructuralMap::adjoint(self))
    }
}

/// An executor's output: the payload of the untracked result, which must
/// be on the space the recording staged.
fn finish<R, D: TensorScalar>(
    family: &'static str,
    output: Result<TensorMap<R, D>, impl std::fmt::Display>,
    staged: &BoundDynamicFusionMapSpace<R>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let fail = failure(family);
    let output = output.map_err(|error| fail(&error))?;
    require_staged(output.logical_space(), staged).map_err(|error| fail(&error))?;
    payload_output(into_dense_payload(output).map_err(|error| fail(&error))?)
}

/// Refuses a result `published` on another space than the one the recording
/// `staged`.
fn require_staged<R>(
    published: &BoundDynamicFusionMapSpace<R>,
    staged: &BoundDynamicFusionMapSpace<R>,
) -> Result<(), Error> {
    if published.space() != staged.space() {
        return Err(Error::Internal(
            "the operation published another space than it staged",
        ));
    }
    Ok(())
}

/// `operation` of a payload on `source`, publishing on `target`.
struct TreeTransformMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    target: BoundDynamicFusionMapSpace<R>,
    operation: TreeTransformOperation,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for TreeTransformMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeTransformMap")
            .field("operation", &self.operation)
            .finish_non_exhaustive()
    }
}

/// `invperm(p)`.
fn inverse(p: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let p: Vec<usize> = p.into_iter().collect();
    let mut inverse = vec![0; p.len()];
    for (position, &axis) in p.iter().enumerate() {
        inverse[axis] = position;
    }
    inverse
}

/// The inverse of `operation` on a source with `nout` codomain axes, in
/// TensorKit's pullback convention: the permutation
/// `invperm(linearize(p))` split at the source's codomain rank, and for a
/// braid the source levels permuted to the output's axes
/// (`levels[p]`), so every strand keeps its level and crosses back the way
/// it came (TensorKit `src/pullbacks/indexmanipulations.jl:18-21`,
/// `braid_pb`; `ext/TensorKitChainRulesCoreExt/linalg.jl:62-81` for
/// `permute` and `transpose`).
fn inverse_operation(operation: &TreeTransformOperation, nout: usize) -> TreeTransformOperation {
    let forward: Vec<usize> = operation
        .codomain_permutation()
        .iter()
        .chain(operation.domain_permutation())
        .copied()
        .collect();
    let inverse = inverse(forward.iter().copied());
    let (codomain, domain) = inverse.split_at(nout);
    let (codomain, domain) = (codomain.iter().copied(), domain.iter().copied());
    match operation.kind() {
        TreeTransformOperationKind::Permute => TreeTransformOperation::permute(codomain, domain),
        TreeTransformOperationKind::Transpose => {
            TreeTransformOperation::transpose(codomain, domain)
        }
        TreeTransformOperationKind::Braid => {
            let levels: Vec<usize> = operation
                .codomain_levels()
                .iter()
                .chain(operation.domain_levels())
                .copied()
                .collect();
            let levels: Vec<usize> = forward.iter().map(|&axis| levels[axis]).collect();
            let (out_codomain, out_domain) =
                levels.split_at(operation.codomain_permutation().len());
            TreeTransformOperation::braid(
                codomain,
                domain,
                out_codomain.iter().copied(),
                out_domain.iter().copied(),
            )
        }
    }
}

impl<R, D> StructuralMap for TreeTransformMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorTransformDispatch<R, D>,
    D: TensorScalar,
{
    type Family = TreeTransform;
    type Rule = R;
    type Scalar = D;

    fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    fn input_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        &self.source
    }

    fn output_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        &self.target
    }

    fn apply(&self, engines: &mut Engines<'_>, input: &[D]) -> Result<Vec<D>, FacadeError<R>> {
        let (space, data) = <R::Mode as TypedTensorTransformDispatch<R, D>>::transform_payload(
            EXEC,
            engines,
            &self.source,
            Some(input),
            &self.operation,
        )?;
        require_staged(&space, &self.target)?;
        Ok(data.ok_or(Error::Internal("a transform of a payload replays it"))?)
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.source.space().required_len());
        hasher.write_usize(self.target.space().required_len());
        std::hash::Hash::hash(&self.operation, &mut HasherRef(hasher));
    }

    fn same(&self, other: &Self) -> bool {
        self.operation == other.operation
            && self.source.space() == other.source.space()
            && self.target.space() == other.target.space()
    }

    /// The pullback of every tree transform in TensorKit is the inverse
    /// transform (`permute`/`transpose`:
    /// `ext/TensorKitChainRulesCoreExt/linalg.jl:62-81`; `braid`:
    /// `src/pullbacks/indexmanipulations.jl:18-31`). It is the adjoint in
    /// TensorKit's dimension-weighted metric because a tree transform of a
    /// unitary category (unitary F and R in a unitary gauge) is an isometry
    /// of that metric; symtn's admitted rules are unitary, the invariant its
    /// own inverse twist (`twist_factor_with_inverse`), inverse flip and
    /// lazy-adjoint transforms (`lazy_adjoint_of_transformed_parent`) already
    /// rest on. Its plan is the inverse operation's own, from the same
    /// cache.
    fn adjoint(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            source: self.target.clone(),
            target: self.source.clone(),
            operation: inverse_operation(&self.operation, self.source.space().nout()),
            dtype: std::marker::PhantomData,
        }
    }
}

/// The dense payload of `t`, moved out when `t` owns it alone (a freshly
/// published result does), else copied.
fn into_dense_payload<R, D: TensorScalar>(t: TensorMap<R, D>) -> Result<Vec<D>, Error> {
    if let TypedTensorRepr::Owned(body) = &t.repr {
        if Arc::strong_count(body) == 1 && Arc::strong_count(&body.data) == 1 {
            let TypedTensorRepr::Owned(body) = t.repr else {
                return Err(Error::Internal("an owned tensor stays owned"));
            };
            let body = Arc::try_unwrap(body)
                .map_err(|_| Error::Internal("a uniquely owned body unwraps"))?;
            return match Arc::try_unwrap(body.data) {
                Ok(TypedData::Dense(data)) => Ok(data),
                Ok(TypedData::Diagonal(_)) => Err(Error::Internal("a transform result is dense")),
                Err(data) => match &*data {
                    TypedData::Dense(data) => Ok(data.clone()),
                    TypedData::Diagonal(_) => Err(Error::Internal("a transform result is dense")),
                },
            };
        }
    }
    Ok(t.dense_data()?.to_vec())
}

/// Every block of a payload scaled by its own factor (`None` leaves it
/// untouched), published on `target`, whose layout is `source`'s: the
/// `twist` and `flip` kernel.
#[derive(Clone, Debug)]
struct ScaleBlocksOp {
    source: DynamicFusionMapSpace,
    target: DynamicFusionMapSpace,
    /// Per block of `target`, widened exactly from the payload dtype.
    factors: Arc<[Option<num_complex::Complex64>]>,
}

fn hash_bits(hasher: &mut dyn Hasher, value: num_complex::Complex64) {
    hasher.write_u64(value.re.to_bits());
    hasher.write_u64(value.im.to_bits());
}

fn same_bits(lhs: num_complex::Complex64, rhs: num_complex::Complex64) -> bool {
    lhs.re.to_bits() == rhs.re.to_bits() && lhs.im.to_bits() == rhs.im.to_bits()
}

/// The first input's dtype and shape, the output of a payload-to-payload op.
fn same_as_input(
    ctx: &mut ExtensionShapeContext<'_>,
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    Ok((ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec()))
}

/// A rank-0 output of the first input's dtype.
fn scalar_of_input(
    ctx: &mut ExtensionShapeContext<'_>,
) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
    Ok((ctx.input_dtype(0)?, Vec::new()))
}

impl SymtnOp for CombineOp {
    const FAMILY: &'static str = COMBINE_FAMILY;

    fn arity(&self) -> usize {
        1 + usize::from(self.beta.is_some())
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hash_bits(hasher, self.alpha);
        if let Some(beta) = self.beta {
            hash_bits(hasher, beta);
        }
    }

    fn same(&self, other: &Self) -> bool {
        same_bits(self.alpha, other.alpha)
            && match (self.beta, other.beta) {
                (None, None) => true,
                (Some(lhs), Some(rhs)) => same_bits(lhs, rhs),
                _ => false,
            }
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        if self.beta.is_some() {
            let (lhs, rhs) = (ctx.input_shape(0)?.to_vec(), ctx.input_shape(1)?.to_vec());
            if lhs.len() != 1 || rhs.len() != 1 {
                return Err(tenferro_tensor::Error::rank_mismatch(
                    COMBINE_FAMILY,
                    1,
                    lhs.len().max(rhs.len()),
                ));
            }
            ctx.require_equal(lhs[0].clone(), rhs[0].clone())?;
        }
        same_as_input(ctx)
    }
}

impl SymtnOp for InnerOp {
    const FAMILY: &'static str = INNER_FAMILY;

    fn arity(&self) -> usize {
        2
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        let (lhs, rhs) = (ctx.input_shape(0)?.to_vec(), ctx.input_shape(1)?.to_vec());
        if lhs.len() != 1 || rhs.len() != 1 {
            return Err(tenferro_tensor::Error::rank_mismatch(
                INNER_FAMILY,
                1,
                lhs.len().max(rhs.len()),
            ));
        }
        ctx.require_equal(lhs[0].clone(), rhs[0].clone())?;
        scalar_of_input(ctx)
    }
}

impl SymtnOp for ScaleByOp {
    const FAMILY: &'static str = SCALE_BY_FAMILY;

    fn arity(&self) -> usize {
        2
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        let scalar = ctx.input_shape(1)?.len();
        if scalar != 0 {
            return Err(tenferro_tensor::Error::rank_mismatch(
                SCALE_BY_FAMILY,
                0,
                scalar,
            ));
        }
        same_as_input(ctx)
    }
}

impl SymtnOp for AdjointOp {
    const FAMILY: &'static str = ADJOINT_FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        for space in [&self.parent, &self.adjoint] {
            hasher.write_usize(space.required_len());
            hasher.write_usize(space.nout());
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.parent == other.parent && self.adjoint == other.adjoint
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((
            ctx.input_dtype(0)?,
            vec![SymDim::from(self.adjoint.required_len())],
        ))
    }
}

impl SymtnOp for NormOp {
    const FAMILY: &'static str = NORM_FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }

    fn output_meta(
        &self,
        _: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((DType::F64, Vec::new()))
    }
}

impl SymtnOp for TrOp {
    const FAMILY: &'static str = TR_FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        scalar_of_input(ctx)
    }
}

impl SymtnOp for TraceIdentityOp {
    const FAMILY: &'static str = TRACE_IDENTITY_FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((
            ctx.input_dtype(0)?,
            vec![SymDim::from(self.0.structure.required_len())],
        ))
    }
}

impl SymtnOp for ScalarOp {
    const FAMILY: &'static str = SCALAR_FAMILY;

    fn key(&self, _: &mut dyn Hasher) {}

    fn same(&self, _: &Self) -> bool {
        true
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        scalar_of_input(ctx)
    }
}

impl<F: MapFamily> SymtnOp for MapOp<F> {
    const FAMILY: &'static str = F::FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        self.0.key(hasher);
    }

    fn same(&self, other: &Self) -> bool {
        self.0.same(&*other.0)
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        Ok((ctx.input_dtype(0)?, vec![SymDim::from(self.0.output_len())]))
    }
}

impl SymtnOp for ScaleBlocksOp {
    const FAMILY: &'static str = SCALE_BLOCKS_FAMILY;

    fn key(&self, hasher: &mut dyn Hasher) {
        for space in [&self.source, &self.target] {
            hasher.write_usize(space.required_len());
            hasher.write_usize(space.nout());
        }
        for factor in self.factors.iter() {
            match factor {
                Some(factor) => hash_bits(hasher, *factor),
                None => hasher.write_u8(0),
            }
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.source == other.source
            && self.target == other.target
            && self.factors.len() == other.factors.len()
            && self
                .factors
                .iter()
                .zip(other.factors.iter())
                .all(|pair| match pair {
                    (Some(lhs), Some(rhs)) => same_bits(*lhs, *rhs),
                    (None, None) => true,
                    _ => false,
                })
    }

    fn output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<(DType, Vec<SymDim>)> {
        same_as_input(ctx)
    }
}

extension_op!(
    TransformOp,
    TraceOp,
    LegOp,
    ScaleBlocksOp,
    CombineOp,
    InnerOp,
    ScaleByOp,
    AdjointOp,
    NormOp,
    TrOp,
    TraceIdentityOp,
    ScalarOp,
);

/// `&mut dyn Hasher` as a `Hasher`, so a key type's `Hash` feeds it.
struct HasherRef<'a>(&'a mut dyn Hasher);

impl Hasher for HasherRef<'_> {
    fn finish(&self) -> u64 {
        self.0.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }
}

/// Runs `$body` with `$d` bound to the payload dtype of `$dtype`.
macro_rules! with_dtype {
    ($dtype:expr, $family:expr, |$d:ident| $body:expr) => {
        match $dtype {
            DType::F64 => {
                type $d = f64;
                $body
            }
            DType::F32 => {
                type $d = f32;
                $body
            }
            DType::C64 => {
                type $d = num_complex::Complex64;
                $body
            }
            DType::C32 => {
                type $d = num_complex::Complex32;
                $body
            }
            other => Err(tenferro_tensor::Error::unsupported_dtype(
                $family,
                other,
                "symtn payloads are f32, f64, Complex32 or Complex64",
            )),
        }
    };
}

/// A backend failure of `family`'s executor, carrying an error's text.
fn failure(
    family: &'static str,
) -> impl Fn(&dyn std::fmt::Display) -> tenferro_tensor::Error + Copy {
    move |error| tenferro_tensor::Error::backend_failure(family, error.to_string())
}

/// [`failure`] as a `map_err` adapter.
fn failed<E: std::fmt::Display>(family: &'static str) -> impl Fn(E) -> tenferro_tensor::Error {
    move |error| failure(family)(&error)
}

/// The inputs of a `N`-input op.
fn exact<'a, 'b, const N: usize>(
    family: &'static str,
    inputs: &'a [TensorRead<'b>],
) -> tenferro_tensor::Result<&'a [TensorRead<'b>; N]> {
    inputs.try_into().map_err(|_| {
        tenferro_tensor::Error::invalid_argument(family, "inputs", "unexpected input count")
    })
}

/// The one value of a rank-0 input.
fn one_value<D: TensorScalar>(
    family: &'static str,
    input: &TensorRead<'_>,
) -> tenferro_tensor::Result<D> {
    match input.as_slice::<D>()? {
        [value] => Ok(*value),
        _ => Err(tenferro_tensor::Error::invalid_argument(
            family,
            "scalar",
            "a scalar input is one value",
        )),
    }
}

fn payload_output<D: TensorScalar>(data: Vec<D>) -> tenferro_tensor::Result<Vec<Tensor>> {
    Ok(vec![Tensor::from_vec_col_major(vec![data.len()], data)?])
}

fn scalar_output<D: TensorScalar>(value: D) -> tenferro_tensor::Result<Vec<Tensor>> {
    Ok(vec![Tensor::from_vec_col_major(Vec::new(), vec![value])?])
}

/// The executor of [`CombineOp`]: the untracked `scale`/`axpby` kernel.
fn execute_combine(
    op: &CombineOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let (x, y) = match (inputs, op.beta) {
        ([x], None) => (x, None),
        ([x, y], Some(beta)) => (x, Some((y, beta))),
        _ => {
            return Err(tenferro_tensor::Error::invalid_argument(
                COMBINE_FAMILY,
                "inputs",
                "one payload per coefficient",
            ))
        }
    };
    with_dtype!(x.dtype(), COMBINE_FAMILY, |D| {
        let alpha = <D as FactorScalar>::from_complex64(op.alpha);
        let rhs = match y {
            Some((y, beta)) => Some((
                y.as_slice::<D>()?,
                <D as FactorScalar>::from_complex64(beta),
            )),
            None => None,
        };
        payload_output(
            host_combine(engine, x.as_slice::<D>()?, alpha, rhs).map_err(failed(COMBINE_FAMILY))?,
        )
    })
}

/// The executor of [`InnerOp`]: the untracked `inner` kernel.
fn execute_inner(
    op: &InnerOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [lhs, rhs] = exact(INNER_FAMILY, inputs)?;
    with_dtype!(lhs.dtype(), INNER_FAMILY, |D| {
        let value: D =
            op.0.inner(engine, lhs.as_slice::<D>()?, rhs.as_slice::<D>()?)
                .map_err(failed(INNER_FAMILY))?;
        scalar_output(value)
    })
}

/// The executor of [`ScaleByOp`]: the untracked `scale` kernel with the
/// scalar's value as the factor.
fn execute_scale_by(
    _: &ScaleByOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input, scalar] = exact(SCALE_BY_FAMILY, inputs)?;
    with_dtype!(input.dtype(), SCALE_BY_FAMILY, |D| {
        let factor = one_value::<D>(SCALE_BY_FAMILY, scalar)?;
        payload_output(
            host_combine(engine, input.as_slice::<D>()?, factor, None)
                .map_err(failed(SCALE_BY_FAMILY))?,
        )
    })
}

/// The executor of [`AdjointOp`]: the untracked lazy adjoint's
/// materialization kernel.
fn execute_adjoint(
    op: &AdjointOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(ADJOINT_FAMILY, inputs)?;
    with_dtype!(input.dtype(), ADJOINT_FAMILY, |D| {
        payload_output(
            symtn_tensors::materialize_adjoint_data_dyn(
                &op.parent,
                &op.adjoint,
                input.as_slice::<D>()?,
                symtn_core::AllRegions,
                symtn_core::AllRegions,
            )
            .map_err(|error| failed(ADJOINT_FAMILY)(Error::from(error)))?,
        )
    })
}

/// The executor of [`NormOp`]: the untracked `norm` kernel at `p = 2`.
fn execute_norm(
    op: &NormOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(NORM_FAMILY, inputs)?;
    with_dtype!(input.dtype(), NORM_FAMILY, |D| {
        let layout = &op.0;
        scalar_output(
            host_dense_norm(
                engine,
                layout.unique,
                &layout.structure,
                layout.nout,
                input.as_slice::<D>()?,
                |sector| layout.weight_of(sector),
                2.0,
            )
            .map_err(failed(NORM_FAMILY))?,
        )
    })
}

/// The executor of [`TrOp`]: the untracked `tr` kernel.
fn execute_tr(
    op: &TrOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(TR_FAMILY, inputs)?;
    with_dtype!(input.dtype(), TR_FAMILY, |D| {
        let layout = &op.0;
        let value = weighted_trace(
            &layout.structure,
            layout.nout,
            input.as_slice::<D>()?,
            |sector| layout.weight_of(sector),
        )
        .map_err(failed(TR_FAMILY))?;
        scalar_output(<D as FactorScalar>::from_complex64(value))
    })
}

/// `value · id` on an endomorphism's payload, the adjoint of
/// `weighted_trace` in TensorKit's metric (TensorKit's `tr` pullback,
/// `scale!!(id!(similar(A)), Δtr)`): `value` on the degeneracy diagonal of
/// every block whose codomain and domain trees coincide, zero elsewhere.
fn trace_identity<D: ScalarOps>(
    structure: &BlockStructure,
    nout: usize,
    value: D,
) -> Result<Vec<D>, Error> {
    let mut data = vec![D::zero(); structure.required_len()];
    for_each_trace_diagonal(structure, nout, |_, runs| {
        for run in runs {
            run.for_each(|position| data[position] = value);
        }
        Ok::<_, Error>(())
    })?;
    Ok(data)
}

/// The executor of [`TraceIdentityOp`].
fn execute_trace_identity(
    op: &TraceIdentityOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(TRACE_IDENTITY_FAMILY, inputs)?;
    with_dtype!(input.dtype(), TRACE_IDENTITY_FAMILY, |D| {
        let value = one_value::<D>(TRACE_IDENTITY_FAMILY, input)?;
        payload_output(
            trace_identity(&op.0.structure, op.0.nout, value)
                .map_err(failed(TRACE_IDENTITY_FAMILY))?,
        )
    })
}

/// The executor of [`ScalarOp`]: the untracked `scalar` kernel.
fn execute_scalar(
    _: &ScalarOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(SCALAR_FAMILY, inputs)?;
    with_dtype!(input.dtype(), SCALAR_FAMILY, |D| {
        scalar_output(rank0_value(input.as_slice::<D>()?))
    })
}

/// The executor of a [`MapOp`]: the untracked map, which may lease its
/// context from the engine's store (a tree transform, trace or contraction
/// does), so the store tenferro lent the executor goes back into the engine
/// for it.
fn execute_map<F: MapFamily>(
    op: &MapOp<F>,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(F::FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.0.execute(engine, input)
    })
}

/// The executor of [`ScaleBlocksOp`]: the untracked `twist`/`flip` block
/// scaling.
fn execute_scale_blocks(
    op: &ScaleBlocksOp,
    _: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(SCALE_BLOCKS_FAMILY, inputs)?;
    with_dtype!(input.dtype(), SCALE_BLOCKS_FAMILY, |D| {
        payload_output(
            op.apply(input.as_slice::<D>()?)
                .map_err(failed(SCALE_BLOCKS_FAMILY))?,
        )
    })
}

/// Only the CPU engine runs the Host kernels; any other engine has no
/// borrowed-engine route.
fn cpu_engine_only<B: tenferro_tensor::Engine + 'static>(_: &dyn Any) -> bool {
    std::any::TypeId::of::<B>() == std::any::TypeId::of::<CpuEngine>()
}

macro_rules! extension_module {
    ($module:ident, $runtime:ident, $op:ident, $family:ident, $execute:ident) => {
        mod $module {
            use super::{cpu_engine_only, $execute, $family, $op};

            tenferro_runtime::extension::define_extension_runtime! {
                runtime = $runtime,
                family_id = $family,
                op_type = $op,
                execute_on_borrowed_engine = $execute,
                borrowed_engine_supported = cpu_engine_only,
            }
        }
    };
}

extension_module!(
    transform_module,
    TransformRuntime,
    TransformOp,
    TREE_TRANSFORM_FAMILY,
    execute_map
);
extension_module!(
    scale_blocks_module,
    ScaleBlocksRuntime,
    ScaleBlocksOp,
    SCALE_BLOCKS_FAMILY,
    execute_scale_blocks
);
extension_module!(
    combine_module,
    CombineRuntime,
    CombineOp,
    COMBINE_FAMILY,
    execute_combine
);
extension_module!(
    inner_module,
    InnerRuntime,
    InnerOp,
    INNER_FAMILY,
    execute_inner
);
extension_module!(
    scale_by_module,
    ScaleByRuntime,
    ScaleByOp,
    SCALE_BY_FAMILY,
    execute_scale_by
);
extension_module!(
    adjoint_module,
    AdjointRuntime,
    AdjointOp,
    ADJOINT_FAMILY,
    execute_adjoint
);
extension_module!(norm_module, NormRuntime, NormOp, NORM_FAMILY, execute_norm);
extension_module!(tr_module, TrRuntime, TrOp, TR_FAMILY, execute_tr);
extension_module!(
    trace_identity_module,
    TraceIdentityRuntime,
    TraceIdentityOp,
    TRACE_IDENTITY_FAMILY,
    execute_trace_identity
);
extension_module!(
    scalar_module,
    ScalarRuntime,
    ScalarOp,
    SCALAR_FAMILY,
    execute_scalar
);

mod contract;
use contract::{execute_contract, ContractOp, ContractRule, CONTRACT_FAMILY};

extension_module!(
    contract_module,
    ContractRuntime,
    ContractOp,
    CONTRACT_FAMILY,
    execute_contract
);

mod trace;
use trace::{TraceOp, TRACE_FAMILY};

extension_module!(
    trace_module,
    TraceRuntime,
    TraceOp,
    TRACE_FAMILY,
    execute_map
);

mod leg;
use leg::{LegOp, LEG_FAMILY};

extension_module!(leg_module, LegRuntime, LegOp, LEG_FAMILY, execute_map);

mod eigh;
mod factor;
mod phase;
mod polar;
mod qr;
mod spectral;
mod svd;
mod triangular;
use factor::{execute_factor, FactorOp, FactorRule, FACTOR_FAMILY};
use phase::{execute_phase_entry, PhaseEntryOp, PhaseEntryRule, PHASE_ENTRY_FAMILY};
use polar::{execute_sylvester, SylvesterOp, SylvesterRule, SYLVESTER_FAMILY};
use spectral::{execute_spectral_scale, SpectralScaleOp, SpectralScaleRule, SPECTRAL_SCALE_FAMILY};
use svd::{execute_kept_svd, KeptSvdOp, KeptSvdRule, KEPT_SVD_FAMILY};
use triangular::{
    execute_rank_mask, execute_triangular_solve, RankMaskOp, RankMaskRule, TriangularSolveOp,
    TriangularSolveRule, RANK_MASK_FAMILY, TRIANGULAR_SOLVE_FAMILY,
};

extension_module!(
    factor_module,
    FactorRuntime,
    FactorOp,
    FACTOR_FAMILY,
    execute_factor
);
extension_module!(
    kept_svd_module,
    KeptSvdRuntime,
    KeptSvdOp,
    KEPT_SVD_FAMILY,
    execute_kept_svd
);
extension_module!(
    spectral_scale_module,
    SpectralScaleRuntime,
    SpectralScaleOp,
    SPECTRAL_SCALE_FAMILY,
    execute_spectral_scale
);
extension_module!(
    phase_entry_module,
    PhaseEntryRuntime,
    PhaseEntryOp,
    PHASE_ENTRY_FAMILY,
    execute_phase_entry
);
extension_module!(
    triangular_solve_module,
    TriangularSolveRuntime,
    TriangularSolveOp,
    TRIANGULAR_SOLVE_FAMILY,
    execute_triangular_solve
);
extension_module!(
    sylvester_module,
    SylvesterRuntime,
    SylvesterOp,
    SYLVESTER_FAMILY,
    execute_sylvester
);
extension_module!(
    rank_mask_module,
    RankMaskRuntime,
    RankMaskOp,
    RANK_MASK_FAMILY,
    execute_rank_mask
);

/// The rule set: a linearize and a transpose rule for every family.
fn rules() -> Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    let mut rules = SemanticExtensionRuleSet::new();
    macro_rules! both {
        ($($rule:expr),* $(,)?) => {$(
            rules = rules
                .with_linearize(Arc::new($rule))?
                .with_linear_transpose(Arc::new($rule))?;
        )*};
    }
    both!(
        CombineRule,
        InnerRule,
        ScaleByRule,
        NormRule,
        ContractRule,
        LinearRule::<AdjointOp>::default(),
        LinearRule::<TrOp>::default(),
        LinearRule::<TraceIdentityOp>::default(),
        LinearRule::<ScalarOp>::default(),
        LinearRule::<TransformOp>::default(),
        LinearRule::<ScaleBlocksOp>::default(),
        LinearRule::<TraceOp>::default(),
        LinearRule::<LegOp>::default(),
        SpectralScaleRule,
        PhaseEntryRule,
        TriangularSolveRule,
        RankMaskRule,
        SylvesterRule,
    );
    rules = rules
        .with_linearize(Arc::new(FactorRule))?
        .with_primal_vjp(Arc::new(FactorRule))?
        .with_linearize(Arc::new(KeptSvdRule))?
        .with_primal_vjp(Arc::new(KeptSvdRule))?;
    Ok(rules)
}

/// Installs every family's module for engine id `id`.
fn install_modules(eager: &EagerRuntime, id: &EngineId) -> Result<(), Error> {
    let modules = [
        combine_module::extension_module::<CpuEngine>(id.clone()),
        inner_module::extension_module::<CpuEngine>(id.clone()),
        scale_by_module::extension_module::<CpuEngine>(id.clone()),
        adjoint_module::extension_module::<CpuEngine>(id.clone()),
        norm_module::extension_module::<CpuEngine>(id.clone()),
        tr_module::extension_module::<CpuEngine>(id.clone()),
        trace_identity_module::extension_module::<CpuEngine>(id.clone()),
        scalar_module::extension_module::<CpuEngine>(id.clone()),
        transform_module::extension_module::<CpuEngine>(id.clone()),
        scale_blocks_module::extension_module::<CpuEngine>(id.clone()),
        contract_module::extension_module::<CpuEngine>(id.clone()),
        trace_module::extension_module::<CpuEngine>(id.clone()),
        leg_module::extension_module::<CpuEngine>(id.clone()),
        factor_module::extension_module::<CpuEngine>(id.clone()),
        kept_svd_module::extension_module::<CpuEngine>(id.clone()),
        spectral_scale_module::extension_module::<CpuEngine>(id.clone()),
        phase_entry_module::extension_module::<CpuEngine>(id.clone()),
        triangular_solve_module::extension_module::<CpuEngine>(id.clone()),
        rank_mask_module::extension_module::<CpuEngine>(id.clone()),
        sylvester_module::extension_module::<CpuEngine>(id.clone()),
    ];
    for module in modules {
        eager
            .install_extension_module(module.map_err(ad_error)?)
            .map_err(ad_error)?;
    }
    Ok(())
}

/// A typed failure while `family_id`'s rule `role` builds its ops.
fn invariant(family_id: &'static str, role: SemanticAdRuleRole, message: &str) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id,
        role,
        message: message.into(),
    }
}

fn rule_payload<T: SymtnOp>(
    op: &dyn ExtensionOp,
    role: SemanticAdRuleRole,
) -> Result<&T, SemanticAdError> {
    payload_of(op, T::FAMILY, role)
}

/// `op` as the payload `T` of `family_id`'s rule `role`.
fn payload_of<'a, T: 'static>(
    op: &'a dyn ExtensionOp,
    family_id: &'static str,
    role: SemanticAdRuleRole,
) -> Result<&'a T, SemanticAdError> {
    op.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| SemanticAdError::Unsupported {
            family_id,
            role,
            message: "symtn rule received another family's payload".into(),
        })
}

fn emit(
    builder: &mut SemanticProgramBuilder,
    op: impl ExtensionOp,
    inputs: &[ProgramValue],
) -> Result<ProgramValue, SemanticAdError> {
    Ok(builder.add_extension(Arc::new(op), inputs)?[0])
}

/// `a − b`, either possibly absent; absent when both are.
fn difference(
    builder: &mut SemanticProgramBuilder,
    a: Option<ProgramValue>,
    b: Option<ProgramValue>,
) -> Result<Option<ProgramValue>, SemanticAdError> {
    Ok(match (a, b) {
        (Some(a), Some(b)) => Some(emit(builder, combine(1.0, Some(-1.0)), &[a, b])?),
        (None, Some(b)) => Some(emit(builder, combine(-1.0, None), &[b])?),
        (a, None) => a,
    })
}

/// `Σ terms`, absent for no term.
fn sum(
    builder: &mut SemanticProgramBuilder,
    terms: impl IntoIterator<Item = ProgramValue>,
) -> Result<AdValue, SemanticAdError> {
    let mut total = None;
    for term in terms {
        total = Some(match total {
            None => term,
            Some(sum) => builder.add_op(CoreSemanticOp::Add, &[sum, term])?[0],
        });
    }
    Ok(total.map_or(AdValue::Absent, AdValue::Value))
}

/// The tangent of a bilinear op `f(a, b)`: `f(δa, b) + f(a, δb)` over the
/// present tangents.
fn bilinear_tangent(
    request: SemanticLinearizeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
    mut apply: impl FnMut(
        &mut SemanticProgramBuilder,
        [ProgramValue; 2],
    ) -> Result<ProgramValue, SemanticAdError>,
) -> Result<SemanticLinearizeResult, SemanticAdError> {
    if !request.active_outputs()[0] {
        return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
    }
    let mut terms = Vec::new();
    for (active, &input) in request.tangent_inputs().iter().enumerate() {
        let AdValue::Value(input) = input else {
            continue;
        };
        let mut operands = [request.primal_inputs()[0], request.primal_inputs()[1]];
        operands[active] = input;
        terms.push(apply(builder, operands)?);
    }
    Ok(SemanticLinearizeResult::new([sum(builder, terms)?], []))
}

/// A one-input op that is linear (or, for `adjoint`, conjugate-linear) in
/// its input: its tangent is the op applied to the tangent, and
/// [`Self::transpose`] emits its adjoint in the TensorKit metric.
trait LinearOp: SymtnOp + ExtensionOp {
    fn transpose(
        &self,
        request: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError>;
}

/// The rules of a [`LinearOp`].
#[derive(Debug)]
struct LinearRule<T>(std::marker::PhantomData<fn() -> T>);

impl<T> Default for LinearRule<T> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<T: LinearOp> SemanticLinearizeRule for LinearRule<T> {
    fn family_id(&self) -> &'static str {
        T::FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<T>(request.op(), SemanticAdRuleRole::Linearize)?;
        let tangent = match (request.active_outputs()[0], request.tangent_inputs()[0]) {
            (true, AdValue::Value(tangent)) => {
                AdValue::Value(emit(builder, op.clone(), &[tangent])?)
            }
            _ => AdValue::Absent,
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl<T: LinearOp> SemanticLinearTransposeRule for LinearRule<T> {
    fn family_id(&self) -> &'static str {
        T::FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<T>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let cotangent = match (request.active_inputs()[0], request.cotangent_outputs()[0]) {
            (true, AdValue::Value(cotangent)) => {
                AdValue::Value(op.transpose(&request, builder, cotangent)?)
            }
            _ => AdValue::Absent,
        };
        Ok(Box::new([cotangent]))
    }
}

/// `adjoint` is conjugate-linear and an isometry of the TensorKit inner
/// product (`Re inner(Δ, δA†) = Re inner(Δ†, δA)` blockwise), so its
/// transpose is the adjoint back onto the input's space: `ΔA = adjoint(Δ)`
/// (TensorKit `ext/TensorKitChainRulesCoreExt/linalg.jl:88-91`, and
/// `constructors.jl:138-140` for `AdjointTensorMap`).
impl LinearOp for AdjointOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, self.back(), &[cotangent])
    }
}

impl AdjointOp {
    /// The transpose: the adjoint back onto the parent space.
    fn back(&self) -> Self {
        Self {
            parent: self.adjoint.clone(),
            adjoint: self.parent.clone(),
        }
    }
}

/// A structural map is linear; its transpose is
/// [`StructuralMap::adjoint`]: a tree transform's inverse, the trace's
/// pullback and back, `restrict_leg`'s `embed_leg` and back.
impl<F: MapFamily> LinearOp for MapOp<F>
where
    Self: ExtensionOp,
{
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let adjoint = MapOp::<F>(self.0.adjoint(), std::marker::PhantomData);
        emit(builder, adjoint, &[cotangent])
    }
}

/// A per-block scaling between two spaces of one layout keeps every block's
/// coupled sector, so `dim(c)` cancels and its adjoint in TensorKit's metric
/// is the conjugate factors back onto the source space. That is TensorKit's
/// pullback of `twist` and `flip`, the same operation with `inv = !inv`
/// (`ext/TensorKitChainRulesCoreExt/linalg.jl:93-103`): the inverse twist is
/// `θ'` (`src/tensors/indexmanipulations.jl:74`), and each inverse flip
/// coefficient is the conjugate of the forward one
/// (`src/fusiontrees/braiding_manipulations.jl:384-414`). No unitarity is
/// assumed: for a non-phase θ the conjugate is still the adjoint.
impl LinearOp for ScaleBlocksOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, self.back(), &[cotangent])
    }
}

impl ScaleBlocksOp {
    /// `input` with every block scaled by its factor, in one fresh buffer.
    fn apply<D: TensorScalar>(&self, input: &[D]) -> Result<Vec<D>, Error> {
        let mut data = input.to_vec();
        scale_blocks_impl(
            &self.target,
            symtn_core::AllRegions,
            &mut data,
            |index, _| {
                self.factors
                    .get(index)
                    .copied()
                    .flatten()
                    .map(<D as FactorScalar>::from_complex64)
            },
        )?;
        Ok(data)
    }

    /// The transpose: the conjugate factors back onto the source space.
    fn back(&self) -> Self {
        Self {
            source: self.target.clone(),
            target: self.source.clone(),
            factors: self
                .factors
                .iter()
                .map(|factor| factor.map(|factor| factor.conj()))
                .collect(),
        }
    }
}

/// `tr(x) = Σ_c dim(c) tr(x_c) = inner(id, x)`, so in the TensorKit metric
/// `Δx = Δ·id` (TensorKit `ext/TensorKitChainRulesCoreExt/linalg.jl:83-86`,
/// `scale!!(id!(similar(A)), Δtr)`); the weight stays in the forward trace.
impl LinearOp for TrOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, TraceIdentityOp(self.0.clone()), &[cotangent])
    }
}

/// `s ↦ s·id` is the transpose of `tr`, so its own transpose is `tr`:
/// `Re inner(Y, δs·id) = Re(conj(tr(Y)) δs)`.
impl LinearOp for TraceIdentityOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, TrOp(self.0.clone()), &[cotangent])
    }
}

/// `scalar` reads the one entry of a rank-0 payload, whose only coupled
/// sector is the unit with `dim = 1`, so the TensorKit and flat metrics
/// agree there and `Δx` is `Δ` in that entry (TensorKit
/// `ext/TensorKitChainRulesCoreExt/tensoroperations.jl:201-209`). The
/// reshape's own flat transpose is then also the TensorKit one, which is
/// why a core op serves here and nowhere a weight is not one. Why a reshape
/// and not a broadcast: a broadcast to one entry is a stride-0 view, which
/// no payload kernel downstream (a `contract` or `trace_pairs` whose output
/// `scalar` read) can borrow as a slice.
impl LinearOp for ScalarOp {
    fn transpose(
        &self,
        request: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        let shape = request
            .primal_input_meta(0)?
            .shape()
            .iter()
            .map(|extent| {
                extent
                    .bound_expr()
                    .cloned()
                    .ok_or_else(|| SemanticAdError::Unsupported {
                        family_id: SCALAR_FAMILY,
                        role: SemanticAdRuleRole::LinearTranspose,
                        message: "a tracked payload has a known length".into(),
                    })
            })
            .collect::<Result<Vec<DimExpr>, _>>()?;
        let mut inputs = vec![cotangent];
        let shape = builder.translate_input_shape_payload(&shape, &mut inputs);
        Ok(builder.add_op(CoreSemanticOp::Reshape { to_shape: shape }, &inputs)?[0])
    }
}

/// `alpha·x + beta·y` is linear in each payload; in the TensorKit metric
/// `Δx = conj(alpha)·Δ` and `Δy = conj(beta)·Δ` (TensorKit
/// `ext/TensorKitChainRulesCoreExt/tensoroperations.jl:8-58`, the
/// `tensoradd!` pullback `dA = conj(α)ΔC`, `dC = conj(β)ΔC`; `linalg.jl:3-12`
/// for `+` and `-`). `scale` is the one-payload case.
#[derive(Debug)]
struct CombineRule;

impl CombineOp {
    fn coefficients(&self) -> [Option<num_complex::Complex64>; 2] {
        [Some(self.alpha), self.beta]
    }
}

impl SemanticLinearizeRule for CombineRule {
    fn family_id(&self) -> &'static str {
        COMBINE_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<CombineOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let present: Vec<_> = request
            .tangent_inputs()
            .iter()
            .zip(op.coefficients())
            .filter_map(|(tangent, coefficient)| match (tangent, coefficient) {
                (AdValue::Value(tangent), Some(coefficient)) => Some((*tangent, coefficient)),
                _ => None,
            })
            .collect();
        let tangent = match present.as_slice() {
            [] => AdValue::Absent,
            &[(x, alpha)] => AdValue::Value(emit(builder, CombineOp { alpha, beta: None }, &[x])?),
            &[(x, alpha), (y, beta)] => AdValue::Value(emit(
                builder,
                CombineOp {
                    alpha,
                    beta: Some(beta),
                },
                &[x, y],
            )?),
            _ => {
                return Err(invariant(
                    COMBINE_FAMILY,
                    SemanticAdRuleRole::Linearize,
                    "a combination has at most two payloads",
                ))
            }
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for CombineRule {
    fn family_id(&self) -> &'static str {
        COMBINE_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<CombineOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let arity = op.arity();
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent; arity].into_boxed_slice());
        };
        let mut result = Vec::with_capacity(arity);
        for (&active, coefficient) in request.active_inputs().iter().zip(op.coefficients()) {
            let Some(coefficient) = coefficient else {
                break;
            };
            result.push(if active {
                let adjoint = CombineOp {
                    alpha: coefficient.conj(),
                    beta: None,
                };
                AdValue::Value(emit(builder, adjoint, &[cotangent])?)
            } else {
                AdValue::Absent
            });
        }
        Ok(result.into_boxed_slice())
    }
}

/// `inner(a, b)` is conjugate-linear in `a` and linear in `b`: its tangent
/// is `inner(δa, b) + inner(a, δb)`, and in the TensorKit metric the
/// cotangents of a scalar cotangent `Δ` are `Δa = b·conj(Δ)` and `Δb = a·Δ`
/// (TensorKit `ext/TensorKitChainRulesCoreExt/linalg.jl:105-108`, `dot`). The
/// flat Euclidean cotangents would be `W` times these; the `W` is carried by
/// `inner` itself.
#[derive(Debug)]
struct InnerRule;

impl SemanticLinearizeRule for InnerRule {
    fn family_id(&self) -> &'static str {
        INNER_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<InnerOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        bilinear_tangent(request, builder, |builder, operands| {
            emit(builder, op.clone(), &operands)
        })
    }
}

impl SemanticLinearTransposeRule for InnerRule {
    fn family_id(&self) -> &'static str {
        INNER_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<InnerOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(Box::new([AdValue::Absent, AdValue::Absent]));
        };
        let mut result = [AdValue::Absent, AdValue::Absent];
        for (active, slot) in result.iter_mut().enumerate() {
            if !request.active_inputs()[active] {
                continue;
            }
            // Δa = b·conj(Δ), Δb = a·Δ: the other operand times the scalar.
            let other = request.primal_input_value(1 - active)?;
            let factor = if active == 0 {
                conj_if_complex(builder, cotangent)?
            } else {
                cotangent
            };
            *slot = AdValue::Value(scale_by(builder, &op.0, other, factor)?);
        }
        Ok(Box::new(result))
    }
}

fn conj_if_complex(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    if matches!(
        builder.value_metadata(value)?.dtype(),
        DType::C32 | DType::C64
    ) {
        Ok(builder.add_op(CoreSemanticOp::Conj, &[value])?[0])
    } else {
        Ok(value)
    }
}

/// `value` converted from `from` to `to` (for a complex `from` and a real
/// `to`, its real part); `value` itself when they agree.
fn convert(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
    from: DType,
    to: DType,
) -> Result<ProgramValue, SemanticAdError> {
    if from == to {
        return Ok(value);
    }
    Ok(builder.add_op(CoreSemanticOp::Convert { from, to }, &[value])?[0])
}

/// `payload · scalar` on `layout`, recorded as [`ScaleByOp`].
fn scale_by(
    builder: &mut SemanticProgramBuilder,
    layout: &Weighted,
    payload: ProgramValue,
    scalar: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    emit(builder, ScaleByOp(layout.clone()), &[payload, scalar])
}

/// `y = α·x` is bilinear: its tangent is `α·δx + δα·x`, and in the TensorKit
/// metric `Δx = conj(α)·Δ` and `Δα = inner(x, Δ) = Σ_c dim(c) conj(x_c)·Δ_c`
/// (TensorKit `ext/TensorKitChainRulesCoreExt/linalg.jl:19-27`,
/// `Δb = dot(a, Δc)`). The flat transpose toward `α` would drop `dim(c)`.
#[derive(Debug)]
struct ScaleByRule;

impl SemanticLinearizeRule for ScaleByRule {
    fn family_id(&self) -> &'static str {
        SCALE_BY_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<ScaleByOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        bilinear_tangent(request, builder, |builder, [payload, scalar]| {
            scale_by(builder, &op.0, payload, scalar)
        })
    }
}

impl SemanticLinearTransposeRule for ScaleByRule {
    fn family_id(&self) -> &'static str {
        SCALE_BY_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<ScaleByOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(Box::new([AdValue::Absent, AdValue::Absent]));
        };
        let mut result = [AdValue::Absent, AdValue::Absent];
        if request.active_inputs()[0] {
            let factor = conj_if_complex(builder, request.primal_input_value(1)?)?;
            result[0] = AdValue::Value(scale_by(builder, &op.0, cotangent, factor)?);
        }
        if request.active_inputs()[1] {
            let payload = request.primal_input_value(0)?;
            result[1] =
                AdValue::Value(emit(builder, InnerOp(op.0.clone()), &[payload, cotangent])?);
        }
        Ok(Box::new(result))
    }
}

/// `n = norm(x)` has `δn = Re inner(x, δx) / h` and, in the TensorKit metric,
/// `Δx = x·Re(Δ) / h` with `h = hypot(n, eps)` (TensorKit
/// `ext/TensorKitChainRulesCoreExt/linalg.jl:110-117`, `p = 2` only). `eps`
/// is the machine epsilon of the payload's real type, `eps(one(n))` there:
/// it keeps the derivative finite at `x = 0`, where it is zero.
#[derive(Debug)]
struct NormRule;

/// `hypot(n, eps)` of the `f64` norm `n` of a `payload` payload.
fn regularized_norm(
    builder: &mut SemanticProgramBuilder,
    n: ProgramValue,
    payload: DType,
) -> Result<ProgramValue, SemanticAdError> {
    let eps = match payload {
        DType::F32 | DType::C32 => f64::from(f32::EPSILON),
        _ => f64::EPSILON,
    };
    let eps = builder.add_op(
        CoreSemanticOp::Constant {
            dtype: DType::F64,
            bytes: eps.to_le_bytes().to_vec(),
        },
        &[],
    )?[0];
    // `m·sqrt(1 + (r/m)²)` with `m = max(n, eps)`, `r = min(n, eps)`: the
    // textbook `sqrt(n² + eps²)` overflows to `inf` (and a zero gradient)
    // once `n` passes about `1.3e154`.
    let large = builder.add_op(CoreSemanticOp::Maximum, &[n, eps])?[0];
    let small = builder.add_op(CoreSemanticOp::Minimum, &[n, eps])?[0];
    let ratio = builder.add_op(CoreSemanticOp::Div, &[small, large])?[0];
    let square = builder.add_op(CoreSemanticOp::Mul, &[ratio, ratio])?[0];
    let one = builder.add_op(
        CoreSemanticOp::Constant {
            dtype: DType::F64,
            bytes: 1.0_f64.to_le_bytes().to_vec(),
        },
        &[],
    )?[0];
    let sum = builder.add_op(CoreSemanticOp::Add, &[one, square])?[0];
    let root = builder.add_op(CoreSemanticOp::Sqrt, &[sum])?[0];
    Ok(builder.add_op(CoreSemanticOp::Mul, &[large, root])?[0])
}

impl SemanticLinearizeRule for NormRule {
    fn family_id(&self) -> &'static str {
        NORM_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<NormOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        let tangent = match (request.active_outputs()[0], request.tangent_inputs()[0]) {
            (true, AdValue::Value(tangent)) => {
                let x = request.primal_inputs()[0];
                let dtype = builder.value_metadata(x)?.dtype();
                let dot = emit(builder, InnerOp(op.0.clone()), &[x, tangent])?;
                let dot = convert(builder, dot, dtype, DType::F64)?;
                let h = regularized_norm(builder, request.primal_outputs()[0], dtype)?;
                AdValue::Value(builder.add_op(CoreSemanticOp::Div, &[dot, h])?[0])
            }
            _ => AdValue::Absent,
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for NormRule {
    fn family_id(&self) -> &'static str {
        NORM_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0).with_output(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<NormOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let cotangent = match (request.active_inputs()[0], request.cotangent_outputs()[0]) {
            (true, AdValue::Value(cotangent)) => {
                let x = request.primal_input_value(0)?;
                let dtype = request.primal_input_meta(0)?.dtype();
                let h = regularized_norm(builder, request.primal_output_value(0)?, dtype)?;
                let factor = builder.add_op(CoreSemanticOp::Div, &[cotangent, h])?[0];
                let factor = convert(builder, factor, DType::F64, dtype)?;
                AdValue::Value(scale_by(builder, &op.0, x, factor)?)
            }
            _ => AdValue::Absent,
        };
        Ok(Box::new([cotangent]))
    }
}

#[cfg(test)]
mod tests;
