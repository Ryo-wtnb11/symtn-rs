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
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRuleSet,
    SemanticLinearTransposeRequest, SemanticLinearTransposeRule, SemanticLinearizeRequest,
    SemanticLinearizeResult, SemanticLinearizeRule,
};
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, ProgramValue, SemanticProgramBuilder};
use tenferro_runtime::{DType, EngineId, ExecutionEngine, SymDim, Tensor, TensorRead};

use super::linear_ops::host_combine;
use super::reduction_ops::{host_weighted_inner, run_cached_dim};
use super::storage::sealed;
use super::*;

const SCALE_FAMILY: &str = "symtn.scale.v1";
const INNER_FAMILY: &str = "symtn.inner.v1";
const SCALE_BY_FAMILY: &str = "symtn.scale_by.v1";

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
///     s.grad(&loss, &tracked)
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
        let rules = SemanticExtensionRuleSet::new()
            .with_linearize(Arc::new(ScaleRule))
            .and_then(|rules| rules.with_linear_transpose(Arc::new(ScaleRule)))
            .and_then(|rules| rules.with_linearize(Arc::new(InnerRule)))
            .and_then(|rules| rules.with_linear_transpose(Arc::new(InnerRule)))
            .and_then(|rules| rules.with_linearize(Arc::new(ScaleByRule)))
            .and_then(|rules| rules.with_linear_transpose(Arc::new(ScaleByRule)))
            .map_err(ad_error)?;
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
        let modules = [
            scale_module::extension_module::<CpuEngine>(id.clone()),
            inner_module::extension_module::<CpuEngine>(id.clone()),
            scale_by_module::extension_module::<CpuEngine>(id.clone()),
        ];
        for module in modules {
            self.eager
                .install_extension_module(module.map_err(ad_error)?)
                .map_err(ad_error)?;
        }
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
}

impl std::fmt::Debug for AdSession<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdSession").finish_non_exhaustive()
    }
}

impl ExecContext for AdSession<'_> {
    fn engines(&mut self) -> Engines<'_> {
        Engines::ad(&mut *self.engine)
    }
}

/// The storage of a tracked tensor: its reduced-block payload as one eager
/// value of an [`AdRuntime`].
///
/// `TensorMap<R, D, Tracked>` supports [`TensorMap::scale`] and
/// [`TensorMap::inner`]. Every other operation of the families it shares
/// with Host storage ([`TensorMap::axpby`], [`TensorMap::axpby_into`],
/// [`TensorMap::zeros_like`], [`TensorMap::norm`], [`TensorMap::adjoint`])
/// returns [`Error::UnsupportedAutodiff`]; the other families do not exist
/// for it.
#[derive(Debug)]
pub struct Tracked {
    value: EagerTensor,
}

/// A scalar computed from tracked tensors, as [`TensorMap::inner`] returns
/// it on [`Tracked`] storage; [`AdSession::grad`] differentiates it.
#[derive(Debug)]
pub struct AdScalar {
    value: EagerTensor,
}

impl<D> TensorStorage<D> for Tracked {
    fn len(&self) -> usize {
        self.value.shape().iter().product()
    }

    fn placement(&self) -> Placement {
        Placement::Host
    }
}

impl sealed::Sealed for Tracked {
    fn admit_adjoint() -> Result<(), Error> {
        Err(unsupported("adjoint"))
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
        if y.is_some() {
            return Err(unsupported("axpby"));
        }
        admit_host_engine(engines)?;
        let op = ScaleOp {
            factor: alpha.widen_complex(),
        };
        let value = record(engines, Arc::new(op), &[payload(x)?])?;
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
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &TensorMap<R, D, Self>,
        _: f64,
    ) -> Result<AdScalar, FacadeError<R>> {
        Err(unsupported("norm").into())
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<AdScalar, FacadeError<R>> {
        admit_host_engine(engines)?;
        let op = InnerOp(Weighted::of(x.logical_space())?);
        let value = record(engines, Arc::new(op), &[payload(x)?, payload(y)?])?;
        Ok(AdScalar { value })
    }
}

impl AdSession<'_> {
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

    /// The untracked value of `t`, on the same spaces.
    ///
    /// # Errors
    ///
    /// [`Error::Autodiff`] when the value cannot be read.
    pub fn value<R, D: TensorScalar>(
        &self,
        t: &TensorMap<R, D, Tracked>,
    ) -> Result<TensorMap<R, D>, Error> {
        untracked(t, payload(t)?)
    }

    /// The gradient of `Re(loss)` with respect to `wrt`, in TensorKit's
    /// convention: `d Re(loss) = Re inner(grad, δwrt)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `wrt` carries no gradient (a constant,
    /// or computed only from constants); [`Error::Autodiff`] when `loss` does
    /// not depend on `wrt`, a rule is missing, or the tensors belong to
    /// another [`AdRuntime`].
    pub fn grad<R, D: TensorScalar>(
        &mut self,
        loss: &AdScalar,
        wrt: &TensorMap<R, D, Tracked>,
    ) -> Result<TensorMap<R, D>, Error> {
        let wrt_value = differentiable(wrt)?;
        let grad = self
            .runtime
            .eager
            .with_eager_session(&mut *self.engine, |session| {
                session.grad(&loss.value, wrt_value)
            })
            .map_err(ad_error)?;
        untracked(wrt, &grad)
    }

    /// The vector-Jacobian product: the cotangent of `wrt` given the
    /// cotangent of `out`, both in TensorKit's convention.
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`] or `SpaceMismatch` when `cotangent` is not
    /// on `out`'s runtime and space; otherwise as [`Self::grad`].
    pub fn vjp<R, D: TensorScalar>(
        &mut self,
        out: &TensorMap<R, D, Tracked>,
        wrt: &TensorMap<R, D, Tracked>,
        cotangent: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D>, Error> {
        let seed = self.seed(out, cotangent)?;
        let (out, wrt_value) = (payload(out)?, differentiable(wrt)?);
        let result = self
            .runtime
            .eager
            .with_eager_session(&mut *self.engine, |session| {
                let seed = session.constant_from(seed)?;
                session.vjp(out, wrt_value, &seed)
            })
            .map_err(ad_error)?;
        untracked(wrt, &result)
    }

    /// The Jacobian-vector product: the tangent of `out` given the tangent
    /// of `wrt`.
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`] or `SpaceMismatch` when `tangent` is not on
    /// `wrt`'s runtime and space; otherwise as [`Self::grad`].
    pub fn jvp<R, D: TensorScalar>(
        &mut self,
        out: &TensorMap<R, D, Tracked>,
        wrt: &TensorMap<R, D, Tracked>,
        tangent: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D>, Error> {
        let seed = self.seed(wrt, tangent)?;
        let (out_value, wrt) = (payload(out)?, differentiable(wrt)?);
        let result = self
            .runtime
            .eager
            .with_eager_session(&mut *self.engine, |session| {
                let seed = session.constant_from(seed)?;
                session.jvp(out_value, wrt, &seed)
            })
            .map_err(ad_error)?;
        untracked(out, &result)
    }

    /// `seed`'s payload, after the checks an elementwise operation makes
    /// against `on`: runtime first, then space.
    fn seed<R, D: TensorScalar>(
        &self,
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
        TypedTensorRepr::Adjoint(_) => Err(unsupported("adjoint")),
    }
}

/// The eager value of `wrt`, refused when it carries no gradient.
fn differentiable<R, D>(wrt: &TensorMap<R, D, Tracked>) -> Result<&EagerTensor, Error> {
    let value = payload(wrt)?;
    if !value.tracks_grad() {
        return Err(Error::InvalidArgument(
            "wrt carries no gradient: it is a constant or computed only from constants".into(),
        ));
    }
    Ok(value)
}

/// Applies `op` to tracked payloads, recording it on the session's engine.
fn record(
    engines: &mut Engines<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
) -> Result<EagerTensor, Error> {
    let engine = engines.ad_engine().ok_or_else(|| {
        Error::InvalidArgument(
            "a tracked tensor runs only with its AdSession as the execution context".into(),
        )
    })?;
    apply_eager(engine, op, inputs)
        .map_err(ad_error)?
        .pop()
        .ok_or(Error::Internal("an extension op returns its one output"))
}

/// A rank-1 tenferro tensor holding a copy of `data`.
fn host_tensor<D: TensorScalar>(data: &[D]) -> Result<Tensor, Error> {
    Tensor::from_vec_col_major(vec![data.len()], data.to_vec()).map_err(ad_error)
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
    Ok(TensorMap {
        runtime: like.runtime.clone(),
        repr: owned_repr(TypedTensorBody::dense(
            like.logical_space().clone(),
            data.to_vec(),
        )),
    })
}

/// `factor * x` on a flat payload.
#[derive(Clone, Debug)]
struct ScaleOp {
    /// The factor widened exactly from the payload dtype.
    factor: num_complex::Complex64,
}

/// The layout a weighted reduction reads: the block structure, its codomain
/// arity and `dim(c)` per coupled sector.
#[derive(Clone, Debug)]
struct Weighted {
    structure: Arc<BlockStructure>,
    nout: usize,
    unique: bool,
    /// `dim(c)` per coupled sector, sorted by sector; empty for unique
    /// fusion, whose every `dim(c)` is one.
    weights: Arc<[(SectorId, f64)]>,
}

impl Weighted {
    fn of<R>(space: &BoundDynamicFusionMapSpace<R>) -> Result<Self, FacadeError<R>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedSpaceModeDispatch<R>,
    {
        let provider = space.provider();
        let structure = space.space().structure();
        let nout = space.space().nout();
        let unique = <R::Mode as TypedTensorModeDispatch<R>>::fusion_style(EXEC, provider)
            == symtn_core::FusionStyleKind::Unique;
        // Unique fusion never reads a weight (every `dim(c)` is one).
        let mut weights = Vec::new();
        if !unique {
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

/// `Σ_c dim(c) · Σ conj(a_c) b_c` of two flat payloads on one structure.
#[derive(Clone, Debug)]
struct InnerOp(Weighted);

/// `payload · scalar`: a flat payload scaled by a rank-0 tracked scalar.
/// It carries the payload's layout because its transpose toward the scalar
/// is the weighted inner product.
#[derive(Clone, Debug)]
struct ScaleByOp(Weighted);

impl ExtensionOp for ScaleOp {
    fn family_id(&self) -> &'static str {
        SCALE_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u64(self.factor.re.to_bits());
        hasher.write_u64(self.factor.im.to_bits());
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.factor.re.to_bits() == other.factor.re.to_bits()
                && self.factor.im.to_bits() == other.factor.im.to_bits()
        })
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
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
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

impl ExtensionOp for InnerOp {
    fn family_id(&self) -> &'static str {
        INNER_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0.same(&other.0))
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        2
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
        let (lhs, rhs) = (ctx.input_shape(0)?.to_vec(), ctx.input_shape(1)?.to_vec());
        if lhs.len() != 1 || rhs.len() != 1 {
            return Err(tenferro_tensor::Error::rank_mismatch(
                INNER_FAMILY,
                1,
                lhs.len().max(rhs.len()),
            ));
        }
        ctx.require_equal(lhs[0].clone(), rhs[0].clone())?;
        Ok(vec![(ctx.input_dtype(0)?, Vec::new())])
    }
}

impl ExtensionOp for ScaleByOp {
    fn family_id(&self) -> &'static str {
        SCALE_BY_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        self.0.hash(hasher);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.0.same(&other.0))
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        2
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
        let scalar = ctx.input_shape(1)?.len();
        if scalar != 0 {
            return Err(tenferro_tensor::Error::rank_mismatch(
                SCALE_BY_FAMILY,
                0,
                scalar,
            ));
        }
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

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

fn kernel_error(family: &'static str) -> impl Fn(Error) -> tenferro_tensor::Error {
    move |error| tenferro_tensor::Error::backend_failure(family, error.to_string())
}

/// The executor of [`ScaleOp`]: the untracked `scale` kernel.
fn execute_scale(
    op: &ScaleOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = inputs else {
        return Err(tenferro_tensor::Error::invalid_argument(
            SCALE_FAMILY,
            "inputs",
            "scale takes one payload",
        ));
    };
    let output = with_dtype!(input.dtype(), SCALE_FAMILY, |D| {
        let data = input.as_slice::<D>()?;
        let factor = <D as FactorScalar>::from_complex64(op.factor);
        let output =
            host_combine(engine, data, factor, None).map_err(kernel_error(SCALE_FAMILY))?;
        Tensor::from_vec_col_major(vec![output.len()], output)
    })?;
    Ok(vec![output])
}

/// The executor of [`InnerOp`]: the untracked `inner` kernel.
fn execute_inner(
    op: &InnerOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [lhs, rhs] = inputs else {
        return Err(tenferro_tensor::Error::invalid_argument(
            INNER_FAMILY,
            "inputs",
            "inner takes two payloads",
        ));
    };
    let output = with_dtype!(lhs.dtype(), INNER_FAMILY, |D| {
        let value: D =
            op.0.inner(engine, lhs.as_slice::<D>()?, rhs.as_slice::<D>()?)
                .map_err(kernel_error(INNER_FAMILY))?;
        Tensor::from_vec_col_major(Vec::new(), vec![value])
    })?;
    Ok(vec![output])
}

/// The executor of [`ScaleByOp`]: the untracked `scale` kernel with the
/// scalar's value as the factor.
fn execute_scale_by(
    _: &ScaleByOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input, scalar] = inputs else {
        return Err(tenferro_tensor::Error::invalid_argument(
            SCALE_BY_FAMILY,
            "inputs",
            "scale_by takes a payload and a scalar",
        ));
    };
    let output = with_dtype!(input.dtype(), SCALE_BY_FAMILY, |D| {
        let [factor] = scalar.as_slice::<D>()? else {
            return Err(tenferro_tensor::Error::invalid_argument(
                SCALE_BY_FAMILY,
                "scalar",
                "the factor is one value",
            ));
        };
        let output = host_combine(engine, input.as_slice::<D>()?, *factor, None)
            .map_err(kernel_error(SCALE_BY_FAMILY))?;
        Tensor::from_vec_col_major(vec![output.len()], output)
    })?;
    Ok(vec![output])
}

/// Only the CPU engine runs the Host kernels; any other engine has no
/// borrowed-engine route.
fn cpu_engine_only<B: tenferro_tensor::Engine + 'static>(_: &dyn Any) -> bool {
    std::any::TypeId::of::<B>() == std::any::TypeId::of::<CpuEngine>()
}

mod scale_module {
    use super::{cpu_engine_only, execute_scale, ScaleOp, SCALE_FAMILY};

    tenferro_runtime::extension::define_extension_runtime! {
        runtime = ScaleRuntime,
        family_id = SCALE_FAMILY,
        op_type = ScaleOp,
        execute_on_borrowed_engine = execute_scale,
        borrowed_engine_supported = cpu_engine_only,
    }
}

mod inner_module {
    use super::{cpu_engine_only, execute_inner, InnerOp, INNER_FAMILY};

    tenferro_runtime::extension::define_extension_runtime! {
        runtime = InnerRuntime,
        family_id = INNER_FAMILY,
        op_type = InnerOp,
        execute_on_borrowed_engine = execute_inner,
        borrowed_engine_supported = cpu_engine_only,
    }
}

mod scale_by_module {
    use super::{cpu_engine_only, execute_scale_by, ScaleByOp, SCALE_BY_FAMILY};

    tenferro_runtime::extension::define_extension_runtime! {
        runtime = ScaleByRuntime,
        family_id = SCALE_BY_FAMILY,
        op_type = ScaleByOp,
        execute_on_borrowed_engine = execute_scale_by,
        borrowed_engine_supported = cpu_engine_only,
    }
}

fn rule_payload<'a, T: 'static>(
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

/// `scale` is linear: its tangent is the same scaling, and its transpose in
/// the TensorKit metric scales by `conj(factor)` (TensorKit
/// `ChainRulesCore.rrule(::typeof(scale), …)`: `ΔA = conj(α) Δ`).
#[derive(Debug)]
struct ScaleRule;

impl SemanticLinearizeRule for ScaleRule {
    fn family_id(&self) -> &'static str {
        SCALE_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op =
            rule_payload::<ScaleOp>(request.op(), SCALE_FAMILY, SemanticAdRuleRole::Linearize)?;
        let tangent = match (request.active_outputs()[0], request.tangent_inputs()[0]) {
            (true, AdValue::Value(tangent)) => {
                AdValue::Value(builder.add_extension(Arc::new(op.clone()), &[tangent])?[0])
            }
            _ => AdValue::Absent,
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for ScaleRule {
    fn family_id(&self) -> &'static str {
        SCALE_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<ScaleOp>(
            request.op(),
            SCALE_FAMILY,
            SemanticAdRuleRole::LinearTranspose,
        )?;
        let cotangent = match (request.active_inputs()[0], request.cotangent_outputs()[0]) {
            (true, AdValue::Value(cotangent)) => {
                let adjoint = ScaleOp {
                    factor: op.factor.conj(),
                };
                AdValue::Value(builder.add_extension(Arc::new(adjoint), &[cotangent])?[0])
            }
            _ => AdValue::Absent,
        };
        Ok(Box::new([cotangent]))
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
        let op =
            rule_payload::<InnerOp>(request.op(), INNER_FAMILY, SemanticAdRuleRole::Linearize)?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let mut tangent = None;
        for (active, &input) in request.tangent_inputs().iter().enumerate() {
            let AdValue::Value(input) = input else {
                continue;
            };
            let mut operands = [request.primal_inputs()[0], request.primal_inputs()[1]];
            operands[active] = input;
            let term = builder.add_extension(Arc::new(op.clone()), &operands)?[0];
            tangent = Some(match tangent {
                None => term,
                Some(sum) => builder.add_op(CoreSemanticOp::Add, &[sum, term])?[0],
            });
        }
        Ok(SemanticLinearizeResult::new(
            [tangent.map_or(AdValue::Absent, AdValue::Value)],
            [],
        ))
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
        let op = rule_payload::<InnerOp>(
            request.op(),
            INNER_FAMILY,
            SemanticAdRuleRole::LinearTranspose,
        )?;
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

/// `payload · scalar` on `layout`, recorded as [`ScaleByOp`].
fn scale_by(
    builder: &mut SemanticProgramBuilder,
    layout: &Weighted,
    payload: ProgramValue,
    scalar: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    Ok(builder.add_extension(Arc::new(ScaleByOp(layout.clone())), &[payload, scalar])?[0])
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
        let op = rule_payload::<ScaleByOp>(
            request.op(),
            SCALE_BY_FAMILY,
            SemanticAdRuleRole::Linearize,
        )?;
        if !request.active_outputs()[0] {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        }
        let mut tangent = None;
        for (active, &input) in request.tangent_inputs().iter().enumerate() {
            let AdValue::Value(input) = input else {
                continue;
            };
            let mut operands = [request.primal_inputs()[0], request.primal_inputs()[1]];
            operands[active] = input;
            let term = scale_by(builder, &op.0, operands[0], operands[1])?;
            tangent = Some(match tangent {
                None => term,
                Some(sum) => builder.add_op(CoreSemanticOp::Add, &[sum, term])?[0],
            });
        }
        Ok(SemanticLinearizeResult::new(
            [tangent.map_or(AdValue::Absent, AdValue::Value)],
            [],
        ))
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
        let op = rule_payload::<ScaleByOp>(
            request.op(),
            SCALE_BY_FAMILY,
            SemanticAdRuleRole::LinearTranspose,
        )?;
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
            let inner = InnerOp(op.0.clone());
            result[1] =
                AdValue::Value(builder.add_extension(Arc::new(inner), &[payload, cotangent])?[0]);
        }
        Ok(Box::new(result))
    }
}

#[cfg(test)]
mod tests;
