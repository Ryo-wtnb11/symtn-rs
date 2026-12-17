//! Tracked `trace_pairs`: one extension op whose executor runs the untracked
//! trace, and TensorKit's pullback, the output cotangent tensored with the
//! twisted identity on the traced legs.

use super::contract::inverse;
use super::*;

pub(super) const TRACE_FAMILY: &str = "symtn.trace.v1";

impl<R, D> TraceExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    fn trace_owned(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &symtn_tensors::TensorTraceFusionStructure<f64>,
        _: usize,
        _: Option<D>,
        _: &TensorMap<R, D, Self>,
        _: D,
    ) -> Result<Self, TransformExecError> {
        Err(Error::Internal("a tracked trace is recorded, never replayed in place").into())
    }

    fn trace_into(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: &symtn_tensors::TensorTraceFusionStructure<f64>,
        _: Option<D>,
        _: &TensorMap<R, D, Self>,
        _: &mut Self,
        _: D,
        _: D,
    ) -> Result<(), TransformExecError> {
        Err(unsupported("trace_pairs_into").into())
    }

    fn record_trace(
        engines: &mut Engines<'_>,
        _: ExecToken,
        source: &TensorMap<R, D, Self>,
        pairs: &[(usize, usize)],
    ) -> Option<Result<TensorMap<R, D, Self>, FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedTensorTraceDispatch<R, D>,
        D: TensorScalar,
    {
        Some(record_trace(engines, source, pairs))
    }
}

/// Records `trace_pairs(pairs)` of `t` as [`TraceOp`]: the result space is
/// the one the untracked trace publishes, staged and compiled through the
/// same caches, and the executor runs the untracked trace.
fn record_trace<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    pairs: &[(usize, usize)],
) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    admit_host_engine(engines)?;
    let axes = super::super::checked_generic_contract::trace_pair_axes(
        t.rank(),
        t.codomain_rank(),
        pairs,
    )?
    .ok_or(Error::Internal("a recorded trace has pairs"))?;
    let source = t.logical_space().clone();
    let target = <R::Mode as TypedTensorTraceDispatch<R, D>>::traced_space(
        EXEC,
        &source,
        symtn_tensors::TensorTraceAxisSpec::new_with_conjugation(
            &axes.output_axes,
            &axes.trace_lhs,
            &axes.trace_rhs,
            false,
        ),
        axes.destination_codomain_rank,
    )?;
    // TensorKit's `E = one!(permute(space(A), q))`: the identity on
    // `W = ⊗_k space(A, q₁[k])`, a domain leg read dualized.
    let (codomain, domain, nout) = (t.codomain(), t.domain(), t.codomain_rank());
    let identity = axes
        .trace_lhs
        .iter()
        .map(|&axis| match axis.checked_sub(nout) {
            None => Ok(codomain[axis].clone()),
            Some(axis) => domain[axis].dual(),
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The twist of a bosonic rule is the identity: skipped by its braiding
    // style, a capability of the provider.
    let bosonic = <R::Mode as TypedTensorModeDispatch<R>>::braiding_style(EXEC, t.provider())
        == symtn_core::BraidingStyleKind::Bosonic;
    let twist = if bosonic {
        Vec::new()
    } else {
        (0..identity.len())
            .filter(|&k| !identity[k].is_dual())
            .collect()
    };
    let product: Vec<usize> = axes
        .output_axes
        .iter()
        .chain(&axes.trace_lhs)
        .chain(&axes.trace_rhs)
        .copied()
        .collect();
    let map = TraceMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        target: target.clone(),
        pairs: pairs.to_vec(),
        identity,
        twist,
        embedding: inverse(product),
        adjoint: false,
        dtype: std::marker::PhantomData,
    };
    let value = record(engines, Arc::new(TraceOp(Arc::new(map))), &[payload(t)?])?;
    Ok(t.published(target, Tracked { value }))
}

/// `trace_pairs(pairs)` of a payload on `source`, publishing on `target`,
/// or, as its `adjoint`, TensorKit's pullback from `target` back onto
/// `source`.
struct TraceMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    target: BoundDynamicFusionMapSpace<R>,
    pairs: Vec<(usize, usize)>,
    /// `W`, the legs of the identity `E: W ← W` on the traced pairs.
    identity: Vec<GradedSpace<R>>,
    /// The legs of `E`'s codomain the pullback twists.
    twist: Vec<usize>,
    /// `invperm((p..., q₁..., q₂...))`: each source axis's leg of `Δ ⊗ E`.
    embedding: Vec<usize>,
    adjoint: bool,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for TraceMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceMap")
            .field("pairs", &self.pairs)
            .field("adjoint", &self.adjoint)
            .finish_non_exhaustive()
    }
}

impl<R, D> TraceMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    /// TensorKit's `tensortrace!` pullback with `conjA = false` and `α = 1`
    /// (`ext/TensorKitChainRulesCoreExt/tensoroperations.jl:152-199`; the
    /// same steps as `trace_permute_pullback_ΔA!`,
    /// `src/pullbacks/tensoroperations.jl:50-63`):
    ///
    /// `ΔA = tensorproduct(ΔC, (p, ()), E, ((), q), pdA)` with
    /// `E = twist(one(W ← W), [non-dual legs of W])`, `W = ⊗ space(A, q₁)`,
    /// and `pdA = invperm((p..., q₁..., q₂...))` split at `A`'s codomain
    /// rank.
    ///
    /// The product is a [`TensorMap::contract`] over no pair: its open legs
    /// are `ΔC`'s in axis order (TensorKit `pΔC = (p, ())`) then `E`'s
    /// (`pE = ((), q)`), each operand's put on one side before the output
    /// permute, exactly as `tensorproduct!` lowers to `tensorcontract!`. The
    /// twist is the forward trace's own (`_trace_permute!` twists each
    /// non-dual `q₁` leg, `src/tensors/tensoroperations.jl:246-300`), so the
    /// pullback is its adjoint in TensorKit's metric for fermions too; a
    /// bosonic rule's is the identity and is skipped.
    fn embed(
        &self,
        engines: &mut Engines<'_>,
        delta: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D>, FacadeError<R>> {
        let mut identity = TensorMap::<R, D>::isomorphism(
            &mut *engines,
            &self.runtime,
            &self.identity,
            &self.identity,
        )?;
        if !self.twist.is_empty() {
            identity = identity.twist(&mut *engines, &self.twist, Direction::Forward)?;
        }
        let (codomain, domain) = self.embedding.split_at(self.source.space().nout());
        delta.contract(
            &mut *engines,
            &identity,
            &ContractSpec {
                lhs: &[],
                rhs: &[],
                codomain,
                domain,
            },
        )
    }
}

impl<R, D> PayloadTransform for TraceMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_len(&self) -> usize {
        let output = if self.adjoint {
            &self.source
        } else {
            &self.target
        };
        output.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.source.space().required_len());
        hasher.write_usize(self.target.space().required_len());
        std::hash::Hash::hash(&self.pairs, &mut HasherRef(hasher));
        hasher.write_u8(u8::from(self.adjoint));
    }

    fn same(&self, other: &dyn PayloadTransform) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.pairs == other.pairs
                && self.adjoint == other.adjoint
                && self.source.space() == other.source.space()
                && self.target.space() == other.target.space()
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = |error: &dyn std::fmt::Display| {
            tenferro_tensor::Error::backend_failure(TRACE_FAMILY, error.to_string())
        };
        let (from, to) = if self.adjoint {
            (&self.target, &self.source)
        } else {
            (&self.source, &self.target)
        };
        let input = TensorMap::<R, D> {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                from.clone(),
                input.as_slice::<D>()?.to_vec(),
            )),
        };
        let engines = &mut Engines::single(engine);
        let output = if self.adjoint {
            self.embed(engines, &input)
        } else {
            input.trace_pairs(engines, &self.pairs)
        }
        .map_err(|error| fail(&error))?;
        if output.logical_space().space() != to.space() {
            return Err(fail(&"the trace published another space than it staged"));
        }
        payload_output(into_dense_payload(output).map_err(|error| fail(&error))?)
    }

    /// The trace and its pullback ([`TraceMap::embed`]) are each other's
    /// adjoint in TensorKit's metric.
    fn adjoint(&self) -> Arc<dyn PayloadTransform> {
        Arc::new(Self {
            runtime: self.runtime.clone(),
            source: self.source.clone(),
            target: self.target.clone(),
            pairs: self.pairs.clone(),
            identity: self.identity.clone(),
            twist: self.twist.clone(),
            embedding: self.embedding.clone(),
            adjoint: !self.adjoint,
            dtype: std::marker::PhantomData,
        })
    }
}

/// `trace_pairs` of a payload, or its pullback, erased over the rule and
/// payload dtype it was recorded with.
#[derive(Clone, Debug)]
pub(super) struct TraceOp(Arc<dyn PayloadTransform>);

impl SymtnOp for TraceOp {
    const FAMILY: &'static str = TRACE_FAMILY;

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

extension_op!(TraceOp);

/// The trace is linear; its transpose is [`PayloadTransform::adjoint`], the
/// pullback, whose own transpose is the trace again.
impl LinearOp for TraceOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, TraceOp(self.0.adjoint()), &[cotangent])
    }
}

/// The executor of [`TraceOp`]: the untracked trace or its pullback's
/// contraction, which lease their context from the engine's store, so the
/// store tenferro lent the executor goes back into the engine for them.
pub(super) fn execute_trace(
    op: &TraceOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(TRACE_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.0.execute(engine, input)
    })
}
