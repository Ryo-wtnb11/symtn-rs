//! Tracked `trace_pairs`: one extension op whose executor re-stages the
//! untracked trace from the plan cache and runs it on its input, and
//! TensorKit's pullback, the output cotangent tensored with the
//! twisted identity on the traced legs.

use super::*;

pub(super) const TRACE_FAMILY: &str = "symtn.trace.v1";

/// `trace_pairs` and its pullback.
#[derive(Clone, Debug)]
pub(super) struct Trace;

impl MapFamily for Trace {
    const FAMILY: &'static str = TRACE_FAMILY;
}

/// `trace_pairs` of a payload, or its pullback.
pub(super) type TraceOp = MapOp<Trace>;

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
        axes: symtn_tensors::TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Option<Result<TensorMap<R, D, Self>, FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedTensorTraceDispatch<R, D>,
        D: TensorScalar,
    {
        Some(record_trace(engines, source, axes, dst_nout))
    }
}

/// Records the trace over `axes` of `t` as [`TraceOp`]: the result space is
/// the one the untracked trace publishes, staged and compiled through the
/// same caches, and the executor re-stages it from the plan cache and runs
/// it on its input. The
/// facade validated the pairs and gated the braiding once, for both.
fn record_trace<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Tracked>,
    axes: symtn_tensors::TensorTraceAxisSpec<'_>,
    dst_nout: usize,
) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    let source = t.logical_space().clone();
    let (target, _) = <R::Mode as TypedTensorTraceDispatch<R, D>>::trace_payload(
        EXEC, engines, &source, None, axes, dst_nout,
    )?;
    // TensorKit's `E = one!(permute(space(A), q))`: the identity on
    // `W = ⊗_k space(A, q₁[k])`, a domain leg read dualized.
    let (codomain, domain, nout) = (t.codomain(), t.domain(), t.codomain_rank());
    let identity = axes
        .trace_lhs_axes()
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
        .output_axes()
        .iter()
        .chain(axes.trace_lhs_axes())
        .chain(axes.trace_rhs_axes())
        .copied()
        .collect();
    let map = TraceMap::<R, D> {
        runtime: t.runtime.clone(),
        source,
        target: target.clone(),
        output_axes: axes.output_axes().to_vec(),
        trace_lhs: axes.trace_lhs_axes().to_vec(),
        trace_rhs: axes.trace_rhs_axes().to_vec(),
        dst_nout,
        identity,
        twist,
        embedding: inverse(product),
        adjoint: false,
        dtype: std::marker::PhantomData,
    };
    let value = record_map(engines, map, payload(t)?)?;
    Ok(t.published(target, Tracked { value }))
}

/// The trace of a payload on `source` over the pairs
/// `(trace_lhs[k], trace_rhs[k])`, keeping `output_axes` (`dst_nout` of them
/// in the codomain) and publishing on `target`, or, as its `adjoint`,
/// TensorKit's pullback from `target` back onto `source`.
struct TraceMap<R, D> {
    runtime: Runtime,
    source: BoundDynamicFusionMapSpace<R>,
    target: BoundDynamicFusionMapSpace<R>,
    output_axes: Vec<usize>,
    trace_lhs: Vec<usize>,
    trace_rhs: Vec<usize>,
    dst_nout: usize,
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
            .field("trace_lhs", &self.trace_lhs)
            .field("trace_rhs", &self.trace_rhs)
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
    /// The product is a contraction over no pair, replayed on the borrowed
    /// `ΔC` ([`TypedTensorContractDispatch::contract_payloads`]): its open
    /// legs are `ΔC`'s in axis order (TensorKit `pΔC = (p, ())`) then `E`'s
    /// (`pE = ((), q)`), each operand's put on one side before the output
    /// permute, exactly as `tensorproduct!` lowers to `tensorcontract!`. The
    /// twist is the forward trace's own (`_trace_permute!` twists each
    /// non-dual `q₁` leg, `src/tensors/tensoroperations.jl:246-300`), so the
    /// pullback is its adjoint in TensorKit's metric for fermions too; a
    /// bosonic rule's is the identity and is skipped.
    fn embed(&self, engines: &mut Engines<'_>, delta: &[D]) -> Result<Vec<D>, FacadeError<R>> {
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
        <R::Mode as TypedTensorContractDispatch<R, D>>::contract_payloads(
            EXEC,
            engines,
            [
                (&self.target, false, delta),
                (identity.logical_space(), false, identity.dense_data()?),
            ],
            &self.source,
            Some(&ContractSpec {
                lhs: &[],
                rhs: &[],
                codomain,
                domain,
            }),
            None,
        )
    }

    /// The traced axes as the trace staging reads them.
    fn spec(&self) -> symtn_tensors::TensorTraceAxisSpec<'_> {
        symtn_tensors::TensorTraceAxisSpec::new(&self.output_axes, &self.trace_lhs, &self.trace_rhs)
    }
}

impl<R, D> StructuralMap for TraceMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorTraceDispatch<R, D>
        + TypedTensorContractDispatch<R, D>
        + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    type Family = Trace;
    type Rule = R;
    type Scalar = D;

    fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    fn input_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        if self.adjoint {
            &self.target
        } else {
            &self.source
        }
    }

    fn output_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        if self.adjoint {
            &self.source
        } else {
            &self.target
        }
    }

    fn apply(&self, engines: &mut Engines<'_>, input: &[D]) -> Result<Vec<D>, FacadeError<R>> {
        if self.adjoint {
            return self.embed(engines, input);
        }
        let (space, data) = <R::Mode as TypedTensorTraceDispatch<R, D>>::trace_payload(
            EXEC,
            engines,
            &self.source,
            Some(input),
            self.spec(),
            self.dst_nout,
        )?;
        require_staged(&space, &self.target)?;
        Ok(data.ok_or(Error::Internal("a trace of a payload replays it"))?)
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.source.space().required_len());
        hasher.write_usize(self.target.space().required_len());
        std::hash::Hash::hash(&self.trace_lhs, &mut HasherRef(hasher));
        std::hash::Hash::hash(&self.trace_rhs, &mut HasherRef(hasher));
        hasher.write_u8(u8::from(self.adjoint));
    }

    /// The pairs and the source fix the kept axes and their split.
    fn same(&self, other: &Self) -> bool {
        self.trace_lhs == other.trace_lhs
            && self.trace_rhs == other.trace_rhs
            && self.adjoint == other.adjoint
            && self.source.space() == other.source.space()
            && self.target.space() == other.target.space()
    }

    /// The trace and its pullback ([`TraceMap::embed`]) are each other's
    /// adjoint in TensorKit's metric.
    fn adjoint(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            source: self.source.clone(),
            target: self.target.clone(),
            output_axes: self.output_axes.clone(),
            trace_lhs: self.trace_lhs.clone(),
            trace_rhs: self.trace_rhs.clone(),
            dst_nout: self.dst_nout,
            identity: self.identity.clone(),
            twist: self.twist.clone(),
            embedding: self.embedding.clone(),
            adjoint: !self.adjoint,
            dtype: std::marker::PhantomData,
        }
    }
}
