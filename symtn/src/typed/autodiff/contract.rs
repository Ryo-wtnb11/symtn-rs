//! Tracked `contract` and `compose`: one extension op whose executor runs
//! the untracked contraction, and TensorKit's pullback, which contracts the
//! output cotangent against the twisted adjoint of the other operand.

use super::*;

pub(super) const CONTRACT_FAMILY: &str = "symtn.contract.v1";

impl<R, D> ContractExec<R, D> for Tracked
where
    R: Send + Sync,
    D: TensorScalar,
{
    fn contract_owned<C: symtn_tensors::DenseBlockScalar>(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: ContractReplay<'_, D, C>,
        _: &TensorMap<R, D, Self>,
        _: &TensorMap<R, D, Self>,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        Err(Error::Internal("a tracked contraction is recorded, never replayed in place").into())
    }

    fn contract_into<C: symtn_tensors::DenseBlockScalar>(
        _: &mut Engines<'_>,
        _: ExecToken,
        _: ContractReplay<'_, D, C>,
        _: &TensorMap<R, D, Self>,
        _: &TensorMap<R, D, Self>,
        _: &mut Self,
        _: D,
        _: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        Err(unsupported("contract_into").into())
    }

    fn record_contract(
        engines: &mut Engines<'_>,
        _: ExecToken,
        lhs: &TensorMap<R, D, Self>,
        rhs: &TensorMap<R, D, Self>,
        contraction: Contraction<'_>,
    ) -> Option<Result<TensorMap<R, D, Self>, FacadeError<R>>>
    where
        R: TypedSectorAdmission,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        let kind = match contraction {
            Contraction::Contract(spec) => ContractKind::of(spec),
            Contraction::Compose => ContractKind::Compose,
            // No TensorKit rule: its ChainRules extension has none for
            // `planarcontract!`.
            Contraction::Planar => {
                return Some(Err(
                    unsupported("planar_contract and planar_contract_into").into()
                ))
            }
        };
        Some(record_contraction(engines, lhs, rhs, kind))
    }
}

/// Records `kind` of `lhs` and `rhs` as [`ContractOp`]: the result space is
/// the one the untracked contraction publishes, staged and planned through
/// the same caches, and the executor runs the untracked contraction.
fn record_contraction<R, D>(
    engines: &mut Engines<'_>,
    lhs: &TensorMap<R, D, Tracked>,
    rhs: &TensorMap<R, D, Tracked>,
    kind: ContractKind,
) -> Result<TensorMap<R, D, Tracked>, FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    admit_host_engine(engines)?;
    let target = <R::Mode as TypedTensorContractDispatch<R, D>>::contracted_space(
        EXEC,
        engines,
        lhs.logical_space(),
        rhs.logical_space(),
        kind.spec().as_ref(),
    )?;
    let map = ContractMap::<R, D> {
        runtime: lhs.runtime.clone(),
        operands: [
            ContractOperand::plain(lhs.logical_space().clone()),
            ContractOperand::plain(rhs.logical_space().clone()),
        ],
        target: target.clone(),
        kind,
        dtype: std::marker::PhantomData,
    };
    let value = record(
        engines,
        Arc::new(ContractOp(Arc::new(map))),
        &[payload(lhs)?, payload(rhs)?],
    )?;
    Ok(lhs.published(target, Tracked { value }))
}

/// The axes of a recorded contraction, owned.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ContractKind {
    /// [`TensorMap::contract`] with these [`ContractSpec`] fields.
    Contract {
        lhs: Vec<usize>,
        rhs: Vec<usize>,
        codomain: Vec<usize>,
        domain: Vec<usize>,
    },
    /// [`TensorMap::compose`].
    Compose,
}

impl ContractKind {
    fn of(spec: &ContractSpec<'_>) -> Self {
        Self::Contract {
            lhs: spec.lhs.to_vec(),
            rhs: spec.rhs.to_vec(),
            codomain: spec.codomain.to_vec(),
            domain: spec.domain.to_vec(),
        }
    }

    fn spec(&self) -> Option<ContractSpec<'_>> {
        match self {
            Self::Contract {
                lhs,
                rhs,
                codomain,
                domain,
            } => Some(ContractSpec {
                lhs,
                rhs,
                codomain,
                domain,
            }),
            Self::Compose => None,
        }
    }

    /// TensorKit's `tensorcontract(A, pA, B, pB, pAB)` as a [`ContractSpec`]:
    /// `pa = (open, contracted)` of the left operand, `pb = (contracted,
    /// open)` of the right one, and `pab` over TensorKit's output labels,
    /// the open legs in `pa.0` then `pb.1` order. A [`ContractSpec`] labels
    /// each operand's open legs in ascending axis order instead, so each
    /// label is translated to that leg's rank among its operand's open legs.
    fn tensorkit(
        pa: (&[usize], &[usize]),
        pb: (&[usize], &[usize]),
        pab: (&[usize], &[usize]),
    ) -> Self {
        let rank = |open: &[usize], axis: usize| open.iter().filter(|&&a| a < axis).count();
        let label = |t: usize| match t.checked_sub(pa.0.len()) {
            None => rank(pa.0, pa.0[t]),
            Some(t) => pa.0.len() + rank(pb.1, pb.1[t]),
        };
        Self::Contract {
            lhs: pa.1.to_vec(),
            rhs: pb.0.to_vec(),
            codomain: pab.0.iter().map(|&t| label(t)).collect(),
            domain: pab.1.iter().map(|&t| label(t)).collect(),
        }
    }
}

/// One operand of a recorded contraction: the stored payload's space, and
/// what the executor applies to it first, TensorKit's `twist(t, legs)` and
/// then the conjugation flag of `tensorcontract!` (the adjoint, with
/// TensorKit's `adjointtensorindices` already applied to the axes of the
/// [`ContractKind`]).
#[derive(Clone, Debug)]
struct ContractOperand<R> {
    space: BoundDynamicFusionMapSpace<R>,
    twist: Vec<usize>,
    adjoint: bool,
}

impl<R> ContractOperand<R> {
    fn plain(space: BoundDynamicFusionMapSpace<R>) -> Self {
        Self {
            space,
            twist: Vec::new(),
            adjoint: false,
        }
    }

    fn is_plain(&self) -> bool {
        self.twist.is_empty() && !self.adjoint
    }

    fn same(&self, other: &Self) -> bool {
        self.space.space() == other.space.space()
            && self.twist == other.twist
            && self.adjoint == other.adjoint
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.space.space().required_len());
        hasher.write_usize(self.space.space().nout());
        std::hash::Hash::hash(&self.twist, &mut HasherRef(hasher));
        hasher.write_u8(u8::from(self.adjoint));
    }
}

/// `contract` or `compose` of two payloads, erased over the rule and payload
/// dtype it was recorded with.
#[derive(Clone, Debug)]
pub(super) struct ContractOp(Arc<dyn PayloadContract>);

/// What [`ContractOp`] needs of its rule-typed contraction.
trait PayloadContract: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn output_len(&self) -> usize;

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn PayloadContract) -> bool;

    /// The untracked contraction of the two inputs.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>>;

    /// The pullback toward operand `slot` (TensorKit's rule), a contraction
    /// of the cotangent with the other operand: inputs `[Δ, rhs]` for slot
    /// 0 and `[lhs, Δ]` for slot 1. `None` for a pullback itself, whose
    /// operands carry a twist or an adjoint: second order through a
    /// contraction is not derived.
    fn pullback(&self, slot: usize) -> Option<Arc<dyn PayloadContract>>;
}

/// `kind` of `operands` (each as [`ContractOperand`] prepares it),
/// publishing on `target`.
struct ContractMap<R, D> {
    runtime: Runtime,
    operands: [ContractOperand<R>; 2],
    target: BoundDynamicFusionMapSpace<R>,
    kind: ContractKind,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for ContractMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContractMap")
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

/// `invperm(p)`.
pub(super) fn inverse(p: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let p: Vec<usize> = p.into_iter().collect();
    let mut inverse = vec![0; p.len()];
    for (position, &axis) in p.iter().enumerate() {
        inverse[axis] = position;
    }
    inverse
}

impl<R, D> ContractMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    /// Whether axis `axis` of a tensor on `space` is dual, TensorKit
    /// `isdual(space(t, axis))` (a domain leg reads dualized).
    fn is_dual(space: &BoundDynamicFusionMapSpace<R>, axis: usize) -> bool {
        space.space().homspace().external_axis_is_dual(axis) == Some(true)
    }

    /// TensorKit `adjointtensorindex`: axis `axis` of a tensor on `space` in
    /// its adjoint.
    fn adjoint_axis(space: &BoundDynamicFusionMapSpace<R>, axis: usize) -> usize {
        let (nout, nin) = (space.space().nout(), space.space().nin());
        if axis < nout {
            nin + axis
        } else {
            axis - nout
        }
    }

    fn with(
        &self,
        operands: [ContractOperand<R>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        kind: ContractKind,
    ) -> Arc<dyn PayloadContract> {
        Arc::new(Self {
            runtime: self.runtime.clone(),
            operands,
            target: target.clone(),
            kind,
            dtype: std::marker::PhantomData,
        })
    }

    /// TensorKit's `tensorcontract!` pullback with `conjA = conjB = false`
    /// and `α = 1` (`ext/TensorKitChainRulesCoreExt/tensoroperations.jl:
    /// 60-150`; the same steps as `blas_contract_pullback_ΔA!`/`ΔB!`,
    /// `src/pullbacks/tensoroperations.jl:1-48`). With `pA = (oA, cA)`,
    /// `pB = (cB, oB)` (open axes ascending, contracted axes in spec order)
    /// and `pΔC = repartition(invperm(pAB), |oA|)`:
    ///
    /// - `ΔA = tensorcontract(ΔC, pΔC, false, tB, reverse(pB), true, ipA)`,
    ///   `tB = twist(B, [non-dual cB] ++ [dual oB])`, `ipA =
    ///   invperm(pA)` split at `A`'s codomain rank;
    /// - `ΔB = tensorcontract(tA, reverse(pA), true, ΔC, pΔC, false, ipB)`,
    ///   `tA = twist(A, [dual oA] ++ [non-dual cA])`, `ipB = invperm(pB)`
    ///   split at `B`'s codomain rank.
    ///
    /// The conjugated operand is its adjoint with `adjointtensorindices`
    /// applied to its axes, as TensorKit's `tensorcontract!` itself does
    /// (`src/tensors/tensoroperations.jl:130-162`); the contraction then
    /// applies its own supertrace twist to the adjoint's dual contracted
    /// legs, as `blas_contract!` does in TensorKit's call. The twists vanish
    /// for bosonic rules (`twist` returns its input).
    fn contract_pullback(&self, slot: usize, spec: ContractSpec<'_>) -> Arc<dyn PayloadContract> {
        let [a, b] = [&self.operands[0].space, &self.operands[1].space];
        let open = |rank: usize, contracted: &[usize]| -> Vec<usize> {
            (0..rank)
                .filter(|axis| !contracted.contains(axis))
                .collect()
        };
        let (oa, ob) = (
            open(a.space().rank(), spec.lhs),
            open(b.space().rank(), spec.rhs),
        );
        let (ca, cb) = (spec.lhs, spec.rhs);
        let ipab = inverse(spec.output_axes());
        let (delta_open_a, delta_open_b) = ipab.split_at(oa.len());
        let delta = ContractOperand::plain(self.target.clone());
        if slot == 0 {
            let twist = cb
                .iter()
                .copied()
                .filter(|&i| !Self::is_dual(b, i))
                .chain(ob.iter().copied().filter(|&i| Self::is_dual(b, i)))
                .collect();
            let adj = |axes: &[usize]| -> Vec<usize> {
                axes.iter().map(|&i| Self::adjoint_axis(b, i)).collect()
            };
            let ipa = inverse(oa.iter().chain(ca).copied());
            let (ipa_codomain, ipa_domain) = ipa.split_at(a.space().nout());
            let kind = ContractKind::tensorkit(
                (delta_open_a, delta_open_b),
                (&adj(&ob), &adj(cb)),
                (ipa_codomain, ipa_domain),
            );
            let b = ContractOperand {
                space: b.clone(),
                twist,
                adjoint: true,
            };
            self.with([delta, b], a, kind)
        } else {
            let twist = oa
                .iter()
                .copied()
                .filter(|&i| Self::is_dual(a, i))
                .chain(ca.iter().copied().filter(|&i| !Self::is_dual(a, i)))
                .collect();
            let adj = |axes: &[usize]| -> Vec<usize> {
                axes.iter().map(|&i| Self::adjoint_axis(a, i)).collect()
            };
            let ipb = inverse(cb.iter().chain(&ob).copied());
            let (ipb_codomain, ipb_domain) = ipb.split_at(b.space().nout());
            let kind = ContractKind::tensorkit(
                (&adj(ca), &adj(&oa)),
                (delta_open_a, delta_open_b),
                (ipb_codomain, ipb_domain),
            );
            let a = ContractOperand {
                space: a.clone(),
                twist,
                adjoint: true,
            };
            self.with([a, delta], b, kind)
        }
    }

    /// The payload on `operand`'s space as the executor contracts it: the
    /// twist, then the (lazy) adjoint.
    fn prepare(
        &self,
        engines: &mut Engines<'_>,
        operand: &ContractOperand<R>,
        input: &TensorRead<'_>,
    ) -> Result<TensorMap<R, D>, FacadeError<R>> {
        let mut t = TensorMap::<R, D> {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                operand.space.clone(),
                input
                    .as_slice::<D>()
                    .map_err(|error| Error::Autodiff(error.to_string()))?
                    .to_vec(),
            )),
        };
        if !operand.twist.is_empty() {
            t = t.twist(&mut *engines, &operand.twist, Direction::Forward)?;
        }
        if operand.adjoint {
            t = t.adjoint(&mut *engines)?;
        }
        Ok(t)
    }

    fn contract(
        &self,
        engines: &mut Engines<'_>,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
    ) -> Result<TensorMap<R, D>, FacadeError<R>> {
        let lhs = self.prepare(engines, &self.operands[0], lhs)?;
        let rhs = self.prepare(engines, &self.operands[1], rhs)?;
        match self.kind.spec() {
            Some(spec) => lhs.contract(&mut *engines, &rhs, &spec),
            None => lhs.compose(&mut *engines, &rhs),
        }
    }
}

impl<R, D> PayloadContract for ContractMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_len(&self) -> usize {
        self.target.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        for operand in &self.operands {
            operand.key(hasher);
        }
        hasher.write_usize(self.target.space().required_len());
        std::hash::Hash::hash(&self.kind, &mut HasherRef(hasher));
    }

    fn same(&self, other: &dyn PayloadContract) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.kind == other.kind
                && self.target.space() == other.target.space()
                && self.operands[0].same(&other.operands[0])
                && self.operands[1].same(&other.operands[1])
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = |error: &dyn std::fmt::Display| {
            tenferro_tensor::Error::backend_failure(CONTRACT_FAMILY, error.to_string())
        };
        let output = self
            .contract(&mut Engines::single(engine), lhs, rhs)
            .map_err(|error| fail(&error))?;
        if output.logical_space().space() != self.target.space() {
            return Err(fail(
                &"the contraction published another space than it staged",
            ));
        }
        payload_output(into_dense_payload(output).map_err(|error| fail(&error))?)
    }

    /// TensorKit's pullbacks: [`Self::contract_pullback`] for `contract`;
    /// for `compose` (`*`), `ΔA = Δ·B†` and `ΔB = A†·Δ`
    /// (`ext/TensorKitChainRulesCoreExt/linalg.jl:14-17`), with no twist,
    /// as `mul!` has none.
    fn pullback(&self, slot: usize) -> Option<Arc<dyn PayloadContract>> {
        if !self.operands.iter().all(ContractOperand::is_plain) {
            return None;
        }
        Some(match self.kind.spec() {
            Some(spec) => self.contract_pullback(slot, spec),
            None => {
                let delta = ContractOperand::plain(self.target.clone());
                let other = ContractOperand {
                    space: self.operands[1 - slot].space.clone(),
                    twist: Vec::new(),
                    adjoint: true,
                };
                let operands = if slot == 0 {
                    [delta, other]
                } else {
                    [other, delta]
                };
                self.with(operands, &self.operands[slot].space, ContractKind::Compose)
            }
        })
    }
}

impl SymtnOp for ContractOp {
    const FAMILY: &'static str = CONTRACT_FAMILY;

    fn arity(&self) -> usize {
        2
    }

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

extension_op!(ContractOp);

/// The executor of [`ContractOp`]: the untracked contraction, which leases
/// its context from the engine's store, so the store tenferro lent the
/// executor goes back into the engine for it.
pub(super) fn execute_contract(
    op: &ContractOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [lhs, rhs] = exact(CONTRACT_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.0.execute(engine, lhs, rhs)
    })
}

/// A contraction is bilinear: its tangent is `contract(δA, B) + contract(A,
/// δB)`, and its transpose toward each operand is
/// [`PayloadContract::pullback`], TensorKit's rule.
#[derive(Debug)]
pub(super) struct ContractRule;

impl SemanticLinearizeRule for ContractRule {
    fn family_id(&self) -> &'static str {
        CONTRACT_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = rule_payload::<ContractOp>(request.op(), SemanticAdRuleRole::Linearize)?;
        bilinear_tangent(request, builder, |builder, operands| {
            emit(builder, op.clone(), &operands)
        })
    }
}

impl SemanticLinearTransposeRule for ContractRule {
    fn family_id(&self) -> &'static str {
        CONTRACT_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = rule_payload::<ContractOp>(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(Box::new([AdValue::Absent, AdValue::Absent]));
        };
        let mut result = [AdValue::Absent, AdValue::Absent];
        for (slot, cotangent_of) in result.iter_mut().enumerate() {
            if !request.active_inputs()[slot] {
                continue;
            }
            let pullback =
                op.0.pullback(slot)
                    .ok_or_else(|| SemanticAdError::Unsupported {
                        family_id: CONTRACT_FAMILY,
                        role: SemanticAdRuleRole::LinearTranspose,
                        message: "second-order derivatives through contract and compose".into(),
                    })?;
            let other = request.primal_input_value(1 - slot)?;
            let inputs = if slot == 0 {
                [cotangent, other]
            } else {
                [other, cotangent]
            };
            *cotangent_of = AdValue::Value(emit(builder, ContractOp(pullback), &inputs)?);
        }
        Ok(Box::new(result))
    }
}
