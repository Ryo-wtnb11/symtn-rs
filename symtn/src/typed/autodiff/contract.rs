//! Tracked `contract` and `compose`: one extension op whose executor runs
//! the untracked contraction into the recorded space (replaying the route a
//! checked Generic recording kept), and TensorKit's pullback, which
//! contracts the output cotangent against the twisted adjoint of the other
//! operand. A `compose` transposes to one `compose` whatever its operands'
//! adjoint flags.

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

/// Records `kind` of `lhs` and `rhs` as [`ContractOp`]: the result space and
/// the route are the ones the untracked contraction publishes and plans,
/// through the same caches, and the executor contracts into that space (see
/// [`ContractMap`] for which route it keeps).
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
    let (target, route) = <R::Mode as TypedTensorContractDispatch<R, D>>::contracted_space(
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
        route: Some(route),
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
/// what the executor applies to it first, TensorKit's `twist(t, legs)` (the
/// op the rule emits for it, `None` when every factor is one) and then the
/// conjugation flag of `tensorcontract!` (the adjoint, with TensorKit's
/// `adjointtensorindices` already applied to the axes of the
/// [`ContractKind`]).
#[derive(Clone, Debug)]
struct ContractOperand<R> {
    space: BoundDynamicFusionMapSpace<R>,
    twist: Option<ScaleBlocksOp>,
    adjoint: bool,
}

impl<R> ContractOperand<R> {
    fn plain(space: BoundDynamicFusionMapSpace<R>) -> Self {
        Self {
            space,
            twist: None,
            adjoint: false,
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.space.space() == other.space.space()
            && match (&self.twist, &other.twist) {
                (Some(lhs), Some(rhs)) => SymtnOp::same(lhs, rhs),
                (lhs, rhs) => lhs.is_none() && rhs.is_none(),
            }
            && self.adjoint == other.adjoint
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.space.space().required_len());
        hasher.write_usize(self.space.space().nout());
        match &self.twist {
            Some(twist) => SymtnOp::key(twist, hasher),
            None => hasher.write_u8(0),
        }
        hasher.write_u8(u8::from(self.adjoint));
    }
}

/// `contract` or `compose` of two payloads, erased over the rule and payload
/// dtype it was recorded with.
#[derive(Clone, Debug)]
pub(super) struct ContractOp(Arc<dyn PayloadContract>);

impl ContractOp {
    /// `compose` of the payloads on `operands`' spaces, each taken as its
    /// adjoint where flagged, published on `target`: the products a
    /// factorization's rules emit between its factors.
    pub(super) fn compose<R, D>(
        runtime: &Runtime,
        operands: [(&BoundDynamicFusionMapSpace<R>, bool); 2],
        target: &BoundDynamicFusionMapSpace<R>,
    ) -> Self
    where
        R: TypedSectorAdmission + Send + Sync,
        R::Mode: TypedTensorContractDispatch<R, D>,
        D: TensorScalar,
    {
        let operand = |(space, adjoint): (&BoundDynamicFusionMapSpace<R>, bool)| ContractOperand {
            space: space.clone(),
            twist: None,
            adjoint,
        };
        Self(Arc::new(ContractMap::<R, D> {
            runtime: runtime.clone(),
            operands: operands.map(operand),
            target: target.clone(),
            kind: ContractKind::Compose,
            route: None,
        }))
    }

    /// Emits this contraction's transpose toward operand `slot` of the
    /// output cotangent `delta`, given the other operand `other`: for
    /// `compose` of plain operands, `Δ·B†` (slot 0) or `A†·Δ` (slot 1); for
    /// flagged operands see [`ContractMap::pullback`].
    pub(super) fn transpose(
        &self,
        slot: usize,
        builder: &mut SemanticProgramBuilder,
        delta: ProgramValue,
        other: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        self.0.transpose(slot, builder, delta, other)
    }
}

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

    /// Emits the transpose toward operand `slot` of the output cotangent
    /// `delta`, given the other operand's value `other`.
    fn transpose(
        &self,
        slot: usize,
        builder: &mut SemanticProgramBuilder,
        delta: ProgramValue,
        other: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError>;
}

/// `kind` of `operands` (each as [`ContractOperand`] prepares it),
/// publishing on `target`, by `route` when the recording kept one.
///
/// Only a checked Generic recording keeps its route: no cache holds a
/// checked route, so without it every execution would stage and plan
/// again. A multiplicity-free executor probes the resident route cache
/// instead, and a map a rule builds keeps nothing and runs as
/// `contract_into` does. A kept route lives as long as its op: on the
/// session's tape, and in each compiled program of tenferro's extension
/// cache, which keeps at most its `max_entries` programs. The memory is
/// therefore bounded by the recorded checked contractions of the tape and
/// of those programs, each retaining its route's `charged_bytes`
/// (transformers shared with the structure caches counted once more).
struct ContractMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    runtime: Runtime,
    operands: [ContractOperand<R>; 2],
    target: BoundDynamicFusionMapSpace<R>,
    kind: ContractKind,
    route: Option<<R::Mode as TypedTensorContractDispatch<R, D>>::ContractRoute>,
}

impl<R, D> std::fmt::Debug for ContractMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContractMap")
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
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
            route: None,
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
    fn contract_pullback(
        &self,
        slot: usize,
        spec: ContractSpec<'_>,
    ) -> Result<Arc<dyn PayloadContract>, FacadeError<R>> {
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
            let twist: Vec<usize> = cb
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
                twist: twist_op::<R, D>(b, &twist)?,
                adjoint: true,
            };
            Ok(self.with([delta, b], a, kind))
        } else {
            let twist: Vec<usize> = oa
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
                twist: twist_op::<R, D>(a, &twist)?,
                adjoint: true,
            };
            Ok(self.with([a, delta], b, kind))
        }
    }

    fn contract(
        &self,
        engines: &mut Engines<'_>,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
    ) -> Result<Vec<D>, FacadeError<R>> {
        let [lhs, rhs] = [lhs, rhs].map(|input| input.as_slice::<D>().map_err(ad_error));
        let (lhs, rhs) = (lhs?, rhs?);
        let [a, b] = &self.operands;
        // A twisted operand is one fresh buffer; otherwise the contraction
        // reads the input in place, the adjoint lazily.
        let twisted = |operand: &ContractOperand<R>, input: &[D]| {
            operand
                .twist
                .as_ref()
                .map(|twist| twist.apply(input))
                .transpose()
        };
        let (lhs_twisted, rhs_twisted) = (twisted(a, lhs)?, twisted(b, rhs)?);
        <R::Mode as TypedTensorContractDispatch<R, D>>::contract_payloads(
            EXEC,
            engines,
            [
                (&a.space, a.adjoint, lhs_twisted.as_deref().unwrap_or(lhs)),
                (&b.space, b.adjoint, rhs_twisted.as_deref().unwrap_or(rhs)),
            ],
            &self.target,
            self.kind.spec().as_ref(),
            self.route.as_ref(),
        )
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
        let output = self.contract(&mut Engines::single(engine), lhs, rhs);
        payload_output(output.map_err(failed(CONTRACT_FAMILY))?)
    }

    /// A `compose`, and a `contract` of plain operands, transposes through
    /// one contraction, [`ContractMap::pullback`]. A `contract` whose
    /// operands carry a twist or an adjoint (a pullback itself, so at second
    /// order) is the plain contraction of the prepared operands, `C = K(P₀
    /// a, P₁ b)` with `P = adjoint ∘ twist`; its transpose toward `a` is
    /// `P₀ᵀ(Kᵀ₀(Δ, P₁ b))`, each factor an op whose own rules already exist:
    /// `P₁ b` as the twist and `adjoint` ops, `Kᵀ₀` as
    /// [`ContractMap::pullback`] of the plain contraction, and `P₀ᵀ` as
    /// those ops' own transposes (the adjoint back, the conjugate twist
    /// factors).
    ///
    /// Why not one fused `contract`: the transpose of an operand that is
    /// conjugated and twisted is again a contraction only after moving the
    /// adjoint and the twist through `K`, a second derivation of the
    /// supertrace signs that the composed form reuses from the first-order
    /// rules instead. It costs two payload passes per transpose, at second
    /// order only.
    fn transpose(
        &self,
        slot: usize,
        builder: &mut SemanticProgramBuilder,
        delta: ProgramValue,
        other: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if self.kind == ContractKind::Compose
            || self
                .operands
                .iter()
                .all(|operand| operand.twist.is_none() && !operand.adjoint)
        {
            let (map, inputs) = self.pullback(slot, delta, other).map_err(rule_error)?;
            return emit(builder, ContractOp(map), &inputs);
        }
        let prepared = self.prepared().map_err(rule_error)?;
        let plain = self.with(
            [
                ContractOperand::plain(prepared[0].space.clone()),
                ContractOperand::plain(prepared[1].space.clone()),
            ],
            &self.target,
            self.kind.clone(),
        );
        let other = prepared[1 - slot].prepare(builder, other)?;
        let delta = plain.transpose(slot, builder, delta, other)?;
        prepared[slot].unprepare(builder, delta)
    }
}

impl<R, D> ContractMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    /// The contraction toward operand `slot` of `delta`, given the other
    /// operand `other`, and its two inputs in order.
    ///
    /// For `contract` of plain operands, [`Self::contract_pullback`]. For
    /// `compose` (`*`) of `Â·B̂`, each operand its stored payload or that
    /// payload's adjoint by its flag: TensorKit's `ΔÂ = Δ·B̂†` and `ΔB̂ =
    /// Â†·Δ` (`ext/TensorKitChainRulesCoreExt/linalg.jl:14-17`), and for a
    /// flagged operand the adjoint of that (`:88-91`), which `(X·Y)† =
    /// Y†·X†` turns into a `compose` with the factors exchanged: `ΔA = B̂·Δ†`
    /// for `Â = A†`, `ΔB = Δ†·Â` for `B̂ = B†`. The executor reads every
    /// flag lazily, so no `adjoint` op is emitted. No operand of a `compose`
    /// carries a twist (`mul!` has none, and [`ContractOp::compose`] and
    /// this arm build none).
    #[allow(clippy::type_complexity)]
    fn pullback(
        &self,
        slot: usize,
        delta: ProgramValue,
        other: ProgramValue,
    ) -> Result<(Arc<dyn PayloadContract>, [ProgramValue; 2]), FacadeError<R>> {
        match self.kind.spec() {
            Some(spec) => {
                let inputs = if slot == 0 {
                    [delta, other]
                } else {
                    [other, delta]
                };
                Ok((self.contract_pullback(slot, spec)?, inputs))
            }
            None => {
                let flagged = self.operands[slot].adjoint;
                let delta_operand = ContractOperand {
                    space: self.target.clone(),
                    twist: None,
                    adjoint: flagged,
                };
                let other_operand = ContractOperand {
                    space: self.operands[1 - slot].space.clone(),
                    twist: None,
                    adjoint: self.operands[1 - slot].adjoint == flagged,
                };
                let (operands, inputs) = if (slot == 0) != flagged {
                    ([delta_operand, other_operand], [delta, other])
                } else {
                    ([other_operand, delta_operand], [other, delta])
                };
                let map = self.with(operands, &self.operands[slot].space, ContractKind::Compose);
                Ok((map, inputs))
            }
        }
    }

    /// Each operand's [`Prepared`] form.
    fn prepared(&self) -> Result<[Prepared<R>; 2], FacadeError<R>> {
        let prepare = |operand: &ContractOperand<R>| -> Result<Prepared<R>, FacadeError<R>> {
            let twist = operand.twist.clone();
            let adjoint = if operand.adjoint {
                Some(<R::Mode as TypedAdjointSpace<R>>::lazy_adjoint(
                    EXEC,
                    &operand.space,
                )?)
            } else {
                None
            };
            let space = adjoint.as_ref().map_or_else(
                || operand.space.clone(),
                |adjoint| adjoint.logical().clone(),
            );
            Ok(Prepared {
                space,
                twist,
                adjoint: adjoint.as_ref().map(AdjointOp::of),
            })
        };
        Ok([prepare(&self.operands[0])?, prepare(&self.operands[1])?])
    }
}

/// An operand as the executor contracts it, `P = adjoint ∘ twist`, written
/// as the ops of the twist and of the adjoint.
struct Prepared<R> {
    /// The space `P` publishes on.
    space: BoundDynamicFusionMapSpace<R>,
    twist: Option<ScaleBlocksOp>,
    adjoint: Option<AdjointOp>,
}

impl<R> Prepared<R> {
    /// Emits `P x`.
    fn prepare(
        &self,
        builder: &mut SemanticProgramBuilder,
        mut x: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if let Some(twist) = &self.twist {
            x = emit(builder, twist.clone(), &[x])?;
        }
        if let Some(adjoint) = &self.adjoint {
            x = emit(builder, adjoint.clone(), &[x])?;
        }
        Ok(x)
    }

    /// Emits `Pᵀ y`: each op's own transpose, in reverse order.
    fn unprepare(
        &self,
        builder: &mut SemanticProgramBuilder,
        mut y: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        if let Some(adjoint) = &self.adjoint {
            y = emit(builder, adjoint.back(), &[y])?;
        }
        if let Some(twist) = &self.twist {
            y = emit(builder, twist.back(), &[y])?;
        }
        Ok(y)
    }
}

/// A typed failure while a contraction rule builds its ops.
fn rule_error(error: impl std::fmt::Display) -> SemanticAdError {
    SemanticAdError::Unsupported {
        family_id: CONTRACT_FAMILY,
        role: SemanticAdRuleRole::LinearTranspose,
        message: error.to_string(),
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

/// The executor of [`ContractOp`]: [`ContractMap`]'s contraction, which
/// leases its context from the engine's store, so the store tenferro lent
/// the executor goes back into the engine for it.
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
/// [`ContractMap::pullback`], TensorKit's rule.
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
            let other = request.primal_input_value(1 - slot)?;
            *cotangent_of = AdValue::Value(op.0.transpose(slot, builder, cotangent, other)?);
        }
        Ok(Box::new(result))
    }
}
