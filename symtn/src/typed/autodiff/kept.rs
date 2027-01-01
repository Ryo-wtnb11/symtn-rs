//! The tracked truncated factorizations `svd_trunc` and `eigh_trunc`: one
//! extension op, [`KeptOp`], holding the full factors of its source's value
//! and the kept set `W` of their bond. What differs per factorization is its
//! [`KeptKind`]: the full pushforward and pullback of its [`FactorKind`],
//! and the pullback that multiplies on `W` alone.
//!
//! The selection is decided on the detached spectrum and is not
//! differentiated, as MatrixAlgebraKit's `svd_trunc` and `eigh_trunc` rrules
//! keep `ind` in their pullback closures
//! (`ext/MatrixAlgebraKitChainRulesCoreExt.jl`). TensorKit applies them per
//! coupled sector with that sector's `ind` (`src/factorizations/
//! pullbacks.jl:27-44`). QSpace has no derivative rule.
//!
//! Forward mode is the full pushforward followed by the restriction:
//! MatrixAlgebraKit has no truncated pushforward (`src/pushforwards/
//! svd.jl:72-74`), and the full factors' tangent is dense.

use super::factor::{hash_tol, FactorKind, FactorMap, PayloadFactor};
use super::leg::{leg_op, LegOp};
use super::*;

pub(super) const KEPT_FAMILY: &str = "symtn.kept_factor.v1";

/// A kept set `W` of a factorization's bond that discards at least one
/// position: the selection, its complement `W̄`, and the spaces of the
/// factors cut to `W`, in the factorization's output order.
pub(super) struct Kept<R> {
    pub(super) selection: LegSelection<R>,
    pub(super) complement: LegSelection<R>,
    pub(super) factors: Vec<BoundDynamicFusionMapSpace<R>>,
}

/// The legs of one factor a selection cuts.
pub(super) type CutLegs<'a, R> = Vec<(usize, &'a LegSelection<R>)>;

/// A factorization with a truncated form.
pub(super) trait KeptKind<R: TypedSectorAdmission, D>: FactorKind<R, D>
where
    R::Mode: TypedTensorModeDispatch<R>,
{
    /// The bond legs of every factor, in output order, for a source of
    /// `nout` codomain legs.
    fn bond_legs(nout: usize, selection: &LegSelection<R>) -> Vec<CutLegs<'_, R>>;

    /// The full pushforward when only the kept factors carry a tangent: as
    /// [`FactorKind::linearize`], which judges the gauge of every vector of
    /// the bond, unless the kind judges less.
    #[allow(clippy::too_many_arguments)]
    fn linearize_kept(
        &self,
        map: &FactorMap<R, D, Self>,
        _: &Kept<R>,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        self.linearize(map, builder, outputs, active, tangent, tol)
    }

    /// The source's cotangent from the `cotangents` of the kept factors (at
    /// least one present), given the full factors and the kept ones.
    #[allow(clippy::too_many_arguments)]
    fn vjp_kept(
        &self,
        map: &FactorMap<R, D, Self>,
        kept: &Kept<R>,
        builder: &mut SemanticProgramBuilder,
        full: &[ProgramValue],
        cut: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError>;
}

/// The positions of `selection`'s parent leg it does not keep.
fn complement<R>(selection: &LegSelection<R>) -> Result<LegSelection<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    let leg = selection.parent().leg();
    let mut entries = Vec::new();
    for (&sector, &degeneracy) in leg.sectors().iter().zip(leg.degeneracies()) {
        let mut mask = vec![true; degeneracy];
        if let Ok(index) = selection
            .entries
            .binary_search_by_key(&sector, |(id, _)| *id)
        {
            for position in selection.entries[index].1.iter().cloned().flatten() {
                mask[position] = false;
            }
        }
        let runs = crate::typed::space::kept_runs(&mask);
        if !runs.is_empty() {
            entries.push((sector, runs));
        }
    }
    LegSelection::from_runs(selection.parent(), entries)
        .map_err(|_| Error::Internal("the complement of a bond selection is a selection"))
}

/// The truncated factorization `kind` of a source on `source`, whose full
/// factors live on `spaces`, cut to `selection` of the bond, under the
/// tolerances `tol`; and the spaces of its kept factors.
pub(super) fn kept_op<R, D, K>(
    source: &BoundDynamicFusionMapSpace<R>,
    spaces: Vec<BoundDynamicFusionMapSpace<R>>,
    kind: K,
    selection: &LegSelection<R>,
    tol: FactorizationAdTol,
) -> Result<(KeptOp, Vec<BoundDynamicFusionMapSpace<R>>), Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
    K: KeptKind<R, D>,
{
    let kept = if selection.is_full() {
        None
    } else {
        let legs = K::bond_legs(source.space().nout(), selection);
        Some(Kept {
            selection: selection.clone(),
            complement: complement(selection)?,
            factors: (spaces.iter().zip(&legs))
                .map(|(space, legs)| crate::typed::space::restricted_space(space, legs))
                .collect::<Result<_, _>>()?,
        })
    };
    let factors = kept.as_ref().map_or(&spaces, |kept| &kept.factors).clone();
    let map = KeptMap::<R, D, K> {
        full: FactorMap::new(source.clone(), spaces, kind),
        kept,
    };
    let map = Arc::new(map);
    Ok((KeptOp { map, tol }, factors))
}

/// Records the truncated factorization `kind` of `t`: [`KeptOp`] on `t`
/// with the outputs made of the untracked full factors `full` of its value,
/// cut to `selection` of the bond, under the session's tolerances `tol`.
/// Returns the kept factors, the spectrum at the payload dtype.
pub(super) fn record_kept<R, D, K, const N: usize>(
    engines: &mut Engines<'_>,
    t: &Tensor<R, D, Tracked>,
    kind: K,
    full: [Tensor<R, D>; N],
    selection: &LegSelection<R>,
    tol: FactorizationAdTol,
) -> Result<[Tensor<R, D, Tracked>; N], Error>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
    K: KeptKind<R, D>,
{
    let spaces = full.iter().map(|f| f.logical_space().clone()).collect();
    let (op, factors) = kept_op(t.logical_space(), spaces, kind, selection, tol)?;
    admit_host_engine(engines)?;
    // The owned full factors move into the outputs, uncopied.
    let mut outputs = Vec::with_capacity(2 * N);
    for factor in full {
        outputs.extend(payload_output(into_dense_payload(factor)?).map_err(ad_error)?);
    }
    let outputs = op.map.with_kept(outputs).map_err(ad_error)?;
    let value = payload(t)?;
    let values = Arc::clone(value.runtime())
        .with_eager_session(ad_engine(engines)?, |session| {
            record_eager_in_session(session, Arc::new(op), &[value], outputs)
        })
        .map_err(ad_error)?;
    factors
        .into_iter()
        .zip(values)
        .map(|(space, value)| Tensor::published(space, Tracked { value }))
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| Error::Internal("a truncated factorization returns each kept factor"))
}

/// `A → [F_W…, F…]`: the full factors `F` of `A` cut to a static kept set
/// `W` of the bond, the full factors returned too, erased over the rule and
/// payload dtype it was recorded with. When `W` is the whole bond the kept
/// factors are the full ones: `A → [F…]`. Its rules differentiate the full
/// factors as the full factorization's do, so the tangent and the cotangent
/// rules are each other's transpose, and only the kept factors are returned
/// to the caller.
///
/// It is recorded with the factors `W` was decided on, which are its outputs
/// ([`record_kept`]); only a derivative program that replays it factorizes
/// `A` again.
#[derive(Clone, Debug)]
pub(super) struct KeptOp {
    map: Arc<dyn KeptPayload>,
    tol: FactorizationAdTol,
}

/// What [`KeptOp`] needs of its rule-typed map. Values and cotangents are
/// those of the op's outputs: the kept factors, when something is
/// discarded, then the full ones.
trait KeptPayload: std::fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    /// The payload length of every output.
    fn output_lens(&self) -> Vec<usize>;

    fn key(&self, hasher: &mut dyn Hasher);

    fn same(&self, other: &dyn KeptPayload) -> bool;

    /// The outputs from the payloads of the `full` factors: the kept ones
    /// cut on the spaces the recording staged, then the full ones themselves.
    fn with_kept(
        &self,
        full: Vec<tenferro_tensor::Tensor>,
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>>;

    /// The outputs from the source's payload.
    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        source: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>>;

    /// The tangent of each output (absent where `active` is false) from
    /// the source's `tangent`.
    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError>;

    /// The source's cotangent from the outputs and their cotangents.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError>;
}

struct KeptMap<R, D, K> {
    /// The full factorization of the source: its spaces and rules.
    full: FactorMap<R, D, K>,
    /// Absent when nothing is discarded.
    kept: Option<Kept<R>>,
}

impl<R, D, K> std::fmt::Debug for KeptMap<R, D, K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeptMap")
            .field(
                "kept",
                &self.kept.as_ref().map(|kept| &kept.selection.entries),
            )
            .finish_non_exhaustive()
    }
}

impl<R, D, K> KeptMap<R, D, K>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
    K: KeptKind<R, D>,
{
    fn legs<'a>(&self, kept: &'a Kept<R>) -> Vec<CutLegs<'a, R>> {
        K::bond_legs(self.full.source.space().nout(), &kept.selection)
    }

    /// The restriction of full factor `slot` to the kept set, or the
    /// embedding of its kept factor back, for the rule `role`.
    fn leg(
        &self,
        kept: &Kept<R>,
        slot: usize,
        embed: bool,
        role: SemanticAdRuleRole,
    ) -> Result<LegOp, SemanticAdError> {
        leg_op::<R, D>(&self.full.outputs[slot], &self.legs(kept)[slot], embed)
            .map(|(op, _)| op)
            .map_err(|error| invariant(KEPT_FAMILY, role, &error.to_string()))
    }
}

impl<R, D, K> KeptPayload for KeptMap<R, D, K>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
    K: KeptKind<R, D>,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_lens(&self) -> Vec<usize> {
        let kept = self.kept.iter().flat_map(|kept| &kept.factors);
        kept.chain(&self.full.outputs)
            .map(|space| space.space().required_len())
            .collect()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        self.full.key(hasher);
        let kept = self.kept.as_ref().map(|kept| &kept.selection.entries);
        std::hash::Hash::hash(&kept, &mut HasherRef(hasher));
    }

    fn same(&self, other: &dyn KeptPayload) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            PayloadFactor::same(&self.full, &other.full)
                && match (&self.kept, &other.kept) {
                    (Some(a), Some(b)) => {
                        a.selection.parent() == b.selection.parent()
                            && a.selection.entries == b.selection.entries
                    }
                    (a, b) => a.is_none() && b.is_none(),
                }
        })
    }

    fn with_kept(
        &self,
        full: Vec<tenferro_tensor::Tensor>,
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>> {
        let fail = failure(KEPT_FAMILY);
        let mut outputs = Vec::with_capacity(2 * full.len());
        if let Some(kept) = &self.kept {
            let spaces = self.full.outputs.iter().zip(&kept.factors);
            for ((factor, (space, cut)), legs) in full.iter().zip(spaces).zip(&self.legs(kept)) {
                let runs = restriction_runs(space.space().rank(), legs);
                let operand = symtn_tensors::FusionOperand::direct(space.space());
                let data = restrict_payload(cut, operand, factor.as_slice::<D>()?, &runs)
                    .map_err(|error| fail(&error))?;
                outputs.extend(payload_output(data)?);
            }
        }
        outputs.extend(full);
        #[cfg(test)]
        crate::typed::probe::add(crate::typed::probe::Event::KeptFactorOutput, outputs.len());
        Ok(outputs)
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        source: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>> {
        self.with_kept(PayloadFactor::execute(&self.full, engine, source)?)
    }

    /// The full pushforward from `δA`, restricted for the kept factors when
    /// something is discarded.
    fn linearize(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        active: &[bool],
        tangent: AdValue,
        tol: FactorizationAdTol,
    ) -> Result<Vec<AdValue>, SemanticAdError> {
        let factors = self.full.outputs.len();
        let (map, kind) = (&self.full, &self.full.kind);
        let Some(kept) = &self.kept else {
            return kind.linearize(map, builder, outputs, active, tangent, tol);
        };
        let full = &outputs[factors..];
        let (kept_active, full_active) = active.split_at(factors);
        let needed: Vec<bool> = (kept_active.iter().zip(full_active))
            .map(|(&kept, &full)| kept || full)
            .collect();
        let on_full = if full_active.contains(&true) {
            kind.linearize(map, builder, full, &needed, tangent, tol)?
        } else {
            kind.linearize_kept(map, kept, builder, full, &needed, tangent, tol)?
        };
        let mut tangents = vec![AdValue::Absent; 2 * factors];
        for (slot, tangent) in on_full.into_iter().enumerate() {
            let AdValue::Value(tangent) = tangent else {
                continue;
            };
            if kept_active[slot] {
                let restrict = self.leg(kept, slot, false, SemanticAdRuleRole::Linearize)?;
                tangents[slot] = AdValue::Value(emit(builder, restrict, &[tangent])?);
            }
            if full_active[slot] {
                tangents[slot + factors] = AdValue::Value(tangent);
            }
        }
        Ok(tangents)
    }

    /// The full rule when nothing is discarded. Otherwise
    /// [`KeptKind::vjp_kept`] when only the kept factors carry a cotangent
    /// (every first-order pass: the caller holds only those); otherwise the
    /// kept cotangents embedded and added to the full ones, pulled back once
    /// by the full rule, so its checks judge the whole cotangent.
    fn vjp(
        &self,
        builder: &mut SemanticProgramBuilder,
        outputs: &[ProgramValue],
        cotangents: &[AdValue],
        tol: FactorizationAdTol,
    ) -> Result<ProgramValue, SemanticAdError> {
        let factors = self.full.outputs.len();
        let (map, kind) = (&self.full, &self.full.kind);
        let Some(kept) = &self.kept else {
            return kind.vjp(map, builder, outputs, cotangents, tol);
        };
        let (cut, full) = outputs.split_at(factors);
        let (on_cut, on_full) = cotangents.split_at(factors);
        if (on_full.iter()).all(|cotangent| matches!(cotangent, AdValue::Absent)) {
            return kind.vjp_kept(map, kept, builder, full, cut, on_cut, tol);
        }
        let mut total = Vec::with_capacity(factors);
        for (slot, (&cut, &full)) in on_cut.iter().zip(on_full).enumerate() {
            let mut terms = Vec::new();
            if let AdValue::Value(cut) = cut {
                terms.push(emit(
                    builder,
                    self.leg(kept, slot, true, SemanticAdRuleRole::PrimalVjp)?,
                    &[cut],
                )?);
            }
            if let AdValue::Value(full) = full {
                terms.push(full);
            }
            total.push(sum(builder, terms)?);
        }
        kind.vjp(map, builder, full, &total, tol)
    }
}

map_extension_op!(KeptOp, KEPT_FAMILY);

/// The executor of [`KeptOp`]: the untracked factorization, which leases its
/// context from the engine's store, and its cut.
pub(super) fn execute_kept(
    op: &KeptOp,
    engine: &mut dyn tenferro_tensor::Engine,
    store: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>> {
    let [source] = exact(KEPT_FAMILY, inputs)?;
    symtn_dense::engine_slot::with_store_returned(engine, store, |engine| {
        op.map.execute(engine, source)
    })
}

/// The rules of [`KeptOp`]: the full pushforward and pullback of `A`, the
/// kept factors' tangents restricted from the full ones and their cotangents
/// embedded into them, with the pullback run on the kept positions alone
/// when nothing else carries a cotangent.
#[derive(Debug)]
pub(super) struct KeptRule;

impl SemanticLinearizeRule for KeptRule {
    fn family_id(&self) -> &'static str {
        KEPT_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = payload_of::<KeptOp>(request.op(), KEPT_FAMILY, SemanticAdRuleRole::Linearize)?;
        let tangents = op.map.linearize(
            builder,
            request.primal_outputs(),
            request.active_outputs(),
            request.tangent_inputs()[0],
            op.tol,
        )?;
        Ok(SemanticLinearizeResult::new(tangents, []))
    }
}

impl SemanticPrimalVjpRule for KeptRule {
    fn family_id(&self) -> &'static str {
        KEPT_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_outputs()
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = payload_of::<KeptOp>(request.op(), KEPT_FAMILY, SemanticAdRuleRole::PrimalVjp)?;
        let mut source = AdValue::Absent;
        let cotangents = request.cotangent_outputs();
        if request.active_inputs()[0]
            && cotangents
                .iter()
                .any(|cotangent| matches!(cotangent, AdValue::Value(_)))
        {
            let outputs = (0..cotangents.len())
                .map(|index| request.primal_output_value(index))
                .collect::<Result<Vec<_>, _>>()?;
            source = AdValue::Value(op.map.vjp(builder, &outputs, cotangents, op.tol)?);
        }
        Ok(Box::new([source]))
    }
}
