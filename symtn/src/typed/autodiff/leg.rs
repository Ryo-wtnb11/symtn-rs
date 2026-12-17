//! Tracked `restrict_leg` and `embed_leg`: one extension op whose executor
//! runs the untracked restriction or embedding, each pulled back through the
//! other.

use super::*;

pub(super) const LEG_FAMILY: &str = "symtn.leg_selection.v1";

impl<R, D> RestrictExec<R, D> for Tracked
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    fn restrict_leg(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        legs: &[(usize, &LegSelection<R>)],
    ) -> Result<TensorMap<R, D, Self>, FacadeError<R>> {
        admit_host_engine(engines)?;
        require_restriction_set(t.logical_space(), legs)?;
        let restricted = restricted_space(t.logical_space(), legs)?;
        let map = LegMap::<R, D> {
            runtime: t.runtime.clone(),
            parent: t.logical_space().clone(),
            restricted: restricted.clone(),
            legs: legs
                .iter()
                .map(|&(axis, selection)| (axis, selection.clone()))
                .collect(),
            embed: false,
            dtype: std::marker::PhantomData,
        };
        let value = record(engines, Arc::new(LegOp(Arc::new(map))), &[payload(t)?])?;
        Ok(t.published(restricted, Tracked { value }))
    }

    fn embed_leg(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        axis: usize,
        selection: &LegSelection<R>,
    ) -> Result<TensorMap<R, D, Self>, FacadeError<R>> {
        admit_host_engine(engines)?;
        require_selected_leg_of(t.logical_space(), axis, selection.subspace(), "embed_leg")?;
        let parent = space_with_replaced_legs(t.logical_space(), |candidate| {
            (candidate == axis).then_some(selection.parent().leg())
        })?;
        let map = LegMap::<R, D> {
            runtime: t.runtime.clone(),
            parent: parent.clone(),
            restricted: t.logical_space().clone(),
            legs: vec![(axis, selection.clone())],
            embed: true,
            dtype: std::marker::PhantomData,
        };
        let value = record(engines, Arc::new(LegOp(Arc::new(map))), &[payload(t)?])?;
        Ok(t.published(parent, Tracked { value }))
    }
}

/// `restrict_leg(legs)` of a payload on `parent`, publishing on
/// `restricted`, or, when `embed`, the embedding of `legs` from
/// `restricted` back onto `parent`.
struct LegMap<R, D> {
    runtime: Runtime,
    parent: BoundDynamicFusionMapSpace<R>,
    restricted: BoundDynamicFusionMapSpace<R>,
    legs: Vec<(usize, LegSelection<R>)>,
    embed: bool,
    dtype: std::marker::PhantomData<fn() -> D>,
}

impl<R, D> std::fmt::Debug for LegMap<R, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LegMap")
            .field("legs", &self.legs)
            .field("embed", &self.embed)
            .finish_non_exhaustive()
    }
}

impl<R, D> PayloadTransform for LegMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn output_len(&self) -> usize {
        let output = if self.embed {
            &self.parent
        } else {
            &self.restricted
        };
        output.space().required_len()
    }

    fn key(&self, hasher: &mut dyn Hasher) {
        hasher.write_usize(self.parent.space().required_len());
        hasher.write_usize(self.restricted.space().required_len());
        for (axis, selection) in &self.legs {
            hasher.write_usize(*axis);
            std::hash::Hash::hash(&selection.entries, &mut HasherRef(hasher));
        }
        hasher.write_u8(u8::from(self.embed));
    }

    fn same(&self, other: &dyn PayloadTransform) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|other| {
            self.runtime.same_runtime(&other.runtime)
                && self.embed == other.embed
                && self.parent.space() == other.parent.space()
                && self.restricted.space() == other.restricted.space()
                && self.legs.len() == other.legs.len()
                && self.legs.iter().zip(&other.legs).all(|(lhs, rhs)| {
                    lhs.0 == rhs.0
                        && lhs.1.entries == rhs.1.entries
                        && lhs.1.parent() == rhs.1.parent()
                })
        })
    }

    fn execute(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        input: &TensorRead<'_>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let fail = |error: &dyn std::fmt::Display| {
            tenferro_tensor::Error::backend_failure(LEG_FAMILY, error.to_string())
        };
        let (from, to) = if self.embed {
            (&self.restricted, &self.parent)
        } else {
            (&self.parent, &self.restricted)
        };
        let mut t = TensorMap::<R, D> {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                from.clone(),
                input.as_slice::<D>()?.to_vec(),
            )),
        };
        let engines = &mut Engines::single(engine);
        if self.embed {
            // Embeddings of distinct legs commute, as the restrictions they
            // invert do, so one leg at a time is the whole embedding.
            for (axis, selection) in &self.legs {
                t = t
                    .embed_leg(&mut *engines, *axis, selection)
                    .map_err(|error| fail(&error))?;
            }
        } else {
            let legs: Vec<_> = self
                .legs
                .iter()
                .map(|(axis, selection)| (*axis, selection))
                .collect();
            t = t
                .restrict_leg(&mut *engines, &legs)
                .map_err(|error| fail(&error))?;
        }
        if t.logical_space().space() != to.space() {
            return Err(fail(
                &"the leg selection published another space than it staged",
            ));
        }
        payload_output(into_dense_payload(t).map_err(|error| fail(&error))?)
    }

    /// `restrict_leg` composes with the coordinate inclusion `ι_σ` on each
    /// leg, `embed_leg` with its adjoint `ι_σ†` (and the mirror on a domain
    /// leg), so the two are each other's adjoint blockwise. Both keep every
    /// block's coupled sector (`ι_σ` is the identity on irreps), so the
    /// `dim(c)` weights of TensorKit's metric are equal on both sides and
    /// cancel: the adjoint in that metric is the flat blockwise one.
    /// TensorKit has no rule of its own here; its truncation pullback passes
    /// the kept indices `ind` to MatrixAlgebraKit, which zero-fills the
    /// discarded columns exactly as `embed_leg` does
    /// (`src/factorizations/pullbacks.jl:27-44`).
    fn adjoint(&self) -> Arc<dyn PayloadTransform> {
        Arc::new(Self {
            runtime: self.runtime.clone(),
            parent: self.parent.clone(),
            restricted: self.restricted.clone(),
            legs: self.legs.clone(),
            embed: !self.embed,
            dtype: std::marker::PhantomData,
        })
    }
}

/// `restrict_leg` or `embed_leg` of a payload, erased over the rule and
/// payload dtype it was recorded with.
#[derive(Clone, Debug)]
pub(super) struct LegOp(Arc<dyn PayloadTransform>);

impl SymtnOp for LegOp {
    const FAMILY: &'static str = LEG_FAMILY;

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

extension_op!(LegOp);

/// Restriction and embedding are linear; each one's transpose is the
/// other ([`PayloadTransform::adjoint`]).
impl LinearOp for LegOp {
    fn transpose(
        &self,
        _: &SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
        cotangent: ProgramValue,
    ) -> Result<ProgramValue, SemanticAdError> {
        emit(builder, LegOp(self.0.adjoint()), &[cotangent])
    }
}

/// The executor of [`LegOp`]: the untracked restriction or embedding.
pub(super) fn execute_leg(
    op: &LegOp,
    engine: &mut dyn tenferro_tensor::Engine,
    _: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let [input] = exact(LEG_FAMILY, inputs)?;
    op.0.execute(engine, input)
}
