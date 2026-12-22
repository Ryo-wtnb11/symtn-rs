//! Tracked `restrict_leg` and `embed_leg`: one extension op whose executor
//! runs the untracked restriction or embedding kernel on its input between
//! the spaces the recording derived, each pulled back through the other.

use super::*;

pub(super) const LEG_FAMILY: &str = "symtn.leg_selection.v1";

/// `restrict_leg` and `embed_leg`.
#[derive(Clone, Debug)]
pub(super) struct Leg;

impl MapFamily for Leg {
    const FAMILY: &'static str = LEG_FAMILY;
}

/// `restrict_leg` or `embed_leg` of a payload.
pub(super) type LegOp = MapOp<Leg>;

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
        let (op, restricted) = leg_op::<R, D>(&t.runtime, t.logical_space(), legs, false)?;
        let value = record(engines, Arc::new(op), &[payload(t)?])?;
        Ok(t.published(restricted, Tracked { value }))
    }

    fn embed_leg(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        axis: usize,
        selection: &LegSelection<R>,
    ) -> Result<TensorMap<R, D, Self>, FacadeError<R>> {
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
        let value = record_map(engines, map, payload(t)?)?;
        Ok(t.published(parent, Tracked { value }))
    }
}

/// The op of `restrict_leg(legs)` of a payload on `parent`, or, when
/// `embed`, of the embedding of those legs back onto `parent`, for the
/// rules that emit one; and the restricted space.
pub(super) fn leg_op<R, D>(
    runtime: &Runtime,
    parent: &BoundDynamicFusionMapSpace<R>,
    legs: &[(usize, &LegSelection<R>)],
    embed: bool,
) -> Result<(LegOp, BoundDynamicFusionMapSpace<R>), FacadeError<R>>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    require_restriction_set(parent, legs)?;
    let restricted = restricted_space(parent, legs)?;
    let map = LegMap::<R, D> {
        runtime: runtime.clone(),
        parent: parent.clone(),
        restricted: restricted.clone(),
        legs: legs
            .iter()
            .map(|&(axis, selection)| (axis, selection.clone()))
            .collect(),
        embed,
        dtype: std::marker::PhantomData,
    };
    Ok((MapOp(Arc::new(map), std::marker::PhantomData), restricted))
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
            .field(
                "legs",
                &self
                    .legs
                    .iter()
                    .map(|(axis, selection)| (axis, &selection.entries))
                    .collect::<Vec<_>>(),
            )
            .field("embed", &self.embed)
            .finish_non_exhaustive()
    }
}

impl<R, D> StructuralMap for LegMap<R, D>
where
    R: TypedSectorAdmission + Send + Sync + 'static,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    type Family = Leg;
    type Rule = R;
    type Scalar = D;

    fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    fn input_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        if self.embed {
            &self.restricted
        } else {
            &self.parent
        }
    }

    fn output_space(&self) -> &BoundDynamicFusionMapSpace<R> {
        if self.embed {
            &self.parent
        } else {
            &self.restricted
        }
    }

    fn apply(&self, engines: &mut Engines<'_>, input: &[D]) -> Result<Vec<D>, FacadeError<R>> {
        let legs: Vec<_> = self
            .legs
            .iter()
            .map(|(axis, selection)| (*axis, selection))
            .collect();
        let runs = restriction_runs(self.parent.space().rank(), &legs);
        let source = self.input_space();
        let operand = symtn_tensors::FusionOperand::direct(source.space());
        Ok(if self.embed {
            embed_payload(engines, &self.parent, source, operand, input, &runs)?
        } else {
            admit_host_engine(engines)?;
            restrict_payload(&self.restricted, operand, input, &runs)?
        })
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

    fn same(&self, other: &Self) -> bool {
        self.embed == other.embed
            && self.parent.space() == other.parent.space()
            && self.restricted.space() == other.restricted.space()
            && self.legs.len() == other.legs.len()
            && self.legs.iter().zip(&other.legs).all(|(lhs, rhs)| {
                lhs.0 == rhs.0 && lhs.1.entries == rhs.1.entries && lhs.1.parent() == rhs.1.parent()
            })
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
    fn adjoint(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            parent: self.parent.clone(),
            restricted: self.restricted.clone(),
            legs: self.legs.clone(),
            embed: !self.embed,
            dtype: std::marker::PhantomData,
        }
    }
}
