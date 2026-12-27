use super::*;
use crate::sector::RuleIdentity;
use std::borrow::Cow;

/// `data = alpha · diag(diagonal) + beta · data` on the bond blocks of
/// `structure`, where `diagonal[i]` is block `i`'s diagonal
/// ([`crate::tensor_product::bond_spectrum`] proved the bijection and the
/// shapes). `beta == 0` never reads `data` and `alpha == 0` never reads the
/// diagonal, as for the dense replay.
pub(super) fn axpby_bond_diagonal<D: TensorScalar>(
    structure: &symtn_core::BlockStructure,
    data: &mut [D],
    diagonal: &[symtn_matrixalgebra::SectorSpectrum<D>],
    alpha: D,
    beta: D,
) -> Result<(), Error> {
    scale_by_beta(data, beta);
    if alpha.is_zero() {
        return Ok(());
    }
    for (index, entry) in diagonal.iter().enumerate() {
        let block = structure.block(index)?;
        let strides = block.strides();
        let stride = strides[0] + strides[1];
        for (position, &value) in entry.values.iter().enumerate() {
            let slot = &mut data[block.offset() + position * stride];
            *slot = *slot + alpha * value;
        }
    }
    Ok(())
}

/// The one multiplicity-free transform of either coefficient lane onto an
/// existing space `target`. A direct dense source (`proved`: its space)
/// whose `target` was proved once to be the operation's result space
/// replays the proved transformer: one borrowed-key lookup (`probe` lends
/// the borrowed operation), no owned operation and no staging, and `kernel`
/// gets `None`. Otherwise the `operation` is staged against `target`,
/// `kernel` gets it, and the proof is recorded for the next call after the
/// commit.
///
/// Why the proof keys a hit: the exact-layout memo lives on the resident
/// completed transformer of (rule, coefficient, operation, destination and
/// source structures), and the proof adds both spaces' HomSpace and layout
/// identities, so a hit is exactly a request the staging accepted before.
#[allow(private_bounds)]
fn tree_transform_onto_multiplicity_free<'o, R, D, S, T>(
    engines: &mut Engines<'_>,
    (source, source_len): (symtn_tensors::FusionSource<'_, R>, usize),
    proved: Option<&BoundDynamicFusionMapSpace<R>>,
    target: &BoundDynamicFusionMapSpace<R>,
    probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    operation: impl FnOnce() -> Result<Cow<'o, TreeTransformOperation>, Error>,
    kernel: impl FnOnce(
        &mut Engines<'_>,
        TreeReplay<'_, D, <R as MultiplicityFreeFusionSymbols>::Scalar>,
        Option<&TreeTransformOperation>,
    ) -> Result<T, TransformExecError>,
) -> Result<T, Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + crate::engine_lease::MultiplicityFreeCoefficientLane<
            <R as MultiplicityFreeFusionSymbols>::Scalar,
        >,
    S: TransformExec<R, D>,
{
    if let Some(space) = proved {
        let mut hit = None;
        probe(&mut |view| {
            hit = exact_layout_tree_pair_hit_of(space.space().rule_identity(), view, space, target);
        });
        if let Some(structure) = hit {
            return crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
                let replay = TreeReplay::new::<MultiplicityFreeTreeLane>(
                    lease,
                    &structure,
                    target.space().structure(),
                    space.space().structure(),
                    target.space().nout(),
                );
                Ok(kernel(engines, replay, None)?)
            });
        }
    }
    #[cfg(all(test, feature = "autodiff"))]
    super::probe::hit(super::probe::Event::TreeTransformStaged);
    let operation = operation()?;
    let value = crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        let staged = D::lane(lease.context())?
            .tree_context_mut()
            .stage_tree_transform_into_multiplicity_free_in(
                crate::typed::resolve_engine::<S>(engines),
                source,
                source_len,
                &operation,
                target.space(),
            )?;
        let value = kernel(
            engines,
            TreeReplay::staged::<MultiplicityFreeTreeLane, _, _>(lease, &staged),
            Some(&operation),
        )?;
        staged.commit()?;
        Ok::<_, Error>(value)
    })?;
    if let Some(space) = proved {
        // Retention is an optimization: a lookup-only key keeps no proof.
        let _ = admit_exact_tree_pair_layout_of::<R, <R as MultiplicityFreeFusionSymbols>::Scalar>(
            space.space().rule_identity(),
            &operation,
            space,
            target,
        );
    }
    Ok(value)
}

/// The multiplicity-free [`TypedTensorTransformDispatch::transform_into`]
/// of either coefficient lane: [`tree_transform_onto_multiplicity_free`]
/// onto the destination's space, the storage replaying into it.
#[allow(private_bounds)]
fn tree_transform_into_multiplicity_free<R, D, S>(
    engines: &mut Engines<'_>,
    source: &TensorMap<R, D, S>,
    destination: &mut TensorMap<R, D, S>,
    alpha: D,
    beta: D,
    operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
    exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
) -> Result<(), Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + crate::engine_lease::MultiplicityFreeCoefficientLane<
            <R as MultiplicityFreeFusionSymbols>::Scalar,
        >,
    S: TransformExec<R, D>,
{
    // Only an owned dense source keys the exact-layout proof: its key is a
    // direct, unconjugated source content, which neither a lazy adjoint's
    // parent nor a compact payload is.
    let stored = match &source.repr {
        TypedTensorRepr::Owned(body) => match body.data.as_ref() {
            TypedData::Dense(data) => Some((&body.space, data)),
            TypedData::Diagonal(_) => None,
        },
        TypedTensorRepr::Adjoint(_) => None,
    };
    // Why a clone: the destination's storage is borrowed mutably below.
    let target = destination.logical_space().clone();
    tree_transform_onto_multiplicity_free::<R, D, S, _>(
        engines,
        (
            source.fusion_source(),
            transform_source_len(source.storage_body()),
        ),
        stored.map(|(space, _)| space),
        &target,
        exact_layout_probe,
        || operation().map(Cow::Owned),
        |engines, replay, operation| {
            let destination = destination_storage_mut(destination)?;
            let Some(operation) = operation else {
                let (_, data) = stored.ok_or_else(|| {
                    internal_layout_error("a proved transform source is stored dense")
                })?;
                return S::replay_into(
                    engines,
                    EXEC,
                    replay,
                    TransformIntoSource::Stored(data),
                    destination,
                    alpha,
                    beta,
                );
            };
            with_transform_into_source(source, operation, alpha, beta, |input| {
                S::replay_into(engines, EXEC, replay, input, destination, alpha, beta)
            })
        },
    )
}

/// The one owned multiplicity-free transform of either coefficient lane:
/// stage `operation` of a source stored on `source` (`src_len` stored
/// elements), run `kernel` on the staged replay, then commit. `S` picks the
/// engine that stages and replays.
#[allow(private_bounds)]
fn tree_transform_multiplicity_free<R, D, S, T>(
    engines: &mut Engines<'_>,
    source: &BoundDynamicFusionMapSpace<R>,
    src_len: usize,
    operation: &TreeTransformOperation,
    kernel: impl FnOnce(
        &mut Engines<'_>,
        TreeReplay<'_, D, <R as MultiplicityFreeFusionSymbols>::Scalar>,
    ) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + crate::engine_lease::MultiplicityFreeCoefficientLane<
            <R as MultiplicityFreeFusionSymbols>::Scalar,
        >,
    S: TransformExec<R, D>,
{
    crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        let staged = D::lane(lease.context())?
            .tree_context_mut()
            .stage_tree_transform_multiplicity_free_in(
                crate::typed::resolve_engine::<S>(engines),
                symtn_tensors::FusionSource::Direct(source),
                src_len,
                operation,
            )?;
        let value = kernel(
            engines,
            TreeReplay::staged::<MultiplicityFreeTreeLane, _, _>(lease, &staged),
        )?;
        Ok((staged.commit()?, value))
    })
}

/// The multiplicity-free [`TypedTensorTransformDispatch::transform_bond_spectrum`]
/// of either coefficient lane.
#[allow(private_bounds)]
fn transform_bond_spectrum_multiplicity_free<R, D>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D>,
    spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    operation: &TreeTransformOperation,
    require_representable: bool,
) -> Result<BondTransform<R, D>, Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + crate::engine_lease::MultiplicityFreeCoefficientLane<
            <R as MultiplicityFreeFusionSymbols>::Scalar,
        >,
{
    let source = tensor.logical_space();
    let (destination, outcome) =
        crate::typed::with_context_lease::<Vec<D>, _>(engines, |engines, lease| {
            D::lane(lease.context())?
                .tree_context_mut()
                .tree_transform_structure_multiplicity_free_in(
                    crate::typed::host_engine(engines),
                    source,
                    operation,
                    |structure, preview| {
                        crate::tensor_product::bond_spectrum(
                            source.space().structure(),
                            preview,
                            structure,
                            spectrum,
                            require_representable,
                        )
                    },
                    || {
                        symtn_matrixalgebra::seam::diagonal_bond_data(
                            source.space(),
                            spectrum,
                            &|v| v,
                        )
                    },
                )
                .map_err(Error::from)
        })?;
    Ok(BondTransform::from_outcome(destination, outcome))
}

impl<R, D> BondTransform<R, D> {
    pub(in crate::typed) fn from_outcome(
        destination: BoundDynamicFusionMapSpace<R>,
        outcome: symtn_tensors::StructureOutcome<Vec<symtn_matrixalgebra::SectorSpectrum<D>>, D>,
    ) -> Self {
        let output = match outcome {
            symtn_tensors::StructureOutcome::Read(spectrum) => BondOutput::Spectrum(spectrum),
            symtn_tensors::StructureOutcome::Replayed(data) => BondOutput::Dense(data),
        };
        Self {
            destination,
            output,
        }
    }
}

/// TensorKit `permute(t') = adjoint(permute(parent, adjointtensorindices(..)))`
/// and its `braid`/`transpose`/`repartition` twins: the lazy adjoint of the
/// parent's owned transform, one body for every mode. `None` unless `tensor`
/// is a lazy adjoint.
pub(in crate::typed) fn lazy_adjoint_of_transformed_parent<R, D, S>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D, S>,
    operation: &TreeTransformOperation,
) -> Result<Option<TensorMap<R, D, S>>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorTransformDispatch<R, D> + TypedAdjointSpace<R>,
    D: TensorScalar,
    S: TransformExec<R, D>,
{
    let TypedTensorRepr::Adjoint(view) = &tensor.repr else {
        return Ok(None);
    };
    let parent_space = view.parent.space.space();
    let lowered =
        lower_adjoint_tree_transform_operation(parent_space.nout(), parent_space.nin(), operation)?;
    view.parent_tensor()
        .tree_transform(engines, lowered)?
        .adjoint(&mut *engines)
        .map(Some)
}

impl<R, D> MultiplicityFreeTransformExecution<R> for D
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + crate::engine_lease::MultiplicityFreeCoefficientLane<
            <R as MultiplicityFreeFusionSymbols>::Scalar,
        >,
{
    fn transform_bond_spectrum(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self>,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<Self>],
        operation: &TreeTransformOperation,
        require_representable: bool,
    ) -> Result<BondTransform<R, Self>, Error> {
        transform_bond_spectrum_multiplicity_free(
            engines,
            tensor,
            spectrum,
            operation,
            require_representable,
        )
    }

    fn try_lazy_adjoint<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self, S>,
        operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, Self, S>>, Error> {
        lazy_adjoint_of_transformed_parent(engines, tensor, operation)
    }

    fn transform<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, Self, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        // Why owned: a lazy adjoint input already took the mode's
        // lazy-adjoint arm (`try_lazy_adjoint`), for every coefficient scalar.
        let body = tensor
            .owned_body()
            .ok_or_else(|| internal_layout_error("multiplicity-free transform input is owned"))?;
        tree_transform_multiplicity_free::<R, Self, S, _>(
            engines,
            &body.space,
            transform_source_len(body),
            &operation,
            |engines, replay| {
                #[cfg(test)]
                super::probe::hit(super::probe::Event::TreeTransformSeamCall);
                S::replay_owned(engines, EXEC, replay, tensor, Self::from_real(1.0))
            },
        )
    }

    fn transform_members<S: TransformExec<R, Self> + StackExec<Self>>(
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, Self, S>,
        operation: &TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        tree_transform_multiplicity_free::<R, Self, S, _>(
            engines,
            &stack.space,
            stack.member_len,
            operation,
            |engines, replay| S::replay_members(engines, replay, &stack.storage, stack.members),
        )
    }

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        tree_transform_multiplicity_free::<R, Self, Vec<Self>, _>(
            engines,
            source,
            source.space().required_len(),
            operation,
            |_, _| Ok(()),
        )
        .map(|(space, ())| space)
    }

    #[cfg(feature = "autodiff")]
    fn transform_payload(
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[Self],
        operation: &TreeTransformOperation,
    ) -> Result<Vec<Self>, Error> {
        tree_transform_onto_multiplicity_free::<R, Self, Vec<Self>, _>(
            engines,
            (symtn_tensors::FusionSource::Direct(source), payload.len()),
            Some(source),
            target,
            |probe| probe(symtn_tensors::TreeTransformOperationView::of(operation)),
            || Ok(Cow::Borrowed(operation)),
            |engines, replay, _| {
                #[cfg(test)]
                super::probe::hit(super::probe::Event::TreeTransformSeamCall);
                host_replay_owned(engines, replay, payload, Self::from_real(1.0))
            },
        )
    }

    fn transform_into<S: TransformExec<R, Self>>(
        engines: &mut Engines<'_>,
        source: &TensorMap<R, Self, S>,
        destination: &mut TensorMap<R, Self, S>,
        alpha: Self,
        beta: Self,
        operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
        exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    ) -> Result<(), Error> {
        tree_transform_into_multiplicity_free(
            engines,
            source,
            destination,
            alpha,
            beta,
            operation,
            exact_layout_probe,
        )
    }
}

/// The resolved transformer of a typed Host `*_into` request whose spaces
/// were proved to match once before (the exact-layout memo on the
/// process-global entry of coefficient type `C`); `None` takes the full
/// path.
fn exact_layout_tree_pair_hit_of<R, C: 'static + Send + Sync>(
    rule: &RuleIdentity,
    operation: symtn_tensors::TreeTransformOperationView<'_>,
    source: &BoundDynamicFusionMapSpace<R>,
    destination: &BoundDynamicFusionMapSpace<R>,
) -> Option<symtn_tensors::TreeTransformStructure<C>> {
    let (source_homspace, source_layout) = bound_layout_identity(source);
    let (destination_homspace, destination_layout) = bound_layout_identity(destination);
    symtn_tensors::exact_layout_tree_pair_hit::<C>(
        rule,
        operation,
        destination.space().structure(),
        source.space().structure(),
        (&source_homspace, source_layout),
        (&destination_homspace, destination_layout),
    )
}

fn admit_exact_tree_pair_layout_of<R, C: 'static + Send + Sync>(
    rule: &RuleIdentity,
    operation: &TreeTransformOperation,
    source: &BoundDynamicFusionMapSpace<R>,
    destination: &BoundDynamicFusionMapSpace<R>,
) -> bool {
    let (source_homspace, source_layout) = bound_layout_identity(source);
    let (destination_homspace, destination_layout) = bound_layout_identity(destination);
    symtn_tensors::admit_exact_tree_pair_layout::<C>(
        rule,
        operation,
        destination.space().structure(),
        source.space().structure(),
        (&source_homspace, source_layout),
        (&destination_homspace, destination_layout),
    )
}

fn bound_layout_identity<R>(
    space: &BoundDynamicFusionMapSpace<R>,
) -> (symtn_core::HomSpaceId, [usize; 3]) {
    let space = space.space();
    (
        space.homspace().id(),
        [
            space.structure().content_id(),
            space.homspace().codomain().len(),
            space.homspace().domain().len(),
        ],
    )
}
