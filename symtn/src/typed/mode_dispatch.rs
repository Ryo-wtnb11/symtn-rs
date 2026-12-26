use super::*;

impl<R> TypedSpaceModeDispatch<R> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    MultiplicityFreeAdmissionMode: symtn_tensors::RigidCoefficientAlgebra<R>
        + symtn_tensors::CoefficientAlgebra<R, Error = symtn_tensors::OperationError>,
{
    fn vacuum(_: ExecToken, provider: &R) -> SectorId {
        provider.vacuum()
    }

    fn dim(_: ExecToken, provider: &R, sector: SectorId) -> Result<f64, Error> {
        <Self as symtn_tensors::RigidCoefficientAlgebra<R>>::dim(provider, sector)
            .map_err(Into::into)
    }
}

impl<R> TypedSpaceModeDispatch<R> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
{
    fn vacuum(_: ExecToken, provider: &R) -> SectorId {
        CheckedGenericFusion::vacuum(provider)
    }

    fn dim(_: ExecToken, provider: &R, sector: SectorId) -> Result<f64, Error> {
        <Self as symtn_tensors::RigidCoefficientAlgebra<R>>::dim(provider, sector).map_err(
            |error| match error {
                symtn_tensors::CheckedGenericPlanError::Provider(error) => {
                    <Self as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                }
                other => Error::CheckedGenericPlan(other.into()),
            },
        )
    }
}

impl<R> TypedTruncationDispatch<R> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra,
    MultiplicityFreeAdmissionMode: symtn_tensors::RigidCoefficientAlgebra<R>
        + symtn_tensors::CoefficientAlgebra<R, Error = symtn_tensors::OperationError>,
{
    fn decide_bond_truncation<V>(
        _: ExecToken,
        provider: &R,
        spectra: &[symtn_matrixalgebra::SectorSpectrum<V>],
        members: usize,
        truncation: &Truncation,
    ) -> Result<symtn_matrixalgebra::seam::BondTruncation, Error>
    where
        V: SpectrumMagnitude,
    {
        // Magnitude-based, as MatrixAlgebraKit `findtruncated` is.
        symtn_matrixalgebra::seam::decide_bond_truncation::<Self, _, _>(
            provider,
            spectra,
            members,
            truncation,
            &symtn_core::FusionRule::rule_identity(provider),
            |sector| symtn_core::FusionRule::sector_order_key(provider, sector),
        )
        .map_err(Error::from)
    }
}

impl<R> TypedTruncationDispatch<R> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
{
    fn decide_bond_truncation<V>(
        _: ExecToken,
        provider: &R,
        spectra: &[symtn_matrixalgebra::SectorSpectrum<V>],
        members: usize,
        truncation: &Truncation,
    ) -> Result<symtn_matrixalgebra::seam::BondTruncation, Error>
    where
        V: SpectrumMagnitude,
    {
        symtn_matrixalgebra::seam::decide_bond_truncation::<Self, _, _>(
            provider,
            spectra,
            members,
            truncation,
            &CheckedGenericFusion::rule_identity(provider),
            |sector| CheckedGenericFusion::sector_order_key(provider, sector),
        )
        .map_err(Into::into)
    }
}

impl<R> TypedTensorModeDispatch<R> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + CheckedFusionAlgebra,
{
    fn map_provider_error(_: ExecToken, error: <R as TypedSectorAdmission>::Error) -> Error {
        error.into()
    }

    fn fusion_style(_: ExecToken, provider: &R) -> symtn_core::FusionStyleKind {
        symtn_core::FusionRule::fusion_style(provider)
    }

    fn braiding_style(_: ExecToken, provider: &R) -> symtn_core::BraidingStyleKind {
        symtn_core::FusionRule::braiding_style(provider)
    }

    fn sector_order_key(
        _: ExecToken,
        provider: &R,
        sector: SectorId,
    ) -> symtn_core::SectorOrderKey {
        symtn_core::FusionRule::sector_order_key(provider, sector)
    }

    fn coupled_block_dimensions(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<std::collections::BTreeMap<SectorId, usize>, Error> {
        Self::coupled_block_dimensions_structure(EXEC, provider, product).map_err(|error| {
            match error {
                CheckedGenericStructureError::Provider(error) => error.into(),
                CheckedGenericStructureError::Core(error) => error.into(),
            }
        })
    }

    fn coupled_block_dimensions_structure(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<
        std::collections::BTreeMap<SectorId, usize>,
        CheckedGenericStructureError<FusionAlgebraError>,
    > {
        product.try_coupled_sector_block_dimensions(provider)
    }
}

impl<R> TypedTensorRootDispatch<R> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
{
    fn build_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free_checked(
            provider, homspace,
        )
        .map_err(Into::into)
    }

    fn build_root_with(
        _: ExecToken,
        provider: Arc<R>,
        build_homspace: impl FnOnce() -> Result<FusionTreeHomSpace, Error>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free_checked_with(
            provider,
            build_homspace,
        )
    }
}

impl<R, D> TypedTensorConstructionDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + symtn_tensors::RecouplingCoefficientAction<<R as MultiplicityFreeFusionSymbols>::Scalar>,
{
    fn build_construction_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free_checked(
            provider, homspace,
        )
        .map_err(Into::into)
    }
}

impl<R> TypedTensorModeDispatch<R> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericFusion,
{
    fn map_provider_error(_: ExecToken, error: <R as TypedSectorAdmission>::Error) -> Error {
        Error::CheckedGenericStructure(CheckedGenericStructureError::Provider(error).into())
    }

    // Why not ask the provider: admission already required the Generic
    // style (`validate_checked_generic_style`), so an op on admitted data
    // never asks again and cannot be swayed by a provider whose answer
    // changed since.
    fn fusion_style(_: ExecToken, _provider: &R) -> symtn_core::FusionStyleKind {
        symtn_core::FusionStyleKind::Generic
    }

    fn braiding_style(_: ExecToken, provider: &R) -> symtn_core::BraidingStyleKind {
        CheckedGenericFusion::braiding_style(provider)
    }

    fn sector_order_key(
        _: ExecToken,
        provider: &R,
        sector: SectorId,
    ) -> symtn_core::SectorOrderKey {
        CheckedGenericFusion::sector_order_key(provider, sector)
    }

    fn coupled_block_dimensions(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<std::collections::BTreeMap<SectorId, usize>, Error> {
        Self::coupled_block_dimensions_structure(EXEC, provider, product)
            .map_err(|error| Error::CheckedGenericStructure(error.into()))
    }

    fn coupled_block_dimensions_structure(
        _: ExecToken,
        provider: &R,
        product: &FusionProductSpace,
    ) -> Result<
        std::collections::BTreeMap<SectorId, usize>,
        CheckedGenericStructureError<<R as CheckedGenericFusion>::Error>,
    > {
        product.coupled_sector_block_dimensions_checked(provider)
    }
}

impl<R> TypedTensorRootDispatch<R> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericFusion,
{
    fn build_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(provider, homspace)
            .map_err(Into::into)
    }

    fn build_root_with(
        _: ExecToken,
        provider: Arc<R>,
        build_homspace: impl FnOnce() -> Result<FusionTreeHomSpace, Error>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_generic_checked_with(
            provider,
            build_homspace,
        )
    }
}

impl<R, D> TypedTensorConstructionDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericFusion,
    D: TensorScalar,
{
    fn build_construction_root(
        _: ExecToken,
        provider: Arc<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(provider, homspace)
            .map_err(Into::into)
    }
}

impl<R, D> TypedTensorTransformDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar + MultiplicityFreeTransformExecution<R>,
{
    fn transform_bond_spectrum(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
        operation: &TreeTransformOperation,
        require_representable: bool,
    ) -> Result<BondTransform<R, D>, Error> {
        D::transform_bond_spectrum(engines, tensor, spectrum, operation, require_representable)
    }

    fn try_lazy_adjoint_transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, D, S>>, Error> {
        D::try_lazy_adjoint(engines, tensor, operation)
    }

    fn transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        D::transform(engines, tensor, operation)
    }

    fn transform_members<S: TransformExec<R, D> + StackExec<D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        D::transform_members(engines, stack, operation)
    }

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        D::transformed_space(engines, source, operation)
    }

    #[cfg(feature = "autodiff")]
    fn transform_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        operation: &TreeTransformOperation,
    ) -> Result<Vec<D>, Error> {
        D::transform_payload(engines, source, target, payload, operation)
    }

    fn transform_into<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
        operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
        exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    ) -> Result<(), Error> {
        D::transform_into(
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

impl<R, D> TypedTensorTransformDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
    D: TensorScalar,
{
    fn transform_bond_spectrum(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D>,
        spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
        operation: &TreeTransformOperation,
        require_representable: bool,
    ) -> Result<BondTransform<R, D>, Error> {
        let source = tensor.logical_space();
        let (destination, outcome) =
            crate::typed::with_context_lease::<Vec<D>, _>(engines, |engines, lease| {
                let outcome = lease
                    .context()
                    .generic_lane::<D>()?
                    .tree_context_mut()
                    .tree_transform_structure_checked_generic_in(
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
                    )?;
                Ok::<_, Error>(outcome)
            })?;
        Ok(BondTransform::from_outcome(destination, outcome))
    }

    fn try_lazy_adjoint_transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, D, S>>, Error> {
        lazy_adjoint_of_transformed_parent(engines, tensor, operation)
    }

    fn transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        // Why owned: the facade routes every lazy adjoint through
        // `try_lazy_adjoint_transform` above.
        let body = tensor
            .owned_body()
            .ok_or_else(|| internal_layout_error("checked Generic transform input is owned"))?;
        tree_transform_checked_generic::<R, D, S, _>(
            engines,
            &body.space,
            transform_source_len(body),
            &operation,
            |engines, replay| S::replay_owned(engines, EXEC, replay, tensor, D::from_real(1.0)),
        )
    }

    fn transform_members<S: TransformExec<R, D> + StackExec<D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        stack: &StackedTensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        tree_transform_checked_generic::<R, D, S, _>(
            engines,
            &stack.space,
            stack.member_len,
            operation,
            |engines, replay| S::replay_members(engines, replay, &stack.storage, stack.members),
        )
    }

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        tree_transform_checked_generic::<R, D, Vec<D>, _>(
            engines,
            source,
            source.space().required_len(),
            operation,
            |_, _| Ok(()),
        )
        .map(|(space, ())| space)
    }

    /// [`tree_transform_onto_checked_generic`]; no resident probe, as for
    /// [`Self::transform_into`].
    #[cfg(feature = "autodiff")]
    fn transform_payload(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &BoundDynamicFusionMapSpace<R>,
        target: &BoundDynamicFusionMapSpace<R>,
        payload: &[D],
        operation: &TreeTransformOperation,
    ) -> Result<Vec<D>, Error> {
        tree_transform_onto_checked_generic::<R, D, Vec<D>, _, _>(
            engines,
            (symtn_tensors::FusionSource::Direct(source), payload.len()),
            target,
            operation,
            || Ok(()),
            |engines, replay, ()| host_replay_owned(engines, replay, payload, D::from_real(1.0)),
        )
    }

    /// No exact-layout probe: its key family is multiplicity-free direct
    /// only, so a checked entry can never hit it.
    fn transform_into<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &TensorMap<R, D, S>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
        operation: impl FnOnce() -> Result<TreeTransformOperation, Error>,
        _exact_layout_probe: impl FnOnce(&mut dyn FnMut(symtn_tensors::TreeTransformOperationView<'_>)),
    ) -> Result<(), Error> {
        let operation = operation()?;
        // Why a clone: the destination's storage is borrowed mutably below.
        let target = destination.logical_space().clone();
        tree_transform_onto_checked_generic::<R, D, S, _, _>(
            engines,
            (
                source.fusion_source(),
                transform_source_len(source.storage_body()),
            ),
            &target,
            &operation,
            || destination_storage_mut(destination),
            |engines, replay, destination| {
                with_transform_into_source(source, &operation, alpha, beta, |input| {
                    S::replay_into(engines, EXEC, replay, input, destination, alpha, beta)
                })
            },
        )
    }
}

/// The one checked Generic transform onto an existing space `target`:
/// `operation` staged against `target`, then `admit`, the storage's
/// `kernel` on the staged replay, and the commit.
fn tree_transform_onto_checked_generic<R, D, S, X, T>(
    engines: &mut Engines<'_>,
    (source, source_len): (symtn_tensors::FusionSource<'_, R>, usize),
    target: &BoundDynamicFusionMapSpace<R>,
    operation: &TreeTransformOperation,
    admit: impl FnOnce() -> Result<X, Error>,
    kernel: impl FnOnce(&mut Engines<'_>, TreeReplay<'_, D, f64>, X) -> Result<T, TransformExecError>,
) -> Result<T, Error>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
    D: TensorScalar,
    S: TransformExec<R, D>,
{
    crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        let staged = lease
            .context()
            .generic_lane::<D>()?
            .tree_context_mut()
            .stage_tree_transform_into_checked_generic_in::<R, Error>(
                crate::typed::resolve_engine::<S>(engines),
                source,
                source_len,
                operation,
                target.space(),
            )?;
        let admitted = admit()?;
        let value = kernel(
            engines,
            TreeReplay::staged::<CheckedGenericTreeLane, _, _>(lease, &staged),
            admitted,
        )
        .map_err(checked_generic_exec_error::<<R as CheckedGenericFusion>::Error>)?;
        staged.commit()?;
        Ok(value)
    })
}

/// The one checked Generic owned tree transform: stage `operation` of a
/// source stored on `source` (`src_len` stored elements), run `kernel` on
/// the staged replay, then commit. `S` picks the engine that stages and
/// replays.
fn tree_transform_checked_generic<R, D, S, T>(
    engines: &mut Engines<'_>,
    source: &BoundDynamicFusionMapSpace<R>,
    src_len: usize,
    operation: &TreeTransformOperation,
    kernel: impl FnOnce(&mut Engines<'_>, TreeReplay<'_, D, f64>) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
    D: TensorScalar,
    S: TransformExec<R, D>,
{
    crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        let staged = lease
            .context()
            .generic_lane::<D>()?
            .tree_context_mut()
            .stage_tree_transform_checked_generic_in(
                crate::typed::resolve_engine::<S>(engines),
                symtn_tensors::FusionSource::Direct(source),
                src_len,
                operation,
            )?;
        let value = kernel(
            engines,
            TreeReplay::staged::<CheckedGenericTreeLane, _, _>(lease, &staged),
        )
        .map_err(checked_generic_exec_error::<<R as CheckedGenericFusion>::Error>)?;
        Ok((staged.commit()?, value))
    })
}

impl<R, D> TypedTensorTwistDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Scalar: TwistCoefficient<D>,
    MultiplicityFreeAdmissionMode: symtn_tensors::RigidCoefficientAlgebra<R>
        + symtn_tensors::CoefficientAlgebra<R, Error = symtn_tensors::OperationError>,
    D: TensorScalar,
{
    type Coeff = R::Scalar;

    fn twist_values<'a>(
        _: ExecToken,
        provider: &'a R,
        structure: &symtn_core::BlockStructure,
        codomain_rank: usize,
        legs: &[usize],
    ) -> Result<Option<impl Fn(SectorId) -> R::Scalar + 'a>, Error> {
        if twist_is_identity_over_blocks(provider, structure, codomain_rank, legs)? {
            return Ok(None);
        }
        Ok(Some(move |sector| provider.twist_scalar(sector)))
    }
}

impl<R, D> TypedTensorTwistDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
{
    type Coeff = f64;

    fn twist_values<'a>(
        _: ExecToken,
        provider: &'a R,
        structure: &symtn_core::BlockStructure,
        codomain_rank: usize,
        legs: &[usize],
    ) -> Result<Option<impl Fn(SectorId) -> f64 + 'a>, Error> {
        // Why stage first: a late provider failure must leave no scaled
        // payload to publish, and replay over the staged table must never
        // call the provider.
        let mut staged = HashMap::<SectorId, f64>::new();
        for block_index in 0..structure.block_count() {
            let block = structure.block(block_index).map_err(Error::from)?;
            let BlockKey::FusionTree(key) = block.key() else {
                continue;
            };
            for &leg in legs {
                let sector = uncoupled_sector_of_leg(key, codomain_rank, leg);
                if let std::collections::hash_map::Entry::Vacant(entry) = staged.entry(sector) {
                    let value = provider.try_twist_scalar(sector).map_err(|error| {
                        Error::CheckedGenericPlan(CheckedGenericPlanError::Provider(error).into())
                    })?;
                    entry.insert(value);
                }
            }
        }
        if staged.values().all(|&value| value == 1.0) {
            return Ok(None);
        }
        Ok(Some(move |sector| staged[&sector]))
    }
}

impl<R, D> TypedTensorFlipDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    R::Scalar: TwistCoefficient<D>,
    D: TensorScalar,
{
    type Coeff = R::Scalar;

    fn root(
        _: ExecToken,
        space: &BoundDynamicFusionMapSpace<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        Ok(space.derive_from_final_homspace(homspace)?)
    }

    fn pivotal_values<'a>(
        _: ExecToken,
        provider: &'a R,
        _structure: &symtn_core::BlockStructure,
        _codomain_rank: usize,
        _occurrences: &[(usize, bool)],
    ) -> Result<impl Fn(SectorId) -> (R::Scalar, R::Scalar) + 'a, Error> {
        Ok(move |sector| {
            (
                provider.frobenius_schur_phase_scalar(sector),
                provider.twist_scalar(sector),
            )
        })
    }
}

impl<R, D> TypedTensorFlipDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
{
    type Coeff = f64;

    fn root(
        _: ExecToken,
        space: &BoundDynamicFusionMapSpace<R>,
        homspace: FusionTreeHomSpace,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        <Self as TypedTensorRootDispatch<R>>::build_root(
            EXEC,
            Arc::clone(space.provider_arc()),
            homspace,
        )
    }

    fn pivotal_values<'a>(
        _: ExecToken,
        provider: &'a R,
        structure: &symtn_core::BlockStructure,
        codomain_rank: usize,
        occurrences: &[(usize, bool)],
    ) -> Result<impl Fn(SectorId) -> (f64, f64) + 'a, Error> {
        // Why stage first: any pivotal failure leaves the input and
        // destination unpublished, while replay over this table cannot query
        // the provider.
        let mut staged = HashMap::<SectorId, (f64, f64)>::new();
        for block_index in 0..structure.block_count() {
            let block = structure.block(block_index).map_err(Error::from)?;
            let BlockKey::FusionTree(key) = block.key() else {
                continue;
            };
            for &(leg, _) in occurrences {
                let sector = uncoupled_sector_of_leg(key, codomain_rank, leg);
                if let std::collections::hash_map::Entry::Vacant(entry) = staged.entry(sector) {
                    let chi =
                        provider
                            .try_frobenius_schur_phase_scalar(sector)
                            .map_err(|error| {
                                Error::CheckedGenericPlan(
                                    CheckedGenericPlanError::Provider(error).into(),
                                )
                            })?;
                    let theta = provider.try_twist_scalar(sector).map_err(|error| {
                        Error::CheckedGenericPlan(CheckedGenericPlanError::Provider(error).into())
                    })?;
                    entry.insert((chi, theta));
                }
            }
        }
        Ok(move |sector| staged[&sector])
    }
}

impl<R, D> TypedTensorProductDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec
        + CanonicalUnitFusionRule,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar,
    D: TensorScalar
        + symtn_tensors::RecouplingCoefficientAction<<R as MultiplicityFreeFusionSymbols>::Scalar>,
{
    fn product(
        _: ExecToken,
        lhs_space: &BoundDynamicFusionMapSpace<R>,
        lhs_data: &[D],
        rhs_space: &BoundDynamicFusionMapSpace<R>,
        rhs_data: &[D],
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), Error> {
        Ok(tensorproduct_owned_multiplicity_free(
            BoundDynamicTensorRef::try_new(lhs_space, lhs_data)?,
            BoundDynamicTensorRef::try_new(rhs_space, rhs_data)?,
        )?)
    }
}

impl<R, D> TypedTensorProductDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericRigidSymbols<Scalar = f64>,
    D: TensorScalar,
{
    fn product(
        _: ExecToken,
        lhs_space: &BoundDynamicFusionMapSpace<R>,
        lhs_data: &[D],
        rhs_space: &BoundDynamicFusionMapSpace<R>,
        rhs_data: &[D],
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), Error> {
        Ok(tensorproduct_owned_checked_generic(
            lhs_space, lhs_data, rhs_space, rhs_data,
        )?)
    }
}

impl<R, D> TypedTensorContractDispatch<R, D> for MultiplicityFreeAdmissionMode
where
    R: TypedSectorAdmission<Error = FusionAlgebraError, Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    <R as MultiplicityFreeFusionSymbols>::Scalar:
        CategoricalScalar + symtn_tensors::DenseRecouplingScalar + TwistCoefficient<D>,
    MultiplicityFreeAdmissionMode: symtn_tensors::RigidCoefficientAlgebra<R>
        + symtn_tensors::CoefficientAlgebra<R, Error = symtn_tensors::OperationError>,
    D: TensorScalar + MultiplicityFreeContractExecution<R> + MultiplicityFreeTransformExecution<R>,
{
    fn contract<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        D::contract(engines, lhs, rhs, spec, planar)
    }

    fn contract_into<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        D::contract_into(engines, lhs, rhs, spec, planar, destination, alpha, beta)
    }

    fn compose<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        D::compose(engines, lhs, rhs)
    }

    #[cfg(feature = "autodiff")]
    type ContractRoute = ();

    #[cfg(feature = "autodiff")]
    fn contracted_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Self::ContractRoute), Error> {
        Ok((D::contracted_space(engines, lhs, rhs, spec)?, ()))
    }

    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        _: ExecToken,
        engines: &mut Engines<'_>,
        operands: [PayloadOperand<'_, R, D>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
        _: Option<&Self::ContractRoute>,
    ) -> Result<Vec<D>, Error> {
        D::contract_payloads(engines, operands, target, spec)
    }
}

impl<R, D> TypedTensorContractDispatch<R, D> for CheckedGenericAdmissionMode
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
{
    fn contract<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        let output_axes = spec.output_axes();
        let request = contract_request(spec, &output_axes, planar);
        checked_generic_contract_owned(engines, lhs, rhs, request)
    }

    fn contract_into<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        let output_axes = spec.output_axes();
        // Why a clone: the destination's storage is borrowed mutably below.
        let target = destination.logical_space().clone();
        contract_staged_checked_generic::<R, D, S, _, _>(
            engines,
            [lhs.contract_side(), rhs.contract_side()],
            contract_request(spec, &output_axes, planar),
            Some(&target),
            move || destination_storage_mut(destination),
            |engines, replay, destination| {
                S::contract_into(engines, EXEC, replay, lhs, rhs, destination, alpha, beta)
            },
        )?;
        Ok(())
    }

    fn compose<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        checked_generic_contract_owned(engines, lhs, rhs, symtn_tensors::ContractRequest::Compose)
    }

    #[cfg(feature = "autodiff")]
    type ContractRoute = PlannedRoute<f64>;

    /// [`contract_staged_checked_generic`] with the route as its replay.
    #[cfg(feature = "autodiff")]
    fn contracted_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Self::ContractRoute), Error> {
        let output_axes = spec.map(ContractSpec::output_axes);
        contract_staged_checked_generic::<R, D, Vec<D>, _, _>(
            engines,
            [ContractInput::direct(lhs), ContractInput::direct(rhs)],
            crate::typed::contract_or_compose_request(spec, &output_axes),
            None,
            || Ok(()),
            |_, replay, ()| Ok(PlannedRoute(replay.resolution.clone())),
        )
    }

    /// The recorded `route` replayed on the Host into `target`, else
    /// [`contract_staged_checked_generic`] checked against `target`.
    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        _: ExecToken,
        engines: &mut Engines<'_>,
        [lhs, rhs]: [PayloadOperand<'_, R, D>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<ContractSpec<'_>>,
        route: Option<&Self::ContractRoute>,
    ) -> Result<Vec<D>, Error> {
        let inputs = [ContractInput::payload(lhs), ContractInput::payload(rhs)];
        let replay =
            |engines: &mut Engines<'_>,
             lease: &mut crate::engine_lease::ContextLease,
             resolution: &symtn_tensors::StorageContractResolution<f64>| {
                super::contract_ops::host_route_replay_owned::<CheckedGenericTreeLane, D, f64>(
                    crate::typed::host_engine(engines),
                    lease.context(),
                    resolution,
                    target.space().structure(),
                    (lhs.0.space().structure(), lhs.2),
                    (rhs.0.space().structure(), rhs.2),
                )
            };
        if let Some(route) = route.filter(|_| inputs.iter().all(|input| input.stored_len_matches()))
        {
            return crate::typed::with_context_lease::<Vec<D>, _>(engines, |engines, lease| {
                replay(engines, lease, &route.0)
            })
            .map_err(checked_generic_exec_error::<<R as CheckedGenericFusion>::Error>);
        }
        let output_axes = spec.map(ContractSpec::output_axes);
        contract_staged_checked_generic::<R, D, Vec<D>, _, _>(
            engines,
            inputs,
            crate::typed::contract_or_compose_request(spec, &output_axes),
            Some(target),
            || Ok(()),
            |engines, staged, ()| replay(engines, staged.lease, staged.resolution),
        )
        .map(|(_, data)| data)
    }
}

/// The one checked Generic contraction and composition body on any storage:
/// stage the destination and check it against `target`, `admit` (an
/// `_into` entry's destination ownership), route
/// ([`symtn_tensors::StagedContract::route`]), run the storage's `kernel` on
/// the route's replay on the engine's context, then commit and publish what
/// the route staged. `S` picks the engine that plans and replays. Planning
/// and the commit run outside the lease: the checked planner reads no
/// context.
///
/// Why always staged, unlike the multiplicity-free
/// `contract_resident_or_staged_multiplicity_free`: checked Generic routes
/// are planned under the call's transaction and published only by its
/// commit, so no resident route exists to replay; a recorded route travels
/// with its recording instead (`contract_payloads`).
fn contract_staged_checked_generic<'a, R, D, S, X, T>(
    engines: &mut Engines<'_>,
    [lhs, rhs]: [ContractInput<'a, R>; 2],
    request: symtn_tensors::ContractRequest<'a>,
    target: Option<&BoundDynamicFusionMapSpace<R>>,
    admit: impl FnOnce() -> Result<X, Error>,
    kernel: impl FnOnce(
        &mut Engines<'_>,
        ContractReplay<'_, D, f64>,
        X,
    ) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), Error>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    #[cfg(test)]
    super::probe::hit(super::probe::Event::CheckedContractStaged);
    let adjoints = [
        lhs.lazy_adjoint::<CheckedGenericAdmissionMode>()?,
        rhs.lazy_adjoint::<CheckedGenericAdmissionMode>()?,
    ];
    let mut staged = symtn_tensors::StagedContract::checked_generic(
        lhs.staged(&adjoints[0]),
        rhs.staged(&adjoints[1]),
        request,
    )?;
    if let Some(target) = target {
        staged.require_destination(target.space())?;
    }
    let admitted = admit()?;
    let resolution = staged.route(crate::typed::resolve_engine::<S>(engines))?;
    let value = crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        kernel(
            engines,
            ContractReplay::new::<CheckedGenericTreeLane>(
                lease,
                &resolution,
                (staged.destination(), staged.destination_len()),
                (lhs.operand(), rhs.operand()),
            ),
            admitted,
        )
    })
    .map_err(checked_generic_exec_error::<<R as CheckedGenericFusion>::Error>)?;
    Ok((staged.commit(&resolution)?, value))
}

/// The checked Generic owned contraction or composition of two tensors.
fn checked_generic_contract_owned<'a, R, D, S>(
    engines: &mut Engines<'_>,
    lhs: &'a TensorMap<R, D, S>,
    rhs: &'a TensorMap<R, D, S>,
    request: symtn_tensors::ContractRequest<'a>,
) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    contract_staged_checked_generic::<R, D, S, _, _>(
        engines,
        [lhs.contract_side(), rhs.contract_side()],
        request,
        None,
        || Ok(()),
        |engines, replay, ()| S::contract_owned(engines, EXEC, replay, lhs, rhs),
    )
}
