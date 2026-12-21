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

    fn dim(_: ExecToken, provider: &R, sector: SectorId) -> Result<f64, FacadeError<R>> {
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

    fn dim(_: ExecToken, provider: &R, sector: SectorId) -> Result<f64, FacadeError<R>> {
        <Self as symtn_tensors::RigidCoefficientAlgebra<R>>::dim(provider, sector).map_err(
            |error| match error {
                symtn_tensors::CheckedGenericPlanError::Provider(error) => {
                    <Self as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                }
                other => GenericTensorError::Plan(other),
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
        truncation: &Truncation,
    ) -> Result<symtn_matrixalgebra::TruncationDecision, Error>
    where
        V: SpectrumMagnitude,
    {
        // Magnitude-based, as MatrixAlgebraKit `findtruncated` is.
        symtn_matrixalgebra::seam::decide_bond_truncation::<Self, _, _>(
            provider,
            spectra,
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
        truncation: &Truncation,
    ) -> Result<symtn_matrixalgebra::TruncationDecision, Self::FacadeError>
    where
        V: SpectrumMagnitude,
    {
        symtn_matrixalgebra::seam::decide_bond_truncation::<Self, _, _>(
            provider,
            spectra,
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
    type FacadeError = Error;

    fn map_provider_error(
        _: ExecToken,
        error: <R as TypedSectorAdmission>::Error,
    ) -> Self::FacadeError {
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
    ) -> Result<std::collections::BTreeMap<SectorId, usize>, Self::FacadeError> {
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
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free_checked(
            provider, homspace,
        )
        .map_err(Into::into)
    }

    fn build_root_with(
        _: ExecToken,
        provider: Arc<R>,
        build_homspace: impl FnOnce() -> Result<FusionTreeHomSpace, Self::FacadeError>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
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
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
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
    type FacadeError = GenericTensorError<<R as CheckedGenericFusion>::Error>;

    fn map_provider_error(
        _: ExecToken,
        error: <R as TypedSectorAdmission>::Error,
    ) -> Self::FacadeError {
        GenericTensorError::Structure(CheckedGenericStructureError::Provider(error))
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
    ) -> Result<std::collections::BTreeMap<SectorId, usize>, Self::FacadeError> {
        Self::coupled_block_dimensions_structure(EXEC, provider, product)
            .map_err(GenericTensorError::Structure)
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
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(provider, homspace)
            .map_err(Into::into)
    }

    fn build_root_with(
        _: ExecToken,
        provider: Arc<R>,
        build_homspace: impl FnOnce() -> Result<FusionTreeHomSpace, Self::FacadeError>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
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
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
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

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        space: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        D::transformed_space(engines, space, operation)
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
    ) -> Result<BondTransform<R, D>, Self::FacadeError> {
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
                Ok::<_, Self::FacadeError>(outcome)
            })?;
        Ok(BondTransform::from_outcome(destination, outcome))
    }

    fn try_lazy_adjoint_transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: &TreeTransformOperation,
    ) -> Result<Option<TensorMap<R, D, S>>, Self::FacadeError> {
        lazy_adjoint_of_transformed_parent(engines, tensor, operation)
    }

    fn transform<S: TransformExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        tensor: &TensorMap<R, D, S>,
        operation: TreeTransformOperation,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Self::FacadeError> {
        // Why owned: the facade routes every lazy adjoint through
        // `try_lazy_adjoint_transform` above.
        let body = tensor
            .owned_body()
            .ok_or_else(|| internal_layout_error("checked Generic transform input is owned"))?;
        let src_len = transform_source_len(body);
        crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
            let staged = lease
                .context()
                .generic_lane::<D>()?
                .tree_context_mut()
                .stage_tree_transform_checked_generic_in(
                    crate::typed::resolve_engine::<S>(engines),
                    symtn_tensors::FusionSource::Direct(&body.space),
                    src_len,
                    &operation,
                )?;
            let data = S::replay_owned(
                engines,
                EXEC,
                TreeReplay::staged::<CheckedGenericTreeLane, _, _>(lease, &staged),
                tensor,
                D::from_real(1.0),
            )
            .map_err(checked_generic_exec_error)?;
            Ok((staged.commit()?, data))
        })
    }

    #[cfg(feature = "autodiff")]
    fn transformed_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        space: &BoundDynamicFusionMapSpace<R>,
        operation: &TreeTransformOperation,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        crate::typed::with_context_lease::<Vec<D>, _>(engines, |engines, lease| {
            let staged = lease
                .context()
                .generic_lane::<D>()?
                .tree_context_mut()
                .stage_tree_transform_checked_generic_in(
                    crate::typed::host_engine(engines),
                    symtn_tensors::FusionSource::Direct(space),
                    space.space().required_len(),
                    operation,
                )?;
            Ok(staged.commit()?)
        })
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
    ) -> Result<(), Self::FacadeError> {
        let operation = operation()?;
        let destination_space = destination.logical_space().space().clone();
        let source_len = transform_source_len(source.storage_body());
        crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
            let staged = lease
                .context()
                .generic_lane::<D>()?
                .tree_context_mut()
                .stage_tree_transform_into_checked_generic_in::<R, Self::FacadeError>(
                crate::typed::resolve_engine::<S>(engines),
                source.fusion_source(),
                source_len,
                &operation,
                &destination_space,
            )?;
            let destination_data = destination_storage_mut(destination)?;
            with_transform_into_source(source, &operation, alpha, beta, |input| {
                S::replay_into(
                    engines,
                    EXEC,
                    TreeReplay::staged::<CheckedGenericTreeLane, _, _>(lease, &staged),
                    input,
                    destination_data,
                    alpha,
                    beta,
                )
            })
            .map_err(checked_generic_exec_error)?;
            staged.commit()?;
            Ok(())
        })
    }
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
    ) -> Result<Option<impl Fn(SectorId) -> f64 + 'a>, Self::FacadeError> {
        // Why stage first: a late provider failure must leave no scaled
        // payload to publish, and replay over the staged table must never
        // call the provider.
        let mut staged = HashMap::<SectorId, f64>::new();
        for block_index in 0..structure.block_count() {
            let block = structure
                .block(block_index)
                .map_err(Error::from)
                .map_err(GenericTensorError::Facade)?;
            let BlockKey::FusionTree(key) = block.key() else {
                continue;
            };
            for &leg in legs {
                let sector = uncoupled_sector_of_leg(key, codomain_rank, leg);
                if let std::collections::hash_map::Entry::Vacant(entry) = staged.entry(sector) {
                    let value = provider.try_twist_scalar(sector).map_err(|error| {
                        GenericTensorError::Plan(CheckedGenericPlanError::Provider(error))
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
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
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
    ) -> Result<impl Fn(SectorId) -> (f64, f64) + 'a, Self::FacadeError> {
        // Why stage first: any pivotal failure leaves the input and
        // destination unpublished, while replay over this table cannot query
        // the provider.
        let mut staged = HashMap::<SectorId, (f64, f64)>::new();
        for block_index in 0..structure.block_count() {
            let block = structure
                .block(block_index)
                .map_err(Error::from)
                .map_err(GenericTensorError::Facade)?;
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
                                GenericTensorError::Plan(CheckedGenericPlanError::Provider(error))
                            })?;
                    let theta = provider.try_twist_scalar(sector).map_err(|error| {
                        GenericTensorError::Plan(CheckedGenericPlanError::Provider(error))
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
    ) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), Self::FacadeError> {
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
        spec: &ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Error> {
        D::contract(engines, lhs, rhs, spec, planar)
    }

    fn contract_into<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: &ContractSpec<'_>,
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
    fn contracted_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<&ContractSpec<'_>>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        D::contracted_space(engines, lhs, rhs, spec)
    }

    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        _: ExecToken,
        engines: &mut Engines<'_>,
        operands: [PayloadOperand<'_, R, D>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<&ContractSpec<'_>>,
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
        spec: &ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Self::FacadeError> {
        let output_axes = spec.output_axes();
        let request = contract_request(spec, &output_axes, planar);
        checked_generic_contract_owned(engines, lhs, rhs, request)
    }

    fn contract_into<S: ContractExec<R, D>>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &TensorMap<R, D, S>,
        rhs: &TensorMap<R, D, S>,
        spec: &ContractSpec<'_>,
        planar: Option<&symtn_tensors::PlanarContractOrders>,
        destination: &mut TensorMap<R, D, S>,
        alpha: D,
        beta: D,
    ) -> Result<(), Self::FacadeError> {
        let output_axes = spec.output_axes();
        contract_staged_checked_generic::<R, D, S, _, _>(
            engines,
            (
                lhs.fusion_source(),
                transform_source_len(lhs.storage_body()),
            ),
            (
                rhs.fusion_source(),
                transform_source_len(rhs.storage_body()),
            ),
            contract_request(spec, &output_axes, planar),
            move |staged| {
                staged.require_destination(destination.logical_space().space())?;
                Ok(destination_storage_mut(destination)?)
            },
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
    ) -> Result<(BoundDynamicFusionMapSpace<R>, S), Self::FacadeError> {
        checked_generic_contract_owned(engines, lhs, rhs, symtn_tensors::ContractRequest::Compose)
    }

    #[cfg(feature = "autodiff")]
    fn contracted_space(
        _: ExecToken,
        engines: &mut Engines<'_>,
        lhs: &BoundDynamicFusionMapSpace<R>,
        rhs: &BoundDynamicFusionMapSpace<R>,
        spec: Option<&ContractSpec<'_>>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::FacadeError> {
        let output_axes = spec.map(ContractSpec::output_axes);
        let request = crate::typed::contract_or_compose_request(spec, &output_axes);
        let mut staged = symtn_tensors::StagedContract::checked_generic(
            (
                symtn_tensors::FusionSource::Direct(lhs),
                lhs.space().required_len(),
            ),
            (
                symtn_tensors::FusionSource::Direct(rhs),
                rhs.space().required_len(),
            ),
            request,
        )?;
        // Why not `contract_staged_checked_generic`: it takes a context
        // lease for its replay, which a space alone does not need.
        let resolution = route_checked_generic(crate::typed::host_engine(engines), &mut staged)?;
        Ok(staged.commit(&resolution)?)
    }

    /// [`contract_staged_checked_generic`] on borrowed payloads. Why no
    /// resident-route probe: checked Generic routes are planned under the
    /// call's transaction and published only by its commit, so none is
    /// resident to replay.
    #[cfg(feature = "autodiff")]
    fn contract_payloads(
        _: ExecToken,
        engines: &mut Engines<'_>,
        [lhs, rhs]: [PayloadOperand<'_, R, D>; 2],
        target: &BoundDynamicFusionMapSpace<R>,
        spec: Option<&ContractSpec<'_>>,
    ) -> Result<Vec<D>, Self::FacadeError> {
        if [lhs, rhs]
            .iter()
            .any(|(space, _, data)| data.len() != space.space().required_len())
        {
            return Err(Error::Internal("a contraction operand has its space's length").into());
        }
        let output_axes = spec.map(ContractSpec::output_axes);
        let request = crate::typed::contract_or_compose_request(spec, &output_axes);
        let adjoint = |(space, adjoint, _): PayloadOperand<'_, R, D>| {
            adjoint
                .then(|| <Self as TypedAdjointSpace<R>>::lazy_adjoint(EXEC, space))
                .transpose()
        };
        let (lhs_adjoint, rhs_adjoint) = (adjoint(lhs)?, adjoint(rhs)?);
        let (_, data) = contract_staged_checked_generic::<R, D, Vec<D>, _, _>(
            engines,
            super::contract_ops::payload_source(lhs, &lhs_adjoint),
            super::contract_ops::payload_source(rhs, &rhs_adjoint),
            request,
            |staged| Ok(staged.require_destination(target.space())?),
            |engines, replay, ()| {
                let ContractReplay {
                    lease,
                    resolution,
                    destination,
                    ..
                } = replay;
                super::contract_ops::host_route_replay_owned::<CheckedGenericTreeLane, D, f64>(
                    crate::typed::host_engine(engines),
                    lease.context(),
                    resolution,
                    destination,
                    (lhs.0.space().structure(), lhs.2),
                    (rhs.0.space().structure(), rhs.2),
                )
            },
        )?;
        Ok(data)
    }
}

/// The checked Generic route of `staged`: the canonical core, resolved
/// without any context, else the rest of the planner under the call's own
/// transaction.
fn route_checked_generic<'a, R>(
    engine: &mut dyn symtn_dense::Engine,
    staged: &mut CheckedGenericStaged<'a, R>,
) -> Result<symtn_tensors::StorageContractResolution<f64>, FacadeError<R>>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
{
    Ok(match staged.try_core()? {
        symtn_tensors::CoreRoute::Hit(core) => core,
        symtn_tensors::CoreRoute::Miss(miss) => staged.plan_beyond_core(engine, miss)?,
    })
}

/// A checked Generic staged contraction.
type CheckedGenericStaged<'a, R> =
    symtn_tensors::StagedContract<'a, R, symtn_tensors::CheckedContractStage<'a, R>>;

/// The one checked Generic contraction and composition body on any storage:
/// stage the destination, `admit` it (an `_into` entry's destination
/// checks), route ([`route_checked_generic`]), run the storage's `kernel` on
/// the route's replay on the engine's context, then commit and publish what
/// the route staged. `S` picks the engine that plans and replays. Planning
/// and the commit run outside the lease: the checked planner reads no
/// context.
#[allow(clippy::type_complexity)]
fn contract_staged_checked_generic<'a, R, D, S, X, T>(
    engines: &mut Engines<'_>,
    lhs: (symtn_tensors::FusionSource<'a, R>, usize),
    rhs: (symtn_tensors::FusionSource<'a, R>, usize),
    request: symtn_tensors::ContractRequest<'a>,
    admit: impl FnOnce(&CheckedGenericStaged<'a, R>) -> Result<X, FacadeError<R>>,
    kernel: impl FnOnce(
        &mut Engines<'_>,
        ContractReplay<'_, D, f64>,
        X,
    ) -> Result<T, TransformExecError>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), FacadeError<R>>
where
    R: TypedSectorAdmission<
            Error = <R as CheckedGenericFusion>::Error,
            Mode = CheckedGenericAdmissionMode,
        > + CheckedGenericPivotal<Scalar = f64>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    let mut staged = symtn_tensors::StagedContract::checked_generic(lhs, rhs, request)?;
    let admitted = admit(&staged)?;
    let resolution =
        route_checked_generic(crate::typed::resolve_engine::<S>(engines), &mut staged)?;
    let value = crate::typed::with_context_lease::<S, _>(engines, |engines, lease| {
        kernel(
            engines,
            ContractReplay::new::<CheckedGenericTreeLane>(
                lease,
                &resolution,
                (staged.destination(), staged.destination_len()),
                (lhs.0.operand(), rhs.0.operand()),
            ),
            admitted,
        )
    })
    .map_err(checked_generic_exec_error)?;
    Ok((staged.commit(&resolution)?, value))
}

/// The checked Generic owned contraction or composition of two tensors.
fn checked_generic_contract_owned<'a, R, D, S>(
    engines: &mut Engines<'_>,
    lhs: &'a TensorMap<R, D, S>,
    rhs: &'a TensorMap<R, D, S>,
    request: symtn_tensors::ContractRequest<'a>,
) -> Result<(BoundDynamicFusionMapSpace<R>, S), FacadeError<R>>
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
        (
            lhs.fusion_source(),
            transform_source_len(lhs.storage_body()),
        ),
        (
            rhs.fusion_source(),
            transform_source_len(rhs.storage_body()),
        ),
        request,
        |_| Ok(()),
        |engines, replay, ()| S::contract_owned(engines, EXEC, replay, lhs, rhs),
    )
}
