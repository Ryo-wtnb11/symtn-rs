use super::*;

impl<R, D> TensorMap<R, D>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    D: TensorScalar,
{
    pub(in crate::typed) fn insert_unit_multiplicity_free(
        &self,
        engines: &mut Engines<'_>,
        insertion: UnitLegInsertion,
    ) -> Result<Self, Error>
    where
        R: CanonicalUnitFusionRule,
    {
        let provider = self.logical_space().provider();
        let source_hom = self.logical_space().space().homspace();
        let homspace = match insertion {
            UnitLegInsertion::Left { position, dual } => {
                source_hom.insert_left_unit(provider, position, dual)?
            }
            UnitLegInsertion::Right { position, dual } => {
                source_hom.insert_right_unit(provider, position, dual)?
            }
        };
        let destination = self.logical_space().derive_from_final_homspace(homspace)?;
        validate_unit_layout_correspondence_checked(
            provider,
            (source_hom, self.logical_space().space().structure()),
            (
                destination.space().homspace(),
                destination.space().structure(),
            ),
            insertion,
        )
        .map_err(map_checked_unit_layout_error)?;
        let data = self.shareable_dense_payload(engines);
        Ok(Self {
            repr: owned_repr(TypedTensorBody::with_shared_payload(destination, data)),
        })
    }

    pub(in crate::typed) fn remove_unit_multiplicity_free(
        &self,
        engines: &mut Engines<'_>,
        axis: usize,
    ) -> Result<Self, Error>
    where
        R: CanonicalUnitFusionRule,
    {
        if axis >= self.rank() {
            return Err(Error::InvalidArgument(format!(
                "TensorMap::remove_unit: axis {axis} is out of range for rank {}",
                self.rank()
            )));
        }
        let provider = self.logical_space().provider();
        let source_hom = self.logical_space().space().homspace();
        let nout = source_hom.codomain().len();
        let leg = if axis < nout {
            &source_hom.codomain().legs()[axis]
        } else {
            &source_hom.domain().legs()[axis - nout]
        };
        if leg.sectors() != [provider.vacuum()] || leg.degeneracy(provider.vacuum()) != Some(1) {
            return Err(Error::InvalidArgument(format!(
                "TensorMap::remove_unit: axis {axis} is not a canonical unit leg"
            )));
        }
        // The insertion that this removal undoes, for the correspondence
        // validator: a codomain leg is the right seam's insertion, a domain
        // leg the left seam's.
        let insertion = if axis < nout {
            UnitLegInsertion::Right {
                position: axis,
                dual: leg.is_dual(),
            }
        } else {
            UnitLegInsertion::Left {
                position: axis,
                dual: leg.is_dual(),
            }
        };
        let homspace = source_hom.remove_unit(provider, axis)?;
        let destination = self.logical_space().derive_from_final_homspace(homspace)?;
        validate_unit_layout_correspondence_checked(
            provider,
            (
                destination.space().homspace(),
                destination.space().structure(),
            ),
            (source_hom, self.logical_space().space().structure()),
            insertion,
        )
        .map_err(map_checked_unit_layout_error)?;
        let data = self.shareable_dense_payload(engines);
        Ok(Self {
            repr: owned_repr(TypedTensorBody::with_shared_payload(destination, data)),
        })
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorUnitDispatch<R, D>,
    D: TensorScalar,
{
    /// Inserts a unit leg, which holds only the unit sector with degeneracy
    /// one, as leg `position` of `side`.
    ///
    /// `position` counts the legs of that side only, from `0` to the rank of
    /// the side: `0` puts the unit first, the rank puts it last. With
    /// [`Duality::Dual`] the leg is on the dual space. The entries do not
    /// change, since the leg has dimension one.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{CpuEngine, Duality, Error, GradedSpace, Side, TensorMap};
    ///
    /// let engine = &mut CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 3)])?;
    /// let unit = GradedSpace::new(U1, [(charge(0), 1)])?;
    /// let t = TensorMap::<_, f64>::zeros(engine, [&v, &v], [&v])?;
    ///
    /// // First leg of the domain: v ⊗ v <- unit ⊗ v.
    /// let a = t.insert_unit(engine, Side::Domain, 0, Duality::Plain)?;
    /// assert_eq!(a.codomain(), t.codomain());
    /// assert_eq!(a.domain(), [unit.clone(), v.clone()]);
    ///
    /// // Last leg of the codomain: v ⊗ v ⊗ unit <- v.
    /// let b = t.insert_unit(engine, Side::Codomain, 2, Duality::Plain)?;
    /// assert_eq!(b.codomain(), [v.clone(), v.clone(), unit]);
    /// assert_eq!(b.domain(), t.domain());
    ///
    /// // `remove_unit` counts over all legs, codomain first: axis 2 for both.
    /// assert_eq!(a.remove_unit(engine, 2)?.domain(), t.domain());
    /// assert_eq!(b.remove_unit(engine, 2)?.codomain(), t.codomain());
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// In TensorKit, whose `i` runs over all legs, these are
    /// `insertrightunit(t, position; dual)` for the codomain and
    /// `insertleftunit(t, numout(t) + position + 1; dual)` for the domain.
    ///
    /// # Cost
    ///
    /// O(1) for a dense payload: the new body shares the payload allocation,
    /// exactly as TensorKit's `copy = false` default shares `t.data` for an
    /// ordinary `TensorMap`. A lazy dense adjoint is first converted to a
    /// fresh dense tensor. A compact spectrum factor materializes
    /// into a fresh dense payload first (one copy) — the unit-leg payload
    /// contract; TensorKit routes its `DiagonalTensorMap` through the generic
    /// similar+block-copy branch for the same reason. No device arm.
    ///
    /// The provider must certify that its vacuum obeys the canonical unit
    /// laws (`CanonicalUnitFusionRule`, or `CheckedCanonicalUnitFusionRule`
    /// for checked Generic); the hom-space transform and the layout validator
    /// both demand it. Results retain the same provider instance.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `position` exceeds the rank of `side`.
    /// Otherwise the layout derivation's and unit-correspondence validator's
    /// own classes; checked-Generic failures are the `CheckedGeneric*`
    /// variants of [`Error`].
    pub fn insert_unit(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        side: Side,
        position: usize,
        dual: Duality,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.insert_unit_impl(engines, side, position, dual)
    }

    fn insert_unit_impl(
        &self,
        engines: &mut Engines<'_>,
        side: Side,
        position: usize,
        dual: Duality,
    ) -> Result<Self, Error> {
        let nout = self.codomain_rank();
        let (name, rank) = match side {
            Side::Codomain => ("codomain", nout),
            Side::Domain => ("domain", self.domain_rank()),
        };
        if position > rank {
            return Err(Error::InvalidArgument(format!(
                "TensorMap::insert_unit: position {position} exceeds the {name} rank {rank}"
            )));
        }
        let dual = dual.is_dual();
        // The kernel counts over all legs. There the slot between the two
        // sides belongs to the codomain for `Right` and the domain for `Left`.
        let insertion = match side {
            Side::Codomain => UnitLegInsertion::Right { position, dual },
            Side::Domain => UnitLegInsertion::Left {
                position: nout + position,
                dual,
            },
        };
        <R::Mode as TypedTensorUnitDispatch<R, D>>::insert_unit(EXEC, engines, self, insertion)
    }

    /// TensorKit `removeunit(t, i)`: removes the canonical unit leg at flat
    /// external axis `axis`. The selected leg must contain exactly the vacuum
    /// sector with degeneracy one.
    ///
    /// This undoes [`Self::insert_unit`]: axis `position` removes a leg
    /// inserted in the codomain, axis `self.codomain_rank() + position` one
    /// inserted in the domain. Sharing and compact materialization exactly as
    /// there — a dense insert→remove round trip returns to the original spaces
    /// on the original payload allocation.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `axis` is out of range or the leg is
    /// not a canonical unit leg. Otherwise the layout derivation's and
    /// validator's own classes; checked-Generic failures are the
    /// `CheckedGeneric*` variants of [`Error`].
    pub fn remove_unit(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        axis: usize,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.remove_unit_impl(engines, axis)
    }

    fn remove_unit_impl(&self, engines: &mut Engines<'_>, axis: usize) -> Result<Self, Error> {
        <R::Mode as TypedTensorUnitDispatch<R, D>>::remove_unit(EXEC, engines, self, axis)
    }
}

pub(in crate::typed) fn generic_insert_unit<R, D>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D>,
    insertion: UnitLegInsertion,
) -> Result<TensorMap<R, D>, Error>
where
    R: CheckedCanonicalUnitFusionRule,
    D: TensorScalar,
{
    let provider = tensor.logical_space().provider();
    let source_hom = tensor.logical_space().space().homspace();
    let homspace = match insertion {
        UnitLegInsertion::Left { position, dual } => source_hom
            .insert_left_unit_checked(provider, position, dual)
            .map_err(Error::from)?,
        UnitLegInsertion::Right { position, dual } => source_hom
            .insert_right_unit_checked(provider, position, dual)
            .map_err(Error::from)?,
    };
    // TensorKit cfaa073e4d1e3eb2167edcbdc3be9872f41e7d91 derives the result
    // space before sharing `t.data` in `insertleftunit` / `insertrightunit`:
    // https://github.com/Jutho/TensorKit.jl/blob/cfaa073e4d1e3eb2167edcbdc3be9872f41e7d91/src/tensors/indexmanipulations.jl#L103-L172
    // Rust's checked provider can still reject the derived layout, so keep it
    // staged until the exact source/destination correspondence is proved.
    let validation_homspace = homspace.clone();
    let prepared = tensor
        .logical_space()
        .prepare_final_homspace_generic_with_checked(provider, homspace)
        .map_err(|error| Error::CheckedGenericStructure(error.into()))?;
    validate_unit_layout_correspondence_generic_checked(
        provider,
        (source_hom, tensor.logical_space().space().structure()),
        (&validation_homspace, prepared.structure()),
        insertion,
    )
    .map_err(|error| Error::CheckedGenericStructure(error.into()))?;
    let destination = tensor
        .logical_space()
        .commit_final_homspace_generic_bound_checked(prepared)
        .map_err(map_checked_unit_commit_error::<<R as CheckedGenericFusion>::Error>)?;
    let data = tensor.shareable_dense_payload(engines);
    Ok(TensorMap {
        repr: owned_repr(TypedTensorBody::with_shared_payload(destination, data)),
    })
}

pub(in crate::typed) fn generic_remove_unit<R, D>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D>,
    axis: usize,
) -> Result<TensorMap<R, D>, Error>
where
    R: CheckedCanonicalUnitFusionRule,
    D: TensorScalar,
{
    if axis >= tensor.rank() {
        return Err(Error::InvalidArgument(format!(
            "TensorMap::remove_unit: axis {axis} is out of range for rank {}",
            tensor.rank()
        )));
    }
    let provider = tensor.logical_space().provider();
    let source_hom = tensor.logical_space().space().homspace();
    let nout = source_hom.codomain().len();
    let leg = if axis < nout {
        &source_hom.codomain().legs()[axis]
    } else {
        &source_hom.domain().legs()[axis - nout]
    };
    let vacuum = CheckedGenericFusion::vacuum(provider);
    if leg.sectors() != [vacuum] || leg.degeneracy(vacuum) != Some(1) {
        return Err(Error::InvalidArgument(format!(
            "TensorMap::remove_unit: axis {axis} is not a canonical unit leg"
        )));
    }
    let insertion = if axis < nout {
        UnitLegInsertion::Right {
            position: axis,
            dual: leg.is_dual(),
        }
    } else {
        UnitLegInsertion::Left {
            position: axis,
            dual: leg.is_dual(),
        }
    };
    let homspace = source_hom
        .remove_unit_checked(provider, axis)
        .map_err(Error::from)?;
    // TensorKit cfaa073e4d1e3eb2167edcbdc3be9872f41e7d91 keeps the payload
    // only after deriving the smaller space in `removeunit`:
    // https://github.com/Jutho/TensorKit.jl/blob/cfaa073e4d1e3eb2167edcbdc3be9872f41e7d91/src/tensors/indexmanipulations.jl#L174-L197
    // The checked Rust path additionally delays publication until its layout
    // correspondence with the already-admitted larger source is proved.
    let validation_homspace = homspace.clone();
    let prepared = tensor
        .logical_space()
        .prepare_final_homspace_generic_with_checked(provider, homspace)
        .map_err(|error| Error::CheckedGenericStructure(error.into()))?;
    validate_unit_layout_correspondence_generic_checked(
        provider,
        (&validation_homspace, prepared.structure()),
        (source_hom, tensor.logical_space().space().structure()),
        insertion,
    )
    .map_err(|error| Error::CheckedGenericStructure(error.into()))?;
    let destination = tensor
        .logical_space()
        .commit_final_homspace_generic_bound_checked(prepared)
        .map_err(map_checked_unit_commit_error::<<R as CheckedGenericFusion>::Error>)?;
    let data = tensor.shareable_dense_payload(engines);
    Ok(TensorMap {
        repr: owned_repr(TypedTensorBody::with_shared_payload(destination, data)),
    })
}

fn map_checked_unit_commit_error<E: std::error::Error + Send + Sync + 'static>(
    error: OperationError,
) -> Error {
    match error {
        OperationError::Core(error) => {
            Error::CheckedGenericStructure(CheckedGenericStructureError::<E>::Core(error).into())
        }
        error => Error::from(error),
    }
}
