use super::*;

impl<R, D, S> TensorMap<R, D, S>
where
    D: TensorScalar,
    S: MaterializeExec<R, D>,
{
    /// An owned dense copy with this tensor's space, values, provider,
    /// runtime and placement (TensorKit `copy`, or `TensorMap(d)` for a
    /// diagonal).
    ///
    /// The result is neither a lazy adjoint nor a compact diagonal, and its
    /// payload is freshly allocated, so writing to it never changes `self`.
    /// This is the remedy for operations that reject lazy or compact inputs,
    /// such as `*_into` sources and checked-Generic
    /// factorizations. A lazy adjoint is conjugate-transposed from its parent
    /// in one pass.
    ///
    /// Why not named `copy`: TensorKit's `copy(::DiagonalTensorMap)` stays
    /// diagonal, and `Clone` here is a shallow handle copy.
    ///
    /// # Cost
    ///
    /// One payload allocation of `required_len` elements and one pass over
    /// it, plus two fixed body wrappers. A compact diagonal is zero-filled and
    /// then writes its `O(Σ_c k_c)` values.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(
    ///     U1FusionRule,
    ///     [(charge(0), 2), (charge(1), 1)],
    /// )?;
    /// let t: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, &runtime, [&v], [&v], 7)?;
    /// let adjoint = t.adjoint(engine)?;
    /// let mut owned = adjoint.materialize(engine)?;
    /// assert_eq!(owned.dense_data()?, adjoint.materialize(engine)?.dense_data()?);
    /// owned.scale_in_place(engine, 2.0)?;
    /// assert_ne!(owned.dense_data()?, adjoint.materialize(engine)?.dense_data()?);
    /// # Ok::<(), symtn::typed::Error>(())
    /// ```
    ///
    /// # CUDA storage
    ///
    /// The result is a fresh allocation on the same device, never sharing
    /// storage with `self`, and equal to the Host result: finite values,
    /// infinities and signed zeros bit for bit. A NaN stays NaN, but its
    /// payload and sign bits may be canonicalized.
    ///
    /// Every step moves bits rather than computing them, because a device
    /// copy that scales by a complex `1` does not: `cuda_region_axpby`'s
    /// conjugating route multiplies by `(1, 0)`, which turns `(0, -inf)` into
    /// `(NaN, -inf)` and loses `-0`. The lazy adjoint's
    /// block map is the Host one; the device only lowers it.
    /// - Owned: one Tenferro gather of the whole allocation, which allocates
    ///   the output.
    /// - Lazy adjoint, real or complex: one launch of symtn's move kernel
    ///   over the parent, one unit-coefficient item per block (the
    ///   transpose), each conjugating its read for a complex payload, into a
    ///   fresh output.
    ///
    /// Nothing is downloaded. Owned: one payload-sized device allocation and
    /// one 8-byte index upload. Lazy adjoint: one payload-sized device
    /// allocation and one upload of the move table, whose size depends on
    /// the block structure (`O(blocks × rank)` words), not on the element
    /// count. The transfer counters also charge each upload as a device
    /// allocation.
    ///
    /// # Errors
    ///
    /// [`Error::Operation`] only if an engine-internal layout invariant is
    /// broken. On CUDA also [`Error::PlacementMismatch`] for a payload of
    /// another device or engine, and CUDA backend errors.
    pub fn materialize(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.materialize_impl(engines)
    }

    fn materialize_impl(&self, engines: &mut Engines<'_>) -> Result<Self, Error> {
        let body = match &self.repr {
            TypedTensorRepr::Owned(body) => {
                if let Some((host, spectrum)) =
                    S::as_host(EXEC, self).and_then(|t| Some((t, t.spectrum()?)))
                {
                    admit_host_engine(engines)?;
                    let data = symtn_matrixalgebra::seam::diagonal_bond_data(
                        host.logical_space().space(),
                        spectrum,
                        &|value| value,
                    )?;
                    return S::from_host(EXEC, host.with_data(data));
                }
                let storage = S::materialize(
                    engines,
                    EXEC,
                    self,
                    dense_payload(body.data.as_ref())?,
                    None,
                )?;
                Arc::new(TypedTensorBody::dense(
                    self.logical_space().clone(),
                    storage,
                ))
            }
            TypedTensorRepr::Adjoint(view) => self.materialized_adjoint_body(engines, view)?,
        };
        Ok(Self {
            runtime: self.runtime.clone(),
            repr: TypedTensorRepr::Owned(body),
        })
    }

    /// [`Self::materialize`]'s lazy-adjoint arm, as the owned body.
    fn materialized_adjoint_body(
        &self,
        engines: &mut Engines<'_>,
        view: &TypedAdjointView<R, D, S>,
    ) -> Result<Arc<TypedTensorBody<R, D, S>>, Error> {
        #[cfg(test)]
        probe::hit(probe::Event::AdjointMaterialization);
        let source = dense_payload(view.parent.data.as_ref())?;
        let storage = S::materialize(engines, EXEC, self, source, Some(&view.adjoint.block_map()))?;
        Ok(Arc::new(TypedTensorBody::dense(
            self.logical_space().clone(),
            storage,
        )))
    }
}

fn dense_payload<D, S>(data: &TypedData<D, S>) -> Result<&S, Error> {
    match data {
        TypedData::Dense(storage) => Ok(storage),
        TypedData::Diagonal(_) => Err(internal_layout_error(
            "a compact diagonal takes the compact arm",
        )),
    }
}

/// The materialize kernel for one storage: [`TensorMap::materialize`]
/// owns the representation arms and the adjoint block map, and calls this
/// once, last.
#[doc(hidden)]
pub trait MaterializeExec<R, D>: TypedStorage<R, D> {
    /// A fresh payload for `t`'s logical space: a copy of owned dense
    /// `source` without a `map`, else lazy adjoint `t`'s parent `source`
    /// written block by block as `map` names.
    fn materialize(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        source: &Self,
        map: Option<&symtn_tensors::AdjointBlockMap<'_>>,
    ) -> Result<Self, Error>;
}

impl<R, D: TensorScalar> MaterializeExec<R, D> for Vec<D> {
    fn materialize(
        engines: &mut Engines<'_>,
        _: ExecToken,
        _t: &TensorMap<R, D>,
        source: &Self,
        map: Option<&symtn_tensors::AdjointBlockMap<'_>>,
    ) -> Result<Self, Error> {
        admit_host_engine(engines)?;
        let Some(map) = map else {
            return Ok(source.clone());
        };
        Ok(symtn_tensors::materialize_adjoint_data_dyn(
            map.parent_space(),
            map.adjoint_space(),
            source,
            symtn_core::AllRegions,
            symtn_core::AllRegions,
        )?)
    }
}

impl<R, D> TensorMap<R, D>
where
    D: TensorScalar,
{
    /// The payload a space-only rewrite (unit-leg insert/remove) may install
    /// in its new body: a dense payload is shared at pointer cost; a lazy
    /// adjoint or a compact spectrum goes through [`Self::materialize`] into
    /// a **fresh** dense payload (one copy) — the unit-leg payload contract.
    ///
    /// Infallible for the reason [`TypedTensorBody::materialized_dense_data`]
    /// is: the diagonal fill is total on a bond space this module built from
    /// that same spectrum.
    pub(super) fn shareable_dense_payload(&self, engines: &mut Engines<'_>) -> Arc<TypedData<D>> {
        if let Some(body) = self.owned_body() {
            if matches!(body.data.as_ref(), TypedData::Dense(_)) {
                return Arc::clone(&body.data);
            }
        }
        let body = self
            .materialize(&mut *engines)
            .and_then(|materialized| materialized.materialized_body_uncached(engines))
            .expect("a pre-admitted typed tensor must materialize");
        Arc::clone(&body.data)
    }

    /// Builds an operation-local logical tensor: a full receiver-sized
    /// logical payload, released with the operation. Prefer an oriented
    /// kernel or algebraic redirect when one implements the same semantics.
    pub(super) fn materialized_tensor_uncached(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Self, Error> {
        Ok(Self {
            runtime: self.runtime.clone(),
            repr: TypedTensorRepr::Owned(self.materialized_body_uncached(engines)?),
        })
    }

    /// The body of [`Self::materialized_tensor_uncached`]: the receiver's own
    /// body, or a lazy adjoint's operation-local materialization.
    pub(super) fn materialized_body_uncached(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Arc<TypedTensorBody<R, D>>, Error> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => Ok(Arc::clone(body)),
            TypedTensorRepr::Adjoint(view) => self.materialized_adjoint_body(engines, view),
        }
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    S: HostReadableStorage<D>,
{
    /// Whole reduced payload in the tensor's logical coupled-sector layout,
    /// borrowed from dense Host storage without copying.
    ///
    /// These are fusion-tree-indexed reduced block entries, not entries in the
    /// physical carrier basis. Use [`Self::to_physical_dense`] when the
    /// provider implements [`PhysicalFusionBasis`] and physical entries are
    /// required.
    ///
    /// ```
    ///
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::typed::{Error, GradedSpace, Runtime, TensorMap};
    ///
    /// let engine = &mut symtn::typed::CpuEngine::serial();
    /// let runtime = Runtime::new();
    /// let v = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let t: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, &runtime, [&v], [&v], 1)?;
    /// assert_eq!(t.dense_data()?.len(), 4);
    /// let adjoint = t.adjoint(engine)?;
    /// assert!(matches!(adjoint.dense_data(), Err(Error::Unsupported { .. })));
    /// assert_eq!(adjoint.materialize(engine)?.dense_data()?.len(), 4);
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] with [`crate::error::Alternative::Materialize`]
    /// for a lazy adjoint or a compact diagonal, whose entries are not stored
    /// densely; call [`Self::materialize`] first. Never copies.
    pub fn dense_data(&self) -> Result<&[D], Error> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => match &*body.data {
                TypedData::Dense(data) => Ok(data.as_slice()),
                TypedData::Diagonal(_) => Err(materialize_unsupported("dense_data")),
            },
            TypedTensorRepr::Adjoint(_) => Err(materialize_unsupported("dense_data")),
        }
    }
}

impl<R, D, S> TypedTensorBody<R, D, S>
where
    D: TensorScalar,
    S: HostReadableStorage<D>,
{
    /// The payload in the dense coupled layout: borrowed for a dense payload,
    /// densified into an operation-local buffer for a compact diagonal.
    ///
    /// Why not cached in the body: a retained densification is an implicit
    /// receiver-sized copy the caller never asked for. Every caller
    /// that reaches the compact arm documents the copy as part of its cost.
    pub(super) fn materialized_dense_data(&self) -> std::borrow::Cow<'_, [D]> {
        match &*self.data {
            TypedData::Dense(data) => std::borrow::Cow::Borrowed(data.as_slice()),
            TypedData::Diagonal(spectrum) => {
                #[cfg(test)]
                probe::hit(probe::Event::DiagonalMaterialization);
                std::borrow::Cow::Owned(
                    symtn_matrixalgebra::seam::diagonal_bond_data(
                        self.space.space(),
                        spectrum,
                        &|value| value,
                    )
                    .expect("diagonal fill is total on the stored bond space"),
                )
            }
        }
    }
}

impl<R, D, S> TypedAdjointView<R, D, S>
where
    S: HostReadableStorage<D>,
{
    /// The parent payload, which is dense by the [`TypedAdjointView::new`]
    /// invariant.
    pub(super) fn parent_data(&self) -> &[D] {
        match &*self.parent.data {
            TypedData::Dense(data) => data.as_slice(),
            TypedData::Diagonal(_) => {
                unreachable!("TypedAdjointView::new admits only dense parents")
            }
        }
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    /// Builds a compact diagonal map `bond <- bond` from `(sector label,
    /// values)` pairs.
    ///
    /// symtn's typed counterpart of TensorKit `DiagonalTensorMap` / `diagm`
    /// stores `O(Σ_c k_c)` values. A label is any value the rule accepts as
    /// one ([`IntoSector`]). Input labels may be permuted, but must name
    /// every nonzero bond sector exactly once; output is canonicalized to the
    /// bond's engine-sector order. Each vector must equal that sector's
    /// degeneracy. All validation precedes checked layout admission, and the
    /// supplied dual flag is preserved.
    pub fn diagonal<L, M>(
        cx: &mut (impl ExecContext + ?Sized),
        runtime: &Runtime,
        bond: &GradedSpace<R>,
        spectra: impl IntoIterator<Item = (L, Vec<D>)>,
    ) -> Result<Self, FacadeError<R>>
    where
        L: IntoSector<R, M>,
    {
        let engines = &mut cx.engines();
        admit_host_engine(engines)?;
        let spectra = spectra
            .into_iter()
            .map(|(label, values)| {
                Ok(SectorSpectrum {
                    sector: sector_of(bond.provider(), label)?,
                    values,
                })
            })
            .collect::<Result<Vec<_>, FacadeError<R>>>()?;
        let mut labels: Vec<_> = spectra.iter().map(|entry| &entry.sector).collect();
        labels.sort_unstable();
        if let Some(duplicate) = labels.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidArgument(format!(
                "sector label {:?} is declared more than once",
                duplicate[0]
            ))
            .into());
        }

        let mut encoded = Vec::with_capacity(spectra.len());
        for entry in &spectra {
            encoded.push(
                TypedSectorAdmission::try_encode_label(bond.provider(), &entry.sector).map_err(
                    |error| {
                        <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                    },
                )?,
            );
        }
        let mut by_id: Vec<_> = encoded.iter().enumerate().collect();
        by_id.sort_unstable_by_key(|(_, id)| *id);
        if let Some(duplicate) = by_id.windows(2).find(|pair| pair[0].1 == pair[1].1) {
            return Err(Error::InvalidArgument(format!(
                "SectorCodec law violation: labels {:?} and {:?} both encode to {:?}",
                spectra[duplicate[0].0].sector, spectra[duplicate[1].0].sector, duplicate[0].1
            ))
            .into());
        }
        let mut supplied: HashMap<_, _> = encoded
            .into_iter()
            .zip(spectra)
            .map(|(sector, entry)| (sector, entry.values))
            .collect();
        if bond
            .leg()
            .sectors()
            .iter()
            .any(|sector| !supplied.contains_key(sector))
        {
            return Err(Error::InvalidArgument(
                "diagonal spectrum is missing a bond sector".into(),
            )
            .into());
        }
        if supplied.len() != bond.leg().sectors().len() {
            return Err(Error::InvalidArgument(
                "diagonal spectrum contains an unknown bond sector".into(),
            )
            .into());
        }
        let mut spectrum = Vec::with_capacity(bond.degeneracies().len());
        for (&sector, &degeneracy) in bond.leg().sectors().iter().zip(bond.degeneracies()) {
            let values = supplied
                .remove(&sector)
                .expect("complete checked spectrum contains every bond sector");
            if values.len() != degeneracy {
                return Err(Error::InvalidArgument(
                    "diagonal spectrum length does not match bond degeneracy".into(),
                )
                .into());
            }
            spectrum.push(symtn_matrixalgebra::SectorSpectrum { sector, values });
        }
        let homspace = FusionTreeHomSpace::new(
            FusionProductSpace::new([bond.leg().clone()]),
            FusionProductSpace::new([bond.leg().clone()]),
        );
        let space = <R::Mode as TypedTensorConstructionDispatch<R, D>>::build_construction_root(
            EXEC,
            Arc::clone(bond.provider_arc()),
            homspace,
        )?;
        Ok(Self {
            runtime: runtime.clone(),
            repr: owned_repr(TypedTensorBody::diagonal(space, spectrum)),
        })
    }
}

/// One block's diagonal in a dense rank-(1,1) payload: `count` entries from
/// `offset`, `step` elements apart.
pub(super) struct BlockDiagonal {
    pub(super) sector: SectorId,
    pub(super) offset: usize,
    pub(super) step: usize,
    pub(super) count: usize,
}

/// The diagonal of each block of `t`'s dense rank-(1,1) layout (a
/// rectangular `m_c x n_c` block has `min(m_c, n_c)` entries), in canonical
/// bond-sector order, as compact storage keeps it. Shared by the Host read
/// and the device gather, so both placements read the same entries in the
/// same order.
pub(super) fn dense_diagonals<R, D, S>(
    t: &TensorMap<R, D, S>,
    operation: &str,
) -> Result<Vec<BlockDiagonal>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    let structure = t.logical_space().space().structure();
    let mut diagonals = Vec::with_capacity(structure.block_count());
    for index in 0..structure.block_count() {
        let block = structure.block(index).map_err(Error::from)?;
        let BlockKey::FusionTree(key) = block.key() else {
            return Err(Error::InvalidArgument(format!(
                "{operation} requires a fusion-tree block layout"
            ))
            .into());
        };
        diagonals.push(BlockDiagonal {
            sector: key.codomain_tree().coupled(),
            offset: block.offset(),
            step: block.strides()[0] + block.strides()[1],
            count: block.shape()[0].min(block.shape()[1]),
        });
    }
    diagonals.sort_unstable_by_key(|diagonal| diagonal.sector);
    if let Some(pair) = diagonals
        .windows(2)
        .find(|pair| pair[0].sector == pair[1].sector)
    {
        return Err(Error::InvalidArgument(format!(
            "{operation}: coupled sector {:?} names more than one block",
            pair[0].sector
        ))
        .into());
    }
    Ok(diagonals)
}

/// `raw` with each sector decoded to the provider label of `t`'s rule; a
/// label the provider cannot decode fails the whole read.
pub(super) fn labelled_spectra<R, D, S>(
    t: &TensorMap<R, D, S>,
    raw: Vec<symtn_matrixalgebra::SectorSpectrum<D>>,
) -> Result<Vec<SectorSpectrum<R::Sector, D>>, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
{
    raw.into_iter()
        .map(|entry| {
            Ok(SectorSpectrum {
                sector: TypedSectorAdmission::try_decode_label(
                    t.logical_space().provider(),
                    entry.sector,
                )
                .map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?,
                values: entry.values,
            })
        })
        .collect()
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    /// The leg of a `bond <- bond` endomorphism, after proving that is what
    /// the receiver is.
    fn require_bond_map(&self, operation: &str) -> Result<(), FacadeError<R>> {
        let homspace = self.logical_space().space().homspace();
        if homspace.codomain().len() != 1 || homspace.domain().len() != 1 {
            return Err(Error::InvalidArgument(format!(
                "{operation} requires a rank-(1,1) bond <- bond map, got rank {}|{}",
                homspace.codomain().len(),
                homspace.domain().len()
            ))
            .into());
        }
        Ok(())
    }

    /// Returns the per-coupled-sector diagonal of a one-leg `W_out <- W_in`
    /// map.
    ///
    /// MatrixAlgebraKit's `diagview`, and the spectrum reader for a factor that
    /// is diagonal by construction but not stored compactly — an explicitly
    /// materialized compact-SVD `s`, the rectangular `s` of
    /// [`Self::svd_full`], or a device `s`/`d` brought back with `place`.
    /// A rectangular sector block `m_c x n_c` contributes its leading
    /// `min(m_c, n_c)` diagonal entries; a sector present on only one leg has
    /// no block and no entry ([`GradedSpace::extend_spectrum`] pads such a
    /// spectrum to a full leg). Compact storage is cloned; dense storage is read one strided
    /// diagonal per block.
    /// Off-diagonal entries are never inspected, so this returns the diagonal
    /// of an arbitrary endomorphism, not a proof that it is diagonal — use
    /// [`crate::expert::is_diagonal`] for that.
    ///
    /// [`crate::expert::diagonal_spectrum`] is a different question: it
    /// answers whether the payload *is* compact.
    ///
    /// # Complexity
    ///
    /// `O(sum_c k_c)` reads and one output allocation per sector; no dense
    /// block is materialized and no payload-sized copy is made.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for a lazy adjoint (adjoin the result of the
    /// owned parent, or read [`Self::materialize`]'s result, instead), for a
    /// receiver that is not a rank-(1,1) map, and
    /// for a layout whose blocks are not fusion-tree keyed.
    ///
    /// Each sector is decoded to its provider label. A provider that cannot
    /// decode one returns its own error: for a checked Generic provider that
    /// is [`GenericTensorError::Structure`] wrapping
    /// [`CheckedGenericStructureError::Provider`],
    /// and for a multiplicity-free provider [`Error::FusionAlgebra`]. No
    /// partial spectrum is returned. In a truncated factorization this is the
    /// step where a decode failure surfaces, before `find_truncated`.
    pub fn diagview(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
    ) -> Result<Vec<SectorSpectrum<R::Sector, D>>, FacadeError<R>> {
        let engines = &mut cx.engines();
        self.diagview_impl(engines)
    }

    fn diagview_impl(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Vec<SectorSpectrum<R::Sector, D>>, FacadeError<R>> {
        admit_host_engine(engines)?;
        let body = self.owned_body().ok_or_else(|| {
            FacadeError::<R>::from(Error::InvalidArgument(
                "diagview requires an owned tensor, not a lazy adjoint".to_string(),
            ))
        })?;
        self.require_bond_map("diagview")?;
        let raw: Vec<symtn_matrixalgebra::SectorSpectrum<D>> = match body.data.as_ref() {
            TypedData::Diagonal(spectrum) => spectrum.clone(),
            TypedData::Dense(_) => {
                let payload = body.materialized_dense_data();
                let data: &[D] = &payload;
                dense_diagonals(self, "diagview")?
                    .into_iter()
                    .map(|diagonal| symtn_matrixalgebra::SectorSpectrum {
                        sector: diagonal.sector,
                        values: (0..diagonal.count)
                            .map(|index| data[diagonal.offset + index * diagonal.step])
                            .collect(),
                    })
                    .collect()
            }
        };
        labelled_spectra(self, raw)
    }

    /// Returns the compact diagonal spectrum without materializing dense data.
    ///
    /// This is typed `diag` readback: [`None`] means the representation has no
    /// directly stored compact spectrum (it is dense or a lazy adjoint);
    /// otherwise it clones only the `O(Σ_c k_c)` compact values in canonical
    /// bond-sector order.
    #[expect(
        clippy::type_complexity,
        reason = "the expert compact readback exposes provider-labelled sector spectra"
    )]
    pub(crate) fn diagonal_spectrum(
        &self,
    ) -> Result<Option<Vec<SectorSpectrum<R::Sector, D>>>, FacadeError<R>> {
        self.spectrum()
            .map(|spectrum| labelled_spectra(self, spectrum.to_vec()))
            .transpose()
    }
}

impl<R, D> TensorMap<R, D>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    D: TensorScalar,
{
    /// Tests a rank-one map for blockwise diagonality without materializing compact storage.
    ///
    /// This matches TensorKit `isdiag` for finite data at `tol = 0`; positive
    /// tolerance uses `max_offdiag <= tol * max(norm(Inf), 1)`. Negative and
    /// non-finite tolerances are rejected before every shortcut.
    ///
    /// Scale `tol` to the payload dtype, as [`FactorizationScalar`] describes.
    pub(crate) fn is_diagonal(&self, engines: &mut Engines<'_>, tol: f64) -> Result<bool, Error> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(Error::InvalidArgument(
                "diagonal tolerance must be finite and nonnegative".into(),
            ));
        }
        if self.spectrum().is_some() {
            return Ok(true);
        }
        if self.rank() != 2 || self.codomain_rank() != 1 || self.domain_rank() != 1 {
            return Ok(false);
        }
        let body = self.materialized_body_uncached(engines)?;
        let data_payload = body.materialized_dense_data();
        let data: &[D] = &data_payload;
        let mut norm = 0.0_f64;
        let mut offdiag = 0.0_f64;
        for index in 0..self.logical_space().space().structure().block_count() {
            let block = self.logical_space().space().structure().block(index)?;
            for row in 0..block.shape()[0] {
                for col in 0..block.shape()[1] {
                    let value = data
                        [block.offset() + row * block.strides()[0] + col * block.strides()[1]]
                        .widen_complex()
                        .norm();
                    norm = norm.max(value);
                    if row != col {
                        if !value.is_finite() {
                            return Ok(false);
                        }
                        offdiag = offdiag.max(value);
                    }
                }
            }
        }
        Ok(offdiag <= tol * norm.max(1.0))
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    D: TensorScalar,
{
    /// Provider-labelled fusion trees and borrowed values for every fusion-tree
    /// subblock: TensorKit `subblocks(t)`. For coupled-sector matrices use
    /// [`Self::blocks`].
    ///
    /// All labels are decoded and all views are validated before the iterator is
    /// returned, so iteration is infallible. In particular, a checked-provider
    /// decode failure exposes no prefix. Blocks remain in canonical stored order.
    ///
    /// Copies no numeric payload.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] with [`crate::error::Alternative::Materialize`]
    /// for a lazy adjoint or a compact diagonal, whose subblocks are not
    /// stored densely; call [`Self::materialize`] first. Otherwise an error
    /// if the provider cannot decode a stored fusion-tree label, or if stored
    /// block metadata does not form a valid view into the logical tensor
    /// data.
    #[expect(
        clippy::type_complexity,
        reason = "the public block iterator yields labelled trees with borrowed block views"
    )]
    pub fn subblocks<'a>(
        &'a self,
    ) -> Result<
        impl ExactSizeIterator<Item = (BlockFusionTrees<R::Sector>, BlockView<'a, D>)> + 'a,
        FacadeError<R>,
    > {
        let data = self
            .dense_data()
            .map_err(|_| materialize_unsupported("subblocks"))
            .map_err(FacadeError::<R>::from)?;
        let structure = self.logical_space().space().structure();
        let mut labelled = Vec::with_capacity(structure.block_count());
        for index in 0..structure.block_count() {
            let block = structure
                .block(index)
                .map_err(Error::from)
                .map_err(FacadeError::<R>::from)?;
            let trees = decode_block_fusion_trees(self.logical_space().provider(), block.key())?;
            labelled.push((trees, block));
        }

        let blocks = labelled
            .into_iter()
            .map(|(trees, block)| {
                BlockView::new(data, block.shape(), block.strides(), block.offset())
                    .map(|values| (trees, values))
                    .map_err(Error::from)
                    .map_err(FacadeError::<R>::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(blocks.into_iter())
    }

    /// Provider-labelled fusion trees of one subblock, by its index in
    /// [`Self::subblocks`] order.
    pub fn subblock_fusion_trees(
        &self,
        index: usize,
    ) -> Result<BlockFusionTrees<R::Sector>, FacadeError<R>> {
        let block = self
            .logical_space()
            .space()
            .structure()
            .block(index)
            .map_err(Error::from)
            .map_err(FacadeError::<R>::from)?;
        decode_block_fusion_trees(self.logical_space().provider(), block.key())
    }
}

impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    S: TensorStorage<D>,
{
    /// The matrix of coupled sector `coupled`: TensorKit `block(t, c)`.
    ///
    /// A borrowed view on Host and CUDA storage alike; nothing is copied,
    /// transferred or materialized. A lazy adjoint yields its parent's region
    /// flagged as conjugate-transposed, and a compact diagonal its stored
    /// values, as TensorKit returns `block(parent, c)'` and `Diagonal(view)`.
    /// Row and column order are described on [`CoupledBlock`].
    ///
    /// A sector the tensor stores no block for gives TensorKit's empty view:
    /// `blockdim(codomain, c) × blockdim(domain, c)`, where one of the two is
    /// zero.
    ///
    /// # Complexity
    ///
    /// `O(log C)` for `C` stored coupled sectors, after the per-structure
    /// region table is compiled once (`O(subblocks)`, cached and shared with
    /// [`Self::tr`] and [`Self::inner`]). An absent sector additionally folds
    /// the fused dimensions of both sides, `O(legs · sectors · channels)`.
    ///
    /// # Errors
    ///
    /// Returns the provider's error when `coupled` names no label or the
    /// provider cannot encode it.
    pub fn block<M>(
        &self,
        coupled: impl IntoSector<R, M>,
    ) -> Result<CoupledBlock<'_, R, D, S>, FacadeError<R>> {
        let provider = self.logical_space().provider();
        let coupled = sector_of(provider, coupled)?;
        let id = TypedSectorAdmission::try_encode_label(provider, &coupled).map_err(|error| {
            <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
        })?;
        let regions = self.stored_sector_regions()?;
        match regions.binary_search_by_key(&id, CoupledSectorRegion::coupled) {
            Ok(index) => self
                .coupled_block(regions, index)
                .map_err(FacadeError::<R>::from),
            Err(_) => {
                let homspace = self.logical_space().space().homspace();
                let rows = <R::Mode as TypedTensorModeDispatch<R>>::coupled_block_dimensions(
                    EXEC,
                    provider,
                    homspace.codomain(),
                )?
                .get(&id)
                .copied()
                .unwrap_or(0);
                let cols = <R::Mode as TypedTensorModeDispatch<R>>::coupled_block_dimensions(
                    EXEC,
                    provider,
                    homspace.domain(),
                )?
                .get(&id)
                .copied()
                .unwrap_or(0);
                // A coupled sector nonempty on both sides always has a stored
                // region, so a miss with two nonzero dimensions is a broken layout.
                if rows != 0 && cols != 0 {
                    return Err(FacadeError::<R>::from(internal_layout_error(
                        "a sector fused on both sides has no stored block",
                    )));
                }
                let payload = match self.storage_body().data.as_ref() {
                    TypedData::Dense(storage) => CoupledBlockPayload::Dense {
                        storage,
                        offset: 0,
                        adjoint: matches!(self.repr, TypedTensorRepr::Adjoint(_)),
                    },
                    TypedData::Diagonal(_) => CoupledBlockPayload::Diagonal(&[]),
                };
                Ok(CoupledBlock {
                    rows,
                    cols,
                    payload,
                    provider,
                    region: None,
                })
            }
        }
    }

    /// Every stored coupled sector with its matrix: TensorKit `blocks(t)`.
    ///
    /// Sectors come in ascending [`crate::sector::SectorId`] order, the storage
    /// order [`GradedSpace::sectors`] also uses, which is not TensorKit's
    /// `blocksectors` order in general. Each view is the one [`Self::block`]
    /// returns. All labels are decoded before the iterator is returned, so
    /// iteration is infallible.
    ///
    /// # Errors
    ///
    /// Fails when the provider cannot decode a stored coupled sector.
    #[expect(
        clippy::type_complexity,
        reason = "the public block iterator yields labelled sectors with borrowed matrix views"
    )]
    pub fn blocks<'a>(
        &'a self,
    ) -> Result<
        impl ExactSizeIterator<Item = (R::Sector, CoupledBlock<'a, R, D, S>)> + 'a,
        FacadeError<R>,
    > {
        let regions = self.stored_sector_regions()?;
        let provider = self.logical_space().provider();
        let blocks = (0..regions.len())
            .map(|index| {
                let sector =
                    TypedSectorAdmission::try_decode_label(provider, regions[index].coupled())
                        .map_err(|error| {
                            <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                        })?;
                let block = self
                    .coupled_block(Arc::clone(&regions), index)
                    .map_err(FacadeError::<R>::from)?;
                Ok((sector, block))
            })
            .collect::<Result<Vec<_>, FacadeError<R>>>()?;
        Ok(blocks.into_iter())
    }

    /// Coupled regions of the stored payload's own layout. For a lazy adjoint
    /// that is the parent's layout, whose sector `c` holds `block(t', c)'`.
    fn stored_sector_regions(&self) -> Result<Arc<[CoupledSectorRegion]>, FacadeError<R>> {
        let space = self.storage_body().space.space();
        let regions =
            sector_regions(space.structure(), space.nout()).map_err(FacadeError::<R>::from)?;
        debug_assert!(
            regions
                .windows(2)
                .all(|pair| pair[0].coupled() < pair[1].coupled()),
            "coupled regions are sorted by sector id"
        );
        Ok(regions)
    }

    fn coupled_block(
        &self,
        regions: Arc<[CoupledSectorRegion]>,
        index: usize,
    ) -> Result<CoupledBlock<'_, R, D, S>, Error> {
        let region = &regions[index];
        let adjoint = matches!(self.repr, TypedTensorRepr::Adjoint(_));
        let (rows, cols) = if adjoint {
            (region.cols(), region.rows())
        } else {
            (region.rows(), region.cols())
        };
        let payload = match self.storage_body().data.as_ref() {
            TypedData::Dense(storage) => {
                if region.range().end > storage.len() {
                    return Err(internal_layout_error("coupled region outside the payload"));
                }
                CoupledBlockPayload::Dense {
                    storage,
                    offset: region.range().start,
                    adjoint,
                }
            }
            // Every compact constructor stores the spectrum in bond-leg id
            // order, the order of the bond space's regions.
            TypedData::Diagonal(spectrum) => {
                let values = spectrum
                    .binary_search_by_key(&region.coupled(), |entry| entry.sector)
                    .map(|index| spectrum[index].values.as_slice())
                    .ok()
                    .filter(|values| values.len() == rows && rows == cols)
                    .ok_or_else(|| {
                        internal_layout_error("compact spectrum disagrees with its bond space")
                    })?;
                CoupledBlockPayload::Diagonal(values)
            }
        };
        Ok(CoupledBlock {
            rows,
            cols,
            payload,
            provider: self.logical_space().provider(),
            region: Some((regions, index, adjoint)),
        })
    }
}
