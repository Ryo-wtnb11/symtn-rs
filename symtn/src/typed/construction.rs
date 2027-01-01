use super::*;

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    /// Returns the first leg's provider allocation after proving that every
    /// leg has the same categorical identity.
    fn authority<'a>(legs: &[&'a GradedSpace<R>]) -> Result<&'a Arc<R>, Error> {
        let (first, rest) = legs.split_first().ok_or_else(|| {
            Error::InvalidArgument(
                "at least one leg is required to infer the fusion provider".into(),
            )
        })?;
        // Equal identities, rather than pointer equality, let separately
        // allocated providers interoperate. This guard precedes every provider
        // query and layout-admission stage.
        let expected_identity = TypedSectorAdmission::typed_rule_identity(first.rule());
        for leg in rest {
            let actual_identity = TypedSectorAdmission::typed_rule_identity(leg.rule());
            if actual_identity != expected_identity {
                return Err(Error::RuleMismatch);
            }
        }
        Ok(first.provider_arc())
    }

    /// Validation half of [`Self::build`]: admits the complete bound layout
    /// without touching payload or runtime RNG state.
    fn build_space(
        provider: Arc<R>,
        codomain: &[&GradedSpace<R>],
        domain: &[&GradedSpace<R>],
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error> {
        let homspace = FusionTreeHomSpace::new(
            FusionProductSpace::new(codomain.iter().map(|leg| leg.leg().clone())),
            FusionProductSpace::new(domain.iter().map(|leg| leg.leg().clone())),
        );
        <R::Mode as TypedTensorConstructionDispatch<R, D>>::build_construction_root(
            EXEC, provider, homspace,
        )
    }

    /// Payload half of [`Self::build`]: fills only a fully admitted layout and
    /// validates its final data length before publication.
    fn fill_space(
        engines: &mut Engines<'_>,
        space: BoundDynamicFusionMapSpace<R>,
        fill: Fill<'_, D>,
    ) -> Result<Self, Error> {
        let data = apply_fill(engines, space.space(), fill)?;
        BoundDynamicTensorRef::try_new(&space, &data).map_err(Error::from)?;
        Ok(Self {
            repr: owned_repr(TypedTensorBody::dense(space, data)),
        })
    }

    fn build(
        engines: &mut Engines<'_>,
        provider: Arc<R>,
        codomain: &[&GradedSpace<R>],
        domain: &[&GradedSpace<R>],
        fill: Fill<'_, D>,
    ) -> Result<Self, Error> {
        let space = Self::build_space(provider, codomain, domain)?;
        Self::fill_space(engines, space, fill)
    }

    /// Zero tensor map on `codomain <- domain` (TensorKit `zeros(T, W <- V)`).
    ///
    /// Every leg must have the same rule identity; the first leg's exact
    /// provider allocation becomes the tensor's authority. Identity mismatch
    /// is reported before provider algebra is queried. Layout admission and
    /// payload validation are transactional: failure publishes no tensor.
    ///
    /// # Complexity
    ///
    /// One fusion-tree layout admission plus one `O(stored_len)` zeroed
    /// payload allocation.
    ///
    /// A table [`CategoryRule`](crate::sector::CategoryRule) payload is `Complex64` even
    /// where F is real (Fibonacci, Ising). This is stricter than TensorKit,
    /// which types real-F data by `fusionscalartype` and only braiding by
    /// `braidingscalartype`: a symtn provider has one `Scalar` for F, R and
    /// the twist, and an operation never changes the payload dtype implicitly.
    ///
    /// ```compile_fail
    /// use symtn::sector::{
    ///     CategoryRule, EnumeratedCodec, MultiplicityFreeFusion, SectorCodec, SectorId,
    ///     TableCategory,
    /// };
    /// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeFusion>>;
    /// use symtn::{GradedSpace, Tensor};
    /// # let engine = &mut symtn::CpuEngine::serial();
    /// let category = TableCategory::fibonacci();
    /// let rule: Table =
    ///     CategoryRule::try_new(category, EnumeratedCodec::new()).unwrap();
    /// let tau_label = rule.decode_sector(SectorId::new(1)).unwrap();
    /// let tau = GradedSpace::new(
    ///     rule,
    ///     [(tau_label, 1)],
    /// ).unwrap();
    /// // A complex categorical coefficient cannot act on a real payload.
    /// let _: Tensor<Table, f64> =
    ///     Tensor::zeros(engine, [&tau], [&tau]).unwrap();
    /// ```
    pub fn zeros<'a, Codomain, Domain>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: Codomain,
        domain: Domain,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::zeros_impl(engines, codomain, domain)
    }

    fn zeros_impl<'a, Codomain, Domain>(
        engines: &mut Engines<'_>,
        codomain: Codomain,
        domain: Domain,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        admit_host_engine(engines)?;
        let codomain: Vec<_> = codomain.into_iter().collect();
        let domain: Vec<_> = domain.into_iter().collect();
        let legs: Vec<_> = codomain.iter().chain(&domain).copied().collect();
        let provider = Arc::clone(Self::authority(&legs)?);
        Self::build(engines, provider, &codomain, &domain, Fill::Zeros)
    }

    /// Tensor map whose every symmetry-allowed element is produced by
    /// `fill(trees, indices)`, one fusion-tree subblock at a time (the unit
    /// [`Self::subblocks`] reads back; coupled-sector blocks are
    /// [`Self::blocks`]).
    ///
    /// All block keys are decoded exactly once before the first callback.
    /// Therefore a late decode failure invokes `fill` zero times and publishes
    /// neither a partial payload nor a tensor.
    ///
    /// **No TensorKit counterpart.** TensorKit builds an uninitialized,
    /// zeroed, or random tensor and then mutates its blocks; this labelled
    /// callback is symtn's semantic-fixture constructor.
    ///
    /// # Complexity
    ///
    /// One layout admission, one decode per stored block, and one callback per
    /// stored element.
    pub fn from_subblock_fn<'a, Codomain, Domain, F>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: Codomain,
        domain: Domain,
        mut fill: F,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        F: FnMut(&BlockFusionTrees<R::Sector>, &[usize]) -> D,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::from_blocks(engines, codomain, domain, |_, trees| {
            Ok(move |block: usize, indices: &[usize]| fill(&trees[block], indices))
        })
    }

    /// Tensor map with the value `v(block, indices)` at each element, blocks
    /// by their index in the structure. `values` makes `v` from the admitted
    /// structure and the decoded trees of every block: work per block belongs
    /// there, and its error precedes the payload.
    pub(super) fn from_blocks<'a, Codomain, Domain, V>(
        engines: &mut Engines<'_>,
        codomain: Codomain,
        domain: Domain,
        values: impl FnOnce(&BlockStructure, Vec<BlockFusionTrees<R::Sector>>) -> Result<V, Error>,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        V: FnMut(usize, &[usize]) -> D,
        R: 'a,
    {
        admit_host_engine(engines)?;
        let codomain: Vec<_> = codomain.into_iter().collect();
        let domain: Vec<_> = domain.into_iter().collect();
        let legs: Vec<_> = codomain.iter().chain(&domain).copied().collect();
        let provider = Arc::clone(Self::authority(&legs)?);
        let space = Self::build_space(Arc::clone(&provider), &codomain, &domain)?;
        let structure = space.space().structure();
        let trees = (0..structure.block_count())
            .map(|block| {
                decode_block_fusion_trees(provider.as_ref(), structure.block(block)?.key())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut value = values(structure, trees)?;
        Self::fill_space(engines, space, Fill::BlockFn(&mut value))
    }

    /// Random tensor map using an explicit deterministic splitmix64 seed.
    ///
    /// Every stored real component is uniform on `[-1, 1)`: an `f64` payload
    /// entry uses one draw, while a `Complex64` entry uses independent draws for
    /// its real and imaginary components. This deliberately differs from
    /// TensorKit's default `rand`, whose components are uniform on `[0, 1)`;
    /// pinned source coordinates are recorded in `symtn/references.md`.
    ///
    /// There is no seedless form: TensorKit takes the RNG from the caller, and
    /// the seed is this API's explicit counterpart of that argument.
    ///
    /// Reproducibility is defined for the same symtn version and layout;
    /// it is not a cross-library byte-stream contract. Semantic cross-version
    /// fixtures should use [`Self::from_subblock_fn`].
    ///
    /// # Complexity
    ///
    /// One layout admission and one `O(stored_len)` payload allocation/fill.
    pub fn rand_with_seed<'a, Codomain, Domain>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: Codomain,
        domain: Domain,
        seed: u64,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::rand_with_seed_impl(engines, codomain, domain, seed)
    }

    fn rand_with_seed_impl<'a, Codomain, Domain>(
        engines: &mut Engines<'_>,
        codomain: Codomain,
        domain: Domain,
        seed: u64,
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        admit_host_engine(engines)?;
        let codomain: Vec<_> = codomain.into_iter().collect();
        let domain: Vec<_> = domain.into_iter().collect();
        let legs: Vec<_> = codomain.iter().chain(&domain).copied().collect();
        let provider = Arc::clone(Self::authority(&legs)?);
        Self::build(engines, provider, &codomain, &domain, Fill::Rand(seed))
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission
        + MultiplicityFreeRigidSymbols
        + PhysicalFusionBasis<Scalar = <R as MultiplicityFreeFusionSymbols>::Scalar>,
    R::Mode: TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar
        + symtn_tensors::RecouplingCoefficientAction<<R as MultiplicityFreeFusionSymbols>::Scalar>,
{
    /// Tensor map from its full array in the physical basis, the inverse of
    /// [`Self::to_array`] (TensorKit `TensorMap(array, W <- V)`).
    ///
    /// `data` holds every entry of the array, including the zeros the symmetry
    /// forces, not the reduced data that [`Self::dense_data`] returns. To give
    /// only the values the symmetry allows, use [`Self::from_subblock_fn`].
    ///
    /// The array has one axis per leg, codomain first, ordered as
    /// [`PhysicalDense`] describes. It is column-major, the first leg fastest,
    /// so a matrix typed row by row is read as its transpose. Only the length
    /// can be checked against the legs: an array with another axis order goes
    /// in unnoticed when it happens to fit the symmetry.
    ///
    /// The array must fit the symmetry: it is projected onto the symmetric
    /// tensors, and the Frobenius norm of the part that is lost may be at most
    /// `sqrt(eps)` of the real scalar type, an absolute bound of `1.5e-8` for
    /// `f64` and `3.5e-4` for `f32`, as in TensorKit.
    ///
    /// Where every array fits, as for [`crate::sector::Trivial`], nothing is
    /// checked and any value is kept.
    ///
    /// # Cost
    ///
    /// One projection. The check adds one expansion, the time of
    /// [`Self::to_array`], and one temporary array of the size of
    /// `data`.
    ///
    /// # Errors
    ///
    /// - [`Error::NotSymmetric`] with the norm of the lost part, when it is
    ///   above the bound. A NaN or infinite entry is refused too; TensorKit
    ///   also refuses NaN but accepts an infinity that the projection
    ///   reproduces, for example on the diagonal of a U(1) matrix.
    /// - [`Error::Operation`] when the length of `data` is not the product of
    ///   the leg dimensions, before any other work on the entries.
    /// - As [`Self::zeros`] for the legs.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{CpuEngine, Error, GradedSpace, Tensor};
    ///
    /// let engine = &mut CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 1), (charge(1), 1)])?;
    /// // S1+ S2- takes |0 1> to |1 0>. Entry <i1 i2| t |j1 j2> is at
    /// // i1 + 2 i2 + 4 j1 + 8 j2.
    /// let mut hop = [0.0; 16];
    /// hop[1 + 8] = 1.0;
    /// let t = Tensor::from_array(engine, [&v, &v], [&v, &v], &hop)?;
    /// for (trees, block) in t.subblocks()? {
    ///     let (i1, j1) = (trees.codomain_uncoupled()[0], trees.domain_uncoupled()[0]);
    ///     let moved = i1.charge() == 1 && j1.charge() == 0;
    ///     assert_eq!(block.get(&[0; 4]), Some(&if moved { 1.0 } else { 0.0 }));
    /// }
    ///
    /// // S+ alone changes the charge.
    /// let raise = [0.0, 1.0, 0.0, 0.0];
    /// let error = Tensor::from_array(engine, [&v], [&v], &raise).unwrap_err();
    /// assert_eq!(error, Error::NotSymmetric { residual: 1.0 });
    /// # Ok::<(), Error>(())
    /// ```
    pub fn from_array<'a, Codomain, Domain>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: Codomain,
        domain: Domain,
        data: &[D],
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::from_array_impl(engines, codomain, domain, data)
    }

    fn from_array_impl<'a, Codomain, Domain>(
        engines: &mut Engines<'_>,
        codomain: Codomain,
        domain: Domain,
        data: &[D],
    ) -> Result<Self, Error>
    where
        Codomain: IntoIterator<Item = &'a GradedSpace<R>>,
        Domain: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        admit_host_engine(engines)?;
        let codomain: Vec<_> = codomain.into_iter().collect();
        let domain: Vec<_> = domain.into_iter().collect();
        let legs: Vec<_> = codomain.iter().chain(&domain).copied().collect();
        let provider = Arc::clone(Self::authority(&legs)?);
        let space = Self::build_space(provider, &codomain, &domain)?;
        let (reduced, fitting) =
            project_physical_host(&space, data).map_err(physical_conversion_error)?;
        if let Some(fitting) = fitting {
            let residual = data
                .iter()
                .zip(fitting)
                .map(|(&entry, kept)| (entry.widen_complex() - kept.widen_complex()).norm())
                .fold(0.0, f64::hypot);
            // Why not `residual > bound`: a NaN must not pass.
            let fits = residual <= D::epsilon().sqrt();
            if !fits {
                return Err(Error::NotSymmetric { residual });
            }
        }
        Ok(Self {
            repr: owned_repr(TypedTensorBody::dense(space, reduced)),
        })
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar,
{
    /// The fused external sector content of one side of a structural
    /// constructor (TensorKit `fuse`, `spaces/gradedspace.jl:150-158`): the
    /// core coupled-dimension fold, so an empty side is the unit space and
    /// absent channels carry no entry. Stored sector content is already
    /// external, so duality is dropped.
    fn fused_content(
        provider: &R,
        legs: &[&GradedSpace<R>],
    ) -> Result<std::collections::BTreeMap<symtn_core::SectorId, usize>, Error> {
        let product = FusionProductSpace::new(legs.iter().map(|space| space.leg().clone()));
        <R::Mode as TypedTensorModeDispatch<R>>::coupled_block_dimensions(EXEC, provider, &product)
    }

    /// Shared body of the structural constructors: checks the fused fit,
    /// builds zeros and writes the (partial) identity into every
    /// coupled-sector matrix.
    fn structural<'a, C, M>(
        engines: &mut Engines<'_>,
        codomain: C,
        domain: M,
        embed: bool,
    ) -> Result<Self, Error>
    where
        C: IntoIterator<Item = &'a GradedSpace<R>>,
        M: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let codomain: Vec<&GradedSpace<R>> = codomain.into_iter().collect();
        let domain: Vec<&GradedSpace<R>> = domain.into_iter().collect();
        let legs: Vec<&GradedSpace<R>> = codomain.iter().chain(&domain).copied().collect();
        let provider = Arc::clone(Self::authority(&legs)?);
        let fused_codomain = Self::fused_content(&provider, &codomain)?;
        let fused_domain = Self::fused_content(&provider, &domain)?;
        let fits = if embed {
            // TensorKit `domain ≾ codomain`: sectorwise embeddable.
            fused_domain
                .iter()
                .all(|(sector, deg)| fused_codomain.get(sector).is_some_and(|d| d >= deg))
        } else {
            // TensorKit `domain ≅ codomain`: identical fused sector content.
            fused_codomain == fused_domain
        };
        if !fits {
            return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
                message: if embed {
                    "isometry: codomain and domain are not isometrically embeddable (fused sector content differs)"
                } else {
                    "isomorphism: codomain and domain are not isomorphic (fused sector content differs)"
                },
            }));
        }
        let mut tensor = Self::build(
            engines,
            Arc::clone(&provider),
            &codomain,
            &domain,
            Fill::Zeros,
        )?;
        // TensorKit's `one!` per coupled-sector block (`tensors/linalg.jl:102-158`),
        // over (fusion tree, vertex, degeneracy) rows and columns in
        // TensorKit's tree order.
        write_identity_blocks_generic(&mut tensor, |sector, dual| {
            let sector = if dual {
                provider.try_dual_id(sector).map_err(|error| {
                    <R::Mode as TypedTensorModeDispatch<R>>::map_provider_error(EXEC, error)
                })?
            } else {
                sector
            };
            Ok::<_, Error>(<R::Mode as TypedTensorModeDispatch<R>>::sector_order_key(
                EXEC, &provider, sector,
            ))
        })?;
        Ok(tensor)
    }

    /// The canonical structural isomorphism `codomain <- domain` (TensorKit
    /// `isomorphism(W ← V)`; also TensorKit `id(V)` as `isomorphism(V, V)` and
    /// `unitary`, which only adds a Euclidean inner-product check every symtn
    /// provider satisfies): every coupled-sector block is the identity matrix
    /// with rows and columns in TensorKit's fusion-tree order, which requires
    /// the fused codomain and domain to carry identical sector content. Since
    /// [`Self::block`] lists trees in storage order, a block between different
    /// spaces can read as a permuted identity there. Multiplicity-free and
    /// checked-Generic providers alike. The one difference from TensorKit is
    /// SU(N) with three or more legs on one side, where TensorKit's inner-line
    /// order is SUNRepresentations' hash order and symtn uses sector order.
    ///
    /// # Errors
    ///
    /// Everything [`Self::zeros`] reports, plus `SpaceMismatch`
    /// when the fused codomain and domain differ in sector content
    /// (TensorKit's `SpaceMismatch` on `domain ≅ codomain`; an empty side is
    /// the unit space), and `CoreError::ElementCountOverflow` when a fused
    /// degeneracy overflows `usize`.
    ///
    /// # Complexity
    ///
    /// One fused-content fold over the legs, one sort of each coupled block's
    /// trees, plus one `O(stored_len)` payload.
    pub fn isomorphism<'a, C, M>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: C,
        domain: M,
    ) -> Result<Self, Error>
    where
        C: IntoIterator<Item = &'a GradedSpace<R>>,
        M: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::isomorphism_impl(engines, codomain, domain)
    }

    fn isomorphism_impl<'a, C, M>(
        engines: &mut Engines<'_>,
        codomain: C,
        domain: M,
    ) -> Result<Self, Error>
    where
        C: IntoIterator<Item = &'a GradedSpace<R>>,
        M: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        admit_host_engine(engines)?;
        Self::structural(engines, codomain, domain, false)
    }

    /// The canonical isometry `codomain <- domain` (TensorKit
    /// `isometry(W ← V)`): each
    /// coupled-sector block is the partial identity (the first `cols` columns
    /// of the identity) with rows and columns in TensorKit's fusion-tree
    /// order, so `t† ∘ t = isomorphism(domain, domain)`. Requires
    /// the domain to embed isometrically in the codomain (sectorwise
    /// `deg_domain <= deg_codomain` on the fused content). Multiplicity-free
    /// and checked-Generic providers alike. The one difference from TensorKit
    /// is SU(N) with three or more legs on one side, where TensorKit's
    /// inner-line order is SUNRepresentations' hash order and symtn uses
    /// sector order.
    ///
    /// # Errors
    ///
    /// Everything [`Self::zeros`] reports, plus `SpaceMismatch`
    /// when the fused domain does not embed sectorwise into the fused
    /// codomain (TensorKit's `SpaceMismatch` on `domain ≾ codomain`; an empty
    /// side is the unit space), and `CoreError::ElementCountOverflow` when a
    /// fused degeneracy overflows `usize`.
    ///
    /// # Complexity
    ///
    /// One fused-content fold over the legs, one sort of each coupled block's
    /// trees, plus one `O(stored_len)` payload.
    pub fn isometry<'a, C, M>(
        cx: &mut (impl ExecContext + ?Sized),
        codomain: C,
        domain: M,
    ) -> Result<Self, Error>
    where
        C: IntoIterator<Item = &'a GradedSpace<R>>,
        M: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        let engines = &mut cx.engines();
        Self::isometry_impl(engines, codomain, domain)
    }

    fn isometry_impl<'a, C, M>(
        engines: &mut Engines<'_>,
        codomain: C,
        domain: M,
    ) -> Result<Self, Error>
    where
        C: IntoIterator<Item = &'a GradedSpace<R>>,
        M: IntoIterator<Item = &'a GradedSpace<R>>,
        R: 'a,
    {
        admit_host_engine(engines)?;
        Self::structural(engines, codomain, domain, true)
    }
}

#[allow(private_bounds)]
impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
    D: TensorScalar,
    S: ElementwiseExec<R, D>,
{
    /// A zero tensor on the same spaces, dtype and storage as `self`
    /// (TensorKit `zerovector`), for every fusion mode and symbol lane.
    /// Dense and compact payloads are freshly initialized to exact positive
    /// zero, independently of non-finite source values. A lazy adjoint zeros
    /// its canonical parent and stays a lazy adjoint.
    pub fn zeros_like(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.zeros_like_impl(engines)
    }

    fn zeros_like_impl(&self, engines: &mut Engines<'_>) -> Result<Self, Error> {
        if let TypedTensorRepr::Adjoint(view) = &self.repr {
            let parent = view.parent_tensor().zeros_like(&mut *engines)?;
            return parent.lazy_adjoint_on(&view.adjoint);
        }
        if let Some(spectrum) = self.spectrum() {
            admit_host_engine(engines)?;
            return Ok(self.with_spectrum(
                spectrum
                    .iter()
                    .map(|entry| symtn_matrixalgebra::SectorSpectrum {
                        sector: entry.sector,
                        values: vec![D::from_real(0.0); entry.values.len()],
                    })
                    .collect(),
            ));
        }
        S::zeros(engines, self)
    }
}
