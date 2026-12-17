use super::*;
use std::cell::Cell;

/// One source coupled-sector region's route to its two compact factor
/// regions. A zero-rank region has neither factor region.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompactFactorRoute {
    pub(super) source_region: usize,
    pub(super) left_region: Option<usize>,
    pub(super) right_region: Option<usize>,
    pub(super) sector: SectorId,
    pub(super) rank: usize,
}

impl CompactFactorRoute {
    /// Index of the source region in [`CompactFactorPlan::source_regions`].
    pub fn source_region(&self) -> usize {
        self.source_region
    }

    /// Index in [`CompactFactorPlan::left_regions`]; `None` at rank zero.
    pub fn left_region(&self) -> Option<usize> {
        self.left_region
    }

    /// Index in [`CompactFactorPlan::right_regions`]; `None` at rank zero.
    pub fn right_region(&self) -> Option<usize> {
        self.right_region
    }

    pub fn sector(&self) -> SectorId {
        self.sector
    }

    /// The compact bond dimension `min(rows, cols)` of this sector.
    pub fn rank(&self) -> usize {
        self.rank
    }
}

/// Per-call routing from the source coupled-sector regions to the two factor
/// regions: the one placement-neutral authority for the compact bond, the
/// factor spaces, the sector routes and their tree layouts, shared by Host
/// and CUDA. Owned by the calling factorization and dropped with it.
///
/// Reference map (TensorKit `initialize_output` + `foreachblock`, QSpace
/// `EigenSymmetric` / `blockSVD`), what was ported and the Rust differences:
/// `docs/design.md#factorization`.
///
/// Why not `Arc` the plan or its source half: nothing shares it beyond the
/// one call that builds it, so the wrappers would be two heap allocations per
/// call with no owner to serve.
#[derive(Debug)]
pub struct CompactFactorPlan {
    pub(super) source_layout: ValidatedDynamicFusionLayout,
    pub(super) source_regions: Arc<[CoupledSectorRegion]>,
    pub(super) left_layout: ValidatedDynamicFusionLayout,
    pub(super) right_layout: ValidatedDynamicFusionLayout,
    pub(super) left_regions: Arc<[CoupledSectorRegion]>,
    pub(super) right_regions: Arc<[CoupledSectorRegion]>,
    pub(super) routes: Vec<CompactFactorRoute>,
    /// A part's plan ([`Self::restrict`]): per source region, its index in
    /// the whole plan, and the part's left and right factor lengths.
    ///
    /// A part's plan describes regions only: the layouts above stay the
    /// whole plan's, so every method that reads them refuses a part
    /// ([`Self::whole`]), and the crate's publish paths read them only on
    /// plans they build themselves from their input.
    pub(super) part: Option<Box<PlanPart>>,
}

#[derive(Debug)]
pub(super) struct PlanPart {
    global: Vec<usize>,
    left_len: usize,
    right_len: usize,
}

impl CompactFactorPlan {
    pub fn source_regions(&self) -> &Arc<[CoupledSectorRegion]> {
        &self.source_regions
    }

    pub fn left_regions(&self) -> &[CoupledSectorRegion] {
        &self.left_regions
    }

    pub fn right_regions(&self) -> &[CoupledSectorRegion] {
        &self.right_regions
    }

    /// The index in the whole plan of source region `region`: itself, unless
    /// this is a part's plan ([`Self::restrict`]).
    pub fn global_region(&self, region: usize) -> usize {
        self.part
            .as_ref()
            .and_then(|part| part.global.get(region).copied())
            .unwrap_or(region)
    }

    /// The length of the left factor buffer: the left layout's, or a part's.
    pub fn left_len(&self) -> usize {
        match &self.part {
            Some(part) => part.left_len,
            None => self.left_layout.required_len(),
        }
    }

    /// The length of the right factor buffer: the right layout's, or a
    /// part's.
    pub fn right_len(&self) -> usize {
        match &self.part {
            Some(part) => part.right_len,
            None => self.right_layout.required_len(),
        }
    }

    /// This plan restricted to the source regions `source` holds, every
    /// region rebased to its start in its part: the source regions to
    /// `source`'s starts, each route's factor regions to `left`'s and
    /// `right`'s. A body that runs this plan on a part's buffers runs the
    /// whole plan's work on exactly those regions, and its output lengths are
    /// the subsets' ([`Self::left_len`]).
    ///
    /// The part keeps one route per held source region, renumbered in source
    /// order, so [`Self::routes`]'s position invariant holds for it too.
    ///
    /// Only a part of a mixed-residency payload needs it; a whole payload
    /// runs the plan itself. O(#regions), with one copy of each held
    /// region's tree table.
    ///
    /// # Errors
    ///
    /// [`OperationError::Internal`] unless a source region is held exactly
    /// when its factor regions are, and the factor subsets hold nothing
    /// else: the three subsets must come from one sector map.
    pub fn restrict<S: symtn_core::RegionSubset>(
        &self,
        source: S,
        left: S,
        right: S,
    ) -> Result<Self, OperationError> {
        self.whole()?;
        let broken = || OperationError::Internal {
            message: "a part's factor regions do not follow its source regions by sector",
        };
        let start = |subset: &S, regions: &[CoupledSectorRegion], index: usize| {
            subset.locate_region(index, regions[index].range().start)
        };
        let mut part = PlanPart {
            global: Vec::new(),
            left_len: left.len(self.left_layout.required_len()),
            right_len: right.len(self.right_layout.required_len()),
        };
        let (mut sources, mut lefts, mut rights, mut routes) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for route in &self.routes {
            let held = start(&source, &self.source_regions, route.source_region);
            let factor = |subset: &S, regions: &[CoupledSectorRegion], index: Option<usize>| {
                index.map(|index| (index, start(subset, regions, index)))
            };
            let left_at = factor(&left, &self.left_regions, route.left_region);
            let right_at = factor(&right, &self.right_regions, route.right_region);
            let Some(held) = held else {
                if matches!(left_at, Some((_, Some(_)))) || matches!(right_at, Some((_, Some(_)))) {
                    return Err(broken());
                }
                continue;
            };
            let place = |at: Option<(usize, Option<usize>)>,
                         regions: &[CoupledSectorRegion],
                         out: &mut Vec<CoupledSectorRegion>| {
                at.map(|(index, at)| {
                    let at = at.ok_or_else(broken)?;
                    out.push(regions[index].with_start(at));
                    Ok::<_, OperationError>(out.len() - 1)
                })
                .transpose()
            };
            let left_region = place(left_at, &self.left_regions, &mut lefts)?;
            let right_region = place(right_at, &self.right_regions, &mut rights)?;
            sources.push(self.source_regions[route.source_region].with_start(held));
            part.global.push(route.source_region);
            routes.push(CompactFactorRoute {
                source_region: sources.len() - 1,
                left_region,
                right_region,
                ..*route
            });
        }
        let held = |subset: &S, regions: &[CoupledSectorRegion]| {
            (0..regions.len())
                .filter(|&index| start(subset, regions, index).is_some())
                .count()
        };
        if held(&left, &self.left_regions) != lefts.len()
            || held(&right, &self.right_regions) != rights.len()
        {
            return Err(broken());
        }
        Ok(Self {
            source_layout: self.source_layout.clone(),
            source_regions: sources.into(),
            left_layout: self.left_layout.clone(),
            right_layout: self.right_layout.clone(),
            left_regions: lefts.into(),
            right_regions: rights.into(),
            routes,
            part: Some(Box::new(part)),
        })
    }

    /// One route per source region, in source order: `routes()[i]` reads
    /// source region `i`, so a route's `source_region` is also its position
    /// here, in a compiled plan and in a [`Self::restrict`] part alike.
    pub fn routes(&self) -> &[CompactFactorRoute] {
        &self.routes
    }

    /// The nonzero-rank routes with their `(left, right)` factor regions: a
    /// zero-rank sector has nothing to decompose or publish.
    pub fn executed_routes(&self) -> impl Iterator<Item = (&CompactFactorRoute, usize, usize)> {
        self.routes
            .iter()
            .filter_map(|route| Some((route, route.left_region?, route.right_region?)))
    }

    /// `route`'s source block of `data` with its `(rows, cols)`.
    ///
    /// # Errors
    ///
    /// [`OperationError::ElementCountMismatch`] when `data` ends before the
    /// route's source region.
    pub(super) fn source_block<'a, D>(
        &self,
        data: &'a [D],
        route: &CompactFactorRoute,
    ) -> Result<(&'a [D], usize, usize), OperationError> {
        let source = &self.source_regions[route.source_region];
        let block = data
            .get(source.range())
            .ok_or(OperationError::ElementCountMismatch {
                expected: source.range().end,
                actual: data.len(),
            })?;
        Ok((block, source.rows(), source.cols()))
    }

    /// This plan, unless it is a part's: a part's plan holds the whole
    /// plan's layouts, which do not describe its rebased regions.
    fn whole(&self) -> Result<&Self, OperationError> {
        match self.part {
            None => Ok(self),
            Some(_) => Err(OperationError::Internal {
                message: "a part's compact factor plan has no factor layout",
            }),
        }
    }

    /// The left factor space `codomain <- W`, bound to `input`'s provider.
    pub fn left_space<R>(
        &self,
        input: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, OperationError> {
        input.rebind_validated(&self.whole()?.left_layout)
    }

    /// The right factor space `W <- domain`, bound to `input`'s provider.
    pub fn right_space<R>(
        &self,
        input: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, OperationError> {
        input.rebind_validated(&self.whole()?.right_layout)
    }

    /// The spectrum factor space `W <- W` of the compact bond, by the one
    /// spectrum-bond rule of [`spectrum_bond`] in fusion mode `M`.
    pub fn bond_space<M, R>(
        &self,
        input: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, M::Error>
    where
        M: FactorMode<R>,
    {
        leg_bond_space::<M, R>(input, compact_bond_leg(&self.whole()?.source_regions))
    }

    /// Whether `route`'s left factor region lists the source's codomain
    /// trees with the source's extents and offsets, so the source rows map
    /// to the factor rows positionally. `false` at rank zero.
    pub fn left_preserves_trees(&self, route: &CompactFactorRoute) -> bool {
        route.left_region.is_some_and(|index| {
            self.left_regions[index].row_trees()
                == self.source_regions[route.source_region].row_trees()
        })
    }

    /// The domain-tree counterpart of [`Self::left_preserves_trees`].
    pub fn right_preserves_trees(&self, route: &CompactFactorRoute) -> bool {
        route.right_region.is_some_and(|index| {
            self.right_regions[index].col_trees()
                == self.source_regions[route.source_region].col_trees()
        })
    }
}

#[doc(hidden)]
#[derive(Debug)]
pub enum CheckedGenericFactorPlanError<E> {
    Provider(E),
    Operation(OperationError),
}

impl<E> From<CheckedGenericStructureError<E>> for CheckedGenericFactorPlanError<E> {
    fn from(error: CheckedGenericStructureError<E>) -> Self {
        match error {
            CheckedGenericStructureError::Provider(error) => Self::Provider(error),
            CheckedGenericStructureError::Core(error) => {
                Self::Operation(OperationError::from_core_preserving_context(error))
            }
        }
    }
}

impl<E> From<OperationError> for CheckedGenericFactorPlanError<E> {
    fn from(error: OperationError) -> Self {
        Self::Operation(error)
    }
}

impl<E> From<DenseError> for CheckedGenericFactorPlanError<E> {
    fn from(error: DenseError) -> Self {
        Self::Operation(OperationError::Dense(error))
    }
}

impl<E: fmt::Display> fmt::Display for CheckedGenericFactorPlanError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(_) => f.write_str("fusion provider failed"),
            Self::Operation(_) => f.write_str("tensor operation failed"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for CheckedGenericFactorPlanError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Provider(error) => Some(error),
            Self::Operation(error) => Some(error),
        }
    }
}

/// The Host direct-region plan of `input`'s canonical layout.
pub(super) fn compact_factor_plan<R>(
    input: &BoundDynamicFusionMapSpace<R>,
) -> Result<CompactFactorPlan, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    build_compact_factor_plan(input, input.validated_layout())
}

pub(super) fn build_compact_factor_plan<R>(
    input: &BoundDynamicFusionMapSpace<R>,
    source_layout: ValidatedDynamicFusionLayout,
) -> Result<CompactFactorPlan, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    let space = input.space();
    let regions = input_regions(space.structure(), space.nout())?;
    let plan =
        route_compact_factors::<MultiplicityFreeAdmissionMode, R>(input, source_layout, regions)?;
    // The direct path publishes each dense factor region positionally, so it
    // is sound only when each factor lists the source's trees in the source's
    // order. Why an internal error, not a by-tree scatter: the source and both
    // factors are canonical, and a canonical layout enumerates one side's
    // trees of a coupled sector by the same fusion walk of that side's legs
    // whatever the other side is, so the orders agree by construction.
    let preserved = plan.routes.iter().all(|route| {
        route.rank == 0 || (plan.left_preserves_trees(route) && plan.right_preserves_trees(route))
    });
    debug_assert!(
        preserved,
        "canonical factor tree order differs from the source's"
    );
    if !preserved {
        return Err(OperationError::Internal {
            message: "compact factor tree order differs from the source's",
        });
    }
    Ok(plan)
}

/// The compact factor plan of `input` over its coupled-sector regions,
/// whatever the factors' tree order; each route then reports whether its
/// factor regions keep the source's trees
/// ([`CompactFactorPlan::left_preserves_trees`]).
///
/// The regions are cached per structure, so a caller that admitted them
/// first (a device op does, before its placement checks) pays no second
/// compilation here.
///
/// The factor spaces come from fusion mode `M`'s factor-space authority, the
/// one the Host factorization of that mode publishes through.
pub fn compact_factor_routes<M, R>(
    input: &BoundDynamicFusionMapSpace<R>,
) -> Result<CompactFactorPlan, M::Error>
where
    M: FactorMode<R>,
{
    let space = input.space();
    let regions = input_regions(space.structure(), space.nout())?;
    route_compact_factors::<M, R>(input, input.validated_layout(), regions)
}

fn route_compact_factors<M, R>(
    input: &BoundDynamicFusionMapSpace<R>,
    source_layout: ValidatedDynamicFusionLayout,
    regions: Arc<[CoupledSectorRegion]>,
) -> Result<CompactFactorPlan, M::Error>
where
    M: FactorMode<R>,
{
    let space = input.space();
    let bond = FusionProductSpace::new([compact_bond_leg(&regions)]);
    let authority = M::authority(input);
    // Why no pre-commit check: the routes compiled below and the callers'
    // per-route tree comparison are this plan's placement proof.
    let factor_space = |homspace| authority.commit(authority.stage(homspace)?, |_| Ok(()));
    let u_space = factor_space(FusionTreeHomSpace::new(
        space.homspace().codomain().clone(),
        bond.clone(),
    ))?;
    let vh_space = factor_space(FusionTreeHomSpace::new(
        bond,
        space.homspace().domain().clone(),
    ))?;
    let left_regions = input_regions(u_space.space().structure(), u_space.space().nout())?;
    let right_regions = input_regions(vh_space.space().structure(), vh_space.space().nout())?;
    let routes = compile_compact_factor_routes(&regions, &left_regions, &right_regions)?;
    Ok(CompactFactorPlan {
        source_layout,
        source_regions: regions,
        left_layout: u_space.validated_layout(),
        right_layout: vh_space.validated_layout(),
        left_regions,
        right_regions,
        routes,
        part: None,
    })
}

/// The bond leg `W` shared by both compact factors: one sector per source
/// region with degeneracy `min(rows, cols)`.
pub(super) fn compact_bond_leg(regions: &[CoupledSectorRegion]) -> SectorLeg {
    SectorLeg::new(
        regions
            .iter()
            .map(|region| (region_sector(region), region.rows().min(region.cols()))),
        false,
    )
}

/// Whether a compact diagonal's factor with the nondual bond `bond()` lives
/// on the input space itself: the input is a nondual one-leg bond `V <- V`
/// and `bond()` is `V`. TensorKit sizes the factor bond as `fuse(V)`, which is
/// `V` for a nondual `V`; then the factor HomSpace is the admitted one and
/// needs no new space. `bond` runs only for such an input, so a dual input,
/// which keeps the provider-built `fuse(V)`, pays nothing for the check.
pub(super) fn factor_bond_is_input_bond(
    space: &DynamicFusionMapSpace,
    bond: impl FnOnce() -> SectorLeg,
) -> bool {
    let homspace = space.homspace();
    space.nout() == 1
        && space.nin() == 1
        && homspace.codomain() == homspace.domain()
        && !homspace.codomain().legs()[0].is_dual()
        && homspace.codomain().legs()[0] == bond()
}

/// A factor on the admitted input space, one dense matrix per coupled-sector
/// region in `blocks`, written where the region lies.
pub(super) fn factor_on_input_space<R, D>(
    authority: &BoundDynamicFusionMapSpace<R>,
    regions: &[CoupledSectorRegion],
    blocks: impl IntoIterator<Item = Vec<D>>,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    D: FactorScalar,
{
    let space = authority.space();
    let len = space.required_len();
    let mut data = Vec::with_capacity(len);
    let mut placed = Vec::new();
    for (region, block) in regions.iter().zip(blocks) {
        let range = region.range();
        if block.len() != range.len() {
            return Err(OperationError::ElementCountMismatch {
                expected: range.len(),
                actual: block.len(),
            });
        }
        if placed.is_empty() && range.start == data.len() {
            data.extend(block);
        } else {
            // Why not always write in place: regions tile the payload in order
            // for every layout the admission accepts, so a gap is the rare case.
            placed.push((range, block));
        }
    }
    if !placed.is_empty() || data.len() != len {
        data.resize(len, D::zero());
        for (range, block) in placed {
            data[range].copy_from_slice(&block);
        }
    }
    BoundDynFactor::from_bound(authority.clone(), data, space.nout(), space.nin())
}

pub(super) fn compile_compact_factor_routes(
    source_regions: &[CoupledSectorRegion],
    left_regions: &[CoupledSectorRegion],
    right_regions: &[CoupledSectorRegion],
) -> Result<Vec<CompactFactorRoute>, OperationError> {
    let left_by_sector = SectorRegionIndex::new(left_regions)?;
    let right_by_sector = SectorRegionIndex::new(right_regions)?;
    let mut routes = Vec::with_capacity(source_regions.len());
    // Why not per-region `used` tables: the sector -> region index is
    // injective and each nonzero route consumes a distinct index per side, so
    // "an unused nonzero region exists" is exactly "used < nonzero regions".
    let mut used_left = 0usize;
    let mut used_right = 0usize;
    for (source_region, region) in source_regions.iter().enumerate() {
        let sector = region_sector(region);
        let rank = region.rows().min(region.cols());
        let (left_region, right_region) = if rank == 0 {
            (None, None)
        } else {
            let left_region = sector_region_index_of(&left_by_sector, sector, "left")?;
            let right_region = sector_region_index_of(&right_by_sector, sector, "right")?;
            validate_factor_region(&left_regions[left_region], region.rows(), rank, "left")?;
            validate_factor_region(&right_regions[right_region], rank, region.cols(), "right")?;
            used_left += 1;
            used_right += 1;
            (Some(left_region), Some(right_region))
        };
        routes.push(CompactFactorRoute {
            source_region,
            left_region,
            right_region,
            sector,
            rank,
        });
    }
    validate_no_unused_factor_regions(left_regions, used_left, "left")?;
    validate_no_unused_factor_regions(right_regions, used_right, "right")?;
    Ok(routes)
}

#[cfg(test)]
pub(crate) fn compact_factor_plan_for_test<R>(
    input: &BoundDynamicFusionMapSpace<R>,
) -> Result<CompactFactorPlan, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    compact_factor_plan(input)
}

#[cfg(test)]
#[expect(
    clippy::type_complexity,
    reason = "the test seam returns source, left, and right region tables in documented order"
)]
pub(crate) fn compact_factor_plan_regions_for_test(
    plan: &CompactFactorPlan,
) -> (
    Arc<[CoupledSectorRegion]>,
    Arc<[CoupledSectorRegion]>,
    Arc<[CoupledSectorRegion]>,
) {
    (
        Arc::clone(&plan.source_regions),
        Arc::clone(&plan.left_regions),
        Arc::clone(&plan.right_regions),
    )
}

#[cfg(test)]
pub(crate) fn validate_compact_factor_routes_for_test(
    source: &[CoupledSectorRegion],
    u: &[CoupledSectorRegion],
    vh: &[CoupledSectorRegion],
) -> Result<Vec<CompactFactorRoute>, OperationError> {
    compile_compact_factor_routes(source, u, vh)
}

#[cfg(test)]
pub(crate) fn compact_factor_plan_routes_for_test(
    plan: &CompactFactorPlan,
) -> &[CompactFactorRoute] {
    &plan.routes
}

#[cfg(test)]
impl CompactFactorRoute {
    pub(crate) fn factor_regions_for_test(&self) -> (usize, Option<usize>, Option<usize>) {
        (self.source_region, self.left_region, self.right_region)
    }
}

pub(super) fn region_sector(region: &CoupledSectorRegion) -> SectorId {
    region.coupled()
}

/// Proves that a compact diagonal spectrum exactly covers aligned square
/// source regions and returns the sole sector lookup used by its caller.
/// Region labels are unique because callers pass `checked_sector_regions` output.
pub(super) fn aligned_diagonal_spectrum_by_sector<'a, D>(
    regions: &[CoupledSectorRegion],
    spectrum: &'a [SectorSpectrum<D>],
) -> Result<FxHashMap<SectorId, &'a SectorSpectrum<D>>, &'static str> {
    if spectrum.len() != regions.len() {
        return Err("compact diagonal spectrum sector count differs from the bond");
    }
    let mut by_sector = FxHashMap::with_capacity_and_hasher(spectrum.len(), Default::default());
    for entry in spectrum {
        if by_sector.insert(entry.sector, entry).is_some() {
            return Err("compact diagonal spectrum lists a bond sector twice");
        }
    }
    for region in regions {
        let entry = by_sector
            .get(&region.coupled())
            .ok_or("compact diagonal spectrum is missing a bond sector")?;
        if !region.has_aligned_diagonal() || region.rows() != region.cols() {
            return Err("compact diagonal spectrum bond region is not an aligned square diagonal");
        }
        if entry.values.len() != region.rows() {
            return Err("compact diagonal spectrum length differs from the sector degeneracy");
        }
    }
    Ok(by_sector)
}

/// Sector -> region index lookup over one sector-keyed table: factor regions,
/// output regions, or source matricizations.
///
/// Canonical layouts list their regions strictly sorted by coupled sector (a
/// structural invariant of the derived layout, checked here in O(G)), so a
/// binary search serves without building a map. Expert region tables that are
/// not sorted keep the hash-map path, which also reports the duplicate-sector
/// error.
pub(super) enum SectorRegionIndex<'a, M> {
    // Why a cursor and not only the binary search: every caller queries the
    // sectors of another canonical table in sector order, so the last or the
    // next region is the hit and a lookup stays O(1), as the hash map's was.
    Sorted { regions: &'a [M], last: Cell<usize> },
    Map(FxHashMap<SectorId, usize>),
}

impl<'a, M: SectorGeometry> SectorRegionIndex<'a, M> {
    pub(super) fn new(regions: &'a [M]) -> Result<Self, OperationError> {
        if regions
            .windows(2)
            .all(|pair| pair[0].sector() < pair[1].sector())
        {
            return Ok(Self::Sorted {
                regions,
                last: Cell::new(0),
            });
        }
        let mut by_sector = FxHashMap::with_capacity_and_hasher(regions.len(), Default::default());
        for (index, region) in regions.iter().enumerate() {
            if by_sector.insert(region.sector(), index).is_some() {
                return Err(OperationError::Internal {
                    message: "coupled-sector region description contains a duplicate sector",
                });
            }
        }
        Ok(Self::Map(by_sector))
    }

    /// Queries in ascending (non-decreasing) sector order are O(1), any
    /// other order O(log G); the result is correct in every order.
    pub(super) fn get(&self, sector: SectorId) -> Option<usize> {
        match self {
            Self::Sorted { regions, last } => {
                let hint = last.get();
                let index = match (hint..regions.len().min(hint + 2))
                    .find(|&index| regions[index].sector() == sector)
                {
                    Some(index) => index,
                    None => regions
                        .binary_search_by_key(&sector, SectorGeometry::sector)
                        .ok()?,
                };
                last.set(index);
                Some(index)
            }
            Self::Map(map) => map.get(&sector).copied(),
        }
    }
}

pub(super) fn sector_region_index_of(
    regions: &SectorRegionIndex<'_, CoupledSectorRegion>,
    sector: SectorId,
    side: &'static str,
) -> Result<usize, OperationError> {
    regions
        .get(sector)
        .ok_or_else(|| OperationError::SpaceMismatch {
            message: match side {
                "left" => "compact left factor is missing a nonzero-rank sector",
                _ => "compact right factor is missing a nonzero-rank sector",
            },
        })
}

pub(super) fn validate_factor_region(
    region: &CoupledSectorRegion,
    rows: usize,
    cols: usize,
    side: &'static str,
) -> Result<(), OperationError> {
    if region.rows() != rows || region.cols() != cols {
        return Err(OperationError::SpaceMismatch {
            message: match side {
                "left" => "compact left sector region has an unexpected shape",
                _ => "compact right sector region has an unexpected shape",
            },
        });
    }
    Ok(())
}

pub(super) fn validate_no_unused_factor_regions(
    regions: &[CoupledSectorRegion],
    used: usize,
    side: &'static str,
) -> Result<(), OperationError> {
    let nonzero = regions
        .iter()
        .filter(|region| region.rows() != 0 && region.cols() != 0)
        .count();
    if used < nonzero {
        return Err(OperationError::SpaceMismatch {
            message: match side {
                "left" => "compact left factor contains an unused nonzero sector",
                _ => "compact right factor contains an unused nonzero sector",
            },
        });
    }
    Ok(())
}
