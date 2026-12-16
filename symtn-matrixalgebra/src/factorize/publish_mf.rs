use super::*;

/// One coupled sector's factor pair: `left` is `left_rows x kept` (leading
/// columns of a column-major matrix), `right` is `kept x cols` (leading rows
/// of a column-major matrix with leading dimension `right_leading`).
pub(super) struct FactorPair<D> {
    pub(super) sector: SectorId,
    pub(super) kept: usize,
    pub(super) left: Vec<D>,
    pub(super) left_rows: usize,
    pub(super) right: Vec<D>,
    pub(super) right_leading: usize,
}

pub(super) struct SectorRank {
    pub(super) sector: SectorId,
    pub(super) kept: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum FactorSide {
    Left,
    Right,
}

pub(super) fn build_bound_factor_space<R>(
    authority: &BoundDynamicFusionMapSpace<R>,
    homspace: &FusionTreeHomSpace,
    new_leg: SectorLeg,
    side: FactorSide,
) -> Result<BoundDynamicFusionMapSpace<R>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    let bond = FusionProductSpace::new([new_leg]);
    let hom = match side {
        FactorSide::Left => FusionTreeHomSpace::new(homspace.codomain().clone(), bond),
        FactorSide::Right => FusionTreeHomSpace::new(bond, homspace.domain().clone()),
    };
    let authority = MfAuthority(authority);
    let staged = authority.stage(hom)?;
    authority.commit(staged, |_| Ok(()))
}

pub(super) fn build_left_bound_factor<R, D, M>(
    authority: &BoundDynamicFusionMapSpace<R>,
    homspace: &FusionTreeHomSpace,
    matricizations: &[M],
    pairs: &mut [FactorPair<D>],
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
    M: SectorGeometry,
{
    let dimensions = pairs
        .iter()
        .map(|pair| (pair.sector, pair.kept))
        .collect::<BTreeMap<_, _>>();
    build_bound_factor(
        authority,
        homspace,
        matricizations,
        pairs,
        &dimensions,
        FactorSide::Left,
    )
}

pub(super) fn build_bound_factor<R, D, M, P>(
    authority: &BoundDynamicFusionMapSpace<R>,
    homspace: &FusionTreeHomSpace,
    matricizations: &[M],
    pairs: &mut P,
    dimensions: &BTreeMap<SectorId, usize>,
    side: FactorSide,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
    M: SectorGeometry,
    P: SidedFactors<D> + ?Sized,
{
    build_bound_factor_with_placement(
        authority,
        homspace,
        matricizations,
        pairs,
        dimensions,
        side,
        FactorPlacement::AsComputed,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_bound_factor_with_placement<R, D, M, P>(
    authority: &BoundDynamicFusionMapSpace<R>,
    homspace: &FusionTreeHomSpace,
    matricizations: &[M],
    pairs: &mut P,
    dimensions: &BTreeMap<SectorId, usize>,
    side: FactorSide,
    placement: FactorPlacement,
) -> Result<BoundDynFactor<R, D>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    D: FactorScalar,
    M: SectorGeometry,
    P: SidedFactors<D> + ?Sized,
{
    publish_one_sided_factor(
        &MfAuthority(authority),
        homspace,
        matricizations,
        pairs,
        dimensions,
        side,
        placement,
    )
}

/// Publishes one factor `codomain <- W` (left) or `W <- domain` (right) with
/// bond `W` sized by `dimensions`: the per-sector factor columns of `pairs`
/// where the source has the sector, identity completion where it does not.
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_one_sided_factor<A, R, D, M, P>(
    authority: &A,
    homspace: &FusionTreeHomSpace,
    matricizations: &[M],
    pairs: &mut P,
    dimensions: &BTreeMap<SectorId, usize>,
    side: FactorSide,
    placement: FactorPlacement,
) -> Result<BoundDynFactor<R, D>, A::Error>
where
    A: FactorSpaceAuthority<R>,
    D: FactorScalar,
    M: SectorGeometry,
    P: SidedFactors<D> + ?Sized,
{
    let bond = FusionProductSpace::new([SectorLeg::new(
        dimensions
            .iter()
            .map(|(&sector, &dimension)| (sector, dimension)),
        false,
    )]);
    let output_hom = match side {
        FactorSide::Left => FusionTreeHomSpace::new(homspace.codomain().clone(), bond),
        FactorSide::Right => FusionTreeHomSpace::new(bond, homspace.domain().clone()),
    };
    let source_trees = match (side, placement) {
        (FactorSide::Left, FactorPlacement::AsComputed)
        | (FactorSide::Right, FactorPlacement::Adjoint) => FactorSide::Left,
        (FactorSide::Right, FactorPlacement::AsComputed)
        | (FactorSide::Left, FactorPlacement::Adjoint) => FactorSide::Right,
    };
    let staged = authority.stage(output_hom)?;
    let sources = matricizations
        .iter()
        .map(SectorGeometry::sector)
        .collect::<FxHashSet<SectorId>>();
    let space = authority.commit(staged, |structure| {
        let placements = PlacementIndex::new(matricizations, &[source_trees]);
        for block in structure.blocks() {
            let BlockKey::FusionTree(key) = block.key() else {
                continue;
            };
            let tree = match side {
                FactorSide::Left => key.codomain_tree(),
                FactorSide::Right => key.domain_tree(),
            };
            let sector = coupled_of(tree);
            if sources.contains(&sector) {
                placements.placement(sector, source_trees, tree)?;
            }
        }
        Ok(())
    })?;
    let required_len = space.space().required_len();
    #[cfg(test)]
    crate::probe::hit(match side {
        FactorSide::Left => crate::probe::Event::LeftFactorBufferBuilds,
        FactorSide::Right => crate::probe::Event::RightFactorBufferBuilds,
    });
    for index in 0..pairs.len() {
        if !sources.contains(&pairs.pair(index).sector) {
            return Err(OperationError::SpaceMismatch {
                message: "factor sector absent from the source tensor",
            }
            .into());
        }
    }
    let (nout, nin) = match side {
        FactorSide::Left => (space.space().nout(), 1),
        FactorSide::Right => (1, space.space().nin()),
    };
    let identities = one_sided_factor_output_plan(
        space.space().structure(),
        matricizations,
        pairs,
        dimensions,
        required_len,
        side,
        source_trees,
    )
    .ok_or(NON_CANONICAL_FACTOR_OUTPUT)?;
    let data = pairs.take_side(side, &identities, required_len);
    Ok(BoundDynFactor::from_bound(space, data, nout, nin)?)
}

pub(super) fn reorder_columns_in_place<D: Copy>(
    vectors: &mut [D],
    n: usize,
    order: &[usize],
    visited: &mut [bool],
    scratch: &mut [D],
) {
    visited[..n].fill(false);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        scratch[..n].copy_from_slice(&vectors[start * n..(start + 1) * n]);
        let mut destination = start;
        loop {
            visited[destination] = true;
            let source = order[destination];
            if source == start {
                vectors[destination * n..(destination + 1) * n].copy_from_slice(&scratch[..n]);
                break;
            }
            for row in 0..n {
                vectors[destination * n + row] = vectors[source * n + row];
            }
            destination = source;
        }
    }
}

#[cfg(test)]
pub(crate) fn reorder_columns_in_place_for_test<D: Copy>(
    vectors: &mut [D],
    n: usize,
    order: &[usize],
    visited: &mut [bool],
    column_scratch: &mut [D],
) {
    reorder_columns_in_place(vectors, n, order, visited, column_scratch);
}

/// Call-local first-match index of source trees by `(sector, side, key)`,
/// built once per publication call over every matricization.
///
/// Why not scan `tree(side, i)` per output block: the references reach a
/// block in O(1) (TensorKit's hashed sector dictionary, QSpace's cumulative
/// offsets), while the scan cost O(T_c·K) per block. Why one table for the
/// whole call rather than one per matricization and side: with one or two
/// trees per sector a per-table allocation costs more than the lookup it
/// saves, once per sector. For a handful of trees the scan's early exit can
/// still beat the hash plus this single allocation; that constant is
/// disclosed, not dispatched on. Why not key
/// by matricization instead of sector: `sector_matricizations*` produce one
/// matricization per coupled sector and region admission rejects duplicate
/// sectors, so the sector already identifies the matricization.
pub(super) struct PlacementIndex<'a> {
    pub(super) by_tree: FxHashMap<(SectorId, FactorSide, &'a FusionTreeKey), (usize, &'a [usize])>,
}

impl<'a> PlacementIndex<'a> {
    pub(super) fn new<M: SectorGeometry>(matricizations: &'a [M], sides: &[FactorSide]) -> Self {
        debug_assert_eq!(
            matricizations
                .iter()
                .map(SectorGeometry::sector)
                .collect::<FxHashSet<_>>()
                .len(),
            matricizations.len(),
            "placement index requires one matricization per coupled sector"
        );
        let capacity = matricizations
            .iter()
            .map(|matrix| {
                sides
                    .iter()
                    .map(|&side| matrix.tree_count(side))
                    .sum::<usize>()
            })
            .sum();
        let mut by_tree = FxHashMap::with_capacity_and_hasher(capacity, Default::default());
        for matrix in matricizations {
            let sector = matrix.sector();
            for &side in sides {
                let count = matrix.tree_count(side);
                for index in 0..count {
                    if let Some(extent) = matrix.tree(side, index) {
                        by_tree
                            .entry((sector, side, extent.tree))
                            .or_insert((extent.offset, extent.shape));
                    }
                }
                #[cfg(test)]
                {
                    crate::probe::hit(crate::probe::Event::PlacementIndexedSides);
                    crate::probe::add(crate::probe::Event::PlacementIndexedTrees, count);
                }
            }
        }
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::PlacementIndexBuilds);
        Self { by_tree }
    }

    pub(super) fn placement(
        &self,
        sector: SectorId,
        side: FactorSide,
        tree: &FusionTreeKey,
    ) -> Result<(usize, &'a [usize]), OperationError> {
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::PlacementLookups);
        self.by_tree
            .get(&(sector, side, tree))
            .copied()
            .ok_or(OperationError::SpaceMismatch {
                message: match side {
                    FactorSide::Left => "factor codomain tree absent from the source matricization",
                    FactorSide::Right => "factor domain tree absent from the source matricization",
                },
            })
    }
}
