//! Unique tree-pair moves of a whole structure, computed from its tree rows.
//!
//! A Unique tree is fixed by its legs, and a bend reads only the tree whose
//! leg it moves (`duality_manipulations.jl:33-54`), so the bend factors and
//! the duals of moved legs belong to a tree, not to the tree pair. They are
//! computed once per arena row. A crossing depends on two leg sectors, so it
//! is asked for once per pair of them. A block is left with table reads, one
//! product per crossing and the search of its destination.

use super::*;

/// The Unique moves of one operation on the blocks of one split of `source`,
/// into the blocks of `destination`.
#[doc(hidden)]
pub struct UniqueBlockMoves<'a, R: MultiplicityFreeRigidSymbols> {
    operation: PreparedTreePairOperation<'a>,
    source: &'a LocallyValidatedFusionTreeBlockStructure<'a, 'a, R>,
    destination: &'a LocallyValidatedFusionTreeBlockStructure<'a, 'a, R>,
    orientation: FusionTreePairOrientation,
    /// `None` for an operation whose coefficient reads inner lines of the
    /// tree pair: each of its blocks moves in place.
    rows: Option<RowMoves<R::Scalar>>,
}

/// A leg of a source tree pair: its side (0 codomain, 1 domain) and its
/// position in that side's tree.
#[derive(Clone, Copy)]
struct SourceLeg {
    side: usize,
    leg: usize,
}

/// The rows of both structures, and the crossings between them.
struct RowMoves<S> {
    rank: usize,
    /// The source leg at each output leg, codomain then domain.
    output: SmallVec<[SourceLeg; 8]>,
    /// The inverted source pairs, earlier all-codomain axis first.
    crossings: SmallVec<[(SourceLeg, SourceLeg); 28]>,
    /// The side whose trees have the bends over, and per row of it their
    /// factors.
    bent_side: usize,
    over: Vec<Option<S>>,
    /// Per source row, `rank` wide: each leg as the output has it.
    legs: Vec<(SectorId, bool)>,
    /// Per source row, `rank` wide: the number of each leg's all-codomain
    /// sector in `table`; empty without crossings.
    numbers: Vec<usize>,
    table: CrossingTable<S>,
    /// Per destination row: the factors of the bends back.
    back: Vec<Option<S>>,
    /// The output legs of the current block.
    moved: (SmallVec<[SectorId; 8]>, SmallVec<[bool; 8]>),
}

/// `R(first, second)` of the numbered sectors, asked for once per ordered
/// pair that occurs.
struct CrossingTable<S> {
    /// Number 0 is the vacuum.
    sectors: Vec<SectorId>,
    /// `first * sectors.len() + second`; empty when there are more pairs of
    /// sectors than crossings to look up, so that the table is never larger
    /// than the work it replaces.
    values: Vec<Option<S>>,
}

impl<'a, R> UniqueBlockMoves<'a, R>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Clone + Mul<Output = R::Scalar>,
{
    /// `source` holds the pairs `operation` moves as `orientation` reads them.
    pub fn new(
        operation: PreparedTreePairOperation<'a>,
        source: &'a LocallyValidatedFusionTreeBlockStructure<'a, 'a, R>,
        destination: &'a LocallyValidatedFusionTreeBlockStructure<'a, 'a, R>,
        orientation: FusionTreePairOrientation,
    ) -> Result<Self, CoreError> {
        operation.validate_unique_rule(source.rule)?;
        let rows = operation
            .unique_row_axes(source.rule)
            .map(|axes| RowMoves::new(&operation, &axes, source, destination, orientation));
        Ok(Self {
            operation,
            source,
            destination,
            orientation,
            rows,
        })
    }

    /// The destination block of source block `index`, and its coefficient.
    /// `scratch` is written only for a block that moves in place.
    pub fn move_block(
        &mut self,
        index: usize,
        scratch: &mut UniqueTreePairScratch,
    ) -> Result<(usize, R::Scalar), CoreError> {
        let key = self.source.required_fusion_tree_pair_key(index)?;
        if let Some(rows) = &mut self.rows {
            let (codomain, domain) = match self.orientation {
                FusionTreePairOrientation::Direct => (key.codomain_tree(), key.domain_tree()),
                FusionTreePairOrientation::Adjoint => (key.domain_tree(), key.codomain_tree()),
            };
            self.operation
                .validate_source_split(codomain.uncoupled().len(), domain.uncoupled().len())?;
            let moved = rows.move_pair(
                self.source.rule,
                self.destination.structure().sector_structure(),
                self.operation.target_codomain_rank,
                [codomain.index, domain.index],
            )?;
            if let Some(moved) = moved {
                return Ok(moved);
            }
            // The in-place move below names the missing pair.
        }
        let adjoint;
        let key = match self.orientation {
            FusionTreePairOrientation::Direct => key,
            FusionTreePairOrientation::Adjoint => {
                adjoint = key.adjoint();
                &adjoint
            }
        };
        let coefficient = self.operation.execute_unique_rigid_proven_into(
            ValidatedFusionTreePair {
                rule: self.source.rule,
                key,
            },
            scratch,
        )?;
        let pair = scratch.pair_view();
        let destination = self
            .destination
            .structure()
            .find_block_index_by_fusion_tree_pair_view(pair)
            .ok_or_else(|| CoreError::MissingBlockKey {
                key: Box::new(BlockKey::FusionTree(pair.to_key())),
            })?;
        Ok((destination, coefficient))
    }
}

impl<S: CategoricalScalar + Clone + Mul<Output = S>> RowMoves<S> {
    /// `axes` is the source axis at each output position; axes are
    /// linearized: the codomain legs, then the domain legs reversed.
    fn new<R>(
        operation: &PreparedTreePairOperation<'_>,
        axes: &[usize],
        source: &LocallyValidatedFusionTreeBlockStructure<'_, '_, R>,
        destination: &LocallyValidatedFusionTreeBlockStructure<'_, '_, R>,
        orientation: FusionTreePairOrientation,
    ) -> Self
    where
        R: MultiplicityFreeRigidSymbols<Scalar = S>,
    {
        let rule = source.rule;
        let rank = axes.len();
        let (split, target) = (
            operation.source_codomain_rank,
            operation.target_codomain_rank,
        );
        let leg = |axis: usize| {
            if axis < split {
                SourceLeg { side: 0, leg: axis }
            } else {
                SourceLeg {
                    side: 1,
                    leg: rank - 1 - axis,
                }
            }
        };
        let crossings = (0..rank)
            .flat_map(|right| (0..right).map(move |left| (left, right)))
            .map(|(left, right)| (axes[right], axes[left]))
            .filter(|&(first, second)| first < second)
            .map(|(first, second)| (leg(first), leg(second)))
            .collect::<SmallVec<[_; 28]>>();
        let output = axes[..target]
            .iter()
            .chain(axes[target..].iter().rev())
            .map(|&axis| leg(axis))
            .collect::<SmallVec<[SourceLeg; 8]>>();
        // A braid bends every domain leg over and the output's domain legs
        // back; a repartition bends only the legs that change side.
        let braids = !crossings.is_empty();
        let (bent_side, bends) = if braids {
            (1, rank - split)
        } else if split > target {
            (0, split - target)
        } else {
            (1, target - split)
        };
        let structure = source.structure().sector_structure();
        let row_count = structure.tree_rows();
        let mut rows = Self {
            rank,
            output,
            crossings,
            bent_side,
            over: vec![None; row_count],
            legs: vec![(rule.vacuum(), false); row_count * rank],
            numbers: vec![0; if braids { row_count * rank } else { 0 }],
            table: CrossingTable {
                sectors: vec![rule.vacuum()],
                values: Vec::new(),
            },
            back: vec![None; destination.structure().sector_structure().tree_rows()],
            moved: Default::default(),
        };
        let Some(arena) = &structure.trees else {
            return rows;
        };
        let codomain_rows = arena.codomain_rows().unwrap_or(0);
        let mut sides = [0..codomain_rows, codomain_rows..row_count];
        if orientation == FusionTreePairOrientation::Adjoint {
            sides.swap(0, 1);
        }
        let mut number_of = FxHashMap::from_iter([(rule.vacuum(), 0)]);
        for (side, tree_rows) in sides.into_iter().enumerate() {
            let side_rank = if side == 0 { split } else { rank - split };
            for row in tree_rows {
                let tree = arena.view(row);
                // A row of a block of another split is in no pair moved here.
                if tree.uncoupled().len() != side_rank {
                    continue;
                }
                if side == bent_side {
                    rows.over[row] = Some(bent_legs(rule, tree, bends, |factor| {
                        if side == 0 {
                            factor
                        } else {
                            factor.conj()
                        }
                    }));
                }
                for (position, source) in rows.output.iter().enumerate() {
                    if source.side != side {
                        continue;
                    }
                    let slot = row * rank + source.leg;
                    let (sector, is_dual) =
                        (tree.uncoupled()[source.leg], tree.is_dual()[source.leg]);
                    rows.legs[slot] = if (position < target) == (side == 0) {
                        (sector, is_dual)
                    } else {
                        (rule.dual(sector), !is_dual)
                    };
                    if braids {
                        let all_codomain = if side == 0 { sector } else { rule.dual(sector) };
                        let sectors = &mut rows.table.sectors;
                        rows.numbers[slot] = *number_of.entry(all_codomain).or_insert_with(|| {
                            sectors.push(all_codomain);
                            sectors.len() - 1
                        });
                    }
                }
            }
        }
        let sectors = rows.table.sectors.len();
        let pairs = sectors.checked_mul(sectors);
        let blocks = source.structure().block_count();
        let crossed = blocks.checked_mul(rows.crossings.len());
        if let (Some(pairs), Some(crossed)) = (pairs, crossed) {
            if pairs <= crossed {
                rows.table.values = vec![None; pairs];
            }
        }
        rows
    }

    /// `None` when `destination` has no block for the moved pair.
    fn move_pair<R>(
        &mut self,
        rule: &R,
        destination: &SectorStructure,
        target: usize,
        rows: [usize; 2],
    ) -> Result<Option<(usize, S)>, CoreError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = S>,
    {
        let slot = |source: &SourceLeg| rows[source.side] * self.rank + source.leg;
        let (sectors, flags) = &mut self.moved;
        sectors.clear();
        flags.clear();
        for source in &self.output {
            let (sector, is_dual) = self.legs[slot(source)];
            sectors.push(sector);
            flags.push(is_dual);
        }
        let Some((block, row)) = destination.find_unique_tree_pair(
            (&sectors[..target], &flags[..target]),
            (&sectors[target..], &flags[target..]),
        ) else {
            return Ok(None);
        };

        let over = self.over[rows[self.bent_side]]
            .clone()
            .expect("the bends of every row of this split are known");
        if self.crossings.is_empty() {
            return Ok(Some((block, over)));
        }
        let mut braid = S::one();
        for (first, second) in &self.crossings {
            let (first, second) = (self.numbers[slot(first)], self.numbers[slot(second)]);
            // No unit crossing: see `unique_direct_braid`.
            if first != 0 && second != 0 {
                braid = braid * self.table.get(rule, first, second)?;
            }
        }
        let back = self.back[row].get_or_insert_with(|| {
            let tree = destination
                .trees
                .as_ref()
                .expect("a found block has a tree arena")
                .view(row);
            // Domain leg `leg` was the last codomain leg when it bent, dual
            // to what it is now, between the lines the domain had before and
            // after it joined.
            (0..tree.uncoupled().len()).fold(S::one(), |product, leg| {
                product
                    * mf_bend_coefficient(
                        rule,
                        rule.dual(tree.uncoupled()[leg]),
                        &BendLines {
                            coupled: prefix_line(rule, tree, leg),
                            left_coupled: prefix_line(rule, tree, leg + 1),
                            bent_is_dual: !tree.is_dual()[leg],
                        },
                    )
            })
        });
        Ok(Some((block, over * braid * back.clone())))
    }
}

impl<S: CategoricalScalar + Clone> CrossingTable<S> {
    /// `R(first, second)`, the pair in source order as in
    /// `unique_direct_braid`. Filled by the first block that needs the pair,
    /// so that a pair without one fusion channel fails the blocks that cross
    /// it and no other.
    fn get<R>(&mut self, rule: &R, first: usize, second: usize) -> Result<S, CoreError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = S>,
    {
        let mut value = self.values.get_mut(first * self.sectors.len() + second);
        if let Some(Some(known)) = &value {
            return Ok(known.clone());
        }
        let (first, second) = (self.sectors[first], self.sectors[second]);
        let coupled = only_fusion_channel(rule, first, second)?;
        let crossing = rule.r_symbol_scalar(first, second, coupled);
        if let Some(value) = &mut value {
            **value = Some(crossing.clone());
        }
        Ok(crossing)
    }
}

/// The bend factors of the last `count` legs of `tree`, last leg first, each
/// through `factor`.
fn bent_legs<R>(
    rule: &R,
    tree: FusionTreeRef<'_>,
    count: usize,
    factor: impl Fn(R::Scalar) -> R::Scalar,
) -> R::Scalar
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: Mul<Output = R::Scalar>,
{
    let rank = tree.uncoupled().len();
    (rank - count..rank)
        .rev()
        .fold(R::Scalar::one(), |product, leg| {
            product
                * factor(mf_bend_coefficient(
                    rule,
                    tree.uncoupled()[leg],
                    &BendLines {
                        coupled: prefix_line(rule, tree, leg + 1),
                        left_coupled: prefix_line(rule, tree, leg),
                        bent_is_dual: tree.is_dual()[leg],
                    },
                ))
        })
}

/// The sector the first `legs` legs of a validated `tree` couple to.
fn prefix_line<R: FusionRule>(rule: &R, tree: FusionTreeRef<'_>, legs: usize) -> SectorId {
    match legs {
        0 => rule.vacuum(),
        1 => tree.uncoupled()[0],
        _ if legs == tree.uncoupled().len() => tree.coupled(),
        _ => tree.innerlines()[legs - 2],
    }
}
