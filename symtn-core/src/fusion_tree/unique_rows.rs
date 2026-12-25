//! Unique tree-pair moves of a whole structure, computed from its tree rows.
//!
//! A Unique tree is fixed by its legs, and a bend reads only the tree whose
//! leg it moves (`duality_manipulations.jl:33-54`), so the bend factors and
//! the duals of moved legs belong to a tree, not to the tree pair. They are
//! computed once per arena row; a block is left with its crossings and the
//! search of its destination.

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

/// Axes are linearized: the codomain legs, then the domain legs reversed.
struct RowMoves<S> {
    /// The source axis at each output position.
    axes: SmallVec<[usize; 8]>,
    /// The inverted source pairs, earlier axis first.
    crossings: SmallVec<[(usize, usize); 28]>,
    source: Vec<Option<S>>,
    /// Per source row, `axes.len()` wide: the dual of each leg that bends,
    /// and the leg itself where it keeps its side.
    duals: Vec<SectorId>,
    destination: Vec<Option<S>>,
    /// The all-codomain legs of the current block, and its output legs.
    legs: SmallVec<[(SectorId, bool); 8]>,
    moved: (SmallVec<[SectorId; 8]>, SmallVec<[bool; 8]>),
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
        let rows = operation.unique_row_axes(source.rule).map(|axes| {
            let rank = axes.len();
            let crossings = (0..rank)
                .flat_map(|right| (0..right).map(move |left| (left, right)))
                .map(|(left, right)| (axes[right], axes[left]))
                .filter(|&(first, second)| first < second)
                .collect();
            let source_rows = source.structure().sector_structure().tree_rows();
            RowMoves {
                axes,
                crossings,
                source: vec![None; source_rows],
                duals: vec![source.rule.vacuum(); source_rows * rank],
                destination: vec![None; destination.structure().sector_structure().tree_rows()],
                legs: SmallVec::new(),
                moved: Default::default(),
            }
        });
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
            let target = self.operation.target_codomain_rank;
            let moved = rows.move_pair(
                self.source.rule,
                self.destination.structure().sector_structure(),
                target,
                codomain,
                domain,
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
    /// `None` when `destination` has no block for the moved pair.
    fn move_pair<R>(
        &mut self,
        rule: &R,
        destination: &SectorStructure,
        target: usize,
        codomain: &FusionTreeKey,
        domain: &FusionTreeKey,
    ) -> Result<Option<(usize, S)>, CoreError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = S>,
    {
        let rank = self.axes.len();
        let split = codomain.uncoupled().len();
        let braids = !self.crossings.is_empty();
        // A braid bends every domain leg over and the output's domain legs
        // back; a repartition bends only the legs that change side.
        let (right_bends, left_bends) = if braids {
            (0, rank - split)
        } else {
            (split.saturating_sub(target), target.saturating_sub(split))
        };
        if self.source[codomain.index].is_none() {
            let duals = &mut self.duals[codomain.index * rank..][..split];
            duals.copy_from_slice(codomain.uncoupled());
            for &axis in &self.axes[target..] {
                if axis < split {
                    duals[axis] = rule.dual(duals[axis]);
                }
            }
            self.source[codomain.index] =
                Some(bent_legs(rule, codomain.as_view(), right_bends, |factor| {
                    factor
                }));
        }
        if self.source[domain.index].is_none() {
            let duals = &mut self.duals[domain.index * rank..][..rank - split];
            duals.copy_from_slice(domain.uncoupled());
            for dual in duals.iter_mut().rev().take(left_bends) {
                *dual = rule.dual(*dual);
            }
            self.source[domain.index] =
                Some(bent_legs(rule, domain.as_view(), left_bends, |factor| {
                    factor.conj()
                }));
        }

        self.legs.clear();
        self.legs.extend(
            codomain
                .uncoupled()
                .iter()
                .copied()
                .zip(codomain.is_dual().iter().copied()),
        );
        let duals = &self.duals[domain.index * rank..][..rank - split];
        self.legs.extend(
            duals
                .iter()
                .zip(domain.is_dual())
                .rev()
                .map(|(&dual, &is_dual)| (dual, !is_dual)),
        );
        let (sectors, flags) = &mut self.moved;
        sectors.clear();
        flags.clear();
        for &axis in &self.axes[..target] {
            sectors.push(self.legs[axis].0);
            flags.push(self.legs[axis].1);
        }
        for &axis in self.axes[target..].iter().rev() {
            sectors.push(if axis < split {
                self.duals[codomain.index * rank + axis]
            } else {
                domain.uncoupled()[rank - 1 - axis]
            });
            flags.push(!self.legs[axis].1);
        }
        let Some((block, row)) = destination.find_unique_tree_pair(
            (&sectors[..target], &flags[..target]),
            (&sectors[target..], &flags[target..]),
        ) else {
            return Ok(None);
        };

        let filled = "the rows of this block were filled above";
        if !braids {
            let row = if right_bends > 0 { codomain } else { domain };
            return Ok(Some((block, self.source[row.index].clone().expect(filled))));
        }
        let mut braid = S::one();
        for &(first, second) in &self.crossings {
            // `R(first, second)` in source order, and no unit crossing: see
            // `unique_direct_braid`.
            let (first, second) = (self.legs[first].0, self.legs[second].0);
            if first == rule.vacuum() || second == rule.vacuum() {
                continue;
            }
            let coupled = only_fusion_channel(rule, first, second)?;
            braid = braid * rule.r_symbol_scalar(first, second, coupled);
        }
        let back = self.destination[row].get_or_insert_with(|| {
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
        let over = self.source[domain.index].clone().expect(filled);
        Ok(Some((block, over * braid * back.clone())))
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
