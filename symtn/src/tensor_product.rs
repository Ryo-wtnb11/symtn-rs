use std::collections::HashMap;

use symtn_core::{
    merge_fusion_trees_generic_checked, merge_fusion_trees_multiplicity_free, BlockKey,
    CanonicalUnitFusionRule, CategoricalScalar, CheckedFusionAlgebra, CheckedFusionSpaceError,
    CheckedGenericFusion, CheckedGenericRigidSymbols, CheckedGenericStructureError,
    CheckedGenericSymbolError, CoreError, FusionProductSpace, FusionTreeHomSpace,
    FusionTreePairKey, MultiplicityFreeRigidSymbols, MultiplicityIndex, RuleIdentity,
};
use symtn_matrixalgebra::SectorSpectrum;
use symtn_operations::TreeTransformBlock;
use symtn_tensors::{
    BoundDynamicFusionMapSpace, BoundDynamicTensorRef, RecouplingCoefficientAction,
    TreeTransformOperation, TreeTransformOperationKind, TreeTransformRuleCacheKey,
    TreeTransformStructure,
};

use crate::error::Error;
use crate::typed::ScalarOps;

/// Reports a broken internal invariant (a symtn bug, not a misuse) as
/// [`Error::Internal`].
pub(crate) fn internal_layout_error(what: &'static str) -> Error {
    Error::Internal(what)
}

/// Error from fallible checked-Generic tensor-product execution.
///
/// Provider failures and malformed F arrays remain distinct from local tensor
/// layout failures. Tensor product is not a tree-transform plan, so this type
/// deliberately does not reuse `CheckedGenericPlanError`.
#[derive(Debug)]
pub enum CheckedGenericTensorProductError<E> {
    /// The checked provider rejected an algebra or coefficient query.
    Provider(E),
    /// A returned F array did not have the shape fixed by its sectors.
    SymbolShape {
        /// The malformed categorical symbol.
        symbol: &'static str,
        /// Shape required by the fusion multiplicities.
        expected: Vec<usize>,
        /// Shape returned by the provider.
        actual: Vec<usize>,
    },
    /// A provider-independent categorical invariant failed.
    Core(CoreError),
    /// A local tensor layout or payload invariant failed.
    Operation(symtn_tensors::OperationError),
}

impl<E> From<CoreError> for CheckedGenericTensorProductError<E> {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl<E> From<symtn_tensors::OperationError> for CheckedGenericTensorProductError<E> {
    fn from(error: symtn_tensors::OperationError) -> Self {
        Self::Operation(error)
    }
}

impl<E> From<CheckedGenericStructureError<E>> for CheckedGenericTensorProductError<E> {
    fn from(error: CheckedGenericStructureError<E>) -> Self {
        match error {
            CheckedGenericStructureError::Provider(error) => Self::Provider(error),
            CheckedGenericStructureError::Core(error) => Self::Core(error),
        }
    }
}

impl<E: core::fmt::Display> core::fmt::Display for CheckedGenericTensorProductError<E> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Provider(_) => formatter.write_str("fusion provider failed"),
            Self::SymbolShape {
                symbol,
                expected,
                actual,
            } => write!(
                formatter,
                "{symbol} shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::Core(_) => formatter.write_str("invalid tensor structure"),
            Self::Operation(_) => formatter.write_str("tensor operation failed"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for CheckedGenericTensorProductError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Provider(error) => Some(error),
            Self::Core(error) => Some(error),
            Self::Operation(error) => Some(error),
            Self::SymbolShape { .. } => None,
        }
    }
}

fn map_checked_tensor_product_symbol_error<E>(
    error: CheckedGenericSymbolError<E>,
) -> CheckedGenericTensorProductError<E> {
    match error {
        CheckedGenericSymbolError::Provider(error) => {
            CheckedGenericTensorProductError::Provider(error)
        }
        CheckedGenericSymbolError::Shape {
            symbol,
            expected,
            actual,
        } => CheckedGenericTensorProductError::SymbolShape {
            symbol,
            expected,
            actual,
        },
        CheckedGenericSymbolError::Core(error) => CheckedGenericTensorProductError::Core(error),
    }
}

/// Whether `operation` on a tensor of these ranks is the rank-(1,1) leg swap
/// (TensorKit `permute`/`transpose` of a `DiagonalTensorMap`,
/// `src/tensors/diagonal.jl:215-273`) whose compact result [`bond_spectrum`]
/// reads.
pub(crate) fn is_rank_one_diagonal_swap(
    codomain_rank: usize,
    domain_rank: usize,
    operation: &TreeTransformOperation,
) -> bool {
    codomain_rank == 1
        && domain_rank == 1
        && operation.codomain_permutation() == [1]
        && operation.domain_permutation() == [0]
        && matches!(
            operation.kind(),
            TreeTransformOperationKind::Permute | TreeTransformOperationKind::Transpose
        )
}

/// Whether `operation` is the rank-(1,1) braid whose dense result
/// [`bond_spectrum`] lets the compact arm read from the spectrum.
pub(crate) fn is_rank_one_diagonal_braid(
    codomain_rank: usize,
    domain_rank: usize,
    operation: &TreeTransformOperation,
) -> bool {
    codomain_rank == 1
        && domain_rank == 1
        && operation.kind() == TreeTransformOperationKind::Braid
        && operation.codomain_permutation() == [1]
        && operation.domain_permutation() == [0]
}

/// The non-empty block at `offset` in a structure whose block offsets never
/// decrease. Empty blocks may share that offset; at most one non-empty block
/// owns it, because destination storage is injective.
fn nonempty_block_at_sorted_offset(
    structure: &symtn_core::BlockStructure,
    offset: usize,
) -> Option<usize> {
    let (mut low, mut high) = (0, structure.block_count());
    while low < high {
        let middle = low + (high - low) / 2;
        if structure.block(middle).ok()?.offset() < offset {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    (low..structure.block_count())
        .map_while(|index| {
            let block = structure.block(index).ok()?;
            (block.offset() == offset).then_some((index, block))
        })
        .find(|(_, block)| block.shape().iter().product::<usize>() != 0)
        .map(|(index, _)| index)
}

/// The compact spectrum carried through a resolved rank-(1,1) transform, or
/// `None` unless `compiled` proves a one-to-one, single-term map between all
/// square bond blocks with equal shapes. Each destination entry is its source
/// entry scaled by the same compiled coefficient, through the same
/// [`RecouplingCoefficientAction::scale_by_coefficient`], that dense replay of
/// this structure applies, so the result is the dense route's diagonal by
/// construction. With `require_representable`, a coefficient that is not a
/// finite non-zero value of `D` also declines, so the dense replay's
/// off-diagonal `0 · c` products (NaN for an infinite `c`) are kept.
///
/// The output is in destination block order, which is the compact payload
/// order of the destination space.
pub(crate) fn bond_spectrum<C, D>(
    sources: &symtn_core::BlockStructure,
    destinations: &symtn_core::BlockStructure,
    compiled: &TreeTransformStructure<C>,
    spectrum: &[SectorSpectrum<D>],
    require_representable: bool,
) -> Option<Vec<SectorSpectrum<D>>>
where
    C: Copy,
    D: ScalarOps + RecouplingCoefficientAction<C>,
{
    if sources.block_count() != spectrum.len()
        || sources.block_count() != destinations.block_count()
        || compiled.blocks().len() != sources.block_count()
    {
        return None;
    }
    // A compact bond has one physical block per spectrum entry in sector order.
    // Check that correspondence before using compiled layout offsets as identities.
    for (index, entry) in spectrum.iter().enumerate() {
        let source_block = sources.block(index).ok()?;
        let source_pair = source_block.key().as_fusion_tree_pair()?;
        let [rows, columns] = source_block.shape() else {
            return None;
        };
        if source_pair.codomain_tree().coupled() != entry.sector
            || rows != columns
            || entry.values.len() != *rows
        {
            return None;
        }
    }
    let mut source_offsets = None;
    let mut seen_source = smallvec::SmallVec::<[bool; 16]>::from_elem(false, sources.block_count());
    let mut seen_destination =
        smallvec::SmallVec::<[bool; 16]>::from_elem(false, destinations.block_count());
    let mut writes = smallvec::SmallVec::<[(usize, usize, C); 16]>::new();
    let layouts = compiled.layouts();
    for prepared in compiled.blocks() {
        let TreeTransformBlock::Single {
            dst_layout,
            src_layout,
            coefficient,
        } = prepared
        else {
            return None;
        };
        let src = layouts.entry(*src_layout);
        let dst = layouts.entry(*dst_layout);
        // Single layouts are inserted as destination/source pairs before the
        // replay blocks are weight-sorted. Check that this pair's source is
        // the compact spectrum ordinal; only unusual ordering needs a map.
        let ordinal = src_layout
            .checked_sub(1)
            .filter(|_| src_layout % 2 == 1 && dst_layout.checked_add(1) == Some(*src_layout))
            .map(|index| index / 2)
            .filter(|&index| index < sources.block_count())
            .filter(|&index| {
                sources
                    .block(index)
                    .ok()
                    .and_then(|block| isize::try_from(block.offset()).ok())
                    == Some(src.offset)
            });
        let source_index = if let Some(ordinal) = ordinal {
            ordinal
        } else {
            let offsets = source_offsets.get_or_insert_with(|| {
                (0..sources.block_count())
                    .filter_map(|index| {
                        let block = sources.block(index).ok()?;
                        Some((isize::try_from(block.offset()).ok()?, index))
                    })
                    .collect::<HashMap<_, _>>()
            });
            if offsets.len() != sources.block_count() {
                return None;
            }
            *offsets.get(&src.offset)?
        };
        if std::mem::replace(&mut seen_source[source_index], true) {
            return None;
        }
        let source_block = sources.block(source_index).ok()?;
        let [rows, cols] = source_block.shape() else {
            return None;
        };
        // Zero degeneracy is an absent sector, so a bond block is never
        // empty; an empty one is not a bond and has no offset identity.
        if src.element_count != rows.checked_mul(*cols)?
            || dst.element_count != src.element_count
            || dst.element_count == 0
        {
            return None;
        }
        let coefficient = compiled.single_coefficient(*coefficient)?;
        if require_representable {
            let converted = D::coefficient_as_data(coefficient);
            if converted == D::from_real(0.0) || !converted.abs_value().is_finite() {
                return None;
            }
        }
        // The destination block's geometry comes from the destination
        // structure, not the compiled table: a completed transform retains only
        // its normalized replay roles, whose axis order and rank need not be
        // the block's. A non-empty block is identified by its offset, because
        // compilation rejects aliased destinations.
        //
        // Why the source-axis order needs no proof here: the compiled Single
        // maps a square source block onto a destination block of the same
        // shape, either identically or transposed, and both fix a diagonal.
        let destination_index = destinations
            .block(source_index)
            .ok()
            .filter(|block| isize::try_from(block.offset()).ok() == Some(dst.offset))
            .map(|_| source_index);
        let destination_index = if let Some(index) = destination_index {
            index
        } else {
            // A braid or swap sends sector c to its dual, which sits at
            // another ordinal whenever the sector set is not self-dual, so
            // this path is common. The destination is canonical, so its
            // blocks are in offset order and a binary search finds the block
            // without allocating.
            nonempty_block_at_sorted_offset(destinations, usize::try_from(dst.offset).ok()?)?
        };
        if std::mem::replace(&mut seen_destination[destination_index], true)
            || destinations.block(destination_index).ok()?.shape() != source_block.shape()
        {
            return None;
        }
        writes.push((destination_index, source_index, coefficient));
    }
    if seen_source.iter().any(|&covered| !covered) {
        return None;
    }
    writes.sort_unstable_by_key(|&(destination_index, ..)| destination_index);
    writes
        .into_iter()
        .map(|(destination_index, source_index, coefficient)| {
            let destination = destinations.block(destination_index).ok()?;
            Some(SectorSpectrum {
                sector: destination
                    .key()
                    .as_fusion_tree_pair()?
                    .codomain_tree()
                    .coupled(),
                values: spectrum[source_index]
                    .values
                    .iter()
                    .map(|&value| value.scale_by_coefficient(coefficient))
                    .collect(),
            })
        })
        .collect()
}

/// TensorKit tensor product: merge codomain trees with codomain trees and
/// domain trees with domain trees, without crossing either pair of legs.
pub(crate) fn tensorproduct_owned_multiplicity_free<R, D, C>(
    lhs: BoundDynamicTensorRef<'_, R, D>,
    rhs: BoundDynamicTensorRef<'_, R, D>,
) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), symtn_tensors::OperationError>
where
    R: MultiplicityFreeRigidSymbols<Scalar = C>
        + CheckedFusionAlgebra
        + CanonicalUnitFusionRule
        + TreeTransformRuleCacheKey<Key = RuleIdentity>,
    C: CategoricalScalar,
    D: ScalarOps + RecouplingCoefficientAction<C>,
{
    let rule = lhs.space().provider();
    if rule.rule_identity() != rhs.space().provider().rule_identity() {
        return Err(symtn_tensors::OperationError::Core(
            CoreError::FusionRuleMismatch {
                expected: rule.rule_identity(),
                actual: rhs.space().provider().rule_identity(),
            },
        ));
    }
    let lhs_hom = lhs.space().space().homspace();
    let rhs_hom = rhs.space().space().homspace();
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new(
            lhs_hom
                .codomain()
                .legs()
                .iter()
                .chain(rhs_hom.codomain().legs())
                .cloned(),
        ),
        FusionProductSpace::new(
            lhs_hom
                .domain()
                .legs()
                .iter()
                .chain(rhs_hom.domain().legs())
                .cloned(),
        ),
    );
    let prepared_destination = homspace
        .prepare_fusion_tree_layout_checked(rule)
        .map_err(|error| symtn_tensors::OperationError::FusionAlgebra(Box::new(error)))?;
    let destination_indices = prepared_destination
        .keys()
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, key)| (key, index))
        .collect::<HashMap<_, _>>();

    struct Contribution<C> {
        lhs: usize,
        rhs: usize,
        destination: usize,
        coefficient: C,
    }
    let lhs_structure = lhs.space().space().structure();
    let rhs_structure = rhs.space().space().structure();
    let mut contributions = Vec::new();
    for lhs_index in 0..lhs_structure.block_count() {
        let BlockKey::FusionTree(lhs_key) = lhs_structure.block(lhs_index)?.key() else {
            return Err(symtn_tensors::OperationError::ExpectedFusionTreeBlock {
                tensor: "lhs",
                index: lhs_index,
            });
        };
        for rhs_index in 0..rhs_structure.block_count() {
            let BlockKey::FusionTree(rhs_key) = rhs_structure.block(rhs_index)?.key() else {
                return Err(symtn_tensors::OperationError::ExpectedFusionTreeBlock {
                    tensor: "rhs",
                    index: rhs_index,
                });
            };
            for coupled in rule
                .try_fusion_channels(
                    lhs_key.codomain_tree().coupled(),
                    rhs_key.codomain_tree().coupled(),
                )
                .map_err(|error| symtn_tensors::OperationError::FusionAlgebra(Box::new(error)))?
            {
                let codomain = merge_fusion_trees_multiplicity_free(
                    rule,
                    lhs_key.codomain_tree(),
                    rhs_key.codomain_tree(),
                    coupled,
                )
                .map_err(tensor_product_checked_error)?;
                let domain = merge_fusion_trees_multiplicity_free(
                    rule,
                    lhs_key.domain_tree(),
                    rhs_key.domain_tree(),
                    coupled,
                )
                .map_err(tensor_product_checked_error)?;
                for (codomain, codomain_coefficient) in &codomain {
                    for (domain, domain_coefficient) in &domain {
                        let key = FusionTreePairKey::pair(codomain.clone(), domain.clone());
                        let destination_index =
                            destination_indices.get(&key).copied().ok_or_else(|| {
                                symtn_tensors::OperationError::MissingBlockKey {
                                    key: Box::new(BlockKey::FusionTree(key)),
                                }
                            })?;
                        contributions.push(Contribution {
                            lhs: lhs_index,
                            rhs: rhs_index,
                            destination: destination_index,
                            coefficient: codomain_coefficient.clone() * domain_coefficient.conj(),
                        });
                    }
                }
            }
        }
    }

    // Checked provider work and exact destination-key validation precede
    // destination admission. Only deterministic prepared-key replay remains.
    let destination = lhs.space().derive_from_final_homspace(homspace)?;
    let dst_structure = destination.space().structure();
    if dst_structure.block_count() != prepared_destination.keys().len()
        || prepared_destination
            .keys()
            .iter()
            .enumerate()
            .any(|(index, key)| {
                dst_structure.find_block_index_by_fusion_tree_pair(key) != Some(index)
            })
    {
        return Err(symtn_tensors::OperationError::Internal {
            message: "prepared tensor-product keys disagree with the derived destination",
        });
    }

    // Multiple recoupling paths deliberately accumulate below.
    let mut data = vec![D::from_real(0.0); destination.space().required_len()?];
    let lhs_nout = lhs.space().space().nout();
    let rhs_nout = rhs.space().space().nout();
    for contribution in contributions {
        let lhs_block = lhs_structure.block(contribution.lhs)?;
        let rhs_block = rhs_structure.block(contribution.rhs)?;
        let dst_block = dst_structure.block(contribution.destination)?;
        scatter_tensor_product_block(
            lhs.data(),
            lhs_block,
            lhs_nout,
            rhs.data(),
            rhs_block,
            rhs_nout,
            &mut data,
            dst_block,
            contribution.coefficient,
        )?;
    }
    Ok((destination, data))
}

type CheckedGenericTensorProductResult<R, D> = Result<
    (BoundDynamicFusionMapSpace<R>, Vec<D>),
    CheckedGenericTensorProductError<<R as CheckedGenericFusion>::Error>,
>;

fn validate_tensor_product_source_structure<E>(
    tensor: &'static str,
    structure: &symtn_core::BlockStructure,
) -> Result<(), CheckedGenericTensorProductError<E>> {
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let BlockKey::FusionTree(key) = block.key() else {
            return Err(
                symtn_tensors::OperationError::ExpectedFusionTreeBlock { tensor, index }.into(),
            );
        };
        if block.shape().len() != structure.rank() || block.strides().len() != structure.rank() {
            return Err(CoreError::StructureRankMismatch {
                expected: structure.rank(),
                actual: block.shape().len(),
            }
            .into());
        }
        let key_rank = key.codomain_tree().uncoupled().len() + key.domain_tree().uncoupled().len();
        if key_rank != structure.rank() {
            return Err(CoreError::StructureRankMismatch {
                expected: structure.rank(),
                actual: key_rank,
            }
            .into());
        }
        for tree in [key.codomain_tree(), key.domain_tree()] {
            let rank = tree.uncoupled().len();
            if tree.is_dual().len() != rank
                || tree.innerlines().len() != rank.saturating_sub(2)
                || tree.vertices().len() != rank.saturating_sub(1)
            {
                return Err(CoreError::MalformedFusionTree {
                    message: "tensor-product source fusion-tree arrays have inconsistent lengths",
                }
                .into());
            }
        }
        if key.codomain_tree().coupled() != key.domain_tree().coupled() {
            return Err(CoreError::MalformedFusionTree {
                message: "tensor-product source tree pair has mismatched coupled sectors",
            }
            .into());
        }
    }
    Ok(())
}

fn validate_tensor_product_source_structures<E>(
    lhs: &symtn_core::BlockStructure,
    rhs: &symtn_core::BlockStructure,
) -> Result<(), CheckedGenericTensorProductError<E>> {
    validate_tensor_product_source_structure("lhs", lhs)?;
    validate_tensor_product_source_structure("rhs", rhs)
}

pub(crate) fn tensorproduct_owned_checked_generic<R, D>(
    lhs_space: &BoundDynamicFusionMapSpace<R>,
    lhs_data: &[D],
    rhs_space: &BoundDynamicFusionMapSpace<R>,
    rhs_data: &[D],
) -> CheckedGenericTensorProductResult<R, D>
where
    R: CheckedGenericRigidSymbols<Scalar = f64>,
    D: ScalarOps,
{
    let rule = symtn_tensors::admit_checked_generic_pair(lhs_space, rhs_space)?;

    // Local storage validation is deliberately after identity/style rejection
    // and before any provider enumeration or symbol query.
    let lhs = BoundDynamicTensorRef::try_new(lhs_space, lhs_data)?;
    let rhs = BoundDynamicTensorRef::try_new(rhs_space, rhs_data)?;
    let lhs_structure = lhs.space().space().structure();
    let rhs_structure = rhs.space().space().structure();
    validate_tensor_product_source_structures::<R::Error>(lhs_structure, rhs_structure)?;
    let lhs_hom = lhs.space().space().homspace();
    let rhs_hom = rhs.space().space().homspace();
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new(
            lhs_hom
                .codomain()
                .legs()
                .iter()
                .chain(rhs_hom.codomain().legs())
                .cloned(),
        ),
        FusionProductSpace::new(
            lhs_hom
                .domain()
                .legs()
                .iter()
                .chain(rhs_hom.domain().legs())
                .cloned(),
        ),
    );
    let prepared = lhs
        .space()
        .prepare_final_homspace_generic_with_checked(rule, homspace)?;
    let destination_indices = (0..prepared.structure().block_count())
        .map(|index| {
            let block = prepared.structure().block(index)?;
            let BlockKey::FusionTree(key) = block.key() else {
                return Err(symtn_tensors::OperationError::ExpectedFusionTreeBlock {
                    tensor: "tensor-product destination",
                    index,
                });
            };
            Ok((key.clone(), index))
        })
        .collect::<Result<HashMap<_, _>, symtn_tensors::OperationError>>()?;

    struct Contribution {
        lhs: usize,
        rhs: usize,
        destination: usize,
        coefficient: f64,
    }
    let mut contributions = Vec::new();
    for lhs_index in 0..lhs_structure.block_count() {
        let BlockKey::FusionTree(lhs_key) = lhs_structure.block(lhs_index)?.key() else {
            return Err(symtn_tensors::OperationError::ExpectedFusionTreeBlock {
                tensor: "lhs",
                index: lhs_index,
            }
            .into());
        };
        for rhs_index in 0..rhs_structure.block_count() {
            let BlockKey::FusionTree(rhs_key) = rhs_structure.block(rhs_index)?.key() else {
                return Err(symtn_tensors::OperationError::ExpectedFusionTreeBlock {
                    tensor: "rhs",
                    index: rhs_index,
                }
                .into());
            };
            let left_root = lhs_key.codomain_tree().coupled();
            let right_root = rhs_key.codomain_tree().coupled();
            let channels = rule
                .try_fusion_channels(left_root, right_root)
                .map_err(CheckedGenericTensorProductError::Provider)?;
            for coupled in channels {
                let multiplicity = rule
                    .try_nsymbol(left_root, right_root, coupled)
                    .map_err(CheckedGenericTensorProductError::Provider)?;
                for mu in 1..=multiplicity {
                    let mu = MultiplicityIndex::new(mu).ok_or(
                        symtn_tensors::OperationError::InvalidArgument {
                            message: "invalid Generic root multiplicity",
                        },
                    )?;
                    let codomain = merge_fusion_trees_generic_checked(
                        rule,
                        lhs_key.codomain_tree(),
                        rhs_key.codomain_tree(),
                        coupled,
                        mu,
                    )
                    .map_err(map_checked_tensor_product_symbol_error)?;
                    let domain = merge_fusion_trees_generic_checked(
                        rule,
                        lhs_key.domain_tree(),
                        rhs_key.domain_tree(),
                        coupled,
                        mu,
                    )
                    .map_err(map_checked_tensor_product_symbol_error)?;
                    for (codomain, codomain_coefficient) in &codomain {
                        for (domain, domain_coefficient) in &domain {
                            let key = FusionTreePairKey::pair(codomain.clone(), domain.clone());
                            let destination =
                                destination_indices.get(&key).copied().ok_or_else(|| {
                                    symtn_tensors::OperationError::MissingBlockKey {
                                        key: Box::new(BlockKey::FusionTree(key)),
                                    }
                                })?;
                            contributions.push(Contribution {
                                lhs: lhs_index,
                                rhs: rhs_index,
                                destination,
                                coefficient: *codomain_coefficient * domain_coefficient.conj(),
                            });
                        }
                    }
                }
            }
        }
    }

    // All provider and F-array work is complete before payload allocation.
    // Scatter targets the staged structure; publishing the bound destination
    // is the final operation below.
    let mut data = vec![D::from_real(0.0); prepared.required_len()];
    #[cfg(test)]
    if crate::typed::probe::fires(crate::typed::probe::Fault::TensorProductScatter) {
        return Err(symtn_tensors::OperationError::Internal {
            message: "forced late tensor-product scatter failure",
        }
        .into());
    }
    let lhs_nout = lhs.space().space().nout();
    let rhs_nout = rhs.space().space().nout();
    for contribution in contributions {
        scatter_tensor_product_block(
            lhs.data(),
            lhs_structure.block(contribution.lhs)?,
            lhs_nout,
            rhs.data(),
            rhs_structure.block(contribution.rhs)?,
            rhs_nout,
            &mut data,
            prepared.structure().block(contribution.destination)?,
            contribution.coefficient,
        )?;
    }
    let destination = lhs
        .space()
        .commit_final_homspace_generic_bound_checked(prepared)?;
    #[cfg(test)]
    crate::typed::probe::hit(crate::typed::probe::Event::TensorProductCommit);
    Ok((destination, data))
}

fn tensor_product_checked_error(error: CheckedFusionSpaceError) -> symtn_tensors::OperationError {
    match error {
        CheckedFusionSpaceError::Core(error) => symtn_tensors::OperationError::Core(*error),
        CheckedFusionSpaceError::FusionAlgebra(error) => {
            symtn_tensors::OperationError::FusionAlgebra(error)
        }
        _ => symtn_tensors::OperationError::InvalidArgument {
            message: "unknown checked fusion-tree merge error",
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_tensor_product_block<D, C>(
    lhs_data: &[D],
    lhs: symtn_core::BlockRef<'_>,
    lhs_nout: usize,
    rhs_data: &[D],
    rhs: symtn_core::BlockRef<'_>,
    rhs_nout: usize,
    destination_data: &mut [D],
    destination: symtn_core::BlockRef<'_>,
    coefficient: C,
) -> Result<(), symtn_tensors::OperationError>
where
    D: ScalarOps + RecouplingCoefficientAction<C>,
    C: Clone,
{
    if !destination
        .shape()
        .iter()
        .copied()
        .eq(lhs.shape()[..lhs_nout]
            .iter()
            .chain(&rhs.shape()[..rhs_nout])
            .chain(&lhs.shape()[lhs_nout..])
            .chain(&rhs.shape()[rhs_nout..])
            .copied())
    {
        return Err(symtn_tensors::OperationError::Internal {
            message: "tensor-product destination block shape disagrees with its operands",
        });
    }

    let lhs_count = lhs.element_count()?;
    let rhs_count = rhs.element_count()?;
    let mut lhs_coordinates = vec![0; lhs.shape().len()];
    let mut rhs_coordinates = vec![0; rhs.shape().len()];
    for _ in 0..lhs_count {
        let lhs_position = block_position(lhs.offset(), lhs.strides(), &lhs_coordinates);
        rhs_coordinates.fill(0);
        for _ in 0..rhs_count {
            let rhs_position = block_position(rhs.offset(), rhs.strides(), &rhs_coordinates);
            let destination_position = destination.offset()
                + lhs_coordinates[..lhs_nout]
                    .iter()
                    .zip(&destination.strides()[..lhs_nout])
                    .map(|(&index, &stride)| index * stride)
                    .sum::<usize>()
                + rhs_coordinates[..rhs_nout]
                    .iter()
                    .zip(&destination.strides()[lhs_nout..lhs_nout + rhs_nout])
                    .map(|(&index, &stride)| index * stride)
                    .sum::<usize>()
                + lhs_coordinates[lhs_nout..]
                    .iter()
                    .zip(
                        &destination.strides()[lhs_nout + rhs_nout
                            ..lhs_nout + rhs_nout + lhs.shape().len() - lhs_nout],
                    )
                    .map(|(&index, &stride)| index * stride)
                    .sum::<usize>()
                + rhs_coordinates[rhs_nout..]
                    .iter()
                    .zip(
                        &destination.strides()
                            [lhs_nout + rhs_nout + lhs.shape().len() - lhs_nout..],
                    )
                    .map(|(&index, &stride)| index * stride)
                    .sum::<usize>();
            let value = (lhs_data[lhs_position] * rhs_data[rhs_position])
                .scale_by_coefficient(coefficient.clone());
            destination_data[destination_position] = destination_data[destination_position] + value;
            increment_coordinates(&mut rhs_coordinates, rhs.shape());
        }
        increment_coordinates(&mut lhs_coordinates, lhs.shape());
    }
    Ok(())
}

fn block_position(offset: usize, strides: &[usize], coordinates: &[usize]) -> usize {
    offset
        + coordinates
            .iter()
            .zip(strides)
            .map(|(&index, &stride)| index * stride)
            .sum::<usize>()
}

fn increment_coordinates(coordinates: &mut [usize], shape: &[usize]) {
    for (coordinate, &extent) in coordinates.iter_mut().zip(shape) {
        *coordinate += 1;
        if *coordinate < extent {
            return;
        }
        *coordinate = 0;
    }
}

/// Categorical composition (TensorKit `A * B` / `mul!`) of two owned
/// multiplicity-free operands.
///
#[cfg(test)]
mod tests;
