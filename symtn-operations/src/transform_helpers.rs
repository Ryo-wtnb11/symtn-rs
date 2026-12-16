use rustc_hash::FxHashSet;
use symtn_core::{FusionTreeGroupKey, FusionTreePairKey};

pub(crate) fn fusion_tree_pair_matches_group(
    key: &FusionTreePairKey,
    group: &FusionTreeGroupKey,
) -> bool {
    key.codomain_uncoupled() == group.codomain_uncoupled()
        && key.domain_uncoupled() == group.domain_uncoupled()
        && key.codomain_is_dual() == group.codomain_is_dual()
        && key.domain_is_dual() == group.domain_is_dual()
}

pub(crate) fn fusion_tree_pairs_share_group(
    lhs: &FusionTreePairKey,
    rhs: &FusionTreePairKey,
) -> bool {
    lhs.codomain_uncoupled() == rhs.codomain_uncoupled()
        && lhs.domain_uncoupled() == rhs.domain_uncoupled()
        && lhs.codomain_is_dual() == rhs.codomain_is_dual()
        && lhs.domain_is_dual() == rhs.domain_is_dual()
}

pub(crate) fn duplicate_fusion_tree_pair_indices(
    first: &[FusionTreePairKey],
    second: &[FusionTreePairKey],
) -> (Option<usize>, Option<usize>) {
    let capacity = first.len().max(second.len());
    let mut seen = FxHashSet::with_capacity_and_hasher(capacity, Default::default());
    let first_duplicate = first.iter().position(|key| !seen.insert(key));
    seen.clear();
    let second_duplicate = second.iter().position(|key| !seen.insert(key));
    (first_duplicate, second_duplicate)
}

#[cfg(any(test, feature = "testing"))]
pub(crate) fn fusion_tree_group_block_keys(
    structure: &symtn_core::BlockStructure,
    group: &symtn_core::FusionTreeBlockGroup,
    tensor: &'static str,
) -> Result<Vec<FusionTreePairKey>, crate::OperationError> {
    use crate::OperationError;
    use symtn_core::CoreError;

    let mut keys = Vec::with_capacity(group.block_indices().len());
    for &index in group.block_indices() {
        let block = structure.block(index).map_err(|err| match err {
            CoreError::BlockIndexOutOfBounds { index, count } => {
                OperationError::BlockIndexOutOfBounds {
                    tensor,
                    index,
                    count,
                }
            }
            other => OperationError::Core(other),
        })?;
        match block.key().as_fusion_tree_pair() {
            Some(key) if fusion_tree_pair_matches_group(key, group.group_key()) => {
                keys.push(key.clone());
            }
            _ => return Err(OperationError::FusionTreeGroupMismatch { tensor, index }),
        }
    }
    Ok(keys)
}
