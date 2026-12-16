use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::{TreeTransformOperation, TreeTransformOperationKind, INVALID_RAW_AXIS_POSITION};

#[test]
fn operation_values_expose_all_logical_segments_at_runtime_rank() {
    // What: every operation kind preserves its logical segments, including
    // values above the inline-storage rank.
    let transpose = TreeTransformOperation::transpose(0..9, [9]);
    assert_eq!(transpose.kind(), TreeTransformOperationKind::Transpose);
    assert_eq!(
        transpose.codomain_permutation(),
        &(0..9).collect::<Vec<_>>()
    );
    assert_eq!(transpose.domain_permutation(), &[9]);
    assert!(transpose.codomain_levels().is_empty());
    assert!(transpose.domain_levels().is_empty());

    let permute = TreeTransformOperation::permute([1, 0], [2]);
    assert_eq!(permute.kind(), TreeTransformOperationKind::Permute);
    assert_eq!(permute.codomain_permutation(), &[1, 0]);
    assert_eq!(permute.domain_permutation(), &[2]);
    assert!(permute.codomain_levels().is_empty());
    assert!(permute.domain_levels().is_empty());
    assert_eq!(permute.raw_axis_positions(), Some(&[1, 0, 2][..]));

    let braid = TreeTransformOperation::braid([1, 0], [2], [7, 3], [5]);
    assert_eq!(braid.kind(), TreeTransformOperationKind::Braid);
    assert_eq!(braid.codomain_permutation(), &[1, 0]);
    assert_eq!(braid.domain_permutation(), &[2]);
    assert_eq!(braid.codomain_levels(), &[7, 3]);
    assert_eq!(braid.domain_levels(), &[5]);
    assert_eq!(braid.raw_axis_positions(), Some(&[1, 0, 2][..]));
    assert_eq!(transpose.raw_axis_positions(), None);

    let equal = TreeTransformOperation::braid(vec![1, 0], vec![2], vec![7, 3], vec![5]);
    let mut left_hash = DefaultHasher::new();
    let mut right_hash = DefaultHasher::new();
    braid.hash(&mut left_hash);
    equal.hash(&mut right_hash);
    assert!(!Arc::ptr_eq(&braid.data, &equal.data));
    assert_eq!(braid, equal);
    assert_eq!(left_hash.finish(), right_hash.finish());
}

#[test]
fn raw_axis_positions_preserve_invalid_operation_construction() {
    // What: malformed operations remain constructible and defer their
    // established validation errors until a rule-aware execution path.
    let invalid = TreeTransformOperation::permute([0, 0], []);
    assert_eq!(
        invalid.raw_axis_positions(),
        Some(&[INVALID_RAW_AXIS_POSITION, usize::MAX][..])
    );
}

#[test]
fn retained_bytes_include_operation_local_inverse_positions() {
    // What: cache resource accounting charges the full immutable backing
    // allocation, including the derived position segment.
    let word = core::mem::size_of::<usize>();
    let operation = TreeTransformOperation::permute([1, 0], [2]);
    assert_eq!(operation.charged_retained_bytes(), 8 * word);
}

#[test]
fn debug_preserves_the_public_variant_shaped_text() {
    // What: opaque storage leaves the public operation text unchanged.
    assert_eq!(
        format!("{:?}", TreeTransformOperation::transpose([2, 0], [1])),
        "Transpose { codomain_permutation: [2, 0], domain_permutation: [1] }"
    );
    assert_eq!(
        format!("{:?}", TreeTransformOperation::permute([1, 0], [2])),
        "Permute { codomain_permutation: [1, 0], domain_permutation: [2] }"
    );
    assert_eq!(
        format!("{:?}", TreeTransformOperation::braid([1, 0], [2], [0, 1], [2])),
        "Braid { codomain_permutation: [1, 0], domain_permutation: [2], codomain_levels: [0, 1], domain_levels: [2] }"
    );

    let error = crate::OperationError::UnsupportedBraidingStyle {
        operation: Box::new(TreeTransformOperation::permute([1, 0], [2])),
        style: symtn_core::BraidingStyleKind::NoBraiding,
    };
    assert_eq!(
        error.to_string(),
        "unsupported braiding style NoBraiding for tree transform operation Permute { codomain_permutation: [1, 0], domain_permutation: [2] }"
    );
}

#[test]
fn identity_axis_map_requires_the_current_split_and_valid_braid_levels() {
    // What: identity classification accepts exact axes only after the
    // operation itself has a complete source-level description.
    assert!(TreeTransformOperation::permute([0, 1], [2]).is_identity_for(2, 1));
    assert!(TreeTransformOperation::braid([0, 1], [2], [7, 3], [5]).is_identity_for(2, 1));
    assert!(!TreeTransformOperation::braid([0, 1], [2], [7], [5]).is_identity_for(2, 1));
    assert!(!TreeTransformOperation::permute([0], [1, 2]).is_identity_for(2, 1));
    assert!(!TreeTransformOperation::permute([1, 0], [2]).is_identity_for(2, 1));
    assert!(TreeTransformOperation::transpose([0, 1], [2]).is_identity_for(2, 1));
    assert!(!TreeTransformOperation::transpose([0], [1, 2]).is_identity_for(2, 1));
}

#[test]
fn rank_zero_identity_axis_map_is_well_formed() {
    // What: empty Permute/Braid descriptions are valid rank-zero
    // identities, including an exact same-split Transpose.
    assert!(TreeTransformOperation::permute([], []).is_identity_for(0, 0));
    assert!(TreeTransformOperation::braid([], [], [], []).is_identity_for(0, 0));
    assert!(TreeTransformOperation::transpose([], []).is_identity_for(0, 0));
}
