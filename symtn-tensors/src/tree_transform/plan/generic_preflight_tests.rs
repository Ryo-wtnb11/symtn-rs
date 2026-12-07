use super::{validate_generic_tree_pair_preflight, TreeTransformOperation};
use crate::tests::GenericMultiplicityRule;
use symtn_core::{
    BlockKey, BlockSpec, BlockStructure, CoreError, FusionTreeKey, FusionTreePairKey,
    MultiplicityIndex, SectorId,
};
use symtn_operations::OperationError;

#[test]
fn generic_preflight_accepts_valid_braid_before_categorical_admission() {
    let rule = GenericMultiplicityRule;
    let charge = SectorId::new(1);
    let vacuum = SectorId::new(0);
    let valid = FusionTreePairKey::pair(
        FusionTreeKey::try_new_for_rule(
            &rule,
            [charge, charge],
            vacuum,
            [false, false],
            [],
            [MultiplicityIndex::ONE],
        )
        .unwrap(),
        FusionTreeKey::try_new_for_rule(&rule, [], vacuum, [], [], []).unwrap(),
    );
    let valid_structure = BlockStructure::from_blocks(vec![BlockSpec::column_major_with_key(
        BlockKey::from(valid),
        vec![1, 1],
        0,
    )
    .unwrap()])
    .unwrap();

    validate_generic_tree_pair_preflight(
        &rule,
        &TreeTransformOperation::braid([1, 0], [], [0, 1], []),
        &valid_structure,
    )
    .unwrap();

    assert_eq!(
        FusionTreePairKey::try_pair_from_sector_ids(
            [charge.id(), charge.id()],
            [],
            vacuum.id(),
            [false, false],
            [],
            [],
            [],
            [0],
            [],
        )
        .unwrap_err(),
        CoreError::InvalidMultiplicityIndex { value: 0 }
    );

    let malformed = FusionTreePairKey::try_pair_from_sector_ids(
        [charge.id(), charge.id()],
        [],
        vacuum.id(),
        [false, false],
        [],
        [],
        [],
        [2],
        [],
    )
    .unwrap();
    let malformed_structure = BlockStructure::from_blocks(vec![BlockSpec::column_major_with_key(
        BlockKey::from(malformed),
        vec![1, 1],
        0,
    )
    .unwrap()])
    .unwrap();
    let error = match validate_generic_tree_pair_preflight(
        &rule,
        &TreeTransformOperation::braid([0, 0], [], [0, 1], []),
        &malformed_structure,
    ) {
        Ok(_) => panic!("invalid Generic operation unexpectedly admitted"),
        Err(error) => error,
    };

    // What: invalid operation syntax retains precedence over malformed
    // Generic categorical data.
    assert_eq!(
        error,
        OperationError::InvalidPermutation {
            axes: vec![0, 0],
            rank: 2
        }
    );
}

#[test]
fn generic_preflight_checks_rank_syntax_before_opaque_namespace() {
    let rule = GenericMultiplicityRule;
    let structure = BlockStructure::from_blocks(vec![BlockSpec::column_major_with_key(
        BlockKey::opaque([4, 2]),
        vec![1, 1],
        0,
    )
    .unwrap()])
    .unwrap();

    let syntax_error = match validate_generic_tree_pair_preflight(
        &rule,
        &TreeTransformOperation::braid([0, 0], [], [0, 1], []),
        &structure,
    ) {
        Ok(_) => panic!("invalid operation unexpectedly admitted"),
        Err(error) => error,
    };
    assert_eq!(
        syntax_error,
        OperationError::InvalidPermutation {
            axes: vec![0, 0],
            rank: 2
        }
    );

    let namespace_error = match validate_generic_tree_pair_preflight(
        &rule,
        &TreeTransformOperation::braid([0, 1], [], [0, 1], []),
        &structure,
    ) {
        Ok(_) => panic!("opaque namespace unexpectedly admitted"),
        Err(error) => error,
    };
    // What: Generic and multiplicity-free cold admission share the same
    // operation-before-namespace boundary.
    assert_eq!(
        namespace_error,
        OperationError::Core(CoreError::ExpectedFusionTreePairKey {
            actual: symtn_core::BlockKeyKind::Opaque,
        })
    );
}
