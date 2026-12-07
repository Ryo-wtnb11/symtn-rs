use super::*;
use crate::TreeTransformBlockSpec;

#[test]
fn completed_view_exposes_lengths_and_workspace_requirements() {
    let structure = Arc::new(
        BlockStructure::packed_column_major(1, [vec![2], vec![2], vec![1], vec![1], vec![1]])
            .unwrap(),
    );
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[
            TreeTransformBlockSpec::single(2, 2, -1.0_f64),
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 2.0, 3.0, 4.0]),
            TreeTransformBlockSpec::multi(vec![3, 4], vec![3, 4], vec![5.0, 6.0, 7.0, 8.0]),
        ],
    )
    .unwrap();

    let view = transform.task_view().unwrap();
    view.validate_structures_and_lengths(&structure, &structure, 7, 7)
        .unwrap();
    assert_eq!(
        view.workspace_requirements(),
        TreeTransformWorkspaceRequirements {
            packed_source_len: 6,
            packed_destination_len: 6,
            converted_coefficient_len: 8,
            fused_index_len_per_worker: 1,
        }
    );
}

#[test]
fn admission_rejects_structure_or_nonexact_length() {
    let structure = Arc::new(BlockStructure::packed_column_major(1, [vec![2]]).unwrap());
    let other = Arc::new(BlockStructure::packed_column_major(1, [vec![3]]).unwrap());
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[TreeTransformBlockSpec::single(0, 0, 1.0_f64)],
    )
    .unwrap();
    let view = transform.task_view().unwrap();

    assert_eq!(
        view.validate_structures_and_lengths(&structure, &structure, 3, 2),
        Err(OperationError::ElementCountMismatch {
            expected: 2,
            actual: 3,
        })
    );
    assert_eq!(
        view.validate_structures_and_lengths(&other, &structure, 3, 2),
        Err(OperationError::StructureMismatch { tensor: "dst" })
    );
}
