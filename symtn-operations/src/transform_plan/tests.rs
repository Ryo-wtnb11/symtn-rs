use super::*;
use symtn_core::BlockSpec;

fn tree_pair(vertex: usize) -> FusionTreePairKey {
    FusionTreePairKey::try_pair_from_sector_ids(
        [0, 0],
        [],
        0,
        [false, false],
        [],
        [],
        [],
        [vertex],
        [],
    )
    .unwrap()
}

fn structure_with_rank(keys: &[FusionTreePairKey], elements: usize, rank: usize) -> BlockStructure {
    BlockStructure::from_blocks_with_rank(
        rank,
        keys.iter()
            .enumerate()
            .map(|(index, key)| {
                BlockSpec::column_major_with_key(
                    BlockKey::from(key.clone()),
                    std::iter::once(elements)
                        .chain(std::iter::repeat_n(1, rank - 1))
                        .collect(),
                    index * elements,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}

fn structure(keys: &[FusionTreePairKey], elements: usize) -> BlockStructure {
    structure_with_rank(keys, elements, 2)
}

fn matrix_plan(keys: &[FusionTreePairKey; 2]) -> TreeTransformGroupPlan<f64> {
    TreeTransformGroupPlan::new(vec![TreeTransformGroupBlockSpec::try_multi(
        keys.clone(),
        keys.clone(),
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )
    .unwrap()])
}

#[test]
fn categorical_coefficients_are_shared_across_layout_bindings() {
    // What: one categorical plan binds to different degeneracy layouts
    // without copying its recoupling matrices into either replay plan.
    let keys = [tree_pair(1), tree_pair(2)];
    let plan = matrix_plan(&keys);
    let first_layout = structure(&keys, 2);
    let second_layout = structure(&keys, 3);

    let first = plan
        .compile_structures(&first_layout, &first_layout)
        .unwrap();
    let second = plan
        .compile_structures(&second_layout, &second_layout)
        .unwrap();

    assert!(first.shares_recoupling_matrices_with(&second));
    assert_eq!(
        first.block_coefficients(0).unwrap().as_ptr(),
        plan.specs()[0].recoupling_coefficients_dst_src().as_ptr()
    );
    assert_eq!(first.gathered_coefficients(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(second.gathered_coefficients(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn concurrent_cold_bindings_share_the_spec_matrices() {
    // What: racing cold layout bindings both reference the spec's matrix
    // instead of each retaining its own copy.
    let keys = [tree_pair(1), tree_pair(2)];
    let plan = matrix_plan(&keys);
    let first_layout = structure(&keys, 2);
    let second_layout = structure(&keys, 3);
    let barrier = Arc::new(std::sync::Barrier::new(2));

    let (first, second) = std::thread::scope(|scope| {
        let first_barrier = Arc::clone(&barrier);
        let first_plan = &plan;
        let first_layout = &first_layout;
        let first = scope.spawn(move || {
            first_barrier.wait();
            first_plan
                .compile_structures(first_layout, first_layout)
                .unwrap()
        });
        let second_barrier = Arc::clone(&barrier);
        let second_plan = &plan;
        let second_layout = &second_layout;
        let second = scope.spawn(move || {
            second_barrier.wait();
            second_plan
                .compile_structures(second_layout, second_layout)
                .unwrap()
        });
        (first.join().unwrap(), second.join().unwrap())
    });

    assert!(first.shares_recoupling_matrices_with(&second));
}

#[test]
fn debug_output_is_independent_of_binding_and_spec_kind() {
    // What: Debug of a plan is its categorical specs, unchanged by binding,
    // and a grouped binding prints like the equivalent direct binding.
    let keys = [tree_pair(1), tree_pair(2)];
    let plan = matrix_plan(&keys);
    let layout = structure(&keys, 2);
    let wrong_rank = structure_with_rank(&keys, 2, 3);
    let before = format!("{plan:?}");

    let error = plan.compile_structures(&layout, &wrong_rank).unwrap_err();
    assert!(matches!(
        error,
        OperationError::StructureRankMismatch {
            expected: 2,
            actual: 3
        }
    ));
    assert_eq!(format!("{plan:?}"), before);

    let shared = plan.compile_structures(&layout, &layout).unwrap();
    assert_eq!(format!("{plan:?}"), before);
    let owned = TreeTransformStructure::compile_structures(
        &layout,
        &layout,
        &[TreeTransformBlockSpec::multi(
            vec![0, 1],
            vec![0, 1],
            vec![1.0, 2.0, 3.0, 4.0],
        )],
    )
    .unwrap();
    let shared_debug = format!("{shared:?}");
    assert_eq!(shared_debug, format!("{owned:?}"));
}
