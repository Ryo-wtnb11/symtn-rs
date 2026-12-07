use super::*;
use crate::{TreeTransformBlockSpec, TreeTransformStructure};
use symtn_core::{BlockKey, BlockSpec, BlockStructure};

/// What: a run ends only where a range starts after the largest end so
/// far, so a long range followed by ranges inside it is one run, chained
/// overlapping ranges are one run, and disjoint ranges are one run each.
#[test]
fn hull_runs_follow_the_running_maximum() {
    assert_eq!(hull_runs([(0, 100), (1, 2), (3, 4)]), [0]);
    assert_eq!(hull_runs([(0, 3), (3, 6), (6, 9), (10, 11)]), [0, 3]);
    assert_eq!(hull_runs([(0, 1), (2, 3), (4, 5)]), [0, 1, 2]);
    assert!(hull_runs(core::iter::empty::<(isize, isize)>()).is_empty());
}

/// What: two coupled matrices of 4 rows by 3 columns (column-major,
/// stride 4), each with three one-tree specs on rows 0 to 2 (compiled
/// as Singles; matrix 0's row 2 one column wide) and an inactive row 3,
/// all interleaved in its columns: the Singles form one run per matrix,
/// so they are not slice-disjoint, and the inactive rows one run each.
#[test]
fn interleaved_matrices_compile_one_run_each() {
    let mut shapes = Vec::new();
    let mut blocks = Vec::new();
    for matrix in 0..2 {
        for row in 0..4 {
            let cols = if matrix == 0 && row == 2 { 1 } else { 3 };
            shapes.push(vec![1, cols]);
            blocks.push(
                BlockSpec::with_key(
                    BlockKey::ordinal(blocks.len()),
                    vec![1, cols],
                    vec![1, 4],
                    12 * matrix + row,
                )
                .unwrap(),
            );
        }
    }
    let dst = BlockStructure::from_blocks_with_rank(2, blocks).unwrap();
    let src = BlockStructure::packed_column_major(2, shapes).unwrap();
    let specs = (0..2)
        .flat_map(|matrix| {
            (0..3).map(move |row| {
                let key = 4 * matrix + row;
                TreeTransformBlockSpec::multi(vec![key], vec![key], vec![1.0])
            })
        })
        .collect::<Vec<_>>();
    let transform = TreeTransformStructure::compile_structures(&dst, &src, &specs).unwrap();
    let schedule = transform.parallel_schedule();
    assert_eq!(schedule.singles.len(), 6);
    assert_eq!(schedule.single_runs, [0, 3]);
    assert!(!schedule.singles_slice_disjoint());
    assert_eq!(schedule.inactive_runs, [0, 1]);
}

/// What: a group whose second column by start (three elements of stride
/// 1 from element 2) ends before its first (stride 4 from element 1):
/// the group's hull ends at the first column's end, 9, not at its last
/// column's, 4.
#[test]
fn a_group_hull_ends_at_its_largest_column_end() {
    let dst = BlockStructure::from_blocks_with_rank(
        2,
        vec![
            BlockSpec::with_key(BlockKey::ordinal(0), vec![1, 3], vec![1, 4], 1).unwrap(),
            BlockSpec::with_key(BlockKey::ordinal(1), vec![1, 3], vec![1, 1], 2).unwrap(),
        ],
    )
    .unwrap();
    let src = BlockStructure::packed_column_major(2, [vec![1, 3], vec![1, 3]]).unwrap();
    let spec = TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 0.5, 0.5, 1.0]);
    let transform = TreeTransformStructure::compile_structures(&dst, &src, &[spec]).unwrap();
    let span = transform.parallel_schedule().group_spans[0];
    assert_eq!((span.lo, span.hi), (1, 9));
}
