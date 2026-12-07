use super::*;

/// Estimates saturate without rejecting metadata; small counts and extents
/// are the control that still accumulates exactly.
#[test]
fn summary_arithmetic_saturates_without_rejecting_metadata() {
    for elements in [3, usize::MAX] {
        let mut phase = Summary::default();
        for _ in 0..2 {
            let count = phase
                .push(
                    0,
                    Point {
                        runs: elements,
                        elements,
                    },
                )
                .unwrap();
            phase
                .record_job(&[
                    count,
                    Counts::default(),
                    Counts::default(),
                    Counts::default(),
                ])
                .unwrap();
        }
        phase.destination_reads = elements as u64;
        phase.touch((1, 0, 2));
        if elements == usize::MAX {
            phase.touch((2, isize::MIN, isize::MAX));
        }
        phase.finish().unwrap();
        assert_eq!(
            phase.counts[0].elements,
            (elements as u64).saturating_mul(2)
        );
        assert_eq!(
            phase.logical_traffic(true),
            (elements as u64).saturating_mul(5)
        );
        assert_eq!(
            phase.working_set,
            if elements == usize::MAX {
                (usize::MAX as u64).saturating_add(4)
            } else {
                3
            }
        );
    }
}

fn paired_strided_singles(second_source: usize) -> Summary {
    use crate::{TreeTransformBlockSpec, TreeTransformStructure};
    use symtn_core::{BlockKey, BlockSpec, BlockStructure};
    let source = BlockStructure::from_blocks_with_rank(
        1,
        vec![
            BlockSpec::with_key(BlockKey::ordinal(0), vec![2], vec![2], 0).unwrap(),
            BlockSpec::with_key(BlockKey::ordinal(1), vec![2], vec![2], 4).unwrap(),
        ],
    )
    .unwrap();
    let destination = BlockStructure::packed_column_major(1, [vec![2], vec![2]]).unwrap();
    TreeTransformStructure::compile_structures(
        &destination,
        &source,
        &[
            TreeTransformBlockSpec::single(0, 0, 0.75_f64),
            TreeTransformBlockSpec::single(1, second_source, -0.25),
        ],
    )
    .unwrap()
    .parallel_schedule()
    .single_movement
    .clone()
}

/// Source envelopes collapse reuse and conservatively include stride gaps;
/// a distinct source is the control with the larger working set.
#[test]
fn working_set_bounds_repeated_strided_sources() {
    for (second_source, working_set) in [(0, 7), (1, 11)] {
        let phase = paired_strided_singles(second_source);
        assert_eq!(phase.working_set, working_set);
        assert_eq!(phase.traffic, 8);
        assert_eq!(
            phase.counts,
            [
                Counts::default(),
                Counts {
                    items: 2,
                    runs: 2,
                    elements: 4
                },
                Counts::default(),
                Counts::default()
            ]
        );
    }
}

/// Accumulation includes one destination read per output element;
/// overwrite is the control requiring only source reads and writes.
#[test]
fn accumulation_traffic_includes_destination_reads() {
    let phase = paired_strided_singles(0);
    assert_eq!(phase.logical_traffic(true), 12);
    assert_eq!(phase.logical_traffic(false), 8);
}

/// Per-group envelopes combine without retaining a summary for every width;
/// separate groups are the control touching their own packed destinations.
#[test]
fn chunk_summaries_use_whole_phase_source_unions() {
    use crate::{TreeTransformBlockSpec, TreeTransformStructure};
    use symtn_core::BlockStructure;
    let source = BlockStructure::packed_column_major(1, [vec![3], vec![3]]).unwrap();
    let destination = BlockStructure::packed_column_major(1, vec![vec![3]; 4]).unwrap();
    let transform = TreeTransformStructure::compile_structures(
        &destination,
        &source,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 0.0, 0.0, 1.0]),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![0, 1], vec![1.0, 0.0, 0.0, 1.0]),
        ],
    )
    .unwrap();
    let phases = &transform.parallel_schedule().pack_movement;
    let combined = Summary::totals(phases).unwrap();
    assert_eq!(combined.working_set, 18);
    assert_eq!(combined.traffic, 24);
    for phase in phases {
        assert_eq!(phase.working_set, 12);
        assert_eq!(phase.traffic, 12);
    }
}
