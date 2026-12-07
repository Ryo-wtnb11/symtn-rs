use super::*;

fn job(offset: usize, stride: usize) -> Rank2GemmBatchJob {
    Rank2GemmBatchJob {
        dst_offset: offset * stride,
        lhs_offset: offset * stride,
        rhs_offset: offset * stride,
        rows: 2,
        contracted: 2,
        cols: 2,
    }
}

/// Interleaved ±1 coefficients group stably, positive first (first
/// appearance), and each group's runs are its own partition: a strided
/// run never spans the two groups.
#[test]
fn interleaved_coefficients_group_stably_with_per_group_runs() {
    let pairs: Vec<_> = (0..6)
        .map(|i| (job(i, 4), if i % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let (jobs, alphas, runs) = group_scaled_direct_batch(&pairs);
    let order: Vec<_> = jobs.iter().map(|job| job.dst_offset / 4).collect();
    assert_eq!(order, [0, 2, 4, 1, 3, 5]);
    assert_eq!(alphas, [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]);
    // Each group is constant-stride (8 apart): one run per group.
    assert_eq!(runs, [3, 3]);
}

/// Geometry: J0 alone in group A, then J1 and J2 in group
/// B with a stride unlike J0→J1. Splitting a whole-list partition at the
/// group boundary gives [1, 1, 1]; per-group runs give [1, 2].
#[test]
fn runs_are_partitioned_per_group_not_split_from_the_whole_list() {
    let j0 = job(0, 1);
    let j1 = job(5, 1);
    let j2 = job(7, 1);
    let (jobs, _, runs) = group_scaled_direct_batch(&[(j0, 1.0), (j1, -1.0), (j2, -1.0)]);
    assert_eq!(jobs, [j0, j1, j2]);
    assert_eq!(runs, [1, 2]);
    assert_eq!(strided_batch_runs(&jobs), [2, 1]);
}
