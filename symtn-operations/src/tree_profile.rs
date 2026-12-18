use std::time::Duration;

/// Phase times and counts of profiled tree-transform replays.
///
/// A destination with a lane cut runs its plan groups inside the lanes of
/// its direct phase: their time is then part of `single_total` and
/// `strided_kernel`, the `multi_*` durations stay zero, and only the group
/// and column counts are added.
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeTransformReplayProfile {
    pub total: Duration,
    pub validate: Duration,
    pub single_total: Duration,
    pub multi_workspace_prepare: Duration,
    pub multi_pack: Duration,
    pub multi_coefficient_prepare: Duration,
    pub multi_matmul_total: Duration,
    pub multi_dense_matmul_call: Duration,
    pub multi_scatter: Duration,
    pub strided_kernel: Duration,
    pub single_blocks: usize,
    pub multi_blocks: usize,
    pub packed_columns: usize,
    pub scattered_columns: usize,
}

impl TreeTransformReplayProfile {
    #[inline]
    pub fn accumulate(&mut self, other: &Self) {
        self.total += other.total;
        self.validate += other.validate;
        self.single_total += other.single_total;
        self.multi_workspace_prepare += other.multi_workspace_prepare;
        self.multi_pack += other.multi_pack;
        self.multi_coefficient_prepare += other.multi_coefficient_prepare;
        self.multi_matmul_total += other.multi_matmul_total;
        self.multi_dense_matmul_call += other.multi_dense_matmul_call;
        self.multi_scatter += other.multi_scatter;
        self.strided_kernel += other.strided_kernel;
        self.single_blocks += other.single_blocks;
        self.multi_blocks += other.multi_blocks;
        self.packed_columns += other.packed_columns;
        self.scattered_columns += other.scattered_columns;
    }
}
