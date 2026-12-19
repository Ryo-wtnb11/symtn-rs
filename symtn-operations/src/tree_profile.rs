use std::time::Duration;

/// Phase times and counts of profiled tree-transform replays.
///
/// A replay runs its plan groups in the same engine entry as its Singles
/// and inactive fills: their time is part of `single_total` and
/// `strided_kernel`, and only the group and column counts are added.
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeTransformReplayProfile {
    pub total: Duration,
    pub validate: Duration,
    pub single_total: Duration,
    pub multi_coefficient_prepare: Duration,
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
        self.multi_coefficient_prepare += other.multi_coefficient_prepare;
        self.strided_kernel += other.strided_kernel;
        self.single_blocks += other.single_blocks;
        self.multi_blocks += other.multi_blocks;
        self.packed_columns += other.packed_columns;
        self.scattered_columns += other.scattered_columns;
    }
}
