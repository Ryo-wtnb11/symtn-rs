//! The EIGH fault-ranking payload, shared by the all-Host ranking test (a
//! Host engine standing in for the device part) and the split one on a
//! device: an endomorphism of six U(1) sectors, every block 2 × 2 and
//! symmetric except block 2 (not Hermitian) and block 5 (a NaN). Plain
//! numbers, so the symtn unit tests can include it as well.

/// Entry `(row, col)` of the block at `block` in block order.
pub fn entry(block: usize, row: usize, col: usize) -> f64 {
    match (block, row, col) {
        (5, 0, 0) => f64::NAN,
        (2, 1, 0) => 7.0,
        _ => (row + col) as f64 + 1.0,
    }
}
