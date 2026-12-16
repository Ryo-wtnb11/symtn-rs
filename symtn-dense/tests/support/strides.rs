//! Stride helpers shared by the dense region tests.

#![allow(dead_code)]

/// Strides of a column-major layout over `dims` permuted by `order`: axis
/// `order[k]` is the k-th fastest-varying axis.
pub fn permuted_strides(dims: &[usize], order: &[usize], leading: usize) -> Vec<usize> {
    let mut strides = vec![0usize; dims.len()];
    let mut running = leading;
    for &axis in order {
        strides[axis] = running;
        running *= dims[axis];
    }
    strides
}
