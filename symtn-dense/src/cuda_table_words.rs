//! Checked arithmetic for the values the CUDA tables write into device
//! memory. Every result is `None` on overflow, never a wrapped value; each
//! table maps `None` to its own error.

/// `value` as a device table word.
pub(crate) fn word(value: usize) -> Option<i64> {
    i64::try_from(value).ok()
}

/// Number of elements of a `dims` box.
pub(crate) fn element_count(dims: &[usize]) -> Option<usize> {
    dims.iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
}

/// Highest flat position a strided `dims` box at `offset` addresses; `None`
/// for an empty box, which addresses nothing.
pub(crate) fn last_position(offset: usize, dims: &[usize], strides: &[usize]) -> Option<usize> {
    dims.iter()
        .zip(strides)
        .try_fold(offset, |position, (&dim, &stride)| {
            dim.checked_sub(1)
                .and_then(|span| span.checked_mul(stride))
                .and_then(|span| position.checked_add(span))
        })
}
