use super::*;

/// The most bytes of one contiguous run [`span`] walks as one element loop; a
/// longer run is walked in pieces of at most this size, each one such loop.
///
/// Why pieces: an identity map's loop over a contiguous run is lowered by
/// LLVM to one `memcpy` of the whole run, and libc switches a copy above its
/// non-temporal threshold to stores that bypass the cache (several times
/// slower for a multi-megabyte block on a many-core Xeon). glibc's x86
/// tunable rejects thresholds below 0x4040 bytes and its default derives from
/// the shared cache size, so a piece of at most 16 KiB never reaches that
/// switch, whatever the host; one call per 16 KiB is a negligible share of
/// the copy. Scaled and conjugated maps are no `memcpy`, and the pieces only
/// add one outer loop to them.
///
/// Why short runs keep the libc call: code built for the baseline target
/// moves at most 16 bytes per instruction, so an inline copy of a 128-byte
/// run takes 16 data moves plus its loop, while libc's runtime-dispatched
/// `memcpy` takes about 12 instructions for the whole run, call included;
/// no safe Rust can select wider moves at run time.
pub(super) const CONTIGUOUS_PIECE_BYTES: usize = 16 << 10;

/// [`CONTIGUOUS_PIECE_BYTES`] in elements of `T` (at least one).
#[inline(always)]
pub(super) fn contiguous_piece<T>() -> usize {
    (CONTIGUOUS_PIECE_BYTES / size_of::<T>().max(1)).max(1)
}

/// [`span`] of a layout whose contiguous runs are longer than one piece,
/// each run walked in [`contiguous_pieces`].
///
/// Why out of line, called once per `span` call: inside `span` its piece
/// loop and the short-run loop are two near-identical odometer loops in one
/// function, and a profile counted 8 more instructions per short run
/// (slicing, bounds and arithmetic) than the same short-run source alone.
/// Out of line, `span`'s short-run arm is the plain loop alone, and this call
/// adds one call per `span` call whose runs exceed 16 KiB each.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn long_contiguous_runs<S, A, T>(
    dst: &mut [S::Slot],
    src: &[T],
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
    action: &A,
) where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    let len = dims[0];
    odometer!(
        dims,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        index,
        |dst_base, src_base| {
            let (dst_start, src_start) = (dst_base as usize, src_base as usize);
            contiguous_pieces::<S, A, T>(
                &mut dst[dst_start..dst_start + len],
                &src[src_start..src_start + len],
                action,
            );
        }
    );
}

/// Applies `action` to every element pair of two equal-length contiguous
/// runs, one bounded piece at a time.
///
/// Why `chunks`, not `chunks_exact`: a piece loop of constant-length copies
/// is what LLVM's loop-idiom pass merges back into one whole-run `memcpy`;
/// the last piece's shorter length keeps each piece's length a runtime value.
#[inline(always)]
fn contiguous_pieces<S, A, T>(dst: &mut [S::Slot], src: &[T], action: &A)
where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    let piece = contiguous_piece::<T>();
    for (slots, values) in dst.chunks_mut(piece).zip(src.chunks(piece)) {
        #[cfg(test)]
        tests::observe_piece(slots.len());
        for (slot, &value) in slots.iter_mut().zip(values) {
            action.element(slot, value);
        }
    }
}
