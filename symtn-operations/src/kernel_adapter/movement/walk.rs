use super::*;

/// Applies `action` to every `(dst, src)` element pair `layout` addresses
/// from the two offsets, in one odometer over the fused axes with axis 0
/// innermost; a run that steps by one in both operands is walked as two
/// slices. `index` is the caller's traversal scratch of the layout's rank.
///
/// Why `#[inline(always)]`: every leaf path calls this once per item, and
/// whether that call stays out of line was an inlining outcome that small
/// source or flag changes flipped (an out-of-line `span` per item measured
/// slower on short items). Forced, the walk of each item is part of the
/// caller's item loop, which runs once per item list (a leaf's job, a pack
/// column list, a serial phase), on every leaf path alike.
///
/// # Panics
///
/// On an offset outside either slice (bounds-checked indexing).
#[inline(always)]
pub(crate) fn span<S, A, T>(
    dst: &mut [S::Slot],
    src: &[T],
    layout: BakedFusedLayout<'_>,
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
    action: &A,
) where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    walk::<S, A, T, false>(dst, src, layout, dst_offset, src_offset, index, action);
}

/// [`span`] for a caller that has proved every destination slot `layout`
/// addresses distinct, so the visit order is unobservable and the target's
/// [`INJECTIVE_UNIT_DST_WALK`] may cut and regroup unit-destination runs.
///
/// # Panics
///
/// As [`span`].
#[inline(always)]
pub(crate) fn span_injective_dst<S, A, T>(
    dst: &mut [S::Slot],
    src: &[T],
    layout: BakedFusedLayout<'_>,
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
    action: &A,
) where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    walk::<S, A, T, true>(dst, src, layout, dst_offset, src_offset, index, action);
}

/// The body of [`span`]; `INJECTIVE_DST` is [`span_injective_dst`]'s proof.
#[inline(always)]
fn walk<S, A, T, const INJECTIVE_DST: bool>(
    dst: &mut [S::Slot],
    src: &[T],
    layout: BakedFusedLayout<'_>,
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
    action: &A,
) where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    let (dims, dst_strides, src_strides) =
        (layout.dims(), layout.dst_strides(), layout.src_strides());
    let rank = dims.len();
    debug_assert_eq!(rank, dst_strides.len());
    debug_assert_eq!(rank, src_strides.len());
    if rank == 0 || dims.contains(&0) {
        return;
    }
    debug_assert_eq!(rank, index.len());
    let (len, inner_dst, inner_src) = (dims[0], dst_strides[0], src_strides[0]);
    // Why the run kernel is chosen here, once per call, and not per run:
    // the inner strides are a layout property, and a per-run test of them
    // ahead of the general kernel's bodies keeps the odometer's invariants
    // out of registers (spilled and reloaded on every run).
    if inner_dst == 1 && inner_src == 1 {
        if len > contiguous_piece::<T>() {
            long_contiguous_runs::<S, A, T>(
                dst,
                src,
                dims,
                dst_strides,
                src_strides,
                dst_offset,
                src_offset,
                index,
                action,
            );
            return;
        }
        odometer!(
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            |dst_base, src_base| {
                let (dst_start, src_start) = (dst_base as usize, src_base as usize);
                let run = dst[dst_start..dst_start + len].iter_mut();
                for (slot, &value) in run.zip(&src[src_start..src_start + len]) {
                    action.element(slot, value);
                }
            }
        );
        return;
    }
    if inner_dst == 0 && inner_src == 0 {
        odometer!(
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            |dst_base, src_base| {
                let slot = &mut dst[dst_base as usize];
                let value = src[src_base as usize];
                // Why the bound stays `usize`: a zero-stride extent may
                // exceed `isize::MAX`.
                for _ in 0..len {
                    action.element(slot, value);
                }
            }
        );
        return;
    }
    if size_of::<T>() == 0 || size_of::<S::Slot>() == 0 {
        // Why zero-sized operands take the mathematical run: their slices
        // may exceed `isize::MAX`, so a valid window bounds neither a
        // wrapped position nor a negative base, and the windowed walk below
        // could revisit or never leave it. Each of the `len` positions is
        // addressed exactly, and an offset outside `isize`-scaled arithmetic
        // or either slice panics.
        let offset = |base: isize, stride: isize, position: usize| {
            (stride as i128)
                .checked_mul(position as i128)
                .and_then(|offset| offset.checked_add(base as i128))
                .and_then(|offset| usize::try_from(offset).ok())
                .expect("run offset outside usize")
        };
        odometer!(
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            |dst_base, src_base| {
                for position in 0..len {
                    let slot = &mut dst[offset(dst_base, inner_dst, position)];
                    action.element(slot, src[offset(src_base, inner_src, position)]);
                }
            }
        );
        return;
    }
    if inner_dst == 1 && inner_src != 0 {
        let strategy = if INJECTIVE_DST {
            INJECTIVE_UNIT_DST_WALK
        } else {
            UnitDstWalk::Plain
        };
        unit_dst_runs::<S, A, T>(
            strategy,
            dst,
            src,
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            action,
        );
        return;
    }
    let last = len - 1;
    let (dst_size, src_size) = (run_size(last, inner_dst), run_size(last, inner_src));
    let (dst_first, src_first) = (
        run_first(inner_dst, dst_size),
        run_first(inner_src, src_size),
    );
    // Why the run is walked by two in-window positions rather than by
    // `step_by` or `base + position * stride`: both bounds are validated
    // once per run by slicing its windows, after which the loop condition
    // is the only check each position needs; `step_by` checks every step
    // against the remaining length, and indexing from the bases checks both
    // operands as well as counting positions. Each position steps by its
    // stride with wrapping; as a window holds at most `isize::MAX` slots, a
    // positive stride leaves it without wrapping and a negative one wraps
    // past zero to at least `2^(BITS-1)`, so the run ends after exactly
    // `len` positions. A zero-stride
    // operand stays on its one slot while the other ends the run; a
    // repeated destination is thus updated in source order.
    let (dst_delta, src_delta) = (inner_dst as usize, inner_src as usize);
    odometer!(
        dims,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        index,
        |dst_base, src_base| {
            let slots = &mut dst[run_window(dst_base, dst_first, dst_size)];
            let values = &src[run_window(src_base, src_first, src_size)];
            let (mut slot, mut value) = (dst_first, src_first);
            while slot < slots.len() && value < values.len() {
                action.element(&mut slots[slot], values[value]);
                slot = slot.wrapping_add(dst_delta);
                value = value.wrapping_add(src_delta);
            }
        }
    );
}

/// Each operand's run lies in a window of `(len - 1) * |stride| + 1` slots
/// (`last = len - 1`): a layout property, so it is checked once per call (a
/// size that overflows has no slice to address).
#[inline(always)]
pub(super) fn run_size(last: usize, stride: isize) -> usize {
    last.checked_mul(stride.unsigned_abs())
        .and_then(|extent| extent.checked_add(1))
        .expect("run extent overflows usize")
}

/// A run starts at its window's first slot, or its last when the stride is
/// negative.
#[inline(always)]
pub(super) fn run_first(stride: isize, size: usize) -> usize {
    if stride < 0 {
        size - 1
    } else {
        0
    }
}

/// The window of the run based at `base`.
///
/// Why wrapping arithmetic: a slice of sized elements holds at most
/// `isize::MAX` of them, so a negative base (at least `2^(BITS-1)` as
/// `usize`) or a wrapped bound yields a range no such slice satisfies
/// (`start > end` or `end > len`), and slicing panics.
#[inline(always)]
pub(super) fn run_window(base: isize, first: usize, size: usize) -> core::ops::Range<usize> {
    let low = (base as usize).wrapping_sub(first);
    low..low.wrapping_add(size)
}
