//! The one host movement leaf: every two-operand block move that is not a
//! whole planned role (Strided's `UpdatePlan` runs those) walks its fused
//! layout through [`span`], generic over the destination [`Store`] and the
//! per-element [`Action`].
//!
//! The element map is chosen once per role, outside the element loop, by
//! [`with_conjugation!`], [`with_payload_map!`] or [`with_transform_map!`]
//! (the only places that decide identity, zero and scale arms), and each arm
//! binds it as a closure of its own type, so every arm's walk is a separate
//! monomorphic body.

use core::mem::{size_of, MaybeUninit};
use core::ops::{Add, Mul};

use crate::BakedFusedLayout;

/// How a destination slot receives a value.
pub(crate) trait Store<T: Copy> {
    type Slot;

    fn put(slot: &mut Self::Slot, value: T);
}

/// An initialized destination, which an update may read.
pub(crate) enum Init {}

/// An uninitialized destination: only [`Write`] implements [`Action`] for
/// it, so no action can read a slot.
pub(crate) enum Uninit {}

impl<T: Copy> Store<T> for Init {
    type Slot = T;

    fn put(slot: &mut T, value: T) {
        *slot = value;
    }
}

impl<T: Copy> Store<T> for Uninit {
    type Slot = MaybeUninit<T>;

    fn put(slot: &mut MaybeUninit<T>, value: T) {
        slot.write(value);
    }
}

/// What a source element does to its destination slot.
pub(crate) trait Action<S: Store<T>, T: Copy> {
    fn element(&self, slot: &mut S::Slot, value: T);
}

/// `dst = map(src)`, the only action on an uninitialized store.
pub(crate) struct Write<F>(pub(crate) F);

impl<S: Store<T>, T: Copy, F: Fn(T) -> T> Action<S, T> for Write<F> {
    fn element(&self, slot: &mut S::Slot, value: T) {
        S::put(slot, (self.0)(value));
    }
}

/// `dst = dst + map(src)`: the exact accumulate, never `1 * dst + ...`.
pub(crate) struct Accumulate<F>(pub(crate) F);

impl<T: Copy + Add<T, Output = T>, F: Fn(T) -> T> Action<Init, T> for Accumulate<F> {
    fn element(&self, slot: &mut T, value: T) {
        *slot = *slot + (self.0)(value);
    }
}

/// `dst = beta * dst + map(src)`.
pub(crate) struct Axpby<T, F> {
    pub(crate) beta: T,
    pub(crate) map: F,
}

impl<T, F> Action<Init, T> for Axpby<T, F>
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T>,
    F: Fn(T) -> T,
{
    fn element(&self, slot: &mut T, value: T) {
        *slot = self.beta * *slot + (self.map)(value);
    }
}

/// The update an initialized destination receives.
#[derive(Clone, Copy)]
pub(crate) enum Update<T> {
    /// `dst = map(src)`; the destination is never read.
    Overwrite,
    /// `dst = dst + map(src)`.
    Accumulate,
    /// `dst = beta * dst + map(src)`.
    Axpby(T),
}

/// Runs `$run` with `$dst_base` and `$src_base` bound to the bases of every
/// run of axis 0 `$dims` addresses from the two offsets, the outer axes
/// stepped as one odometer with axis 1 fastest. `$index` is the caller's
/// traversal scratch of the layout's rank.
///
/// Why a macro, not a function taking a closure: a run body passed as a
/// closure is a function of its own, called once per run, and whether LLVM
/// inlines it is a cost decision that `#[inline(always)]` on the walk
/// cannot force (a profile showed it as a standalone function called per
/// run).
/// Expanded here, the run body is the loop's own code.
macro_rules! odometer {
    (
        $dims:expr,
        $dst_strides:expr,
        $src_strides:expr,
        $dst_offset:expr,
        $src_offset:expr,
        $index:expr,
        |$dst_base:ident, $src_base:ident| $run:block
    ) => {{
        let dims: &[usize] = $dims;
        let rank = dims.len();
        // Why the reslices: they state the equal ranks once, so the carry
        // loop indexes all four slices by `axis < rank` without a check per
        // slice.
        let (index, dst_strides, src_strides): (&mut [usize], &[isize], &[isize]) = (
            &mut $index[..rank],
            &$dst_strides[..rank],
            &$src_strides[..rank],
        );
        index.fill(0);
        let (mut dst_cursor, mut src_cursor): (isize, isize) = ($dst_offset, $src_offset);
        'runs: loop {
            {
                let ($dst_base, $src_base) = (dst_cursor, src_cursor);
                $run
            }
            let mut axis = 1;
            loop {
                if axis >= rank {
                    break 'runs;
                }
                index[axis] += 1;
                dst_cursor += dst_strides[axis];
                src_cursor += src_strides[axis];
                if index[axis] < dims[axis] {
                    break;
                }
                dst_cursor -= dims[axis] as isize * dst_strides[axis];
                src_cursor -= dims[axis] as isize * src_strides[axis];
                index[axis] = 0;
                axis += 1;
            }
        }
    }};
}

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
/// addresses distinct, so the visit order is unobservable and a run whose
/// source lines conflict in L1 may be walked in [`set_conflict_pieces`].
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
        if INJECTIVE_DST {
            if let Some(piece) = SET_CONFLICT_RULE
                .as_ref()
                .and_then(|rule| set_conflict::<T>(rule, dims, src_strides))
            {
                set_conflict_pieces::<S, A, T>(
                    dst,
                    src,
                    dims,
                    dst_strides,
                    src_strides,
                    dst_offset,
                    src_offset,
                    index,
                    action,
                    piece,
                );
                return;
            }
        }
        unit_dst_runs::<S, A, T>(
            dst,
            src,
            len,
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
fn run_size(last: usize, stride: isize) -> usize {
    last.checked_mul(stride.unsigned_abs())
        .and_then(|extent| extent.checked_add(1))
        .expect("run extent overflows usize")
}

/// A run starts at its window's first slot, or its last when the stride is
/// negative.
#[inline(always)]
fn run_first(stride: isize, size: usize) -> usize {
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
fn run_window(base: isize, first: usize, size: usize) -> core::ops::Range<usize> {
    let low = (base as usize).wrapping_sub(first);
    low..low.wrapping_add(size)
}

/// [`span`]'s walk of runs that step by one in the destination and by
/// `src_strides[0] != 0` in a sized source, each run `len` positions long.
///
/// Why not strided's serial replay (`replay_map_raw_serial`): it takes these
/// scalars without `Send + Sync` and without allocating, but is 1.1 to 1.3
/// times slower than this walk on runs whose source lines do not conflict.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn unit_dst_runs<S, A, T>(
    dst: &mut [S::Slot],
    src: &[T],
    len: usize,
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
    let (last, inner_src) = (len - 1, src_strides[0]);
    let src_size = run_size(last, inner_src);
    let step = inner_src.unsigned_abs();
    // Why `chunks_exact`, not `step_by`: zipping two TrustedRandomAccess
    // iterators gives one counted exit test per element; `step_by` keeps
    // a second remaining-length test per element.
    if inner_src > 0 {
        odometer!(
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            |dst_base, src_base| {
                let slots = &mut dst[run_window(dst_base, 0, len)];
                let values = &src[run_window(src_base, 0, src_size)];
                let (body, tail) = slots.split_at_mut(last);
                for (slot, chunk) in body.iter_mut().zip(values.chunks_exact(step)) {
                    action.element(slot, chunk[0]);
                }
                action.element(&mut tail[0], values[src_size - 1]);
            }
        );
    } else {
        odometer!(
            dims,
            dst_strides,
            src_strides,
            dst_offset,
            src_offset,
            index,
            |dst_base, src_base| {
                let slots = &mut dst[run_window(dst_base, 0, len)];
                let values = &src[run_window(src_base, src_size - 1, src_size)];
                let (body, tail) = slots.split_at_mut(last);
                for (slot, chunk) in body.iter_mut().zip(values.rchunks_exact(step)) {
                    action.element(slot, chunk[step - 1]);
                }
                action.element(&mut tail[0], values[0]);
            }
        );
    }
}

/// One target's L1d set-conflict rule for [`span_injective_dst`]: the
/// cache geometry plus the onsets and piece sizes fitted on that geometry.
///
/// Lines whose addresses differ by a multiple of the way size share a set,
/// so a run stepping `b` bytes puts its lines in
/// `way_bytes / clamp(gcd(b, way_bytes), line, way_bytes)` sets.
// A target without a measured rule constructs none.
#[cfg_attr(
    not(all(target_arch = "aarch64", target_vendor = "apple")),
    allow(dead_code)
)]
struct SetConflictRule {
    /// Hardware: the bytes of one L1d way.
    way_bytes: usize,
    /// Hardware: the L1d associativity, used as the set capacity: a run
    /// conflicts once it puts more than this many lines in one set.
    ways: usize,
    /// Fitted: a run whose byte stride is not a power of two conflicts once
    /// `len^2` exceeds this many times its sets (see [`set_conflict`]).
    spread_onset: usize,
    /// Fitted: the source lines per set one piece keeps live.
    piece_lines_per_set: usize,
    /// Fitted: the shortest piece, below which the per-run cost of the walk
    /// outweighs the set fit.
    min_piece: usize,
}

/// Apple P-core L1d: 128 KiB, 8-way, so a 16 KiB way. The fitted values
/// come from run-length and source-stride scans (`f64` and `c64`, 128
/// columns, source strides of 64 to 520 elements) and were checked on
/// `D x D` transposes for `D` from 32 to 320.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
const SET_CONFLICT_RULE: Option<SetConflictRule> = Some(SetConflictRule {
    way_bytes: 16 << 10,
    ways: 8,
    spread_onset: 400,
    piece_lines_per_set: 2,
    min_piece: 8,
});
/// Why no rule here: the onsets and pieces are fitted per L1 geometry, and
/// no other geometry has been measured; a guessed rule could cut runs that
/// do not conflict. A measured target adds its own constant above.
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
const SET_CONFLICT_RULE: Option<SetConflictRule> = None;

/// The piece length when the source run of a unit-destination layout
/// evicts its own lines before the next step of axis 1 reuses them, else
/// `None`. That reuse needs axis 1 to be the source's reuse axis: the run
/// steps at least one line per position and axis 1 less than one.
///
/// The onset was measured separately for two regimes. A power-of-two byte
/// stride shows a sharp onset at the set capacity, `ways * sets` positions,
/// and cutting below it measured slower. Any other stride shows an earlier,
/// gradual onset near `sqrt(spread_onset * sets)` positions, capped by the
/// set capacity when the stride is a multiple of a line.
///
/// Why only axis 1: when the reuse axis lies further out, the lines of the
/// axes between it and the run are live too, and cutting the run alone is
/// not shown to fit them; such layouts keep the plain walk.
#[inline(always)]
fn set_conflict<T>(rule: &SetConflictRule, dims: &[usize], src_strides: &[isize]) -> Option<usize> {
    let line = strided_kernel::CACHE_LINE_SIZE;
    let step_bytes = src_strides[0].unsigned_abs().checked_mul(size_of::<T>())?;
    if dims.len() < 2 || step_bytes < line || src_strides[1].unsigned_abs() >= line / size_of::<T>()
    {
        return None;
    }
    let twos = step_bytes.trailing_zeros();
    // `gcd(step_bytes, way_bytes)` is at least a line: the run revisits each
    // of its `sets` sets every `sets` positions, so it fills one after
    // `ways * sets` positions.
    let aligned = twos >= line.trailing_zeros();
    let power_of_two = step_bytes.is_power_of_two();
    let sets = rule.way_bytes >> twos.clamp(line.trailing_zeros(), rule.way_bytes.trailing_zeros());
    let len = dims[0];
    // `len > onset` below, without the square root on the plain path.
    let conflicts = (aligned && len > rule.ways * sets)
        || (!power_of_two
            && len
                .checked_mul(len)
                .is_none_or(|square| square > rule.spread_onset * sets));
    if !conflicts {
        return None;
    }
    let onset = if power_of_two {
        rule.ways * sets
    } else {
        let spread = (rule.spread_onset * sets).isqrt();
        if aligned {
            spread.min(rule.ways * sets)
        } else {
            spread
        }
    };
    Some(
        (rule.piece_lines_per_set * sets)
            .min(onset / 2)
            .max(rule.min_piece),
    )
}

/// [`span_injective_dst`] of a layout whose source runs conflict in L1 (see
/// [`set_conflict`]): the inner run is cut into runs of `piece` positions
/// (the last one shorter), and each piece is walked over all outer axes
/// before the next, so a piece's source lines stay resident while the
/// following outer positions reuse them.
///
/// Why only for an injective destination: two pieces visit the outer axes
/// in turn, so a slot reached from two inner positions would be updated in
/// another order than [`span`]'s source order.
///
/// Why out of line, called once per call: the plain walk keeps only the
/// structural test.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn set_conflict_pieces<S, A, T>(
    dst: &mut [S::Slot],
    src: &[T],
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    index: &mut [usize],
    action: &A,
    piece: usize,
) where
    T: Copy,
    S: Store<T>,
    A: Action<S, T>,
{
    let (len, inner_src) = (dims[0], src_strides[0]);
    let mut start = 0;
    while start < len {
        let piece_len = piece.min(len - start);
        // Each piece base is a position of the first run; a wrapped one
        // fails the window check as the plain walk would.
        unit_dst_runs::<S, A, T>(
            dst,
            src,
            piece_len,
            dims,
            dst_strides,
            src_strides,
            dst_offset.wrapping_add(start as isize),
            src_offset.wrapping_add((start as isize).wrapping_mul(inner_src)),
            index,
            action,
        );
        start += piece_len;
    }
}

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
const CONTIGUOUS_PIECE_BYTES: usize = 16 << 10;

/// [`CONTIGUOUS_PIECE_BYTES`] in elements of `T` (at least one).
#[inline(always)]
fn contiguous_piece<T>() -> usize {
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
fn long_contiguous_runs<S, A, T>(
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

/// Binds `$map` to `|x| x` or `|x| conj(x)` over `$t` and evaluates `$body`
/// with it. A pure copy closure lets LLVM lower a contiguous run to
/// `memcpy`.
macro_rules! with_conjugation {
    ($t:ty, $conjugate:expr, |$map:ident| $body:expr) => {
        if $conjugate {
            let $map = |value: $t| $crate::ConjugateValue::maybe_conj(value, true);
            $body
        } else {
            let $map = |value: $t| value;
            $body
        }
    };
}

/// Binds `$map` to the element map of `alpha * op(src)` over `$t` for a
/// payload-typed `alpha` and evaluates `$body` with it.
///
/// Why the identity arm: `1 * (inf + 0i)` is `inf + NaN i`, so `alpha = 1`
/// must copy rather than multiply. Why the zero arm: VectorInterface's
/// `scale(x, 0) = zero(x) * 0`, so a zero scale ignores the source.
macro_rules! with_payload_map {
    ($t:ty, $alpha:expr, $conjugate:expr, |$map:ident| $body:expr) => {{
        let alpha: $t = $alpha;
        let conjugate: bool = $conjugate;
        if ::num_traits::One::is_one(&alpha) {
            $crate::kernel_adapter::movement::with_conjugation!($t, conjugate, |$map| $body)
        } else if ::num_traits::Zero::is_zero(&alpha) {
            let zero = <$t as ::num_traits::Zero>::zero() * alpha;
            let $map = move |_: $t| zero;
            $body
        } else {
            let $map =
                move |value: $t| alpha * $crate::ConjugateValue::maybe_conj(value, conjugate);
            $body
        }
    }};
}

/// Binds `$map` to the element map of a tree-transform scale (see
/// [`TransformScale`](crate::TransformScale)) on `op(src)` over `$t` and
/// evaluates `$body` with it: TensorKit's three source forms, no scale for
/// `One()`, a structural coefficient in its own type, and a payload multiply
/// once `α` is folded in, plus the zero arm of [`with_payload_map!`].
///
/// The structural closure holds the coefficient by reference, so a threaded
/// plan needs only `C: Sync`.
macro_rules! with_transform_map {
    ($t:ty, $scale:expr, $conjugate:expr, |$map:ident| $body:expr) => {{
        let scale = $scale;
        let conjugate: bool = $conjugate;
        if scale.is_identity() {
            $crate::kernel_adapter::movement::with_conjugation!($t, conjugate, |$map| $body)
        } else if scale.is_zero() {
            let zero = scale.apply(<$t as ::num_traits::Zero>::zero());
            let $map = move |_: $t| zero;
            $body
        } else {
            match scale {
                $crate::TransformScale::Structural(coefficient) => {
                    let coefficient = &coefficient;
                    let $map = move |value: $t| {
                        $crate::RecouplingCoefficientAction::scale_by_coefficient(
                            $crate::ConjugateValue::maybe_conj(value, conjugate),
                            *coefficient,
                        )
                    };
                    $body
                }
                $crate::TransformScale::Data(alpha) => {
                    let $map = move |value: $t| {
                        alpha * $crate::ConjugateValue::maybe_conj(value, conjugate)
                    };
                    $body
                }
            }
        }
    }};
}

pub(crate) use {with_conjugation, with_payload_map, with_transform_map};

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    std::thread_local! {
        /// The pieces [`contiguous_pieces`] walked on this thread, and the
        /// longest of them.
        static PIECES: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    pub(super) fn observe_piece(len: usize) {
        PIECES.with(|pieces| {
            let (count, longest) = pieces.get();
            pieces.set((count + 1, longest.max(len)));
        });
    }

    fn take_pieces() -> (usize, usize) {
        PIECES.with(|pieces| pieces.replace((0, 0)))
    }

    /// What: a contiguous run of at most one piece is walked as one loop and
    /// a longer one in pieces of at most [`CONTIGUOUS_PIECE_BYTES`], and on
    /// both stores every element lands where a plain copy puts it, for short
    /// lengths, lengths around the piece size and unaligned starts.
    #[test]
    fn contiguous_runs_copy_whole_or_in_bounded_pieces() {
        let piece = contiguous_piece::<f64>();
        assert_eq!(piece * size_of::<f64>(), CONTIGUOUS_PIECE_BYTES);
        let block = 8;
        let src: Vec<f64> = (0..3 * piece + 8).map(|i| i as f64 + 0.5).collect();
        let lengths = [
            0,
            1,
            block - 1,
            block,
            block + 1,
            2 * block + 1,
            piece - 1,
            piece,
            piece + 1,
            2 * piece + 1,
        ];
        for len in lengths {
            for (dst_offset, src_offset) in [(0, 0), (1, 3), (5, 2)] {
                let layout = [len];
                let baked =
                    BakedFusedLayout::from_compiled_normalized_slices(&layout, &[1], &[1], None);
                let expected = &src[src_offset..src_offset + len];
                let pieces = if len > piece { len.div_ceil(piece) } else { 0 };
                let mut dst = vec![-1.0; len + dst_offset + 1];
                take_pieces();
                span::<Init, _, f64>(
                    &mut dst,
                    &src,
                    baked,
                    dst_offset as isize,
                    src_offset as isize,
                    &mut [0],
                    &Write(|value: f64| value),
                );
                let (count, longest) = take_pieces();
                assert_eq!(count, pieces);
                assert!(longest <= piece);
                assert_eq!(&dst[dst_offset..dst_offset + len], expected);
                assert!(dst[..dst_offset].iter().all(|&value| value == -1.0));
                assert_eq!(dst[dst_offset + len], -1.0);

                // The owned-output path: the margins and `span` together
                // write every slot, and `initialize_owned` returns them.
                let written = crate::owned_overwrite_buffer::initialize_owned::<f64, ()>(
                    len + dst_offset + 1,
                    |uninit| {
                        for slot in &mut uninit[..dst_offset] {
                            slot.write(-1.0);
                        }
                        uninit[dst_offset + len].write(-1.0);
                        span::<Uninit, _, f64>(
                            uninit,
                            &src,
                            baked,
                            dst_offset as isize,
                            src_offset as isize,
                            &mut [0],
                            &Write(|value: f64| value),
                        );
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(take_pieces().0, pieces);
                assert_eq!(written, dst);
            }
        }
    }

    /// What: an outer axis of long contiguous runs pieces every run at
    /// the same bound and keeps each run at its own offsets.
    #[test]
    fn every_long_run_of_a_layout_is_pieced() {
        let piece = contiguous_piece::<f64>();
        let len = piece + 3;
        let src: Vec<f64> = (0..3 * len + 7).map(|i| i as f64).collect();
        let mut dst = vec![0.0; 2 * (len + 2)];
        take_pieces();
        span::<Init, _, f64>(
            &mut dst,
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(
                &[len, 2],
                &[1, (len + 2) as isize],
                &[1, (len + 7) as isize],
                None,
            ),
            0,
            0,
            &mut [0; 2],
            &Write(|value: f64| value),
        );
        assert_eq!(take_pieces(), (4, piece));
        assert_eq!(dst[..len], src[..len]);
        assert_eq!(dst[len + 2..2 * len + 2], src[len + 7..2 * len + 7]);
    }

    /// Walks `dims` through [`set_conflict_pieces`] in pieces of `PIECE`
    /// positions from a source whose axis 1 is unit-strided and whose inner
    /// stride is `way` elements, in both signs, into the dense column-major
    /// destination; each slot must hold `map` of the source element its
    /// multi-index addresses.
    fn assert_pieces_match_formula<T: Copy + PartialEq + core::fmt::Debug>(
        dims: &[usize],
        fill: impl Fn(usize) -> T,
        map: impl Fn(T) -> T + Copy,
    ) {
        const PIECE: usize = 8;
        let way = (16 << 10) / size_of::<T>();
        let len = dims[0];
        assert!(len > PIECE && !len.is_multiple_of(PIECE));
        let outer: Vec<isize> = (1..dims.len())
            .map(|axis| 1 + 2 * (axis as isize - 1))
            .collect();
        let src_len = (len - 1) * way
            + dims[1..]
                .iter()
                .zip(&outer)
                .map(|(&d, &s)| (d - 1) * s as usize)
                .sum::<usize>()
            + 1;
        let src: Vec<T> = (0..src_len).map(&fill).collect();
        let count: usize = dims.iter().product();
        let mut dst_strides = vec![1isize; dims.len()];
        for axis in 1..dims.len() {
            dst_strides[axis] = dst_strides[axis - 1] * dims[axis - 1] as isize;
        }
        for sign in [1isize, -1] {
            let mut src_strides = vec![sign * way as isize];
            src_strides.extend(&outer);
            let src_offset = if sign < 0 {
                ((len - 1) * way) as isize
            } else {
                0
            };
            let mut dst = vec![fill(usize::MAX); count];
            let mut index = vec![0; dims.len()];
            set_conflict_pieces::<Init, _, T>(
                &mut dst,
                &src,
                dims,
                &dst_strides,
                &src_strides,
                0,
                src_offset,
                &mut index,
                &Write(map),
                PIECE,
            );
            for (slot, &value) in dst.iter().enumerate() {
                let (mut rest, mut position) = (slot, src_offset);
                for (&extent, &stride) in dims.iter().zip(&src_strides) {
                    position += (rest % extent) as isize * stride;
                    rest /= extent;
                }
                assert_eq!(
                    value,
                    map(src[position as usize]),
                    "slot {slot}, sign {sign}"
                );
            }
        }
    }

    /// What: the piecewise walk writes every slot of an injective
    /// destination exactly the value its multi-index addresses, for rank 2
    /// and 3, both source stride signs, a run that is not a whole number of
    /// pieces, and real and conjugated complex scalars.
    #[test]
    fn set_conflict_pieces_write_every_slot_from_its_source() {
        use num_complex::Complex64;
        let real = |i: usize| (i % 1009) as f64 + 0.25;
        let complex = |i: usize| Complex64::new((i % 1009) as f64, -((i % 31) as f64) - 0.5);
        for dims in [&[21, 3][..], &[21, 3, 2]] {
            assert_pieces_match_formula(dims, real, |v| v);
            assert_pieces_match_formula(dims, complex, |v: Complex64| v.conj());
        }
    }

    /// What: [`span`] keeps source order on a repeated destination whose
    /// run conflicts in L1: slot `s` is reached from `(s, 0)` and then
    /// `(s - 1, 1)`, and keeps the later; a walk cut into pieces would leave
    /// slot 8 (a piece start) with `(8, 0)`.
    #[test]
    fn span_updates_a_repeated_conflicting_destination_in_source_order() {
        let way = (16 << 10) / size_of::<f64>();
        let len = 21;
        let src: Vec<f64> = (0..(len - 1) * way + 2).map(|i| i as f64).collect();
        let mut dst = vec![-1.0; len + 1];
        span::<Init, _, f64>(
            &mut dst,
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(
                &[len, 2],
                &[1, 1],
                &[way as isize, 1],
                None,
            ),
            0,
            0,
            &mut [0; 2],
            &Write(|value: f64| value),
        );
        let expected: Vec<f64> = (0..=len)
            .map(|slot| match slot {
                0 => 0.0,
                slot => ((slot - 1) * way + 1) as f64,
            })
            .collect();
        assert_eq!(dst, expected);
    }

    /// Stops the traversal at its first element.
    struct StopAtFirst;

    impl Action<Init, f64> for StopAtFirst {
        fn element(&self, slot: &mut f64, value: f64) {
            assert_eq!((*slot, value), (7.0, 42.0));
            panic!("first element visited");
        }
    }

    /// What: a zero-stride extent above `isize::MAX` still visits its first
    /// element rather than walking an empty range.
    #[test]
    #[should_panic(expected = "first element visited")]
    fn span_visits_a_zero_stride_extent_above_isize_max() {
        let dims = [isize::MAX as usize + 1];
        let mut index = [0];
        span::<Init, _, f64>(
            &mut [7.0],
            &[42.0],
            BakedFusedLayout::from_compiled_normalized_slices(&dims, &[0], &[0], None),
            0,
            0,
            &mut index,
            &StopAtFirst,
        );
    }

    /// Counts the visits of a zero-sized run.
    struct Count<'a>(&'a core::cell::Cell<usize>);

    impl Action<Init, ()> for Count<'_> {
        fn element(&self, _: &mut (), _: ()) {
            self.0.set(self.0.get() + 1);
        }
    }

    /// What: a zero-sized source longer than `isize::MAX` with a stride of a
    /// quarter of the address space is walked as exactly its `len`
    /// positions, where a wrapped position would cycle inside its window.
    #[test]
    fn span_walks_exactly_len_positions_of_a_long_zero_sized_run() {
        let quarter = 1usize << (usize::BITS - 2);
        let src = vec![(); 3 * quarter + 1];
        let visits = core::cell::Cell::new(0);
        let mut index = [0];
        span::<Init, _, ()>(
            &mut [()],
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(
                &[4],
                &[0],
                &[quarter as isize],
                None,
            ),
            0,
            0,
            &mut index,
            &Count(&visits),
        );
        assert_eq!(visits.get(), 4);
    }

    /// Records each visited `(dst, src)` offset pair.
    struct Record<'a>(&'a core::cell::RefCell<Vec<(usize, usize)>>);

    impl Action<Init, usize> for Record<'_> {
        fn element(&self, slot: &mut usize, value: usize) {
            self.0.borrow_mut().push((*slot, value));
        }
    }

    /// What: the odometer keeps axis 0 innermost with exact signed offset
    /// arithmetic on negative strides; slot and source values are their
    /// own offsets, so each visit records the pair it addressed.
    #[test]
    fn span_order_keeps_axis_zero_fastest_with_negative_strides() {
        let mut dst: Vec<usize> = (0..400).collect();
        let src: Vec<usize> = (0..400).collect();
        let visits = core::cell::RefCell::new(Vec::new());
        let mut index = [0; 3];
        span::<Init, _, usize>(
            &mut dst,
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(
                &[3, 2, 2],
                &[1, 10, -100],
                &[2, -20, 200],
                None,
            ),
            300,
            60,
            &mut index,
            &Record(&visits),
        );
        let starts = visits
            .borrow()
            .chunks(3)
            .map(|run| run[0])
            .collect::<Vec<_>>();
        assert_eq!(starts, [(300, 60), (310, 40), (200, 260), (210, 240)]);
        assert_eq!(visits.borrow()[..3], [(300, 60), (301, 62), (302, 64)]);

        visits.borrow_mut().clear();
        span::<Init, _, usize>(
            &mut dst,
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(&[3], &[1], &[-2], None),
            0,
            4,
            &mut index[..1],
            &Record(&visits),
        );
        assert_eq!(*visits.borrow(), [(0, 4), (1, 2), (2, 0)]);
    }

    /// What: a repeated destination with a negative source stride is
    /// updated in source position order.
    #[test]
    fn span_updates_a_repeated_destination_in_source_order() {
        let src: Vec<usize> = (0..5).collect();
        let visits = core::cell::RefCell::new(Vec::new());
        let mut index = [0];
        span::<Init, _, usize>(
            &mut [7],
            &src,
            BakedFusedLayout::from_compiled_normalized_slices(&[3], &[0], &[-2], None),
            0,
            4,
            &mut index,
            &Record(&visits),
        );
        assert_eq!(*visits.borrow(), [(7, 4), (7, 2), (7, 0)]);
    }
}
