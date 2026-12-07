//! The host span walk: a two-operand block move that neither a whole planned
//! role (Strided's `UpdatePlan`) nor Strided's raw kernels serve (see
//! `host_scalar_kernels::combine_fused_layout`) walks its fused layout
//! through [`span`], generic over the destination [`Store`] and the
//! per-element [`Action`].
//!
//! [`span`] (any destination) and [`span_injective_dst`] (a destination
//! proved injective) share one walk: one odometer over the outer axes, with
//! the run kernel chosen once per call by the inner strides. Runs that step
//! by one in the destination and stride through the source take one walk,
//! [`unit_dst_runs`], whose strategy ([`UnitDstWalk`]: the inner loop form
//! and whether a run is cut by an L1 set-conflict rule) is a per-target
//! constant for each of the two proofs.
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

/// How a walk steps through unit-destination runs: runs that step by one in
/// the destination and by `src_strides[0] != 0` in a sized source, each
/// `dims[0]` positions long. Every strategy addresses the same `(dst, src)`
/// pairs; they differ in the inner loop form and in whether a run is cut,
/// which changes the visit order and so needs an injective destination.
///
/// Why two loop forms rather than one: the machine form of the plain loop
/// is the vectorizer's choice per caller. In [`span`]'s callers it is a
/// four-way interleave; in the pack writer it is a loop versioned on a unit
/// source stride (dead here) whose general stride runs one element per
/// taken branch. The four-wide form fixes four strided loads per iteration,
/// but its group setup and call cost short runs about a nanosecond each
/// (measured on Apple M4 Max), and on x86_64 it cost them up to about 1.2
/// times the plain loop's time. Each caller proof therefore names its form
/// per target ([`span`]: always [`UnitDstWalk::Plain`];
/// [`span_injective_dst`]: [`INJECTIVE_UNIT_DST_WALK`]).
#[derive(Clone, Copy)]
enum UnitDstWalk {
    /// [`plain_runs`]: one position per iteration, every run whole and in
    /// source order, so a repeated destination keeps [`span`]'s order.
    Plain,
    /// [`four_wide_runs`], four positions per iteration ([`short_runs`] for
    /// runs of at most four positions, which have no group), with runs whose
    /// source lines conflict in L1 under the rule cut by
    /// [`set_conflict_pieces`]. Only for an injective destination.
    // A target whose injective walk is plain constructs none outside tests.
    #[cfg_attr(
        not(all(target_arch = "aarch64", target_vendor = "apple")),
        allow(dead_code)
    )]
    FourWide(Option<SetConflictRule>),
}

/// [`span_injective_dst`]'s walk on Apple cores, where both the four-wide
/// form and the cut were measured to pay: the four-wide form in the pack
/// writer, and the cut by the P-core L1d. That L1d is 128 KiB, 8 ways of
/// 16 KiB, 64 B lines (8 ways and the way size measured by dependent-load
/// cycles; the line size is the one the measured onsets follow). Once source
/// lines are refetched, strides that are not a power of two lose from 3 to 4
/// lines of one pass per set, for a cause not identified; 2 is inside every
/// measured tolerance. Powers of two tolerate 8 alone, but pieces of 8
/// measured slower than pieces of 2 on `D x D` transposes, so one value
/// serves both. For strides of 4 to 32 KiB (4 to 1 sets reached) pieces of 8
/// positions were the fastest of 2 to 32, except `f64` at 4 KiB, where 16
/// was 10 to 14 % faster; shorter pieces lose to the per-run cost, longer
/// ones to the sets.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
const INJECTIVE_UNIT_DST_WALK: UnitDstWalk = UnitDstWalk::FourWide(Some(SetConflictRule {
    line_bytes: 64,
    way_bytes: 16 << 10,
    ways: 8,
    piece_lines_per_set: 2,
    min_piece: 8,
}));
/// [`span_injective_dst`]'s walk elsewhere: plain, as [`span`]'s. Each
/// strategy is enabled per core where it was measured to pay. On an x86_64
/// core with a 32 KiB 8-way L1d (Cascade Lake), the pack path already ran
/// the plain loop's four-way interleave and the four-wide form cost short
/// runs up to about 1.2 times its time; the plain walk did not show the
/// conflict loss, and cutting by the rule with that core's geometry took
/// 0.92 to 1.39 times the plain walk's time. Adding a core takes its
/// geometry constants plus a measurement there.
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
const INJECTIVE_UNIT_DST_WALK: UnitDstWalk = UnitDstWalk::Plain;

/// The walk of unit-destination runs (see [`UnitDstWalk`]) under
/// `strategy`, a constant at every call, so each caller keeps only its own
/// form.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn unit_dst_runs<S, A, T>(
    strategy: UnitDstWalk,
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
    match strategy {
        UnitDstWalk::Plain => plain_runs::<S, A, T>(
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
        ),
        UnitDstWalk::FourWide(rule) => {
            if let Some(piece) = rule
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
            } else if len <= 4 {
                short_runs::<S, A, T>(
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
            } else {
                four_wide_runs::<S, A, T>(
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
            }
        }
    }
}

/// [`UnitDstWalk::Plain`]'s loop over runs of `len` positions.
///
/// Why not strided's serial replay (`replay_map_raw_serial`): it takes these
/// scalars without `Send + Sync` and without allocating, but is 1.1 to 1.3
/// times slower than this walk on runs whose source lines do not conflict.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn plain_runs<S, A, T>(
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

/// [`UnitDstWalk::FourWide`]'s loop over runs of `len > 4` positions, four
/// positions per iteration.
///
/// Why out of line, called once per walk: inlined, the four loads and stores
/// were scheduled in each caller's context, and in the pack writer every
/// store went next to its load, so no two stores were paired. As one
/// function taking both slices, every caller runs one schedule.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn four_wide_runs<S, A, T>(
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
    // The `quads = last / 4` groups of `4 * step` source slots fit the
    // window of `last * step + 1` slots, so `4 * step` does not wrap when
    // there is a group; without one, the chunk size need only be nonzero.
    // Why not `saturating_mul`: its result is opaque to LLVM, which then
    // versions the group loop on a group of one slot.
    let quads = last / 4;
    let group = step.wrapping_mul(4).max(4);
    // Why `chunks_exact`, not `step_by`: zipping two TrustedRandomAccess
    // iterators gives one counted exit test per iteration; `step_by` keeps
    // a second remaining-length test per element. The at most four
    // positions after the groups are indexed.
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
                let (body, rest) = slots.split_at_mut(4 * quads);
                for ([s0, s1, s2, s3], chunk) in body
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(values.chunks_exact(group))
                {
                    action.element(s0, chunk[0]);
                    action.element(s1, chunk[step]);
                    action.element(s2, chunk[2 * step]);
                    action.element(s3, chunk[3 * step]);
                }
                for (position, slot) in (4 * quads..).zip(rest) {
                    action.element(slot, values[position * step]);
                }
            }
        );
    } else {
        let top = group - 1;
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
                let (body, rest) = slots.split_at_mut(4 * quads);
                for ([s0, s1, s2, s3], chunk) in body
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(values.rchunks_exact(group))
                {
                    action.element(s0, chunk[top]);
                    action.element(s1, chunk[top - step]);
                    action.element(s2, chunk[top - 2 * step]);
                    action.element(s3, chunk[top - 3 * step]);
                }
                for (position, slot) in (4 * quads..).zip(rest) {
                    action.element(slot, values[last * step - position * step]);
                }
            }
        );
    }
}

/// [`UnitDstWalk::FourWide`]'s loop over runs of at most four positions,
/// which have no group of four: each position is indexed in its run's
/// source window.
///
/// Why inline: a walk of such runs is typically a whole small block, so
/// the out-of-line call and the group setup of [`four_wide_runs`] would be
/// a large share of it, and with no group there is no store pairing for
/// the call to protect.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn short_runs<S, A, T>(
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
    let (step, src_first) = (inner_src.unsigned_abs(), run_first(inner_src, src_size));
    odometer!(
        dims,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        index,
        |dst_base, src_base| {
            let slots = &mut dst[run_window(dst_base, 0, len)];
            let values = &src[run_window(src_base, src_first, src_size)];
            for (position, slot) in (0..).zip(slots) {
                // `src_first` is 0 or `last * step`; the position's slot lies between.
                let at = if inner_src > 0 {
                    position * step
                } else {
                    src_first - position * step
                };
                action.element(slot, values[at]);
            }
        }
    );
}

/// One target's L1d geometry and the piece sizes measured on it, for
/// [`UnitDstWalk::FourWide`].
// A target whose injective walk is plain constructs none outside tests.
#[cfg_attr(
    not(all(target_arch = "aarch64", target_vendor = "apple")),
    allow(dead_code)
)]
#[derive(Clone, Copy)]
struct SetConflictRule {
    /// Hardware: the bytes of one L1d line.
    line_bytes: usize,
    /// Hardware: the bytes of one L1d way; lines whose addresses differ by a
    /// multiple of it share a set, so there are `way_bytes / line_bytes`
    /// sets.
    way_bytes: usize,
    /// Hardware: the L1d associativity, the distinct lines one set holds.
    ways: usize,
    /// Measured: the source lines one pass of a piece may put in one set.
    piece_lines_per_set: usize,
    /// Measured: the shortest piece. Below it the per-run cost of the walk
    /// outweighs the set fit; it binds when a run reaches 4 sets or fewer.
    min_piece: usize,
}

/// The most sets any rule's geometry has; bounds [`max_lines_per_set`]'s
/// stack scratch.
const MAX_SETS: usize = 256;

// [`max_lines_per_set`] takes the set count to be a power of two that fits
// its scratch.
const _: () = if let UnitDstWalk::FourWide(Some(rule)) = INJECTIVE_UNIT_DST_WALK {
    let sets = rule.way_bytes / rule.line_bytes;
    assert!(rule.line_bytes.is_power_of_two() && rule.way_bytes.is_multiple_of(rule.line_bytes));
    assert!(sets.is_power_of_two() && sets <= MAX_SETS);
};

/// The piece length when the source lines one sweep of axis 1 reads put more
/// than `ways` distinct lines into some L1 set, so that lines are evicted
/// before the next column reuses them; else `None`. That reuse needs axis 1
/// to be the source's reuse axis: the run steps whole lines per position and
/// axis 1 less than one line.
///
/// The count is [`max_lines_per_set`] of the whole sweep, not of one run: a
/// stride with an odd factor sends the line groups of later columns into the
/// sets of earlier ones, which is why such strides conflict at shorter runs
/// than a power of two. A stride that is not a whole number of lines moves
/// each position to a new line in a different column and is not cut.
///
/// Why only axis 1: when the reuse axis lies further out, the lines of the
/// axes between it and the run are live too, and cutting the run alone is
/// not shown to fit them; such layouts keep the plain walk.
#[inline(always)]
fn set_conflict<T>(rule: &SetConflictRule, dims: &[usize], src_strides: &[isize]) -> Option<usize> {
    let element = size_of::<T>();
    let line = rule.line_bytes;
    let step_bytes = src_strides[0].unsigned_abs().checked_mul(element)?;
    let column_step = src_strides.get(1)?.unsigned_abs().saturating_mul(element);
    if step_bytes == 0 || !step_bytes.is_multiple_of(line) || column_step >= line {
        return None;
    }
    let (len, columns) = (dims[0], dims[1]);
    // The lines of position 0 over all columns, taking the run to start a
    // line; a misaligned base adds at most one line group.
    let groups = (columns - 1)
        .saturating_mul(column_step)
        .saturating_add(element)
        .div_ceil(line);
    let sets = rule.way_bytes / line;
    let stride_lines = step_bytes / line;
    // One run reaches `sets / gcd(stride_lines, sets)` sets.
    let reached = sets >> stride_lines.trailing_zeros().min(sets.trailing_zeros());
    let piece = (rule.piece_lines_per_set * reached).max(rule.min_piece);
    // Why the piece is decided before the count: a run no longer than one
    // piece is walked whole either way, and the count costs up to
    // `reached + len` steps, more than the walk of a short run. Past this
    // test `len > 2 * reached`, so the count is a fraction of the walk.
    if piece >= len || max_lines_per_set(stride_lines, len, groups, sets) <= rule.ways {
        return None;
    }
    Some(piece)
}

/// The most distinct lines one L1 set receives from the lines
/// `i * stride_lines + j` for `i < len` and `j < groups` (line indices, the
/// set of a line being its index modulo `sets`, a power of two of at most
/// [`MAX_SETS`]).
///
/// When `groups >= stride_lines` the lines form one range. Otherwise they
/// are distinct: position `i` starts at set `g * k` (`g = gcd(stride_lines,
/// sets)`), and `k` steps through all `sets / g` values in turn, so a set
/// receives `len * (groups / sets)` lines from whole turns of the groups plus
/// one for each start inside the window of `groups % sets` sets ending at it.
fn max_lines_per_set(stride_lines: usize, len: usize, groups: usize, sets: usize) -> usize {
    if groups >= stride_lines {
        return (len - 1)
            .saturating_mul(stride_lines)
            .saturating_add(groups)
            .div_ceil(sets);
    }
    let g = 1 << stride_lines.trailing_zeros().min(sets.trailing_zeros());
    let reached = sets / g;
    let step = (stride_lines / g) % reached;
    let (turns, rest) = (len / reached, len % reached);
    // Consecutive starts that fit in one window.
    let window = (groups % sets).div_ceil(g);
    let whole = len.saturating_mul(groups / sets) + turns * window;
    if rest == 0 || window == 0 {
        return whole;
    }
    if window >= reached || rest.min(window) == 1 {
        return whole + rest.min(window);
    }
    // The starts of the last, partial turn: `i * step mod reached` for
    // `i < rest`; the most of them in a cyclic window of `window`.
    let mut started = [false; MAX_SETS];
    let started = &mut started[..reached];
    let mut k = 0;
    for _ in 0..rest {
        started[k] = true;
        k += step;
        if k >= reached {
            k -= reached;
        }
    }
    let mut inside = started[..window].iter().filter(|&&s| s).count();
    let mut most = inside;
    for first in 1..reached {
        inside += usize::from(started[(first + window - 1) % reached]);
        inside -= usize::from(started[first - 1]);
        most = most.max(inside);
    }
    whole + most
}

/// [`UnitDstWalk::FourWide`] of a layout whose source runs conflict in L1
/// (see [`set_conflict`]): the inner run is cut into runs of `piece`
/// positions (the last one shorter), and each piece is walked by
/// [`four_wide_runs`] over all outer axes before the next, so a piece's
/// source lines stay resident while the following outer positions reuse
/// them.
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
        four_wide_runs::<S, A, T>(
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

    /// What: the per-set line count of a sweep, against hand counts over 256
    /// sets of lines `i * stride + j` (`i < len`, `j < groups`).
    #[test]
    fn max_lines_per_set_counts_the_whole_sweep() {
        // Stride 32 lines: starts at sets 32 * (i mod 8), 16 groups stay
        // inside one start's 32 sets, so each set gets len / 8 lines.
        assert_eq!(max_lines_per_set(32, 64, 16, 256), 8);
        assert_eq!(max_lines_per_set(32, 72, 16, 256), 9);
        // Stride 48 lines (3 * 16): starts at sets 16 * (3i mod 16), and 32
        // groups span two starts, so each set gets 2 * len / 16 lines.
        assert_eq!(max_lines_per_set(48, 64, 32, 256), 8);
        assert_eq!(max_lines_per_set(48, 80, 32, 256), 10);
        // With 4 groups the same stride keeps one start per set: len / 16.
        assert_eq!(max_lines_per_set(48, 80, 4, 256), 5);
        // len 72: 4 whole turns (8 lines) plus starts 3i mod 16 for i < 8,
        // {0, 3, 6, 9, 12, 15, 2, 5}, of which 2 and 3 share a window.
        assert_eq!(max_lines_per_set(48, 72, 32, 256), 10);
        // Groups as wide as the stride: one range of 128 * 16 lines.
        assert_eq!(max_lines_per_set(16, 128, 16, 256), 8);
        assert_eq!(max_lines_per_set(16, 129, 16, 256), 9);
    }

    /// What: a run is cut only when its sweep overfills a set and it is
    /// longer than one piece, the piece holds the measured lines per set of
    /// one pass, and a stride that is not a whole number of lines is never
    /// cut (Apple's geometry, any target).
    #[test]
    fn set_conflict_cuts_only_overfilled_line_multiple_strides() {
        use num_complex::Complex64;
        let rule = SetConflictRule {
            line_bytes: 64,
            way_bytes: 16 << 10,
            ways: 8,
            piece_lines_per_set: 2,
            min_piece: 8,
        };
        // 2048 B stride (power of two, 8 sets reached), 128 f64 columns.
        assert_eq!(set_conflict::<f64>(&rule, &[64, 128], &[256, 1]), None);
        assert_eq!(set_conflict::<f64>(&rule, &[72, 128], &[256, 1]), Some(16));
        // 3072 B stride (16 sets reached): 128 c64 columns overfill at 80,
        // 16 columns do not.
        assert_eq!(
            set_conflict::<Complex64>(&rule, &[64, 128], &[192, 1]),
            None
        );
        assert_eq!(
            set_conflict::<Complex64>(&rule, &[80, 128], &[192, 1]),
            Some(32)
        );
        assert_eq!(set_conflict::<Complex64>(&rule, &[80, 16], &[192, 1]), None);
        // 192 B stride (3 lines, all 256 sets reached, so a piece is 512
        // positions): a run of 9 is never cut, also when 16384 columns
        // (2048 line groups, (8 * 3 + 2048) / 256 > 8 lines per set)
        // overfill the sets.
        assert_eq!(set_conflict::<f64>(&rule, &[9, 16], &[24, 1]), None);
        assert_eq!(set_conflict::<f64>(&rule, &[9, 16384], &[24, 1]), None);
        // 1568 B stride: not a multiple of the line.
        assert_eq!(
            set_conflict::<Complex64>(&rule, &[512, 128], &[98, 1]),
            None
        );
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

    /// What: a unit-stride destination run of every length around the
    /// four-position source groups reads each position `p` of every run
    /// from `src_base + p * stride`, for both stride signs, through `span`,
    /// through `span_injective_dst` and through every [`UnitDstWalk`] on
    /// any target.
    #[test]
    fn unit_destination_runs_read_every_strided_position() {
        let src: Vec<f64> = (0..200).map(|i| i as f64).collect();
        for len in 1..=9 {
            for stride in [3isize, -3, -1] {
                let dst_stride = len as isize + 2;
                let src_offset: isize = if stride < 0 { 120 } else { 5 };
                let (dims, dst_strides, src_strides) = ([len, 2], [1, dst_stride], [stride, 40]);
                let layout = BakedFusedLayout::from_compiled_normalized_slices(
                    &dims,
                    &dst_strides,
                    &src_strides,
                    None,
                );
                for walk in 0..4 {
                    let mut dst = vec![-1.0; 2 * dst_stride as usize];
                    let copy = Write(|value: f64| value);
                    let mut index = [0; 2];
                    match walk {
                        0 => span::<Init, _, f64>(
                            &mut dst, &src, layout, 1, src_offset, &mut index, &copy,
                        ),
                        1 => span_injective_dst::<Init, _, f64>(
                            &mut dst, &src, layout, 1, src_offset, &mut index, &copy,
                        ),
                        _ => unit_dst_runs::<Init, _, f64>(
                            [UnitDstWalk::Plain, UnitDstWalk::FourWide(None)][walk - 2],
                            &mut dst,
                            &src,
                            &dims,
                            &dst_strides,
                            &src_strides,
                            1,
                            src_offset,
                            &mut index,
                            &copy,
                        ),
                    }
                    for column in 0..2 {
                        let run = 1 + column * dst_stride as usize;
                        for p in 0..len {
                            let want =
                                (src_offset + 40 * column as isize + p as isize * stride) as f64;
                            assert_eq!(dst[run + p], want, "len {len} stride {stride} walk {walk}");
                        }
                        assert_eq!(dst[run - 1], -1.0);
                        assert_eq!(dst[run + len], -1.0);
                    }
                }
            }
        }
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
