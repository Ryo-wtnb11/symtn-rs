use super::*;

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
pub(super) enum UnitDstWalk {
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
pub(super) const INJECTIVE_UNIT_DST_WALK: UnitDstWalk =
    UnitDstWalk::FourWide(Some(SetConflictRule {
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
pub(super) const INJECTIVE_UNIT_DST_WALK: UnitDstWalk = UnitDstWalk::Plain;

/// The walk of unit-destination runs (see [`UnitDstWalk`]) under
/// `strategy`, a constant at every call, so each caller keeps only its own
/// form.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn unit_dst_runs<S, A, T>(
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
pub(super) fn four_wide_runs<S, A, T>(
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
