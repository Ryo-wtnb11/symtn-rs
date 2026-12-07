use super::*;

/// One target's L1d geometry and the piece sizes measured on it, for
/// [`UnitDstWalk::FourWide`].
// A target whose injective walk is plain constructs none outside tests.
#[cfg_attr(
    not(all(target_arch = "aarch64", target_vendor = "apple")),
    allow(dead_code)
)]
#[derive(Clone, Copy)]
pub(super) struct SetConflictRule {
    /// Hardware: the bytes of one L1d line.
    pub(super) line_bytes: usize,
    /// Hardware: the bytes of one L1d way; lines whose addresses differ by a
    /// multiple of it share a set, so there are `way_bytes / line_bytes`
    /// sets.
    pub(super) way_bytes: usize,
    /// Hardware: the L1d associativity, the distinct lines one set holds.
    pub(super) ways: usize,
    /// Measured: the source lines one pass of a piece may put in one set.
    pub(super) piece_lines_per_set: usize,
    /// Measured: the shortest piece. Below it the per-run cost of the walk
    /// outweighs the set fit; it binds when a run reaches 4 sets or fewer.
    pub(super) min_piece: usize,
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
pub(super) fn set_conflict<T>(
    rule: &SetConflictRule,
    dims: &[usize],
    src_strides: &[isize],
) -> Option<usize> {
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
pub(super) fn max_lines_per_set(
    stride_lines: usize,
    len: usize,
    groups: usize,
    sets: usize,
) -> usize {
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
pub(super) fn set_conflict_pieces<S, A, T>(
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
