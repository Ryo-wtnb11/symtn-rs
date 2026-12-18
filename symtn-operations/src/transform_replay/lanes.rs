//! Lane-sliced direct replay of a canonical destination: one fork of `W`
//! lanes, in which lane `j` writes, of every inactive layout and every
//! Single, exactly the part it owns ([`TreeTransformLaneGeometry::bounds`]):
//! the whole item for most, a row range for an item of a split class. The destination is handed out with
//! `split_at_mut` before the fork, so ownership needs no hull runs and no
//! unsafe code.
//!
//! A lane's slice of one role is a row range of the role's mixed-radix index
//! (axis 0 least significant). The kernels walk boxes, not ranges: a box is a
//! range that is the full extent of the axes below one axis and a sub-range
//! of that axis ([`role_box`]), and any range splits into a few boxes
//! ([`next_box`]).

use core::ops::Range;

use symtn_dense::lanes::{self, recycle, Cut, SplitTables, Work};

use super::writers::{scheduled_single, DestinationWriter};
use super::*;
use crate::transform_structure::{LaneBound, TreeTransformDirectItem, TreeTransformLaneGeometry};
use crate::BakedFusedLayout;

/// The dims of one box: inline up to the rank metadata width.
type BoxDims = smallvec::SmallVec<[usize; INLINE_FUSED_RANK]>;

/// The length of the box of `r..end` that starts at `r`, at most `cap` rows,
/// over the ascending `levels` (`levels[0] = 1`, each dividing the next) of
/// a role of `total` rows: the largest level `P` with `P | r` and
/// `P <= min(end - r, cap)`, as many multiples of it as fit before the next
/// multiple of the level above it (of `total` at the top), `end` and `cap`.
#[inline]
pub(super) fn next_box(levels: &[usize], total: usize, r: usize, end: usize, cap: usize) -> usize {
    let room = (end - r).min(cap);
    let m = levels
        .iter()
        .rposition(|&level| r.is_multiple_of(level) && level <= room)
        .unwrap_or(0);
    let (level, upper) = (levels[m], levels.get(m + 1).copied().unwrap_or(total));
    let limit = end.min(r - r % upper + upper);
    level * ((limit - r) / level).min(cap / level)
}

/// `role` restricted to its index rows `rows`, which must be a box (see the
/// module docs), and the shifts of its destination and source offsets. The
/// box keeps the axes below its own and shortens its own axis; the axes
/// above it become the offset shifts. O(rank); copies at most rank dims into
/// `dims`.
#[inline]
pub(super) fn role_box<'a>(
    role: BakedFusedLayout<'a>,
    rows: Range<usize>,
    dims: &'a mut BoxDims,
) -> (BakedFusedLayout<'a>, isize, isize) {
    let (extents, dst_strides, src_strides) = (role.dims(), role.dst_strides(), role.src_strides());
    let (start, len) = (rows.start, rows.len());
    let (mut axis, mut weight, mut level) = (0, 1, 1);
    for (a, &extent) in extents.iter().enumerate() {
        if level <= len && start.is_multiple_of(level) && len.is_multiple_of(level) {
            (axis, weight) = (a, level);
        }
        level *= extent;
    }
    let (mut dst, mut src, mut level) = (0isize, 0isize, weight);
    for a in axis..extents.len() {
        let digit = ((start / level) % extents[a]) as isize;
        dst += digit * dst_strides[a];
        src += digit * src_strides[a];
        level *= extents[a];
    }
    let extent = len / weight;
    debug_assert!((start / weight) % extents[axis] + extent <= extents[axis]);
    dims.clear();
    dims.extend_from_slice(&extents[..axis]);
    // A one-row box of an inner axis is the axes below it alone.
    let keep = if extent > 1 || axis == 0 {
        dims.push(extent);
        axis + 1
    } else {
        axis
    };
    (
        BakedFusedLayout::from_compiled_normalized_slices(
            dims,
            &dst_strides[..keep],
            &src_strides[..keep],
            None,
        ),
        dst,
        src,
    )
}

/// Calls `write(box, dst_shift, src_shift)` for the boxes covering `rows` of
/// `role`, in row order.
#[inline(always)]
pub(super) fn for_each_box(
    role: BakedFusedLayout<'_>,
    rows: Range<usize>,
    mut write: impl FnMut(BakedFusedLayout<'_>, isize, isize) -> Result<(), OperationError>,
) -> Result<(), OperationError> {
    let mut levels = BoxDims::new();
    let mut total = 1;
    for &extent in role.dims() {
        levels.push(total);
        total *= extent;
    }
    let mut dims = BoxDims::new();
    let mut r = rows.start;
    while r < rows.end {
        let len = next_box(&levels, total, r, rows.end, usize::MAX);
        let (layout, dst, src) = role_box(role, r..r + len, &mut dims);
        write(layout, dst, src)?;
        r += len;
    }
    Ok(())
}

/// The per-lane destination slices of one call, `lanes × pieces`, lane-major,
/// and the lanes' bounds; between calls only the allocations are kept.
#[derive(Default)]
pub(super) struct LanePieces(Vec<&'static mut [()]>, Vec<LaneBound>);

/// A clone starts empty: the table holds no state between calls.
impl Clone for LanePieces {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl core::fmt::Debug for LanePieces {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LanePieces")
            .field("capacity", &self.0.capacity())
            .finish()
    }
}

impl LanePieces {
    pub(super) fn retained_bytes(&self) -> usize {
        self.0.capacity() * core::mem::size_of::<&mut [()]>()
            + self.1.capacity() * core::mem::size_of::<LaneBound>()
    }
}

/// Writes every inactive layout and every Single of `schedule` into `dst`
/// in one fork of `lanes` lanes on `exec`: lane `j` writes its share of each
/// piece of `geometry` ([`TreeTransformLaneGeometry::bounds`]), and only that.
#[allow(clippy::too_many_arguments)]
pub(super) fn lane_direct<W, T, D>(
    exec: lanes::Exec<'_>,
    geometry: &TreeTransformLaneGeometry,
    lanes: usize,
    layouts: &TreeTransformLayoutTable,
    blocks: &[TreeTransformBlock],
    schedule: &TreeTransformParallelSchedule,
    dst: &mut [T],
    src: &[D],
    writer: &W,
    fused_indices: &mut [usize],
    store: &mut LanePieces,
    tables: &mut SplitTables,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: Copy + Sync,
{
    let pieces = geometry.pieces();
    let required = pieces.last().map_or(0, |piece| piece.start + piece.len());
    if dst.len() != required {
        return Err(OperationError::ElementCountMismatch {
            expected: required,
            actual: dst.len(),
        });
    }
    let LanePieces(store, bounds) = store;
    geometry.bounds(lanes, bounds);
    let bounds = &bounds[..];
    let mut table: Vec<&mut [T]> = recycle(core::mem::take(store));
    table.resize_with(lanes * pieces.len(), Default::default);
    let mut rest = dst;
    for (index, piece) in pieces.iter().enumerate() {
        // The lanes' parts of a piece follow the lane order.
        for lane in 0..lanes {
            let strips = TreeTransformLaneGeometry::strips(piece, lane, bounds);
            let (part, tail) = core::mem::take(&mut rest).split_at_mut(piece.unit * strips.len());
            table[lane * pieces.len() + index] = part;
            rest = tail;
        }
    }
    let rank = layouts.max_fused_rank();
    let work = LaneDirect {
        writer,
        geometry,
        layouts,
        blocks,
        schedule,
        src,
        lanes,
        bounds,
        rank,
        target: core::marker::PhantomData,
    };
    let mut lane = Lane {
        pieces: &mut table[..],
        first: 0,
        kernels: writer.kernels(),
        zero_strides: Vec::new(),
        index: LaneIndex::Shared(fused_indices),
    };
    let mut states = vec![(); lanes];
    let split = super::chunk::split(lanes, |lane, cut| work.cut(lane, cut), tables);
    let ran = lanes::run_native(
        exec,
        &work,
        split,
        &mut states,
        core::slice::from_mut(&mut lane),
    );
    drop(lane);
    *store = recycle(table);
    super::chunk::outcome(ran)
}

/// The lane fork's shared inputs; job `j` is lane `j`.
struct LaneDirect<'a, 't, 'd, W, T, D> {
    writer: &'a W,
    geometry: &'a TreeTransformLaneGeometry,
    layouts: &'a TreeTransformLayoutTable,
    blocks: &'a [TreeTransformBlock],
    schedule: &'a TreeTransformParallelSchedule,
    src: &'a [D],
    lanes: usize,
    bounds: &'a [LaneBound],
    rank: usize,
    target: core::marker::PhantomData<fn(&'t mut [&'d mut [T]])>,
}

/// The lanes `first..` of a split: their piece slices (one row of the table
/// per lane), kernel state and traversal scratch.
struct Lane<'t, 'd, T, K> {
    pieces: &'t mut [&'d mut [T]],
    first: usize,
    kernels: K,
    zero_strides: Vec<isize>,
    index: LaneIndex<'t>,
}

impl<'t, 'd, W, T, D> LaneDirect<'_, 't, 'd, W, T, D>
where
    W: DestinationWriter<T, D>,
{
    fn cut(
        &self,
        lane: &mut Lane<'t, 'd, T, W::Kernels>,
        cut: Cut,
    ) -> Result<Lane<'t, 'd, T, W::Kernels>, OperationError> {
        let at = (cut.job - lane.first) * self.geometry.pieces().len();
        let (left, right) = core::mem::take(&mut lane.pieces).split_at_mut(at);
        lane.pieces = left;
        Ok(Lane {
            pieces: right,
            first: cut.job,
            kernels: self.writer.kernels(),
            zero_strides: Vec::new(),
            index: lane.index.split_off(cut.left, cut.threads, self.rank),
        })
    }
}

impl<'t, 'd, W, T, D> Work for LaneDirect<'_, 't, 'd, W, T, D>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: Copy + Sync,
{
    type Job = ();
    type Lane = Lane<'t, 'd, T, W::Kernels>;
    type Error = OperationError;

    fn count(&self) -> usize {
        self.lanes
    }

    fn run(
        &self,
        job: usize,
        _: &mut (),
        lane: &mut Self::Lane,
        exec: lanes::Exec<'_>,
    ) -> Result<(), OperationError> {
        let count = self.geometry.pieces().len();
        let Lane {
            pieces,
            first,
            kernels,
            zero_strides,
            index,
        } = lane;
        let pieces = &mut pieces[(job - *first) * count..][..count];
        let index = &mut index.get()[..self.rank];
        let mut exec = exec.into_token();
        // A box is never a compiled plan's role, so the gate is never asked.
        let mut gate = LeafGate::new(0);
        let inactive =
            self.schedule
                .inactive
                .iter()
                .map(|&layout| TreeTransformDirectItem::Inactive {
                    layout: layout as usize,
                });
        let singles = self
            .schedule
            .singles
            .iter()
            .map(|&block| TreeTransformDirectItem::Single { block });
        for item in inactive.chain(singles) {
            let entry = match item {
                TreeTransformDirectItem::Inactive { layout } => layout,
                TreeTransformDirectItem::Single { block } => {
                    scheduled_single(self.blocks, block)?.0
                }
            };
            let Some(at) = self.geometry.piece_of(entry) else {
                continue;
            };
            let piece = self.geometry.pieces()[at];
            let strips = TreeTransformLaneGeometry::strips(&piece, job, self.bounds);
            if strips.is_empty() {
                continue;
            }
            let per_strip = self.layouts.entry(entry).element_count / piece.count;
            self.writer.direct(
                kernels,
                zero_strides,
                item,
                self.src,
                &mut *pieces[at],
                (piece.start + piece.unit * strips.start) as isize,
                exec.reborrow(),
                &mut gate,
                index,
                Some(per_strip * strips.start..per_strip * strips.end),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
