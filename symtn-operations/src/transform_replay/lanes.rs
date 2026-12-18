//! Lane-sliced replay of a canonical destination: one fork of `W` lanes, in
//! which lane `j` writes, of every inactive layout, every Single and every
//! recoupling group, exactly the part it owns
//! ([`TreeTransformLaneGeometry::bounds`]): the whole item for most, a row
//! range for an item of a split class. The destination is handed out with
//! `split_at_mut` before the fork, so ownership needs no hull runs and no
//! unsafe code.
//!
//! A group's rows are row-separable: row `r` of every destination is
//! `sum_s U[d, s] x_s[r]` over the same row `r` of every source. So a lane
//! runs the group for its rows alone, in tiles ([`LaneGroups::tile`]): it
//! packs the tile's rows of the `k` sources into its scratch, runs the
//! product against `U^T` on its own token ([`LaneGemm`]) and scatters the
//! `n` destination rows. Each source is read and each destination written
//! once, and a lane's scratch is one tile, not the group.
//!
//! A lane's slice of one role is a row range of the role's mixed-radix index
//! (axis 0 least significant). The kernels walk boxes, not ranges: a box is a
//! range that is the full extent of the axes below one axis and a sub-range
//! of that axis ([`role_box`]), and any range splits into a few boxes
//! ([`next_box`]).

use core::ops::Range;

use core::num::NonZeroUsize;

use symtn_dense::lanes::{self, recycle, Cut, SplitTables, Work};
use symtn_dense::{DenseDType, DenseScalar, DenseView, DenseViewMut, LaneGemm};

use super::writers::{box_index, scheduled_single, DestinationWriter, TileRows};
use super::*;
use crate::kernel_adapter::movement::{span_injective_dst, with_conjugation, Init};
use crate::transform_structure::{
    LaneBound, LanePlan, TreeTransformDirectItem, TreeTransformLaneGeometry,
    TreeTransformRecouplingPlan,
};
use crate::{BakedFusedLayout, DenseBlockScalar};

/// The scratch bytes of one tile, its `k` packed source rows and `n`
/// product rows.
///
/// Why 16 KiB: a tile's scratch is written and read once while `k` source
/// and `n` destination streams pass through it, so it must leave room in L1d
/// for their lines; 16 KiB is half the smallest L1d in use (32 KiB on
/// x86-64, 48-128 KiB elsewhere). In bytes, so the tile's rows scale with the
/// scalar size and with `k + n`.
// ponytail: one constant; make it a machine-profile field only if a host with a smaller L1d shows a row.
pub(super) const TILE_BYTES: usize = 16 << 10;

/// The rows of a group's tile product: the most rows within [`TILE_BYTES`]
/// of scratch that are a multiple of the largest level of the group's roles
/// not above that cap (all of them when the group fits). `levels` visits the
/// group's roles' axis weights.
///
/// Why level multiples: tiles are then the `m`-row windows of the group,
/// and a window starting on a level is one box of every role, or two where
/// it crosses the next level. A tile cut at an arbitrary row splits each
/// role into up to `2 levels + 1` boxes, each its own strided kernel call
/// (6.6 scatter calls per tile against 2.5 on the heff SU(2) transform),
/// and those calls' fixed cost is paid per tile.
fn tile_rows<D>(
    job: &DenseGemmBatchJob,
    levels: impl FnOnce(&mut dyn FnMut(usize)) -> Result<(), OperationError>,
) -> Result<usize, OperationError> {
    let width = (job.contracted + job.cols).max(1) * core::mem::size_of::<D>().max(1);
    let cap = (TILE_BYTES / width).max(1);
    if job.rows <= cap {
        return Ok(job.rows);
    }
    let mut largest = 1;
    levels(&mut |level| {
        if level <= cap {
            largest = largest.max(level);
        }
    })?;
    Ok(cap - cap % largest)
}

/// The dense dtype of `D`.
fn dense_dtype<D: DenseBlockScalar>() -> DenseDType {
    match D::zero().dense_scalar() {
        DenseScalar::F32(_) => DenseDType::F32,
        DenseScalar::F64(_) => DenseDType::F64,
        DenseScalar::C32(_) => DenseDType::C32,
        DenseScalar::C64(_) => DenseDType::C64,
    }
}

/// The estimated time of one product multiply-add at `D`.
pub(super) fn product_cost<D: DenseBlockScalar>() -> f64 {
    LaneGemm::estimate_ns(dense_dtype::<D>(), 1, 1, 1)
}

/// The tile product of each recoupling plan job of one structure, prepared
/// before any region and kept while the workspace replays that structure.
#[derive(Clone, Debug, Default)]
pub(super) struct LaneGemms {
    identity: Option<Weak<()>>,
    gemms: Vec<LaneGemm>,
}

impl LaneGemms {
    /// Prepares the products of `jobs` (the plan of the structure
    /// `identity`) unless they are current. Jobs of one shape share one
    /// plan.
    pub(super) fn prepare<D: DenseBlockScalar, C: Copy>(
        &mut self,
        task: TreeTransformTaskView<'_, C>,
    ) -> Result<(), OperationError> {
        let identity = task.admission_identity();
        let (plan, layouts) = (task.recoupling_plan(), task.layouts());
        let jobs = plan.jobs();
        if self
            .identity
            .as_ref()
            .is_some_and(|known| known.ptr_eq(&identity))
        {
            return Ok(());
        }
        self.identity = None;
        self.gemms.clear();
        let dtype = dense_dtype::<D>();
        let mut last = None;
        for (job, &block) in jobs.iter().zip(plan.block_indices()) {
            let block = recoupling_multi_block(task.blocks(), block)?;
            let mut roles = (block.src_layout_start..block.src_layout_start + block.src_count)
                .chain(block.dst_layout_start..block.dst_layout_start + block.dst_count);
            let shape = (
                tile_rows::<D>(job, |level| {
                    roles.try_for_each(|entry| {
                        let mut at = 1;
                        for &extent in layouts.role(entry)?.dims() {
                            level(at);
                            at *= extent;
                        }
                        Ok(())
                    })
                })?,
                job.contracted,
                job.cols,
            );
            let gemm = match self.gemms.last() {
                Some(gemm) if last == Some(shape) => gemm.clone(),
                _ => LaneGemm::prepare(dtype, shape.0, shape.1, shape.2)
                    .map_err(OperationError::Dense)?,
            };
            self.gemms.push(gemm);
            last = Some(shape);
        }
        self.identity = Some(identity);
        Ok(())
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.gemms.capacity() * core::mem::size_of::<LaneGemm>()
    }
}

/// Sizes the lanes' tile scratch: one buffer each, empty until its lane
/// first writes (and grows) it.
fn reserve<D>(scratch: &mut Vec<Vec<D>>, lanes: usize) {
    if scratch.len() < lanes {
        scratch.resize_with(lanes, Vec::new);
    }
}

/// What a lane needs to run recoupling groups: the transform's tables, the
/// converted coefficients, the prepared tile products and the source.
pub(super) struct LaneGroups<'a, D> {
    layouts: &'a TreeTransformLayoutTable,
    blocks: &'a [TreeTransformBlock],
    plan: &'a TreeTransformRecouplingPlan,
    coefficients: &'a [D],
    gemms: &'a LaneGemms,
    conjugate: bool,
    src: &'a [D],
}

impl<'a, D> LaneGroups<'a, D>
where
    D: DenseRecouplingScalar + ConjugateValue,
{
    /// The groups of `task` from `src` when its destination has a lane cut,
    /// `None` without a cut or a group. `gemms` are the task's
    /// ([`LaneGemms::prepare`]).
    pub(super) fn new<C: Copy>(
        task: TreeTransformTaskView<'a, C>,
        coefficients: &'a [D],
        gemms: &'a LaneGemms,
        src: &'a [D],
    ) -> Result<Option<Self>, OperationError> {
        let lanes = task.lane_geometry()?.is_some() && !task.recoupling_plan().is_empty();
        Ok(lanes.then(|| Self {
            layouts: task.layouts(),
            blocks: task.blocks(),
            plan: task.recoupling_plan(),
            coefficients,
            gemms,
            conjugate: task.storage_conjugate(),
            src,
        }))
    }

    /// Every group whole, in plan order, into `dst` on the caller's `exec`:
    /// the width-one replay.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn serial<W, T>(
        &self,
        writer: &W,
        kernels: &mut W::Kernels,
        zero_strides: &mut Vec<isize>,
        index: &mut [usize],
        exec: &mut lanes::Exec<'_>,
        scratch: &mut Vec<Vec<D>>,
        dst: &mut [T],
    ) -> Result<(), OperationError>
    where
        W: DestinationWriter<T, D>,
    {
        reserve(scratch, 1);
        let mut pieces = [dst];
        for job in 0..self.plan.jobs().len() {
            let rows = self.plan.jobs()[job].rows;
            self.tile(
                writer,
                kernels,
                zero_strides,
                index,
                exec,
                job,
                0..rows,
                &mut scratch[0],
                &mut pieces,
                |_| Ok((0, 0)),
            )?;
        }
        Ok(())
    }

    /// The rows `rows` of group `job` (a recoupling plan job), tile by
    /// tile: pack the tile's rows of the sources into `scratch`, run the
    /// product on `exec` at width one, scatter the product's rows into the
    /// destinations. `slot(entry)` names the slice of `pieces` that holds
    /// destination entry `entry`'s rows, and the destination element that
    /// slice starts at.
    ///
    /// The last tile may be partial: the product then also computes the
    /// scratch rows past it, which hold an earlier tile's values or zeros,
    /// and never scatters them; rows are independent, so they cannot reach
    /// a scattered row.
    #[allow(clippy::too_many_arguments)]
    fn tile<W, T>(
        &self,
        writer: &W,
        kernels: &mut W::Kernels,
        zero_strides: &mut Vec<isize>,
        index: &mut [usize],
        exec: &mut lanes::Exec<'_>,
        job: usize,
        rows: Range<usize>,
        scratch: &mut Vec<D>,
        pieces: &mut [&mut [T]],
        slot: impl Fn(usize) -> Result<(usize, isize), OperationError>,
    ) -> Result<(), OperationError>
    where
        W: DestinationWriter<T, D>,
    {
        if rows.is_empty() {
            return Ok(());
        }
        let MultiBlock {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            ..
        } = recoupling_multi_block(self.blocks, self.plan.block_indices()[job])?;
        let gemm = &self.gemms.gemms[job];
        let (m, k, n) = (gemm.rows(), src_count, dst_count);
        let len = (k + n) * m;
        // The lane's first touch of its scratch.
        if scratch.len() < len {
            scratch.resize(len, D::zero());
        }
        let (x, y) = scratch[..len].split_at_mut(k * m);
        let u = self
            .coefficients
            .get(self.plan.jobs()[job].rhs_offset..)
            .and_then(|u| u.get(..k * n))
            .ok_or(OperationError::ElementCountOverflow)?;
        let alphas = (dst_layout_start..dst_layout_start + n)
            .map(|entry| writer.alpha(entry))
            .collect::<smallvec::SmallVec<[D; 8]>>();
        let mut gate = LeafGate::new(0);
        let mut r = rows.start;
        while r < rows.end {
            // Tiles are the `m`-row windows of the group's rows, cut by the
            // lane's range: a window is one box per role, or two where it
            // crosses one level.
            let tile = r..rows.end.min((r / m + 1) * m);
            with_conjugation!(D, self.conjugate, |map| {
                for s in 0..k {
                    let entry = src_layout_start + s;
                    let src_offset = self.layouts.entry(entry).offset;
                    // A pack role's packed side is column-major, so a box's
                    // packed shift is its first row.
                    let base = (s * m) as isize - r as isize;
                    for_each_box(
                        self.layouts.role(entry)?,
                        tile.clone(),
                        |part, packed, shift| {
                            span_injective_dst::<Init, _, D>(
                                x,
                                self.src,
                                part,
                                base + packed,
                                src_offset + shift,
                                box_index(index, &part)?,
                                &Write(&map),
                            );
                            Ok(())
                        },
                    )?;
                }
            });
            gemm.run(
                &mut exec.reborrow().limit(NonZeroUsize::MIN),
                D::dense_write(DenseViewMut::new_trusted(y, &[n * m], &[1], 0)),
                D::dense_read(DenseView::new_trusted(x, &[k * m], &[1], 0)),
                D::dense_read(DenseView::new_trusted(u, &[k * n], &[1], 0)),
            )
            .map_err(OperationError::Dense)?;
            for (i, &alpha) in alphas.iter().enumerate() {
                let entry = dst_layout_start + i;
                let (piece, start) = slot(entry)?;
                writer.scatter(
                    kernels,
                    zero_strides,
                    entry,
                    y,
                    i * m,
                    &mut *pieces[piece],
                    start,
                    exec.token(),
                    &mut gate,
                    index,
                    Some(TileRows {
                        rows: tile.clone(),
                        alpha,
                    }),
                )?;
            }
            r = tile.end;
        }
        Ok(())
    }
}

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

/// The per-lane destination slices of one call, `lanes × pieces`, lane-major;
/// between calls only the allocation is kept.
#[derive(Default)]
pub(super) struct LanePieces(Vec<&'static mut [()]>);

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
    }
}

/// Writes every inactive layout, every Single and every group of `groups`
/// into `dst` in one fork of `lanes` lanes on `exec`: lane `j` writes its
/// share of each piece of `geometry` under `plan`
/// ([`TreeTransformLaneGeometry::plan`]), and only that, with its own
/// buffer of `scratch`.
#[allow(clippy::too_many_arguments)]
pub(super) fn lane_direct<W, T, D>(
    exec: lanes::Exec<'_>,
    geometry: &TreeTransformLaneGeometry,
    plan: &LanePlan,
    lanes: usize,
    layouts: &TreeTransformLayoutTable,
    blocks: &[TreeTransformBlock],
    dst: &mut [T],
    src: &[D],
    writer: &W,
    groups: Option<LaneGroups<'_, D>>,
    scratch: &mut Vec<Vec<D>>,
    fused_indices: &mut [usize],
    store: &mut LanePieces,
    tables: &mut SplitTables,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: DenseRecouplingScalar + ConjugateValue,
{
    let pieces = geometry.pieces();
    let required = pieces.last().map_or(0, |piece| piece.start + piece.len());
    if dst.len() != required {
        return Err(OperationError::ElementCountMismatch {
            expected: required,
            actual: dst.len(),
        });
    }
    let bounds = &plan.bounds[..];
    let mut table: Vec<&mut [T]> = recycle(core::mem::take(&mut store.0));
    table.resize_with(lanes * pieces.len(), Default::default);
    // The nonempty parts tile the destination in address order.
    let mut rest = dst;
    for &(slot, len) in &plan.parts {
        let (part, tail) = core::mem::take(&mut rest).split_at_mut(len);
        table[slot] = part;
        rest = tail;
    }
    let rank = layouts.max_fused_rank();
    reserve(scratch, lanes);
    let work = LaneDirect {
        writer,
        groups,
        geometry,
        layouts,
        blocks,
        src,
        lanes,
        bounds,
        rank,
        target: core::marker::PhantomData,
    };
    let mut lane = Lane {
        pieces: &mut table[..],
        scratch: &mut scratch[..],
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
    store.0 = recycle(table);
    super::chunk::outcome(ran)
}

/// The lane fork's shared inputs; job `j` is lane `j`.
struct LaneDirect<'a, 't, 'd, W, T, D> {
    writer: &'a W,
    groups: Option<LaneGroups<'a, D>>,
    geometry: &'a TreeTransformLaneGeometry,
    layouts: &'a TreeTransformLayoutTable,
    blocks: &'a [TreeTransformBlock],
    src: &'a [D],
    lanes: usize,
    bounds: &'a [LaneBound],
    rank: usize,
    target: core::marker::PhantomData<fn(&'t mut [&'d mut [T]])>,
}

/// The lanes `first..` of a split: their piece slices (one row of the table
/// per lane), tile scratch (one buffer per lane), kernel state and
/// traversal scratch.
struct Lane<'t, 'd, T, D, K> {
    pieces: &'t mut [&'d mut [T]],
    scratch: &'t mut [Vec<D>],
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
        lane: &mut Lane<'t, 'd, T, D, W::Kernels>,
        cut: Cut,
    ) -> Result<Lane<'t, 'd, T, D, W::Kernels>, OperationError> {
        let at = (cut.job - lane.first) * self.geometry.pieces().len();
        let (left, right) = core::mem::take(&mut lane.pieces).split_at_mut(at);
        lane.pieces = left;
        let (left, scratch) = core::mem::take(&mut lane.scratch).split_at_mut(cut.job - lane.first);
        lane.scratch = left;
        Ok(Lane {
            pieces: right,
            scratch,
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
    D: DenseRecouplingScalar + ConjugateValue,
{
    type Job = ();
    type Lane = Lane<'t, 'd, T, D, W::Kernels>;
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
            scratch,
            first,
            kernels,
            zero_strides,
            index,
        } = lane;
        let pieces = &mut pieces[(job - *first) * count..][..count];
        let index = &mut index.get()[..self.rank];
        let mut exec = exec;
        // A box is never a compiled plan's role, so the gate is never asked.
        let mut gate = LeafGate::new(0);
        // Only the items of the classes this lane writes a part of.
        for &item in self.geometry.lane_items(job, self.bounds) {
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
                exec.token(),
                &mut gate,
                index,
                Some(per_strip * strips.start..per_strip * strips.end),
            )?;
        }
        let Some(groups) = &self.groups else {
            return Ok(());
        };
        let scratch = &mut scratch[job - *first];
        // Every destination of a group lies in pieces of one class, so the
        // lane's strips, and its rows, are the same for all of them.
        let share = |entry: usize| {
            let at = self
                .geometry
                .piece_of(entry)
                .ok_or(OperationError::InvalidArgument {
                    message: "tree transform group destination has no lane piece",
                })?;
            let piece = self.geometry.pieces()[at];
            Ok::<_, OperationError>((
                at,
                piece,
                TreeTransformLaneGeometry::strips(&piece, job, self.bounds),
            ))
        };
        for &group in self.geometry.lane_groups(job, self.bounds) {
            let group = group as usize;
            let block = recoupling_multi_block(self.blocks, groups.plan.block_indices()[group])?;
            let (_, piece, strips) = share(block.dst_layout_start)?;
            let per_strip = block.element_count / piece.count;
            groups.tile(
                self.writer,
                kernels,
                zero_strides,
                index,
                &mut exec,
                group,
                per_strip * strips.start..per_strip * strips.end,
                scratch,
                pieces,
                |entry| {
                    let (at, piece, strips) = share(entry)?;
                    Ok((at, (piece.start + piece.unit * strips.start) as isize))
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
