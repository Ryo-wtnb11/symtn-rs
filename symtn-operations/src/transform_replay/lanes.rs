//! Lane-sliced replay of a canonical destination: one fork of `W` lanes, in
//! which lane `j` writes, of every inactive layout, every Single and every
//! recoupling group, exactly the part it owns
//! ([`TreeTransformLaneGeometry::bounds`]): the whole item for most, a row
//! range for an item of a split class. The destination is handed out with
//! `split_at_mut` before the fork, so ownership needs no unsafe code. A
//! destination without a lane cut replays at one lane, its groups whole.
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

use symtn_dense::lanes::{self, recycle, Cut, Split, SplitTables, Work};
use symtn_dense::{DenseDType, DenseScalar, DenseView, DenseViewMut, LaneGemm};

use super::writers::{box_index, scheduled_single, DestinationWriter, TileRows};
use super::*;
use crate::kernel_adapter::movement::{span_injective_dst, with_conjugation, Init};
use crate::transform_structure::{
    LaneBound, LanePiece, LanePlan, TreeTransformDirectItem, TreeTransformLaneGeometry,
    TreeTransformRecouplingPlan,
};
use crate::{BakedFusedLayout, DenseBlockScalar};

/// The rows of each tile product over `share` rows of a group whose `k + n`
/// roles `levels` visits: the share split evenly over the fewest tiles of at
/// most [`LaneGemm::tile_bytes`] of scratch, each a multiple of the largest
/// level of the roles not above it.
///
/// Why sized to the share, not the group: a tile product computes all its
/// rows, so a lane whose share is shorter than the group's tile would pay a
/// full-size product for a padded tile. Why level multiples: a tile
/// starting on a level is one box of every role, or two where it crosses
/// the next level, while a tile cut at an arbitrary row splits each role
/// into up to `2 levels + 1` boxes, each its own strided kernel call (6.6
/// scatter calls per tile against 2.5 on the heff SU(2) transform), and
/// those calls' fixed cost is paid per tile.
fn tile_rows<D>(
    job: &DenseGemmBatchJob,
    share: usize,
    levels: impl FnOnce(&mut dyn FnMut(usize)) -> Result<(), OperationError>,
) -> Result<usize, OperationError> {
    let width = (job.contracted + job.cols).max(1) * core::mem::size_of::<D>().max(1);
    let cap = (LaneGemm::tile_bytes() / width).max(1);
    let share = share.max(1);
    let tiles = share.div_ceil(cap);
    if tiles <= 1 {
        return Ok(share);
    }
    let even = share.div_ceil(tiles);
    let mut largest = 1;
    levels(&mut |level| {
        if level <= even {
            largest = largest.max(level);
        }
    })?;
    let up = even.div_ceil(largest) * largest;
    Ok(if up <= cap { up } else { even - even % largest })
}

/// The tile product over `share` rows of recoupling plan job `job` of
/// `task`, in cache-sized tiles when `tiled` and over the whole share
/// otherwise; `last` is the previous one prepared, reused for an equal
/// shape.
///
/// Why not tile without a lane cut: a tile is a row range of every role,
/// which is a box only when a role's packed-side strides are the prefix
/// products of its dims, as on a canonical destination; elsewhere a scatter
/// role may be reordered by destination stride, while the whole role is
/// always its compiled move.
fn tile_gemm<D: DenseBlockScalar, C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    job: usize,
    share: usize,
    tiled: bool,
    last: &mut Option<([usize; 3], LaneGemm)>,
) -> Result<LaneGemm, OperationError> {
    let (plan, layouts) = (task.recoupling_plan(), task.layouts());
    let block = recoupling_multi_block(task.blocks(), plan.block_indices()[job])?;
    let job = &plan.jobs()[job];
    let mut roles = (block.src_layout_start..block.src_layout_start + block.src_count)
        .chain(block.dst_layout_start..block.dst_layout_start + block.dst_count);
    let rows = if tiled {
        tile_rows::<D>(job, share, |level| {
            roles.try_for_each(|entry| {
                let mut at = 1;
                for &extent in layouts.role(entry)?.dims() {
                    level(at);
                    at *= extent;
                }
                Ok(())
            })
        })?
    } else {
        share.max(1)
    };
    let shape = [rows, job.contracted, job.cols];
    if let Some((_, gemm)) = last.as_ref().filter(|(known, _)| *known == shape) {
        return Ok(gemm.clone());
    }
    let gemm = LaneGemm::prepare(dense_dtype::<D>(), rows, job.contracted, job.cols)
        .map_err(OperationError::Dense)?;
    *last = Some((shape, gemm.clone()));
    Ok(gemm)
}

/// The tile products of the lanes at `lanes` lanes under `bounds`: for lane
/// `j`, one per group of [`TreeTransformLaneGeometry::lane_groups`], in that
/// order, sized to the lane's share of the group, at
/// `gemms[starts[j]..starts[j + 1]]`. Prepared with the lane plan, before
/// the lane fork, on the caller thread.
pub(super) fn lane_gemms<D: DenseBlockScalar, C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    geometry: &TreeTransformLaneGeometry,
    bounds: &[LaneBound],
    lanes: usize,
    gemms: &mut Vec<LaneGemm>,
    starts: &mut Vec<u32>,
) -> Result<(), OperationError> {
    gemms.clear();
    starts.clear();
    let mut last = None;
    for lane in 0..lanes {
        starts.push(u32::try_from(gemms.len()).map_err(|_| OperationError::ElementCountOverflow)?);
        for &job in geometry.lane_groups(lane, bounds) {
            let job = job as usize;
            let block =
                recoupling_multi_block(task.blocks(), task.recoupling_plan().block_indices()[job])?;
            let (_, piece, strips) = lane_share(geometry, block.dst_layout_start, lane, bounds)?;
            let share = block.element_count / piece.count * strips.len();
            gemms.push(tile_gemm::<D, C>(task, job, share, true, &mut last)?);
        }
    }
    starts.push(u32::try_from(gemms.len()).map_err(|_| OperationError::ElementCountOverflow)?);
    Ok(())
}

/// The piece of destination entry `entry` (its index and itself) and lane
/// `lane`'s strips of it.
fn lane_share(
    geometry: &TreeTransformLaneGeometry,
    entry: usize,
    lane: usize,
    bounds: &[LaneBound],
) -> Result<(usize, LanePiece, Range<usize>), OperationError> {
    let at = geometry
        .piece_of(entry)
        .ok_or(OperationError::InvalidArgument {
            message: "tree transform group destination has no lane piece",
        })?;
    let piece = geometry.pieces()[at];
    Ok((
        at,
        piece,
        TreeTransformLaneGeometry::strips(&piece, lane, bounds),
    ))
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

/// The width-one tile product of each recoupling plan job of one structure
/// (over the whole group, cache-sized tiles of it on a canonical
/// destination), prepared before the replay's region and kept while the
/// workspace replays that structure.
#[derive(Clone, Debug, Default)]
pub(super) struct LaneGemms {
    identity: Option<Weak<()>>,
    gemms: Vec<LaneGemm>,
}

impl LaneGemms {
    /// Prepares the products of `task`'s plan unless they are current.
    /// Jobs of one shape share one plan.
    pub(super) fn prepare<D: DenseBlockScalar, C: Copy>(
        &mut self,
        task: TreeTransformTaskView<'_, C>,
    ) -> Result<(), OperationError> {
        let identity = task.admission_identity();
        let jobs = task.recoupling_plan().jobs();
        if self
            .identity
            .as_ref()
            .is_some_and(|known| known.ptr_eq(&identity))
        {
            return Ok(());
        }
        self.identity = None;
        self.gemms.clear();
        let tiled = task.lane_geometry()?.is_some();
        let mut last = None;
        for (job, rows) in jobs.iter().map(|job| job.rows).enumerate() {
            self.gemms
                .push(tile_gemm::<D, C>(task, job, rows, tiled, &mut last)?);
        }
        self.identity = Some(identity);
        Ok(())
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.gemms.capacity() * core::mem::size_of::<LaneGemm>()
            + self
                .gemms
                .iter()
                .map(LaneGemm::retained_bytes)
                .sum::<usize>()
    }
}

/// Test observation of the widest token a tile product was offered on the
/// calling thread since [`product_budget::take`].
#[cfg(test)]
pub(super) mod product_budget {
    use std::cell::Cell;

    thread_local!(static WIDEST: Cell<usize> = const { Cell::new(0) });

    pub(crate) fn observe(budget: usize) {
        WIDEST.with(|widest| widest.set(widest.get().max(budget)));
    }

    pub(crate) fn take() -> usize {
        WIDEST.with(|widest| widest.replace(0))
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
    conjugate: bool,
    src: &'a [D],
}

impl<'a, D> LaneGroups<'a, D>
where
    D: DenseRecouplingScalar + ConjugateValue,
{
    /// The groups of `task` from `src`, `None` without a group.
    pub(super) fn new<C: Copy>(
        task: TreeTransformTaskView<'a, C>,
        coefficients: &'a [D],
        src: &'a [D],
    ) -> Result<Option<Self>, OperationError> {
        Ok((!task.recoupling_plan().is_empty()).then(|| Self {
            layouts: task.layouts(),
            blocks: task.blocks(),
            plan: task.recoupling_plan(),
            coefficients,
            conjugate: task.storage_conjugate(),
            src,
        }))
    }

    /// Every group whole, in plan order, into `dst` on the caller's `exec`
    /// with `gemms` ([`LaneGemms::prepare`]): the width-one replay. Its
    /// products get the caller's whole token, so a forced `Inner` policy
    /// keeps their own threading; Sequential and one-worker tokens have one
    /// slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn serial<W, T>(
        &self,
        gemms: &LaneGemms,
        writer: &W,
        kernels: &mut W::Kernels,
        zero_strides: &mut Vec<isize>,
        index: &mut [usize],
        box_dims: &mut [usize],
        exec: &mut lanes::Exec<'_>,
        scratch: &mut Vec<Vec<D>>,
        dst: &mut [T],
    ) -> Result<(), OperationError>
    where
        W: DestinationWriter<T, D>,
    {
        reserve(scratch, 1);
        let mut pieces = [dst];
        for (job, (plan, gemm)) in self.plan.jobs().iter().zip(&gemms.gemms).enumerate() {
            self.tile(
                writer,
                kernels,
                zero_strides,
                index,
                box_dims,
                exec,
                NonZeroUsize::MAX,
                job,
                gemm,
                0..plan.rows,
                &mut scratch[0],
                &mut pieces,
                |_| Ok((0, 0)),
            )?;
        }
        Ok(())
    }

    /// The rows `rows` of group `job` (a recoupling plan job), tile by
    /// tile with the tile product `gemm`: pack the tile's rows of the
    /// sources into `scratch`, run the product on `exec` limited to
    /// `product_width`, scatter the product's rows into the destinations.
    /// `scratch` also holds the destinations' scales, resolved once. `slot(entry)` names the slice of `pieces` that holds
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
        box_dims: &mut [usize],
        exec: &mut lanes::Exec<'_>,
        product_width: NonZeroUsize,
        job: usize,
        gemm: &LaneGemm,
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
        let (m, k, n) = (gemm.rows(), src_count, dst_count);
        let len = n + (k + n) * m;
        // The lane's first touch of its scratch.
        if scratch.len() < len {
            scratch.resize(len, D::zero());
        }
        let (alphas, tiles) = scratch[..len].split_at_mut(n);
        let (x, y) = tiles.split_at_mut(k * m);
        let u = self
            .coefficients
            .get(self.plan.jobs()[job].rhs_offset..)
            .and_then(|u| u.get(..k * n))
            .ok_or(OperationError::ElementCountOverflow)?;
        for (i, alpha) in alphas.iter_mut().enumerate() {
            *alpha = writer.alpha(dst_layout_start + i);
        }
        let mut r = rows.start;
        while r < rows.end {
            let tile = r..rows.end.min(r + m);
            with_conjugation!(D, self.conjugate, |map| {
                for s in 0..k {
                    let entry = src_layout_start + s;
                    let src_offset = self.layouts.entry(entry).offset;
                    // A pack role's packed side is column-major, so a box's
                    // packed shift is its first row.
                    let base = (s * m) as isize - r as isize;
                    for_each_box(
                        self.layouts.role(entry)?,
                        BoxRows {
                            range: tile.clone(),
                            dims: box_dims,
                        },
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
            {
                let mut product = exec.reborrow().limit(product_width);
                #[cfg(test)]
                product_budget::observe(product.budget());
                gemm.run(
                    &mut product,
                    D::dense_write(DenseViewMut::new_trusted(y, &[n * m], &[1], 0)),
                    D::dense_read(DenseView::new_trusted(x, &[k * m], &[1], 0)),
                    D::dense_read(DenseView::new_trusted(u, &[k * n], &[1], 0)),
                )
                .map_err(OperationError::Dense)?;
            }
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
                    index,
                    TileRows {
                        rows: BoxRows {
                            range: tile.clone(),
                            dims: box_dims,
                        },
                        alpha,
                    },
                )?;
            }
            r = tile.end;
        }
        Ok(())
    }
}

/// The rows `range` of a role's index, with the scratch their boxes' dims are
/// written to: at least the role's rank.
///
/// Why the caller's scratch: a box shortens one of the role's extents, so the
/// role's own dims cannot serve, and a list per call spills to the heap above
/// the inline rank.
pub(super) struct BoxRows<'a> {
    pub range: Range<usize>,
    pub dims: &'a mut [usize],
}

/// The length of the box of the nonempty `r..end` that starts at `r`, over a
/// role of extents `extents`: the largest level `P` (a product of leading
/// extents) with `P | r` and `P <= end - r`, as many multiples of it as fit
/// before the next multiple of the level above it and `end`. O(rank).
#[inline]
pub(super) fn next_box(extents: &[usize], r: usize, end: usize) -> usize {
    let (mut level, mut upper) = (1, 1);
    for &extent in extents {
        // Levels divide each other: past the first that fails, all fail.
        if !r.is_multiple_of(upper) || upper > end - r {
            break;
        }
        level = upper;
        upper *= extent;
    }
    level * ((end.min(r - r % upper + upper) - r) / level)
}

/// `role` restricted to its index rows `rows`, which must be a box (see the
/// module docs), and the shifts of its destination and source offsets. The
/// box keeps the axes below its own and shortens its own axis; the axes
/// above it become the offset shifts. O(rank); writes the box's dims to the
/// front of `dims`, which holds the role's rank.
#[inline]
pub(super) fn role_box<'a>(
    role: BakedFusedLayout<'a>,
    rows: Range<usize>,
    dims: &'a mut [usize],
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
    dims[..axis].copy_from_slice(&extents[..axis]);
    dims[axis] = extent;
    // A one-row box of an inner axis is the axes below it alone.
    let keep = if extent > 1 || axis == 0 {
        axis + 1
    } else {
        axis
    };
    (
        BakedFusedLayout::from_compiled_normalized_slices(
            &dims[..keep],
            &dst_strides[..keep],
            &src_strides[..keep],
        ),
        dst,
        src,
    )
}

/// Calls `write(box, dst_shift, src_shift)` for the boxes covering `range` of
/// `role`, in row order. Allocates nothing at any rank.
#[inline(always)]
pub(super) fn for_each_box(
    role: BakedFusedLayout<'_>,
    BoxRows { range, dims }: BoxRows<'_>,
    mut write: impl FnMut(BakedFusedLayout<'_>, isize, isize) -> Result<(), OperationError>,
) -> Result<(), OperationError> {
    // A whole role is its own box.
    if range.start == 0 && !range.is_empty() && range.end == role.dims().iter().product::<usize>() {
        return write(role, 0, 0);
    }
    let dims = box_index(dims, &role)?;
    let mut r = range.start;
    while r < range.end {
        let len = next_box(role.dims(), r, range.end);
        let (layout, dst, src) = role_box(role, r..r + len, dims);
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
/// buffer of `scratch` and its tile products of `gemms` ([`lane_gemms`]:
/// the products and each lane's start).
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
    gemms: (&[LaneGemm], &[u32]),
    scratch: &mut Vec<Vec<D>>,
    fused_indices: &mut [usize],
    box_dims: &mut [usize],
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
        gemms,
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
        box_dims: LaneIndex::Shared(box_dims),
    };
    let mut states = vec![(); lanes];
    let split = split(lanes, |lane, cut| work.cut(lane, cut), tables);
    let ran = lanes::run_native(
        exec,
        &work,
        split,
        &mut states,
        core::slice::from_mut(&mut lane),
    );
    drop(lane);
    store.0 = recycle(table);
    outcome(ran)
}

/// The lane fork's shared inputs; job `j` is lane `j`.
struct LaneDirect<'a, 't, 'd, W, T, D> {
    writer: &'a W,
    groups: Option<LaneGroups<'a, D>>,
    gemms: (&'a [LaneGemm], &'a [u32]),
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
/// per lane), tile scratch (one buffer per lane), kernel state, traversal
/// scratch and box dims.
struct Lane<'t, 'd, T, D, K> {
    pieces: &'t mut [&'d mut [T]],
    scratch: &'t mut [Vec<D>],
    first: usize,
    kernels: K,
    zero_strides: Vec<isize>,
    index: LaneIndex<'t>,
    box_dims: LaneIndex<'t>,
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
            box_dims: lane.box_dims.split_off(cut.left, cut.threads, self.rank),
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
            box_dims,
        } = lane;
        let pieces = &mut pieces[(job - *first) * count..][..count];
        let index = &mut index.get()[..self.rank];
        let box_dims = &mut box_dims.get()[..self.rank];
        let mut exec = exec;
        // A box never widens, so the gate is never asked.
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
                Some(BoxRows {
                    range: per_strip * strips.start..per_strip * strips.end,
                    dims: box_dims,
                }),
            )?;
        }
        let Some(groups) = &self.groups else {
            return Ok(());
        };
        let scratch = &mut scratch[job - *first];
        let (gemms, starts) = self.gemms;
        let gemms = &gemms[starts[job] as usize..starts[job + 1] as usize];
        // Every destination of a group lies in pieces of one class, so the
        // lane's strips, and its rows, are the same for all of them.
        let groups_of = self.geometry.lane_groups(job, self.bounds);
        for (&group, gemm) in groups_of.iter().zip(gemms) {
            let group = group as usize;
            let block = recoupling_multi_block(self.blocks, groups.plan.block_indices()[group])?;
            let (_, piece, strips) =
                lane_share(self.geometry, block.dst_layout_start, job, self.bounds)?;
            let per_strip = block.element_count / piece.count;
            groups.tile(
                self.writer,
                kernels,
                zero_strides,
                index,
                box_dims,
                &mut exec,
                // A tile is cache-sized: within a lane it never forks.
                NonZeroUsize::MIN,
                group,
                gemm,
                per_strip * strips.start..per_strip * strips.end,
                scratch,
                pieces,
                |entry| {
                    let (at, piece, strips) = lane_share(self.geometry, entry, job, self.bounds)?;
                    Ok((at, (piece.start + piece.unit * strips.start) as isize))
                },
            )?;
        }
        Ok(())
    }
}

/// The runner's result as the replay's: a job's error as it failed, and a
/// refusal, which a split with one lane per call never meets, as an invalid
/// argument.
pub(super) fn outcome(
    ran: Result<lanes::Outcome<OperationError>, lanes::Refusal<tenferro_cpu::threadteam::Error>>,
) -> Result<(), OperationError> {
    match ran {
        Ok(Ok(())) => Ok(()),
        Ok(Err((_, error))) => Err(error),
        Err(_) => Err(OperationError::InvalidArgument {
            message: "tree transform replay split refused its supply",
        }),
    }
}

/// A [`Split`] over `threads` logical threads whose cut is `cut`, on
/// `tables`; the signature makes the closure generic over its lane borrow.
pub(super) fn split<L, E, F>(threads: usize, cut: F, tables: &mut SplitTables) -> Split<'_, F>
where
    F: Fn(&mut L, Cut) -> Result<L, E> + Sync,
{
    Split {
        threads,
        split: cut,
        tables,
    }
}

#[cfg(test)]
mod tests;
