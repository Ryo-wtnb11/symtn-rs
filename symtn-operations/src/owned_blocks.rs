//! Owned block outputs that every destination block overwrites exactly once.
//!
//! The destination buffer is left uninitialized only when
//! [`blocks_tile_storage`] proves that the blocks' reachable offsets
//! partition `0..required_len`. Each block is then written through a
//! [`BlockOverwrite`] that derives the destination strides and offset from
//! the block itself, so a caller supplies only source geometry and cannot
//! aim a write elsewhere; [`initialize_owned`] publishes the length only after
//! every block reported a complete write. A structure without that proof is
//! written into a zeroed buffer through the initialized kernels, which is the
//! fill-then-overwrite sequence these outputs used before.

use core::mem::MaybeUninit;
use core::ops::{Add, Mul, Range};

use num_traits::{One, Zero};
use smallvec::SmallVec;
use std::borrow::Cow;

use symtn_core::{AllRegions, BlockRef, BlockStructure, RegionSubset};

use crate::owned_overwrite_buffer::initialize_owned;
use crate::{CheckedBlockLayout, ConjugateValue, OperationError};

enum Storage<'a, D> {
    Uninit(&'a mut [MaybeUninit<D>]),
    Zeroed(&'a mut [D]),
}

/// A trailing member axis of a stacked output: `members` copies of the
/// destination structure at stride `destination_stride`, read from a source
/// whose members sit `source_stride` apart.
#[derive(Clone, Copy)]
struct MemberAxis {
    members: usize,
    destination_stride: usize,
    source_stride: usize,
}

/// The single write of one destination block of an owned output.
///
/// For a stacked output ([`overwrite_owned_member_blocks`]) the block is
/// written for every member at once: the member axis is one more strided
/// dimension of the same copy.
#[doc(hidden)]
pub struct BlockOverwrite<'a, D> {
    storage: Storage<'a, D>,
    layout: &'a mut CheckedBlockLayout,
    block: BlockRef<'a>,
    /// The block's offset in the buffer: its canonical offset, rebased to a
    /// part of a mixed-residency payload by the writer's region subset.
    offset: usize,
    member_axis: Option<MemberAxis>,
    written: bool,
}

impl<D> BlockOverwrite<'_, D>
where
    D: Copy + Add<D, Output = D> + Mul<D, Output = D> + PartialEq + Zero + One + ConjugateValue,
{
    fn claim(&self) -> Result<(), OperationError> {
        if self.written {
            return Err(OperationError::InvalidArgument {
                message: "owned output block written twice",
            });
        }
        Ok(())
    }

    /// `block = alpha * op(source)`, where `source_stride(axis)` is the
    /// source stride of the block's logical `axis`, and `op` conjugates when
    /// `conjugate` is set. `alpha = 1` is a bit-exact copy.
    pub fn copy(
        &mut self,
        source_stride: impl FnMut(usize) -> Result<usize, OperationError>,
        source: &[D],
        source_offset: usize,
        conjugate: bool,
        alpha: D,
    ) -> Result<(), OperationError> {
        self.claim()?;
        let block = self.block;
        self.write_piece(
            &block_shape(block.shape(), self.member_axis),
            self.offset,
            source_stride,
            source,
            source_offset,
            conjugate,
            alpha,
        )?;
        self.written = true;
        Ok(())
    }

    /// [`Self::copy`] of an order-preserving gather: on every logical axis
    /// the block's `extent` destination positions read the source positions
    /// `runs[axis]` (all of `0..extent` for `None`), in order. `source_offset`
    /// is the source block's origin; the run starts are added to it here.
    ///
    /// One strided copy per piece of the cartesian product of the per-axis
    /// runs, so a single run per axis is exactly one [`Self::copy`].
    ///
    /// # Errors
    ///
    /// Before any element is written: [`OperationError::InvalidArgument`]
    /// unless `runs` has one entry per axis and every `Some` entry is
    /// nonempty, sorted, disjoint runs whose lengths sum to the block's
    /// extent on that axis ([`check_axis_runs`]), and an offset error when
    /// the reachable source envelope leaves `source`.
    pub fn copy_runs(
        &mut self,
        mut source_stride: impl FnMut(usize) -> Result<usize, OperationError>,
        source: &[D],
        source_offset: usize,
        conjugate: bool,
        alpha: D,
        runs: &[AxisRuns<'_>],
    ) -> Result<(), OperationError> {
        self.claim()?;
        let block = self.block;
        let shape = block.shape();
        // SAFETY (of the uninitialized publish this write contributes to):
        // `initialize_owned` publishes the buffer once every block reported
        // `written`, relying on each block's write to reach every element of
        // its own destination layout. A gather reaches the destination only
        // through the pieces of `for_each_run_piece`; their packed
        // rectangles partition the block exactly when, per axis, the run
        // lengths sum to the block extent. This check is that invariant. It
        // is owned here, not by the caller, because `BlockOverwrite` is the
        // owner of the `MaybeUninit` contract: no runs a safe caller passes
        // can mark the block written with an element left unreached, since
        // any violation returns before the first write and `written` stays
        // false (an unwritten block aborts the output).
        check_axis_runs(shape, runs)?;
        let mut source_strides: SmallVec<[usize; 8]> = SmallVec::with_capacity(shape.len());
        for axis in 0..shape.len() {
            source_strides.push(source_stride(axis)?);
        }
        self.check_source_envelope(shape, runs, &source_strides, source.len(), source_offset)?;
        let member_axis = self.member_axis;
        let strides = block.strides();
        let source_strides = &source_strides;
        let offset = self.offset;
        for_each_run_piece(shape, runs, |piece, packed, sparse| {
            let destination_offset = linear_offset(offset, packed, strides)?;
            let piece_source_offset = linear_offset(source_offset, sparse, source_strides)?;
            let mut piece_shape: SmallVec<[usize; 9]> = SmallVec::from_slice(piece);
            if let Some(member) = member_axis {
                piece_shape.push(member.members);
            }
            self.write_piece(
                &piece_shape,
                destination_offset,
                |axis| Ok(source_strides[axis]),
                source,
                piece_source_offset,
                conjugate,
                alpha,
            )
        })?;
        self.written = true;
        Ok(())
    }

    /// Rejects, before the first piece is written, a gather whose farthest
    /// source element lies outside `source`, so a failing gather writes
    /// nothing. Strides are non-negative, so the farthest element is the
    /// last position of every axis' last run (and the last member).
    fn check_source_envelope(
        &self,
        shape: &[usize],
        runs: &[AxisRuns<'_>],
        source_strides: &[usize],
        source_len: usize,
        source_offset: usize,
    ) -> Result<(), OperationError> {
        if shape.contains(&0) || self.member_axis.is_some_and(|member| member.members == 0) {
            return Ok(());
        }
        let mut last = source_offset;
        for (axis, (&extent, &stride)) in shape.iter().zip(source_strides).enumerate() {
            let position = match runs[axis] {
                None => extent - 1,
                Some(runs) => runs.last().map_or(0, |run| run.end - 1),
            };
            last = position
                .checked_mul(stride)
                .and_then(|step| last.checked_add(step))
                .ok_or(OperationError::ElementCountOverflow)?;
        }
        if let Some(member) = self.member_axis {
            last = (member.members - 1)
                .checked_mul(member.source_stride)
                .and_then(|step| last.checked_add(step))
                .ok_or(OperationError::ElementCountOverflow)?;
        }
        if last >= source_len {
            return Err(OperationError::OffsetOverflow { value: last });
        }
        Ok(())
    }

    /// One strided copy of `shape` (the member count trailing for a stacked
    /// output) from `source_offset` to `destination_offset` along the block's
    /// own destination strides.
    #[allow(clippy::too_many_arguments)]
    fn write_piece(
        &mut self,
        shape: &[usize],
        destination_offset: usize,
        mut source_stride: impl FnMut(usize) -> Result<usize, OperationError>,
        source: &[D],
        source_offset: usize,
        conjugate: bool,
        alpha: D,
    ) -> Result<(), OperationError> {
        let strides = self.block.strides();
        let rank = strides.len();
        let member_axis = self.member_axis;
        self.layout.fill_one(shape, |axis| match member_axis {
            Some(member) if axis == rank => Ok((member.destination_stride, member.source_stride)),
            _ => Ok((strides[axis], source_stride(axis)?)),
        })?;
        let dst_offset = checked_offset(destination_offset)?;
        let src_offset = checked_offset(source_offset)?;
        match &mut self.storage {
            Storage::Uninit(dst) => self
                .layout
                .copy_uninit(dst, source, dst_offset, src_offset, conjugate, alpha)?,
            Storage::Zeroed(dst) => self.layout.tensoradd(
                dst,
                source,
                dst_offset,
                src_offset,
                conjugate,
                alpha,
                D::zero(),
            )?,
        }
        Ok(())
    }

    /// `block = alpha * op_l(lhs) + beta * op_r(rhs)` with the arithmetic of
    /// [`CheckedBlockLayout::add_two_source`]; a zero coefficient drops its
    /// source, and both zero leave the block zero. `source_strides(axis)`
    /// returns the `(lhs, rhs)` strides of logical `axis`, and both are
    /// converted before any write whichever coefficients are zero. Each
    /// source is `(data, offset, conjugate)`.
    pub fn add(
        &mut self,
        mut source_strides: impl FnMut(usize) -> Result<(usize, usize), OperationError>,
        (lhs, lhs_offset, lhs_conjugate): (&[D], usize, bool),
        (rhs, rhs_offset, rhs_conjugate): (&[D], usize, bool),
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError> {
        self.claim()?;
        if self.member_axis.is_some() {
            return Err(OperationError::InvalidArgument {
                message: "a stacked owned output supports block copies only",
            });
        }
        let strides = self.block.strides();
        // With `alpha = 0` the rhs is the layout's first source, which the
        // single-source walks read.
        let swap = alpha.is_zero();
        self.layout.fill_two(self.block.shape(), |axis| {
            let (l, r) = source_strides(axis)?;
            let (first, second) = if swap { (r, l) } else { (l, r) };
            Ok((strides[axis], first, second))
        })?;
        let dst_offset = checked_offset(self.offset)?;
        let lhs_offset = checked_offset(lhs_offset)?;
        let rhs_offset = checked_offset(rhs_offset)?;
        let single = match (alpha.is_zero(), beta.is_zero()) {
            (false, false) => None,
            (false, true) => Some((lhs, lhs_offset, lhs_conjugate, alpha)),
            (true, false) => Some((rhs, rhs_offset, rhs_conjugate, beta)),
            (true, true) => {
                self.write_zero()?;
                self.written = true;
                return Ok(());
            }
        };
        match (&mut self.storage, single) {
            (Storage::Uninit(dst), None) => self.layout.add_two_source_uninit(
                dst,
                lhs,
                rhs,
                dst_offset,
                lhs_offset,
                rhs_offset,
                lhs_conjugate,
                rhs_conjugate,
                alpha,
                beta,
            )?,
            (Storage::Zeroed(dst), None) => self.layout.add_two_source(
                dst,
                lhs,
                rhs,
                dst_offset,
                lhs_offset,
                rhs_offset,
                lhs_conjugate,
                rhs_conjugate,
                alpha,
                beta,
            )?,
            (Storage::Uninit(dst), Some((source, offset, conjugate, factor))) => self
                .layout
                .copy_uninit(dst, source, dst_offset, offset, conjugate, factor)?,
            (Storage::Zeroed(dst), Some((source, offset, conjugate, factor))) => {
                self.layout.tensoradd(
                    dst,
                    source,
                    dst_offset,
                    offset,
                    conjugate,
                    factor,
                    D::zero(),
                )?
            }
        }
        self.written = true;
        Ok(())
    }

    /// Leaves the block zero.
    pub fn zero(&mut self) -> Result<(), OperationError> {
        self.claim()?;
        self.write_zero()?;
        self.written = true;
        Ok(())
    }

    fn write_zero(&mut self) -> Result<(), OperationError> {
        match &mut self.storage {
            // Walks the block's own layout, as every other write does: a
            // tiled block need not be a contiguous range (coupled-sector
            // blocks are sub-matrices of their sector matrix). The source is
            // one zero read with stride zero on every axis.
            Storage::Uninit(dst) => {
                let strides = self.block.strides();
                let member_stride = self.member_axis.map(|member| member.destination_stride);
                let shape = block_shape(self.block.shape(), self.member_axis);
                self.layout.fill_one(&shape, |axis| {
                    Ok((strides.get(axis).copied().or(member_stride).unwrap_or(0), 0))
                })?;
                self.layout.copy_uninit(
                    dst,
                    &[D::zero()],
                    checked_offset(self.offset)?,
                    0,
                    false,
                    D::one(),
                )
            }
            // Why not write zeros: the buffer starts zeroed, and an unproved
            // layout may alias, where the fill-then-overwrite sequence this
            // path preserves left other blocks' writes in place.
            Storage::Zeroed(_) => Ok(()),
        }
    }
}

/// A block's extents, followed by the member count for a stacked output.
///
/// Why borrowed without a member axis: an unstacked block of rank above the
/// inline capacity would otherwise spill one more buffer per block.
fn block_shape(shape: &[usize], member_axis: Option<MemberAxis>) -> Cow<'_, [usize]> {
    match member_axis {
        None => Cow::Borrowed(shape),
        Some(member) => Cow::Owned([shape, &[member.members]].concat()),
    }
}

fn checked_offset(offset: usize) -> Result<isize, OperationError> {
    isize::try_from(offset).map_err(|_| OperationError::OffsetOverflow { value: offset })
}

/// One axis of an order-preserving gather or scatter: `None` is the whole
/// axis, `Some(runs)` the positions on the sparse side, as sorted, disjoint,
/// nonempty half-open runs. The packed side holds the same positions
/// consecutively, in order.
#[doc(hidden)]
pub type AxisRuns<'a> = Option<&'a [Range<usize>]>;

/// Checks that `runs` packs exactly `packed[axis]` positions on every axis:
/// one entry per axis, and each `Some` entry nonempty, sorted, disjoint runs
/// whose lengths sum to that extent. The pieces of [`for_each_run_piece`]
/// then partition the packed block.
///
/// Bounds on the sparse side (`last run end <= sparse extent`) are the
/// caller's, which knows that extent.
#[doc(hidden)]
pub fn check_axis_runs(packed: &[usize], runs: &[AxisRuns<'_>]) -> Result<(), OperationError> {
    if runs.len() != packed.len() {
        return Err(OperationError::InvalidArgument {
            message: "axis runs must name every block axis once",
        });
    }
    for (&extent, runs) in packed.iter().zip(runs) {
        let Some(runs) = runs else { continue };
        let mut covered = 0usize;
        let mut floor = 0usize;
        for run in *runs {
            if run.start < floor || run.start >= run.end {
                return Err(OperationError::InvalidArgument {
                    message: "axis runs must be nonempty, sorted and disjoint",
                });
            }
            floor = run.end;
            covered += run.end - run.start;
        }
        if covered != extent {
            return Err(OperationError::InvalidArgument {
                message: "axis runs must cover the packed block extent exactly",
            });
        }
    }
    Ok(())
}

/// Calls `piece(shape, packed_start, sparse_start)` once per piece of the
/// cartesian product of the per-axis runs, in column-major piece order.
/// `packed` gives each axis' packed extent (the run of a `None` axis).
/// Inline up to rank 8: no heap allocation per call or piece.
///
/// `runs` must have passed [`check_axis_runs`] against `packed`.
#[doc(hidden)]
pub fn for_each_run_piece<E>(
    packed: &[usize],
    runs: &[AxisRuns<'_>],
    mut piece: impl FnMut(&[usize], &[usize], &[usize]) -> Result<(), E>,
) -> Result<(), E> {
    let run = |axis: usize, index: usize| match runs[axis] {
        None => 0..packed[axis],
        Some(runs) => runs[index].clone(),
    };
    let count = |axis: usize| runs[axis].map_or(1, <[Range<usize>]>::len);
    let rank = packed.len();
    if (0..rank).any(|axis| count(axis) == 0) {
        return Ok(());
    }
    let mut index: SmallVec<[usize; 8]> = SmallVec::from_elem(0, rank);
    let mut shape: SmallVec<[usize; 8]> = (0..rank).map(|axis| run(axis, 0).len()).collect();
    let mut packed_start: SmallVec<[usize; 8]> = SmallVec::from_elem(0, rank);
    let mut sparse_start: SmallVec<[usize; 8]> = (0..rank).map(|axis| run(axis, 0).start).collect();
    loop {
        piece(&shape, &packed_start, &sparse_start)?;
        let mut axis = 0;
        loop {
            if axis == rank {
                return Ok(());
            }
            index[axis] += 1;
            if index[axis] < count(axis) {
                packed_start[axis] += shape[axis];
                let next = run(axis, index[axis]);
                shape[axis] = next.len();
                sparse_start[axis] = next.start;
                break;
            }
            let first = run(axis, 0);
            index[axis] = 0;
            packed_start[axis] = 0;
            shape[axis] = first.len();
            sparse_start[axis] = first.start;
            axis += 1;
        }
    }
}

/// `origin + sum_a position[a] * stride[a]`, checked.
fn linear_offset(
    origin: usize,
    position: &[usize],
    strides: &[usize],
) -> Result<usize, OperationError> {
    position
        .iter()
        .zip(strides)
        .try_fold(origin, |offset, (&position, &stride)| {
            position
                .checked_mul(stride)
                .and_then(|step| offset.checked_add(step))
        })
        .ok_or(OperationError::ElementCountOverflow)
}

/// Whether the blocks' reachable offsets partition `0..len`, so writing every
/// block once initializes every element exactly once. Sufficient, not
/// necessary; `false` only costs the zero fill. Two proofs are accepted, both
/// without allocation or hashing:
///
/// - the tiling its constructor recorded on the structure
///   ([`BlockStructure::storage_tiling_proven`]: the canonical coupled-sector
///   layout built from leg degeneracies, TensorKit's block layout);
/// - non-empty blocks that, in index order, are each compact (column-major
///   under some axis permutation) and contiguous from offset zero to `len`.
///
/// Why not `BlockStructure::coupled_sector_regions`: it compiles hashed region
/// metadata on the structure wrapper, which the interner rebuilds whenever the
/// last owner drops it, so a steady-state eager call would pay it every time.
fn blocks_tile_storage(structure: &BlockStructure, len: usize) -> Result<bool, OperationError> {
    Ok(structure.storage_tiling_proven() || compact_blocks_tile_storage(structure, len)?)
}

/// [`blocks_tile_storage`] for the buffer of `subset`: whether the blocks it
/// holds, at their rebased offsets, partition `0..subset.len(len)`.
///
/// For [`AllRegions`] that is the whole-structure proof. For a part, the
/// whole structure must tile `0..len` (so the blocks are pairwise disjoint);
/// each held, nonempty block's reachable envelope (its first and last
/// element, strides being non-negative) must lie in its own region, which
/// the part shifts by one constant, so held blocks stay disjoint within a
/// region and regions are disjoint in the part (`PartRegions::new`); and the
/// held blocks' element counts must sum to the part's length, so the
/// disjoint images cover it. O(blocks x rank), without allocation.
fn subset_blocks_tile_storage<S: RegionSubset>(
    structure: &BlockStructure,
    subset: S,
    len: usize,
) -> Result<bool, OperationError> {
    if !blocks_tile_storage(structure, len)? {
        return Ok(false);
    }
    if S::ALL {
        return Ok(true);
    }
    let mut held = 0usize;
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let count = block.element_count()?;
        if count == 0 {
            continue;
        }
        let Some(first) = subset.locate_block(block.key(), block.offset()) else {
            continue;
        };
        let last = block
            .shape()
            .iter()
            .zip(block.strides())
            .try_fold(block.offset(), |last, (&extent, &stride)| {
                (extent - 1)
                    .checked_mul(stride)
                    .and_then(|step| last.checked_add(step))
            })
            .ok_or(OperationError::ElementCountOverflow)?;
        if subset.locate_block(block.key(), last) != Some(first + (last - block.offset())) {
            return Ok(false);
        }
        held = held
            .checked_add(count)
            .ok_or(OperationError::ElementCountOverflow)?;
    }
    Ok(held == subset.len(len))
}

fn compact_blocks_tile_storage(
    structure: &BlockStructure,
    len: usize,
) -> Result<bool, OperationError> {
    let mut next = 0usize;
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let count = block.element_count()?;
        if count == 0 {
            continue;
        }
        if block.offset() != next || !is_compact(block.shape(), block.strides()) {
            return Ok(false);
        }
        next = next
            .checked_add(count)
            .ok_or(OperationError::ElementCountOverflow)?;
    }
    Ok(next == len)
}

/// For a block with no zero extent: whether its strides, ordered, are the
/// column-major strides of its extents, so it reaches `0..count` from its
/// offset, each once. Each step needs exactly one non-unit axis whose stride
/// is the running product; the product strictly grows, so no axis is used
/// twice. Why not sort the axes: that would spill a buffer past the inline
/// rank on the output path this module exists to keep allocation-free.
fn is_compact(shape: &[usize], strides: &[usize]) -> bool {
    let axes = || shape.iter().zip(strides).filter(|(&extent, _)| extent > 1);
    let mut expected = 1usize;
    for _ in axes() {
        let mut next = axes().filter(|(_, &stride)| stride == expected);
        let (Some((&extent, _)), None) = (next.next(), next.next()) else {
            return false;
        };
        // Cannot overflow: the block's element count was checked.
        expected *= extent;
    }
    true
}

/// Allocates the payload of the blocks of `destination` that `subset` holds
/// (all of them for [`AllRegions`], one part's for a
/// [`symtn_core::PartRegions`], `subset.len(required_len)` elements) and
/// writes each held block once through `write_block`, in block order, at its
/// offset in that buffer; a block the subset does not hold is skipped.
/// `write_block` sees the block with its canonical geometry. Each call must
/// complete exactly one [`BlockOverwrite`] write or return an error; a block
/// left unwritten is an error, and on any error or panic no partially
/// written buffer escapes.
#[doc(hidden)]
pub fn overwrite_owned_blocks<D, S: RegionSubset>(
    destination: &BlockStructure,
    subset: S,
    write_block: impl FnMut(BlockRef<'_>, &mut BlockOverwrite<'_, D>) -> Result<(), OperationError>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Add<D, Output = D> + Mul<D, Output = D> + PartialEq + Zero + One + ConjugateValue,
{
    overwrite_owned_blocks_in(destination, subset, true, None, write_block)
}

/// [`overwrite_owned_blocks`] for `members` outputs of one structure stacked
/// at stride `destination.required_len()`, read from a source whose members
/// sit `source_member_stride` apart: each [`BlockOverwrite::copy`] writes its
/// block, and each piece of a [`BlockOverwrite::copy_runs`] gather its piece,
/// for every member in one strided pass with a trailing member axis.
///
/// The buffer is left uninitialized under the same tiling proof as
/// [`overwrite_owned_blocks`], taken on the member structure: if its blocks
/// partition `0..L`, the (block, member) rectangles partition `0..members * L`,
/// member `m`'s image being the member-0 image shifted by `m * L`. Only
/// [`BlockOverwrite::copy`] and [`BlockOverwrite::copy_runs`] are supported.
#[doc(hidden)]
pub fn overwrite_owned_member_blocks<D>(
    destination: &BlockStructure,
    members: usize,
    source_member_stride: usize,
    write_block: impl FnMut(BlockRef<'_>, &mut BlockOverwrite<'_, D>) -> Result<(), OperationError>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Add<D, Output = D> + Mul<D, Output = D> + PartialEq + Zero + One + ConjugateValue,
{
    let member_axis = MemberAxis {
        members,
        destination_stride: destination.required_len()?,
        source_stride: source_member_stride,
    };
    overwrite_owned_blocks_in(
        destination,
        AllRegions,
        true,
        Some(member_axis),
        write_block,
    )
}

fn overwrite_owned_blocks_in<D, S: RegionSubset>(
    destination: &BlockStructure,
    subset: S,
    allow_uninit: bool,
    member_axis: Option<MemberAxis>,
    mut write_block: impl FnMut(BlockRef<'_>, &mut BlockOverwrite<'_, D>) -> Result<(), OperationError>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Add<D, Output = D> + Mul<D, Output = D> + PartialEq + Zero + One + ConjugateValue,
{
    let canonical_len = destination.required_len()?;
    let member_len = subset.len(canonical_len);
    let len = match member_axis {
        Some(member) => member_len
            .checked_mul(member.members)
            .ok_or(OperationError::ElementCountOverflow)?,
        None => member_len,
    };
    let mut layout = CheckedBlockLayout::default();
    let mut write_all = |mut storage: Storage<'_, D>| -> Result<(), OperationError> {
        for index in 0..destination.block_count() {
            let block = destination.block(index)?;
            let Some(offset) = subset.locate_block(block.key(), block.offset()) else {
                continue;
            };
            let mut writer = BlockOverwrite {
                storage: match &mut storage {
                    Storage::Uninit(dst) => Storage::Uninit(dst),
                    Storage::Zeroed(dst) => Storage::Zeroed(dst),
                },
                layout: &mut layout,
                block,
                offset,
                member_axis,
                written: false,
            };
            write_block(block, &mut writer)?;
            if !writer.written {
                return Err(OperationError::InvalidArgument {
                    message: "owned output block left unwritten",
                });
            }
        }
        Ok(())
    };
    // SAFETY (of the uninitialized publish): `initialize_owned` publishes
    // the buffer once every held block reported a complete write of its own
    // layout at its rebased offset, so the held blocks' rebased images must
    // partition the buffer; `subset_blocks_tile_storage` proves exactly that,
    // for a part as for the whole payload.
    if allow_uninit && subset_blocks_tile_storage(destination, subset, canonical_len)? {
        return initialize_owned(len, |dst| write_all(Storage::Uninit(dst)));
    }
    #[cfg(any(test, feature = "testing"))]
    crate::probe::add(crate::probe::Event::OwnedPrefillElement, len);
    let mut data = vec![D::zero(); len];
    write_all(Storage::Zeroed(&mut data))?;
    Ok(data)
}

#[cfg(test)]
mod tests;
