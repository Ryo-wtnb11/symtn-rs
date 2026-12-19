//! One device's share of a compiled tree transform over a payload whose
//! coupled-sector regions are compacted into per-device parts.
//!
//! Reference: TensorKit 0.17.5 (dc1e6b5)
//! `ext/TensorKitGPUArraysExt.jl:device_transformer` (`:434-448`) derives
//! its device transformer from the cached host one rather than from the
//! fusion trees; a restriction is derived the same way, from the compiled
//! core. Neither TensorKit nor QSpace dd2cc7e places the blocks of one
//! tensor on several devices, so neither has a partition to follow: each
//! kept block is the reference block (`(U, inds_dst, inds_src)` with `U`'s
//! rows restricted), so per destination block the restricted replay is the
//! reference replay of that block.
//!
//! Rust deviations: offsets are rebased per region onto compacted parts; a
//! straddling Multi block keeps only its rows on the device, so each row is
//! computed on exactly one device; the fermionic θ stays a per-call list
//! ([`TreeTransformSubset::destination_scales`]), as in QSpace
//! (`QSpace.hh:QSpace::Permute`), never part of a restriction.

use smallvec::SmallVec;
use symtn_core::{BlockSpec, CoupledSectorRegion, Device, PartRegions};

use super::layout_table::RoleSide;
use super::schedule::LayoutExtent;
use super::*;

/// Where a [`TreeTransformSubset`] reads its source.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubsetSource {
    /// Every contributing source region lives in the local part, so replay
    /// reads that part in place, at its part offsets.
    Part,
    /// A view of `len` elements holding each contributing source region,
    /// in region order, at `(region index, view offset)`; local regions are
    /// copied in and remote ones staged in, so replay reads one buffer.
    View {
        regions: Box<[(usize, usize)]>,
        len: usize,
    },
}

impl SubsetSource {
    /// Where a restriction reads its source `regions`, of which the
    /// device's part holds those `held` flags: the part when it holds every
    /// `contributing` region, else a view of exactly the contributing
    /// regions, compacted in region order. Returns the view's per-region
    /// starts, or `None` when the source is the part.
    ///
    /// # Errors
    ///
    /// `ElementCountOverflow` when the view's length overflows `usize`.
    #[allow(clippy::type_complexity)]
    pub fn for_contributing(
        contributing: &[bool],
        regions: &[CoupledSectorRegion],
        held: impl IntoIterator<Item = bool>,
    ) -> Result<(Self, Option<Vec<Option<usize>>>), OperationError> {
        let local = contributing
            .iter()
            .zip(held)
            .all(|(&contributes, held)| !contributes || held);
        if local {
            return Ok((Self::Part, None));
        }
        let mut starts = vec![None; regions.len()];
        let mut view = Vec::new();
        let mut len = 0usize;
        for (region, _) in contributing.iter().enumerate().filter(|(_, &c)| c) {
            starts[region] = Some(len);
            view.push((region, len));
            len = len
                .checked_add(regions[region].range().len())
                .ok_or(OperationError::ElementCountOverflow)?;
        }
        Ok((
            Self::View {
                regions: view.into_boxed_slice(),
                len,
            },
            Some(starts),
        ))
    }

    /// Retained bytes of the view table (none for the part).
    pub fn charged_bytes(&self) -> usize {
        match self {
            Self::Part => 0,
            Self::View { regions, .. } => regions
                .len()
                .saturating_mul(2 * core::mem::size_of::<usize>()),
        }
    }
}

/// One device's share of a compiled tree transform: the blocks whose
/// destination lives on that device, rows of a straddling Multi block
/// included, compiled against that device's destination part and source
/// buffer ([`Self::source`]).
///
/// [`Self::transform`] replays through the unchanged executors: its bound
/// structures are the part's destination blocks and the source buffer's
/// blocks, at their offsets in those buffers.
#[doc(hidden)]
#[derive(Debug)]
pub struct TreeTransformSubset<T> {
    transform: TreeTransformStructure<T>,
    source: SubsetSource,
    /// Per held destination region, ascending: `(canonical start, canonical
    /// end, part start)`.
    destination: Box<[(usize, usize, usize)]>,
}

impl<T> TreeTransformSubset<T> {
    /// The restricted transform, bound to the part's destination and the
    /// source buffer's structures.
    pub fn transform(&self) -> &TreeTransformStructure<T> {
        &self.transform
    }

    /// Where the replay reads its source.
    pub fn source(&self) -> &SubsetSource {
        &self.source
    }

    /// The call's `(destination block offset, θ)` list (canonical offsets,
    /// strictly increasing) rebased onto this part: the entries inside a
    /// held region, shifted by that region's rebase, which keeps them
    /// strictly increasing. Replaces `out`'s contents. O(#θ + held regions).
    pub fn destination_scales<C: Copy>(&self, scales: &[(usize, C)], out: &mut Vec<(usize, C)>) {
        out.clear();
        let mut regions = self.destination.iter().peekable();
        for &(offset, theta) in scales {
            while regions.next_if(|&&(_, end, _)| end <= offset).is_some() {}
            if let Some(&&(start, _, part)) = regions.peek() {
                if start <= offset {
                    out.push((offset - start + part, theta));
                }
            }
        }
    }

    /// Conservative retained-byte charge: the restricted core (its own
    /// matrices, and a shared one in full), both bound structures and the
    /// two region tables.
    pub fn charged_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            .saturating_add(self.transform.charged_payload_bytes())
            .saturating_add(self.transform.dst_structure().charged_retained_bytes())
            .saturating_add(self.transform.src_structure().charged_retained_bytes())
            .saturating_add(self.source.charged_bytes())
            .saturating_add(
                self.destination
                    .len()
                    .saturating_mul(3 * core::mem::size_of::<usize>()),
            )
    }
}

/// The region of `regions` holding canonical `offset`: the last one starting
/// at or before it, if `offset` lies inside it.
pub(crate) fn region_of(regions: &[CoupledSectorRegion], offset: isize) -> Option<usize> {
    let offset = usize::try_from(offset).ok()?;
    let index = regions
        .partition_point(|region| region.range().start <= offset)
        .checked_sub(1)?;
    regions[index].range().contains(&offset).then_some(index)
}

/// The region of `regions` holding layout entry `entry`, or `None` for an
/// empty entry outside every region (it writes and reads nothing).
fn entry_region(
    entries: &[TreeTransformLayout],
    regions: &[CoupledSectorRegion],
    entry: usize,
) -> Result<Option<usize>, OperationError> {
    let layout = &entries[entry];
    match region_of(regions, layout.offset) {
        Some(region) => Ok(Some(region)),
        None if layout.element_count == 0 => Ok(None),
        None => Err(outside_regions()),
    }
}

fn outside_regions() -> OperationError {
    OperationError::InvalidArgument {
        message: "tree transform block lies outside the coupled-sector regions",
    }
}

/// `offset` (inside region `region`) moved to that region's `start`.
fn rebase(
    regions: &[CoupledSectorRegion],
    region: usize,
    start: usize,
    offset: isize,
) -> Result<isize, OperationError> {
    offset_to_isize(start)?
        .checked_add(offset)
        .and_then(|offset| offset.checked_sub(offset_to_isize(regions[region].range().start).ok()?))
        .ok_or(OperationError::ElementCountOverflow)
}

/// Per block of a structure, its index in a part's structure, if held.
#[doc(hidden)]
pub type BlockMap = Box<[Option<usize>]>;

/// The blocks of `structure` inside the regions `starts` holds, at their
/// rebased offsets, in block order, and per block of `structure` its index
/// there (`None` for a block elsewhere, or an empty block outside every
/// region). The one builder of a part's structure, for every restricted
/// replay. O(blocks · log regions).
///
/// # Errors
///
/// The block-structure errors of the part's blocks.
#[doc(hidden)]
pub fn part_blocks(
    structure: &BlockStructure,
    regions: &[CoupledSectorRegion],
    starts: &[Option<usize>],
) -> Result<(BlockStructure, BlockMap), OperationError> {
    let mut blocks = Vec::new();
    let mut map = vec![None; structure.block_count()].into_boxed_slice();
    for (index, slot) in map.iter_mut().enumerate() {
        let block = structure.block(index)?;
        let Some((region, start)) = region_of(regions, offset_to_isize(block.offset())?)
            .and_then(|region| Some((region, starts[region]?)))
        else {
            continue;
        };
        let offset = start + (block.offset() - regions[region].range().start);
        *slot = Some(blocks.len());
        blocks.push(BlockSpec::with_key(
            block.key().clone(),
            block.shape().to_vec(),
            block.strides().to_vec(),
            offset,
        )?);
    }
    Ok((
        BlockStructure::from_blocks_with_rank(structure.rank(), blocks)?,
        map,
    ))
}

/// The region of `regions` holding block `index` of `structure`, `None`
/// for an empty block outside every region.
///
/// # Errors
///
/// `InvalidArgument` when a non-empty block lies outside the regions.
#[doc(hidden)]
pub fn block_region(
    structure: &BlockStructure,
    regions: &[CoupledSectorRegion],
    index: usize,
) -> Result<Option<usize>, OperationError> {
    let block = structure.block(index)?;
    match region_of(regions, offset_to_isize(block.offset())?) {
        Some(region) => Ok(Some(region)),
        None if block.shape().contains(&0) => Ok(None),
        None => Err(outside_regions()),
    }
}

/// Where each of `dst_count` destination regions of a mixed-residency
/// result lives when it follows its data: on the device holding the most
/// source elements feeding it. `contributions` yields `(destination region,
/// source region, elements)`, a source block once per destination region it
/// writes. Ties, and a region nothing feeds, go to the device of the
/// lowest-index source region among the tied; with no source region at
/// all, the Host. O(contributions + dst_count · devices).
#[doc(hidden)]
pub fn follow_data(
    dst_count: usize,
    src_devices: &[Device],
    contributions: impl IntoIterator<Item = (usize, usize, usize)>,
) -> Box<[Device]> {
    // Per destination region, per device fed from: (device, elements,
    // lowest source region).
    let mut fed: Vec<SmallVec<[(Device, usize, usize); 2]>> = vec![SmallVec::new(); dst_count];
    for (dst, src, elements) in contributions {
        let device = src_devices[src];
        let tally = &mut fed[dst];
        match tally.iter_mut().find(|(d, _, _)| *d == device) {
            Some(entry) => {
                entry.1 += elements;
                entry.2 = entry.2.min(src);
            }
            None => tally.push((device, elements, src)),
        }
    }
    let fallback = src_devices.first().copied().unwrap_or(Device::Host);
    fed.iter()
        .map(|tally| {
            tally
                .iter()
                .max_by_key(|&&(_, elements, src)| (elements, core::cmp::Reverse(src)))
                .filter(|&&(_, elements, _)| elements > 0)
                .map_or(fallback, |&(device, _, _)| device)
        })
        .collect()
}

/// The source elements feeding each destination coupled-sector region of a
/// tree transform or a compiled trace, per source region: one `(destination
/// region, source region, elements)` per contributing pair, sorted by
/// `(destination, source)`, a Multi block's sources counted once per
/// destination region its rows hit
/// ([`TreeTransformStructure::region_contributions`]), a trace's source
/// block once per destination region its terms write. Independent of where
/// the regions live, so one table serves every residency.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionContributions {
    pairs: Box<[(u32, u32, usize)]>,
}

impl RegionContributions {
    /// Every `(destination region, source region, elements)`, ascending.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (usize, usize, usize)> + '_ {
        self.pairs
            .iter()
            .map(|&(dst, src, elements)| (dst as usize, src as usize, elements))
    }

    /// The table of unsorted `(destination region, source region,
    /// elements)` contributions: sorted by `(destination, source)` with
    /// equal pairs summed. O(P log P) for `P` contributions.
    ///
    /// # Errors
    ///
    /// `ElementCountOverflow` when a summed pair's elements overflow
    /// `usize`.
    #[doc(hidden)]
    pub fn from_unsorted(mut pairs: Vec<(u32, u32, usize)>) -> Result<Self, OperationError> {
        pairs.sort_unstable_by_key(|&(dst, src, _)| (dst, src));
        let mut summed: Vec<(u32, u32, usize)> = Vec::with_capacity(pairs.len());
        for (dst, src, elements) in pairs {
            match summed.last_mut() {
                Some(last) if (last.0, last.1) == (dst, src) => {
                    last.2 = last
                        .2
                        .checked_add(elements)
                        .ok_or(OperationError::ElementCountOverflow)?;
                }
                _ => summed.push((dst, src, elements)),
            }
        }
        Ok(Self {
            pairs: summed.into_boxed_slice(),
        })
    }

    /// Retained bytes: this value and its pair table.
    pub fn charged_bytes(&self) -> usize {
        core::mem::size_of::<Self>().saturating_add(
            self.pairs
                .len()
                .saturating_mul(core::mem::size_of::<(u32, u32, usize)>()),
        )
    }
}

impl<T: Copy> TreeTransformStructure<T> {
    /// The [`RegionContributions`] of this transform: `dst_regions` and
    /// `src_regions` are the bound structures' canonical coupled-sector
    /// regions. O(E log R + P log P) for `E` layout entries, `R` regions and
    /// `P` pairs before summing: each entry's region is a binary search.
    ///
    /// # Errors
    ///
    /// `InvalidArgument` when a non-empty block lies outside the regions;
    /// `ElementCountOverflow` when a region count exceeds `u32` or a pair's
    /// elements overflow `usize`.
    #[doc(hidden)]
    pub fn region_contributions(
        &self,
        dst_regions: &[CoupledSectorRegion],
        src_regions: &[CoupledSectorRegion],
    ) -> Result<RegionContributions, OperationError> {
        let index =
            |region: usize| u32::try_from(region).map_err(|_| OperationError::ElementCountOverflow);
        index(dst_regions.len())?;
        index(src_regions.len())?;
        let entries = &self.core.layouts.entries;
        let region = |regions: &[CoupledSectorRegion], entry: usize| {
            #[cfg(any(test, feature = "testing"))]
            crate::probe::add(crate::probe::Event::LayoutEntryVisit, 1);
            entry_region(entries, regions, entry)
        };
        let mut pairs: Vec<(u32, u32, usize)> = Vec::new();
        let mut rows: SmallVec<[usize; 4]> = SmallVec::new();
        for block in &self.core.blocks {
            let (dst, src) = match *block {
                TreeTransformBlock::Single {
                    dst_layout,
                    src_layout,
                    ..
                } => (dst_layout..dst_layout + 1, src_layout..src_layout + 1),
                TreeTransformBlock::Multi {
                    dst_layout_start,
                    dst_count,
                    src_layout_start,
                    src_count,
                    ..
                } => (
                    dst_layout_start..dst_layout_start + dst_count,
                    src_layout_start..src_layout_start + src_count,
                ),
            };
            rows.clear();
            for entry in dst {
                if let Some(r) = region(dst_regions, entry)? {
                    if !rows.contains(&r) {
                        rows.push(r);
                    }
                }
            }
            for entry in src.clone() {
                let Some(s) = region(src_regions, entry)? else {
                    continue;
                };
                for &r in &rows {
                    pairs.push((index(r)?, index(s)?, entries[entry].element_count));
                }
            }
        }
        RegionContributions::from_unsorted(pairs)
    }
}

impl<T: Copy> TreeTransformStructure<T> {
    /// This transform restricted to one device of a mixed-residency payload.
    ///
    /// `dst_regions` and `src_regions` are the canonical coupled-sector
    /// regions of the bound destination and source structures;
    /// `dst_starts[r]` is destination region `r`'s offset in the device's
    /// part of `dst_len` elements (`None` elsewhere), and `src_starts` /
    /// `src_len` the same for the source part on the device.
    ///
    /// The restriction keeps every Single block whose destination region is
    /// held, every Multi block with a held destination row (its coefficient
    /// rows restricted to those, so each row is computed on one device; all
    /// its sources kept), and every held inactive destination. Its source
    /// is the local part when every contributing source region is held
    /// there ([`SubsetSource::Part`]), else a view of exactly the
    /// contributing regions in region order ([`SubsetSource::View`]).
    ///
    /// Copies the kept entries' compiled roles with rebased offsets and
    /// recompiles the recoupling plan, schedule, overwrite coverage and
    /// movement from them: O(kept entries · role rank + blocks + regions).
    ///
    /// # Errors
    ///
    /// `Core` for region tables [`PartRegions::new`] rejects, and
    /// `InvalidArgument` when a non-empty block lies outside the regions.
    #[doc(hidden)]
    pub fn restrict(
        &self,
        dst_regions: &[CoupledSectorRegion],
        dst_starts: &[Option<usize>],
        dst_len: usize,
        src_regions: &[CoupledSectorRegion],
        src_starts: &[Option<usize>],
        src_len: usize,
    ) -> Result<TreeTransformSubset<T>, OperationError> {
        PartRegions::new(dst_regions, dst_starts, dst_len)?;
        PartRegions::new(src_regions, src_starts, src_len)?;
        let core = &*self.core;
        let entries = &core.layouts.entries;
        let held = |entry: usize| -> Result<Option<(usize, usize)>, OperationError> {
            Ok(entry_region(entries, dst_regions, entry)?
                .and_then(|region| Some((region, dst_starts[region]?))))
        };

        // Which blocks (and Multi rows) stay, and which source regions they
        // read.
        let mut contributing = vec![false; src_regions.len()];
        let mut kept: Vec<(usize, SmallRows)> = Vec::new();
        for (index, block) in core.blocks.iter().enumerate() {
            let (rows, sources) = match *block {
                TreeTransformBlock::Single {
                    dst_layout,
                    src_layout,
                    ..
                } => {
                    if held(dst_layout)?.is_none() {
                        continue;
                    }
                    (SmallRows::All, src_layout..src_layout + 1)
                }
                TreeTransformBlock::Multi {
                    dst_layout_start,
                    dst_count,
                    src_layout_start,
                    src_count,
                    ..
                } => {
                    let mut rows = Vec::new();
                    for row in 0..dst_count {
                        if held(dst_layout_start + row)?.is_some() {
                            rows.push(row);
                        }
                    }
                    if rows.is_empty() {
                        continue;
                    }
                    let rows = if rows.len() == dst_count {
                        SmallRows::All
                    } else {
                        SmallRows::Some(rows)
                    };
                    (rows, src_layout_start..src_layout_start + src_count)
                }
            };
            for entry in sources {
                if let Some(region) = entry_region(entries, src_regions, entry)? {
                    contributing[region] = true;
                }
            }
            kept.push((index, rows));
        }

        let (source, view) = SubsetSource::for_contributing(
            &contributing,
            src_regions,
            src_starts.iter().map(Option::is_some),
        )?;
        let view_starts = view.as_deref().unwrap_or(src_starts);
        let source_offset = |entry: usize| -> Result<isize, OperationError> {
            match entry_region(entries, src_regions, entry)? {
                Some(region) => {
                    let start = view_starts[region].ok_or(outside_regions())?;
                    rebase(src_regions, region, start, entries[entry].offset)
                }
                None => Ok(0),
            }
        };
        let destination_offset = |entry: usize| -> Result<isize, OperationError> {
            match held(entry)? {
                Some((region, start)) => rebase(dst_regions, region, start, entries[entry].offset),
                None => Ok(0),
            }
        };

        // The restricted blocks, layout table, extents and coefficients.
        let singles_kept = kept
            .iter()
            .filter(|(index, _)| matches!(core.blocks[*index], TreeTransformBlock::Single { .. }))
            .count();
        let mut table = TreeTransformLayoutTable::default();
        let mut extents: Vec<LayoutExtent> = Vec::new();
        let mut blocks = Vec::with_capacity(kept.len());
        let mut singles = Vec::with_capacity(singles_kept);
        let mut matrices: Vec<Arc<[T]>> = Vec::new();
        let mut matrix_end = singles_kept;
        let layouts = &core.layouts;
        for (index, rows) in &kept {
            match core.blocks[*index] {
                TreeTransformBlock::Single {
                    dst_layout,
                    src_layout,
                    coefficient,
                } => {
                    let dst_offset = destination_offset(dst_layout)?;
                    let src_offset = source_offset(src_layout)?;
                    let new_dst = table.push_copy(layouts, dst_layout, dst_offset)?;
                    let new_src = table.push_copy(layouts, src_layout, src_offset)?;
                    extents.push(layouts.role_extent(
                        dst_layout,
                        dst_offset,
                        entries[dst_layout].element_count,
                        RoleSide::Destination,
                    )?);
                    extents.push(layouts.role_extent(
                        dst_layout,
                        src_offset,
                        entries[src_layout].element_count,
                        RoleSide::Source,
                    )?);
                    singles.push(
                        *core
                            .coefficients
                            .singles
                            .get(coefficient)
                            .ok_or_else(coefficient_mismatch)?,
                    );
                    blocks.push(TreeTransformBlock::Single {
                        dst_layout: new_dst,
                        src_layout: new_src,
                        coefficient: singles.len() - 1,
                    });
                }
                TreeTransformBlock::Multi {
                    dst_layout_start,
                    dst_count,
                    src_layout_start,
                    src_count,
                    element_count,
                    matrix,
                    ..
                } => {
                    let full = core
                        .coefficients
                        .matrices
                        .get(matrix as usize)
                        .ok_or_else(coefficient_mismatch)?;
                    let row_list: Vec<usize> = match rows {
                        SmallRows::All => (0..dst_count).collect(),
                        SmallRows::Some(rows) => rows.clone(),
                    };
                    let restricted: Arc<[T]> = match rows {
                        SmallRows::All => Arc::clone(full),
                        SmallRows::Some(rows) => rows
                            .iter()
                            .flat_map(|&row| &full[row * src_count..(row + 1) * src_count])
                            .copied()
                            .collect(),
                    };
                    let new_dst_start = table.entries.len();
                    for &row in &row_list {
                        let entry = dst_layout_start + row;
                        let offset = destination_offset(entry)?;
                        table.push_copy(layouts, entry, offset)?;
                        extents.push(layouts.role_extent(
                            entry,
                            offset,
                            entries[entry].element_count,
                            RoleSide::Destination,
                        )?);
                    }
                    let new_src_start = table.entries.len();
                    #[expect(
                        clippy::needless_range_loop,
                        reason = "the index is also the entry `push_copy` copies"
                    )]
                    for entry in src_layout_start..src_layout_start + src_count {
                        let offset = source_offset(entry)?;
                        table.push_copy(layouts, entry, offset)?;
                        extents.push(layouts.role_extent(
                            entry,
                            offset,
                            entries[entry].element_count,
                            RoleSide::Source,
                        )?);
                    }
                    let ordinal = u32::try_from(matrices.len())
                        .map_err(|_| OperationError::ElementCountOverflow)?;
                    blocks.push(TreeTransformBlock::Multi {
                        dst_layout_start: new_dst_start,
                        dst_count: row_list.len(),
                        src_layout_start: new_src_start,
                        src_count,
                        coefficient_start: matrix_end,
                        element_count,
                        matrix: ordinal,
                    });
                    matrix_end = matrix_end
                        .checked_add(restricted.len())
                        .ok_or(OperationError::ElementCountOverflow)?;
                    matrices.push(restricted);
                }
            }
        }
        let mut inactive_dst_layouts = Vec::new();
        for &entry in &core.inactive_dst_layouts {
            if held(entry)?.is_none() {
                continue;
            }
            let offset = destination_offset(entry)?;
            inactive_dst_layouts.push(table.push_copy(layouts, entry, offset)?);
            extents.push(layouts.role_extent(
                entry,
                offset,
                entries[entry].element_count,
                RoleSide::Destination,
            )?);
        }
        table.shrink_to_fit();
        blocks.sort_by(|lhs, rhs| {
            tree_transform_block_weight(rhs, &table.entries)
                .cmp(&tree_transform_block_weight(lhs, &table.entries))
        });

        let (dst_structure, _) = part_blocks(&self.dst_structure, dst_regions, dst_starts)?;
        let (src_structure, _) = part_blocks(&self.src_structure, src_regions, view_starts)?;
        let recoupling_plan = compile_recoupling_plan(&blocks)?;
        let mut parallel_schedule =
            compile_parallel_schedule(&blocks, &inactive_dst_layouts, &extents)?;
        let physical_overwrite_len = compile_physical_overwrite_coverage(
            &blocks,
            &inactive_dst_layouts,
            &table.entries,
            &extents,
            &recoupling_plan,
            dst_structure.block_count(),
            dst_structure.storage_tiling_proven(),
            dst_structure.required_len(),
        )?;
        super::ownership::compile_movement(
            &mut parallel_schedule,
            &blocks,
            &table,
            &extents,
            &recoupling_plan,
        )?;

        let destination = dst_regions
            .iter()
            .zip(dst_starts)
            .filter_map(|(region, start)| {
                Some((region.range().start, region.range().end, (*start)?))
            })
            .collect();
        Ok(TreeTransformSubset {
            transform: Self::from_replay_core(
                Arc::new(TreeTransformReplay {
                    rank: core.rank,
                    storage_conjugate: core.storage_conjugate,
                    identity: Arc::new(()),
                    blocks,
                    layouts: table,
                    coefficients: Arc::new(TreeTransformCoefficients::from_parts(
                        singles, matrices,
                    )),
                    inactive_dst_layouts,
                    physical_overwrite_len,
                    recoupling_plan,
                    parallel_schedule,
                    lane_geometry: std::sync::OnceLock::new(),
                }),
                Arc::new(dst_structure),
                Arc::new(src_structure),
            ),
            source,
            destination,
        })
    }
}

/// The rows of a Multi block a restriction keeps.
enum SmallRows {
    All,
    Some(Vec<usize>),
}

fn coefficient_mismatch() -> OperationError {
    OperationError::InvalidArgument {
        message: "tree transform block names a coefficient its payload lacks",
    }
}

/// `transform` restricted to every coupled sector of its destination but
/// the middle one, compacted in sector order, its source held whole: the
/// restricted-part fixture of the lane-cut and lane-replay test matrices.
#[cfg(test)]
pub(crate) fn without_middle_sector(
    transform: &TreeTransformStructure<f64>,
    nout: usize,
) -> TreeTransformStructure<f64> {
    let regions =
        |structure: &BlockStructure| structure.coupled_sector_regions(nout).unwrap().unwrap();
    let (dst, src) = (
        regions(transform.dst_structure()),
        regions(transform.src_structure()),
    );
    assert!(dst.len() >= 3, "a middle sector between two held ones");
    let mut len = 0;
    let dst_starts = (0..dst.len())
        .map(|region| {
            (region != dst.len() / 2).then(|| {
                len += dst[region].range().len();
                len - dst[region].range().len()
            })
        })
        .collect::<Vec<_>>();
    let src_starts = src
        .iter()
        .map(|region| Some(region.range().start))
        .collect::<Vec<_>>();
    transform
        .restrict(
            &dst,
            &dst_starts,
            len,
            &src,
            &src_starts,
            transform.src_structure().required_len(),
        )
        .unwrap()
        .transform()
        .clone()
}

#[cfg(test)]
mod follow_data_tests {
    use super::*;

    const H: Device = Device::Host;
    const G: Device = Device::Cuda(0);

    /// Each destination region goes where most of its source elements
    /// live; a tie goes to the lowest-index source region's device, and so
    /// does a region nothing feeds.
    #[test]
    fn follow_data_rule() {
        // Source regions 0..4 on [G, H, H, G].
        let src = [G, H, H, G];
        let devices = follow_data(
            4,
            &src,
            [
                // Region 0: 5 from G (region 0) beats 2 + 2 from H.
                (0, 0, 5),
                (0, 1, 2),
                (0, 2, 2),
                // Region 1: 3 from H (region 2) vs 3 from G (region 3):
                // the lower source region, 2, is on H.
                (1, 3, 3),
                (1, 2, 3),
                // Region 2: a tie between G (region 0) and H (region 1).
                (2, 1, 4),
                (2, 0, 4),
                // Region 3: nothing feeds it.
            ],
        );
        assert_eq!(&*devices, [G, H, G, G]);
        assert_eq!(&*follow_data(1, &[], []), [H]);
    }
}
