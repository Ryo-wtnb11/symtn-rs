use super::*;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TreeTransformRecouplingPlan {
    source_len: usize,
    destination_len: usize,
    coefficient_len: usize,
    pub(super) block_indices: Vec<usize>,
    pub(super) jobs: Vec<DenseGemmBatchJob>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TreeTransformPackReplay {
    pub src_layout: usize,
    pub packed_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TreeTransformScatterReplay {
    pub dst_layout: usize,
    pub packed_offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TreeTransformScatterGroupReplay {
    /// The group's pack columns in `pack_columns`, in packed order.
    pub pack: Range<usize>,
    /// The group's columns, ordered by destination start.
    pub columns: Range<usize>,
}

/// The inclusive destination hull of one plan group's scatter columns.
/// A group without columns spans `(0, -1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TreeTransformGroupSpan {
    pub lo: isize,
    pub hi: isize,
}

/// A destination write that does not go through a packed GEMM column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TreeTransformDirectItem {
    /// An inactive destination layout: zeroed by an overwrite, beta-scaled
    /// by an accumulation.
    Inactive { layout: usize },
    /// A Single block, by index into the structure's block list.
    Single { block: u32 },
}

/// The replay schedule of a compiled structure, built eagerly with it and
/// immutable afterwards, so derived equality compares every field: the pack
/// and scatter columns, the address-ordered direct lists and their hull
/// runs, the group spans and movement summaries.
///
/// A hull run is a maximal stretch of consecutive items of an address-ordered
/// list whose destination hulls overlap transitively (each item starts at or
/// before the largest hull end so far). Distinct items never share an
/// element, and distinct runs occupy disjoint address intervals, so a replay
/// may cut the destination at run starts and give each part one writer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TreeTransformParallelSchedule {
    pub single_movement: crate::movement_counts::Summary,
    pub inactive_movement: crate::movement_counts::Summary,
    pub member_pack_movement: crate::movement_counts::Summary,
    pub member_scatter_movement: crate::movement_counts::Summary,
    pub pack_movement: Vec<crate::movement_counts::Summary>,
    pub scatter_movement: Vec<crate::movement_counts::Summary>,
    pub pack_prefix: Vec<crate::movement_counts::Job>,
    pub pack_columns: Vec<TreeTransformPackReplay>,
    pub scatter_columns: Vec<TreeTransformScatterReplay>,
    pub scatter_groups: Vec<TreeTransformScatterGroupReplay>,
    pub single_block_count: usize,
    /// The non-empty inactive destination layouts, in destination address
    /// order.
    pub inactive: Vec<u32>,
    /// The non-empty Single blocks, by index into the block list, in
    /// destination address order.
    pub singles: Vec<u32>,
    /// The start, in `inactive`, of each of its hull runs.
    pub inactive_runs: Vec<u32>,
    /// The start, in `singles`, of each of its hull runs.
    pub single_runs: Vec<u32>,
    /// Per plan group, its scatter columns' destination span.
    pub group_spans: Vec<TreeTransformGroupSpan>,
}

impl TreeTransformParallelSchedule {
    /// Whether every ownership run contains exactly one Single.
    #[cfg(test)]
    pub(crate) fn singles_slice_disjoint(&self) -> bool {
        self.single_runs.len() == self.singles.len()
    }

    /// The capacity charge of every vector and movement prefix retained here.
    pub(crate) fn retained_bytes(&self) -> usize {
        let bytes = |capacity: usize, size: usize| capacity.saturating_mul(size);
        bytes(
            self.pack_prefix.capacity(),
            core::mem::size_of::<crate::movement_counts::Job>(),
        )
        .saturating_add(bytes(
            self.pack_columns.capacity(),
            core::mem::size_of::<TreeTransformPackReplay>(),
        ))
        .saturating_add(bytes(
            self.scatter_columns.capacity(),
            core::mem::size_of::<TreeTransformScatterReplay>(),
        ))
        .saturating_add(bytes(
            self.scatter_groups.capacity(),
            core::mem::size_of::<TreeTransformScatterGroupReplay>(),
        ))
        .saturating_add(bytes(self.inactive.capacity(), core::mem::size_of::<u32>()))
        .saturating_add(bytes(self.singles.capacity(), core::mem::size_of::<u32>()))
        .saturating_add(bytes(
            self.inactive_runs.capacity() + self.single_runs.capacity(),
            core::mem::size_of::<u32>(),
        ))
        .saturating_add(bytes(
            self.group_spans.capacity(),
            core::mem::size_of::<TreeTransformGroupSpan>(),
        ))
        .saturating_add(self.single_movement.retained_bytes())
        .saturating_add(self.inactive_movement.retained_bytes())
        .saturating_add(self.member_pack_movement.retained_bytes())
        .saturating_add(self.member_scatter_movement.retained_bytes())
        .saturating_add(
            [&self.pack_movement, &self.scatter_movement]
                .into_iter()
                .map(|groups| {
                    bytes(
                        groups.capacity(),
                        core::mem::size_of::<crate::movement_counts::Summary>(),
                    ) + groups
                        .iter()
                        .map(crate::movement_counts::Summary::retained_bytes)
                        .sum::<usize>()
                })
                .sum::<usize>(),
        )
    }
}

impl TreeTransformRecouplingPlan {
    #[inline]
    pub fn source_len(&self) -> usize {
        self.source_len
    }

    #[inline]
    pub fn destination_len(&self) -> usize {
        self.destination_len
    }

    #[inline]
    pub fn coefficient_len(&self) -> usize {
        self.coefficient_len
    }

    #[inline]
    pub fn jobs(&self) -> &[DenseGemmBatchJob] {
        &self.jobs
    }

    #[inline]
    pub fn block_indices(&self) -> &[usize] {
        &self.block_indices
    }

    #[inline]
    pub fn entries(&self) -> impl ExactSizeIterator<Item = (usize, &DenseGemmBatchJob)> + '_ {
        self.block_indices.iter().copied().zip(self.jobs.iter())
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }
}

/// The inclusive index range `[lo, hi]` of every layout entry, `None` for an
/// empty one: the only raw geometry the schedule, coverage and movement
/// compilers read. It is invariant under axis order and under the fusing
/// normalization (a fused axis spans what its parts span), so compile takes
/// it from the raw table and a restriction from the compiled roles.
/// `i128` holds every `offset + Σ (extent - 1) · stride` of `usize` extents
/// and `isize` strides at the ranks in use; a sum past it saturates.
pub(super) type LayoutExtent = Option<(i128, i128)>;

/// The extent of `element_count` elements at `offset` along `(dims, strides)`.
pub(super) fn layout_extent(
    offset: isize,
    element_count: usize,
    dims: &[usize],
    strides: &[isize],
) -> LayoutExtent {
    if element_count == 0 {
        return None;
    }
    let (mut lo, mut hi) = (offset as i128, offset as i128);
    for (&extent, &stride) in dims.iter().zip(strides) {
        let span = (extent as i128 - 1).saturating_mul(stride as i128);
        if span < 0 {
            lo = lo.saturating_add(span);
        } else {
            hi = hi.saturating_add(span);
        }
    }
    Some((lo, hi))
}

/// Every raw entry's extent, in entry order.
pub(super) fn raw_layout_extents(layouts: &RawLayoutTable) -> Vec<LayoutExtent> {
    (0..layouts.entry_count())
        .map(|index| {
            let entry = layouts.entry(index);
            layout_extent(
                entry.offset,
                entry.element_count,
                layouts.shape(index),
                layouts.strides(index),
            )
        })
        .collect()
}

/// `extent` in `isize`, or `ElementCountOverflow` when either end leaves it.
pub(super) fn layout_index_range(
    extent: LayoutExtent,
) -> Result<Option<(isize, isize)>, OperationError> {
    extent
        .map(|(lo, hi)| {
            isize::try_from(lo)
                .ok()
                .zip(isize::try_from(hi).ok())
                .ok_or(OperationError::ElementCountOverflow)
        })
        .transpose()
}

pub(super) fn compile_recoupling_plan(
    blocks: &[TreeTransformBlock],
) -> Result<TreeTransformRecouplingPlan, OperationError> {
    #[derive(Clone, Copy)]
    struct MultiEntry {
        block_index: usize,
        element_count: usize,
        src_count: usize,
        dst_count: usize,
    }

    let mut entries = Vec::new();
    for (block_index, block) in blocks.iter().enumerate() {
        if let TreeTransformBlock::Multi {
            dst_count,
            src_count,
            element_count,
            ..
        } = *block
        {
            entries.push(MultiEntry {
                block_index,
                element_count,
                src_count,
                dst_count,
            });
        }
    }
    entries.sort_by_key(|entry| {
        (
            entry.element_count,
            entry.src_count,
            entry.dst_count,
            entry.block_index,
        )
    });

    let mut source_len = 0usize;
    let mut destination_len = 0usize;
    let mut coefficient_len = 0usize;
    let mut block_indices = Vec::with_capacity(entries.len());
    let mut jobs = Vec::with_capacity(entries.len());
    for entry in entries {
        let block_source_len = entry
            .element_count
            .checked_mul(entry.src_count)
            .ok_or(OperationError::ElementCountOverflow)?;
        let block_destination_len = entry
            .element_count
            .checked_mul(entry.dst_count)
            .ok_or(OperationError::ElementCountOverflow)?;
        let block_coefficient_len = entry
            .src_count
            .checked_mul(entry.dst_count)
            .ok_or(OperationError::ElementCountOverflow)?;
        block_indices.push(entry.block_index);
        jobs.push(DenseGemmBatchJob {
            dst_offset: destination_len,
            lhs_offset: source_len,
            rhs_offset: coefficient_len,
            rows: entry.element_count,
            contracted: entry.src_count,
            cols: entry.dst_count,
        });
        source_len = source_len
            .checked_add(block_source_len)
            .ok_or(OperationError::ElementCountOverflow)?;
        destination_len = destination_len
            .checked_add(block_destination_len)
            .ok_or(OperationError::ElementCountOverflow)?;
        coefficient_len = coefficient_len
            .checked_add(block_coefficient_len)
            .ok_or(OperationError::ElementCountOverflow)?;
    }
    Ok(TreeTransformRecouplingPlan {
        source_len,
        destination_len,
        coefficient_len,
        block_indices,
        jobs,
    })
}

pub(super) fn tree_transform_block_weight(
    block: &TreeTransformBlock,
    layouts: &[TreeTransformLayout],
) -> usize {
    match *block {
        TreeTransformBlock::Single { dst_layout, .. } => layouts[dst_layout].element_count,
        TreeTransformBlock::Multi {
            dst_count,
            src_count,
            element_count,
            ..
        } => dst_count
            .saturating_mul(src_count)
            .saturating_mul(element_count),
    }
}

/// `Some(required_len)` when writing every active destination and every
/// inactive zero writer once initializes `0..required_len` exactly; `None`
/// for padding and other holes. O(B·rank) in destination block metadata.
#[expect(
    clippy::too_many_arguments,
    reason = "the proof reads the blocks, both layout views, the plan and the destination's three facts"
)]
pub(super) fn compile_physical_overwrite_coverage(
    blocks: &[TreeTransformBlock],
    inactive_dst_layouts: &[usize],
    entries: &[TreeTransformLayout],
    extents: &[LayoutExtent],
    recoupling_plan: &TreeTransformRecouplingPlan,
    destination_block_count: usize,
    destination_tiling_proven: bool,
    required_len: usize,
) -> Result<Option<usize>, OperationError> {
    let multi_count = blocks
        .iter()
        .filter(|block| matches!(block, TreeTransformBlock::Multi { .. }))
        .count();
    let mut scheduled = vec![false; blocks.len()];
    if recoupling_plan.block_indices().len() != multi_count
        || recoupling_plan.block_indices().iter().any(|&index| {
            let Some(slot) = scheduled.get_mut(index) else {
                return true;
            };
            if *slot || !matches!(blocks[index], TreeTransformBlock::Multi { .. }) {
                return true;
            }
            *slot = true;
            false
        })
    {
        return Ok(None);
    }
    let active_layout_count = blocks.iter().try_fold(0usize, |count, block| {
        let destination_count = match *block {
            TreeTransformBlock::Single { .. } => 1,
            TreeTransformBlock::Multi { dst_count, .. } => dst_count,
        };
        count
            .checked_add(destination_count)
            .ok_or(OperationError::ElementCountOverflow)
    })?;
    let covered_layout_count = active_layout_count
        .checked_add(inactive_dst_layouts.len())
        .ok_or(OperationError::ElementCountOverflow)?;

    if covered_layout_count != destination_block_count {
        return Ok(None);
    }

    if destination_tiling_proven {
        return Ok(Some(required_len));
    }

    // Why not require each block to be one contiguous interval: canonical
    // blocks of a coupled sector with several codomain trees interleave
    // their columns. compile_shared_structures has already rejected aliased
    // destination layouts and duplicate block owners, so the written offsets
    // are distinct; with every one inside 0..required_len, a total equal to
    // required_len proves exact cover from block metadata alone.
    let mut covered_len = 0usize;
    let mut record_layout = |layout_index: usize| -> Result<bool, OperationError> {
        let Some((lo, hi)) = layout_index_range(extents[layout_index])? else {
            return Ok(true);
        };
        let in_bounds = lo >= 0 && usize::try_from(hi).is_ok_and(|hi| hi < required_len);
        if in_bounds {
            covered_len = covered_len
                .checked_add(entries[layout_index].element_count)
                .ok_or(OperationError::ElementCountOverflow)?;
        }
        Ok(in_bounds)
    };
    let active_layouts = blocks.iter().flat_map(|block| match *block {
        TreeTransformBlock::Single { dst_layout, .. } => dst_layout..dst_layout + 1,
        TreeTransformBlock::Multi {
            dst_layout_start,
            dst_count,
            ..
        } => dst_layout_start..dst_layout_start + dst_count,
    });
    for layout in active_layouts.chain(inactive_dst_layouts.iter().copied()) {
        if !record_layout(layout)? {
            return Ok(None);
        }
    }

    // PhysicalOverwriteProof additionally requires canonical coupled-sector
    // regions to partition the same 0..required_len range before owned replay.
    Ok((covered_len == required_len).then_some(required_len))
}
