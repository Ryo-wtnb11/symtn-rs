use super::*;

/// Compiles the address-ordered direct lists: the non-empty Singles and
/// inactive destination layouts, each sorted by destination start. O(I log
/// I + B) time and O(I) retained metadata for I intervals and B blocks.
pub(super) fn compile_parallel_schedule(
    blocks: &[TreeTransformBlock],
    inactive_dst_layouts: &[usize],
    extents: &[LayoutExtent],
) -> Result<TreeTransformParallelSchedule, OperationError> {
    let single_block_count = blocks
        .iter()
        .filter(|block| matches!(block, TreeTransformBlock::Single { .. }))
        .count();
    let mut singles = Vec::with_capacity(single_block_count);
    for (block_index, block) in blocks.iter().enumerate() {
        let TreeTransformBlock::Single { dst_layout, .. } = *block else {
            continue;
        };
        let Some((dst_lo, _)) = layout_index_range(extents[dst_layout])? else {
            continue;
        };
        singles.push((dst_lo, checked_u32(block_index)?));
    }
    // Why the order is total: compilation rejects aliased destinations and
    // drops empty ones, so no two keys tie.
    singles.sort_unstable_by_key(|&(dst_lo, _)| dst_lo);
    let mut inactive = Vec::with_capacity(inactive_dst_layouts.len());
    for &layout in inactive_dst_layouts {
        if let Some((lo, _)) = extents[layout] {
            inactive.push((lo, checked_u32(layout)?));
        }
    }
    inactive.sort_unstable_by_key(|&(lo, _)| lo);
    Ok(TreeTransformParallelSchedule {
        single_block_count,
        singles: singles.into_iter().map(|(_, block)| block).collect(),
        inactive: inactive.into_iter().map(|(_, layout)| layout).collect(),
        ..Default::default()
    })
}

fn checked_u32(value: usize) -> Result<u32, OperationError> {
    u32::try_from(value).map_err(|_| OperationError::ElementCountOverflow)
}

/// Counts come from the final normalized roles on every construction path.
/// Per-role address extents take O(1) to combine; gaps make W an upper bound.
/// X still charges every read and write; no payload element is visited.
pub(super) fn compile_movement(
    schedule: &mut TreeTransformParallelSchedule,
    blocks: &[TreeTransformBlock],
    layouts: &TreeTransformLayoutTable,
    extents: &[LayoutExtent],
    recoupling_plan: &TreeTransformRecouplingPlan,
) -> Result<(), OperationError> {
    use crate::movement_counts::Summary;
    let extent = |buffer, layout: usize| {
        // Movement estimates cannot reject otherwise valid metadata.
        let (lo, hi) = layout_index_range(extents[layout])
            .unwrap_or(Some((isize::MIN, isize::MAX)))
            .unwrap_or((0, -1));
        (buffer, lo, hi)
    };
    let packed = |buffer, offset: usize, elements: usize| {
        let lo = isize::try_from(offset).ok();
        let hi = offset
            .checked_add(elements.saturating_sub(1))
            .and_then(|hi| isize::try_from(hi).ok());
        let (lo, hi) = lo.zip(hi).unwrap_or((isize::MIN, isize::MAX));
        (buffer, lo, hi)
    };
    // The pack side: Singles, inactive fills and every group's pack; the
    // scatter side: every group's scatter.
    let (mut pack, mut scatter) = (Summary::default(), Summary::default());
    for &index in &schedule.singles {
        let TreeTransformBlock::Single {
            dst_layout,
            src_layout,
            ..
        } = blocks[index as usize]
        else {
            unreachable!("compiled Single list")
        };
        pack.add_role(
            layouts,
            dst_layout,
            false,
            extent(1, dst_layout),
            extent(0, src_layout),
        )?;
    }
    for &layout in &schedule.inactive {
        let layout = layout as usize;
        pack.add_role(layouts, layout, true, extent(1, layout), (0, 0, -1))?;
    }
    for (block_index, job) in recoupling_plan.entries() {
        let TreeTransformBlock::Multi {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            element_count,
            ..
        } = blocks[block_index]
        else {
            return Err(OperationError::InvalidArgument {
                message: "tree transform recoupling plan references a single block",
            });
        };
        let column = |start: usize, index: usize| {
            index
                .checked_mul(element_count)
                .and_then(|offset| start.checked_add(offset))
                .ok_or(OperationError::ElementCountOverflow)
        };
        for src_index in 0..src_count {
            let src_layout = src_layout_start + src_index;
            pack.add_role(
                layouts,
                src_layout,
                false,
                packed(2, column(job.lhs_offset, src_index)?, element_count),
                extent(0, src_layout),
            )?;
        }
        for dst_index in 0..dst_count {
            let dst_layout = dst_layout_start + dst_index;
            scatter.add_role(
                layouts,
                dst_layout,
                false,
                extent(1, dst_layout),
                packed(3, column(job.dst_offset, dst_index)?, element_count),
            )?;
        }
    }
    pack.finish()?;
    scatter.finish()?;
    schedule.member_pack_movement = pack;
    schedule.member_scatter_movement = scatter;
    Ok(())
}
