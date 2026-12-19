use super::writers::DestinationWriter;
use super::*;
use crate::transform_structure::TreeTransformDirectItem;

/// Replay direct fills and Singles, then plan groups, in one engine entry:
/// in one lane fork when the destination has a lane cut and its width is
/// above one, otherwise on the caller's token, items first and every group
/// whole after them. Inline items keep the caller's whole token (one slot
/// under Sequential, none when the replay cannot fork). The first failure
/// stops replay.
#[allow(clippy::too_many_arguments)]
pub(super) fn replay<W, T, D, C>(
    engine: &mut dyn Engine,
    workspace: &mut TreeTransformWorkspace<D>,
    task: TreeTransformTaskView<'_, C>,
    schedule: &TreeTransformParallelSchedule,
    dst: &mut [T],
    src: &[D],
    writer: &W,
    kernels: &mut W::Kernels,
    profile: Option<&mut TreeTransformReplayProfile>,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    let layouts = task.layouts();
    let plan = task.recoupling_plan();
    // The groups' products are prepared here, before any region.
    if !plan.is_empty() {
        workspace.lane_gemms.prepare::<D, C>(task)?;
    }
    let mut gate = LeafGate::new(layouts.max_planned_elements());
    let start = profile.as_ref().map(|_| std::time::Instant::now());
    super::chunk::direct(
        engine, workspace, task, schedule, dst, src, writer, kernels, &mut gate,
    )?;
    if let (Some(profile), Some(start)) = (profile, start) {
        // The groups ran inside the same entry, whose time this is.
        let elapsed = start.elapsed();
        profile.single_blocks += schedule.single_block_count;
        profile.single_total += elapsed;
        profile.strided_kernel += elapsed;
        profile.multi_blocks += plan.jobs().len();
        profile.packed_columns += plan.jobs().iter().map(|job| job.contracted).sum::<usize>();
        profile.scattered_columns += plan.jobs().iter().map(|job| job.cols).sum::<usize>();
    }
    Ok(())
}

/// The Singles an inline direct replay writes, in their order for the
/// destination kind.
#[derive(Clone, Copy)]
pub(super) enum InlineSingles<'a> {
    /// The schedule's, in destination address order.
    Schedule,
    /// The non-empty Singles of `blocks`, in block (source) order.
    Blocks(&'a [TreeTransformBlock], &'a TreeTransformLayoutTable),
}

impl<'a> InlineSingles<'a> {
    /// Block order for a caller-provided destination (the one-worker
    /// replay, `for block in task.blocks()`), the schedule's address order
    /// on a first-touch destination.
    ///
    /// Why not one order for every destination: address order on the
    /// one-worker caller-provided `permute_into` measured 1.08-1.09x block
    /// order; block order on the owned path loses the
    /// owned permute's write-miss reduction that address order gave it.
    pub(super) fn ordered<C: Copy>(first_touch: bool, task: TreeTransformTaskView<'a, C>) -> Self {
        if first_touch {
            Self::Schedule
        } else {
            Self::Blocks(task.blocks(), task.layouts())
        }
    }
}

/// The direct items on the caller's token `exec`: the inactive layouts in
/// destination address order, then the `singles`, each through the caller
/// gate.
#[allow(clippy::too_many_arguments)]
pub(super) fn inline_direct<W, T, D>(
    mut exec: Exec<'_>,
    schedule: &TreeTransformParallelSchedule,
    singles: InlineSingles<'_>,
    dst: &mut [T],
    src: &[D],
    writer: &W,
    kernels: &mut W::Kernels,
    zero_strides: &mut Vec<isize>,
    index: &mut [usize],
    gate: &mut LeafGate<'_>,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
{
    let (scheduled, blocks) = match singles {
        InlineSingles::Schedule => (&schedule.singles[..], None),
        InlineSingles::Blocks(blocks, layouts) => {
            u32::try_from(blocks.len()).map_err(|_| OperationError::ElementCountOverflow)?;
            (&[][..], Some((blocks, layouts)))
        }
    };
    let inactive = schedule
        .inactive
        .iter()
        .map(|&layout| TreeTransformDirectItem::Inactive {
            layout: layout as usize,
        });
    let scheduled = scheduled
        .iter()
        .map(|&block| TreeTransformDirectItem::Single { block });
    let blocks = blocks.into_iter().flat_map(|(blocks, layouts)| {
        blocks
            .iter()
            .enumerate()
            .filter_map(move |(block, item)| match *item {
                TreeTransformBlock::Single { dst_layout, .. }
                    if layouts.entry(dst_layout).element_count != 0 =>
                {
                    Some(TreeTransformDirectItem::Single {
                        block: block as u32,
                    })
                }
                _ => None,
            })
    });
    // Why one chain, not a loop per order: `direct` is inlined at each call
    // site, and a loop per order made the owned one-worker U1s permute 1.03x
    // slower than one call site.
    for item in inactive.chain(scheduled).chain(blocks) {
        writer.direct(
            kernels,
            zero_strides,
            item,
            src,
            dst,
            0,
            exec.reborrow(),
            gate,
            index,
            None,
        )?;
    }
    Ok(())
}
