use symtn_dense::cost::Place;
use symtn_dense::lanes;

use super::lanes::LaneGroups;
use super::writers::DestinationWriter;
use super::*;
use crate::transform_structure::{LaneCosts, TreeTransformDirectItem};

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
    direct(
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

/// One-slot, Sequential and Inner replays run the width-one sequence
/// without the movement model; of them only Sequential runs without a
/// token. Wider Auto replays price the lane width; when the engine's view
/// decides that the replay does not fork and no planned role can widen, the
/// region runs without a token. Other forced policies keep their widths,
/// and execution gates decide whether one inline item fans out.
#[allow(clippy::too_many_arguments)]
pub(super) fn direct<W, T, D, C>(
    engine: &mut dyn Engine,
    workspace: &mut TreeTransformWorkspace<D>,
    task: TreeTransformTaskView<'_, C>,
    schedule: &TreeTransformParallelSchedule,
    dst: &mut [T],
    src: &[D],
    writer: &W,
    kernels: &mut W::Kernels,
    gate: &mut LeafGate<'_>,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    let layouts = task.layouts();
    let rank = layouts.max_fused_rank();
    let serial = tenferro_cpu::with_cpu_engine(engine, |cpu| {
        let strategy = cpu.batch_policy().strategy;
        let sequential = strategy == tenferro_cpu::CpuBatchStrategy::Sequential;
        if cpu.num_threads() > 1 && !sequential && strategy != tenferro_cpu::CpuBatchStrategy::Inner
        {
            return None;
        }
        let replay = |mut exec: lanes::Exec<'_>| {
            workspace.prepare_fused_indices(1, rank)?;
            workspace
                .gate_keys
                .prepare(Place::Exec(&exec), layouts.max_planned_elements());
            width_one(
                workspace, task, schedule, dst, src, writer, kernels, gate, &mut exec,
            )
        };
        // Why no token under Sequential: the replay runs at width one, so
        // the guarded entry's serial context stands in for one slot of it.
        Some(if sequential {
            crate::host_pool::serial_lane_region_cpu(cpu, replay)
        } else {
            crate::host_pool::enter_cpu(cpu, crate::host_pool::HostPoolSite::Replay, true, replay)
        })
    })
    .flatten();
    if let Some(serial) = serial {
        return serial?;
    }
    let bound = layouts.max_planned_elements();
    movement_width::region(engine, |entry| {
        // Keys a view prepares (on a memo miss) only price the decision; a
        // forking body prepares the leaves' keys on its token.
        let fork = match entry.view() {
            Some((view, constants)) => {
                prepare_decisions::<W, T, D, C>(
                    workspace, task, schedule, writer, &view, constants, bound,
                )?;
                workspace.gate_keys.clear();
                workspace.movement_memo.current().direct_forks()
            }
            None => true,
        };
        entry.enter(fork, |exec, constants| {
            if fork {
                let pricing = Place::Exec(&exec);
                workspace.gate_keys.prepare(pricing, bound);
                prepare_decisions::<W, T, D, C>(
                    workspace, task, schedule, writer, &pricing, constants, bound,
                )?;
            }
            let width = workspace.movement_memo.current().widths[0];
            let serial = workspace.movement_memo.current().serial;
            workspace.prepare_fused_indices(width, rank)?;
            if let Some(geometry) = task.lane_geometry()?.filter(|_| width > 1) {
                let TreeTransformWorkspace {
                    fused_indices,
                    split_tables,
                    lane_pieces,
                    movement_memo,
                    coefficient_scratch,
                    lane_scratch,
                    ..
                } = &mut *workspace;
                let groups = LaneGroups::new(task, coefficient_scratch, src)?;
                return super::lanes::lane_direct(
                    exec,
                    geometry,
                    &movement_memo.current().lane_plan,
                    width,
                    layouts,
                    task.blocks(),
                    dst,
                    src,
                    writer,
                    groups,
                    (
                        &movement_memo.current().lane_gemms,
                        &movement_memo.current().lane_gemm_starts,
                    ),
                    lane_scratch,
                    fused_indices,
                    lane_pieces,
                    split_tables,
                );
            }
            let mut exec = if serial {
                exec.limit(core::num::NonZeroUsize::MIN)
            } else {
                exec
            };
            width_one(
                workspace, task, schedule, dst, src, writer, kernels, gate, &mut exec,
            )
        })
    })
}

/// The width-one replay on `exec`: the inline items on its whole token,
/// then every group whole on the same token, the lane being the whole
/// destination.
#[allow(clippy::too_many_arguments)]
fn width_one<W, T, D, C>(
    workspace: &mut TreeTransformWorkspace<D>,
    task: TreeTransformTaskView<'_, C>,
    schedule: &TreeTransformParallelSchedule,
    dst: &mut [T],
    src: &[D],
    writer: &W,
    kernels: &mut W::Kernels,
    gate: &mut LeafGate<'_>,
    exec: &mut lanes::Exec<'_>,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    let TreeTransformWorkspace {
        zero_strides,
        fused_indices,
        coefficient_scratch,
        lane_gemms,
        lane_scratch,
        ..
    } = workspace;
    inline_direct(
        exec.token(),
        schedule,
        InlineSingles::ordered(W::FIRST_TOUCH, task),
        dst,
        src,
        writer,
        kernels,
        zero_strides,
        fused_indices,
        gate,
    )?;
    if let Some(groups) = LaneGroups::new(task, coefficient_scratch, src)? {
        groups.serial(
            lane_gemms,
            writer,
            kernels,
            zero_strides,
            fused_indices,
            exec,
            lane_scratch,
            dst,
        )?;
    }
    Ok(())
}

/// The call's lane width under `pricing`, current in the memo, with its
/// lane plan and tile products. `bound` is the largest planned role. A
/// token prepares the gate keys before the call; an engine view prepares
/// them only to build a decision, since a retained decision already holds
/// what they decide (`serial`, `widens` and the width are functions of its
/// key, its dispatch row and the structure).
fn prepare_decisions<W, T, D, C>(
    workspace: &mut TreeTransformWorkspace<D>,
    task: TreeTransformTaskView<'_, C>,
    schedule: &TreeTransformParallelSchedule,
    writer: &W,
    pricing: &Place<'_>,
    constants: Option<&movement_width::Constants>,
    bound: usize,
) -> Result<(), OperationError>
where
    W: DestinationWriter<T, D>,
    T: Send + Sync,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    let key = movement_width::decision_key::<D>(
        pricing,
        constants,
        writer.reads_destination(),
        writer.replays_plans(),
        1,
    );
    let TreeTransformWorkspace {
        movement_memo,
        gate_keys,
        ..
    } = workspace;
    let mut built = false;
    // The direct items' unit costs the lane width was priced with: the
    // lane plan's bounds balance the same costs.
    let lane_costs = core::cell::Cell::new(None);
    movement_memo.update(
        key,
        task.admission_identity(),
        movement_width::dispatch_key(pricing),
        !pricing.is_engine(),
        |widths| {
            built = true;
            if pricing.is_engine() {
                gate_keys.prepare(*pricing, bound);
            }
            // Without a cut a destination has one lane.
            let Some(geometry) = task.lane_geometry()? else {
                widths.push(1);
                return Ok(());
            };
            // Why one width for the direct lists and the groups: they run in
            // one lane fork. Its time is the slowest lane's: the fixed cost
            // of every item and group role of each class the lane writes a
            // part of, plus that part of the class's movement and products,
            // so whole classes price as `(setup + work) / q` and a split
            // class as `setup + work / q`.
            let summary = crate::movement_counts::Summary::totals(
                [&schedule.single_movement, &schedule.inactive_movement]
                    .into_iter()
                    .chain(&schedule.pack_movement)
                    .chain(&schedule.scatter_movement),
            )?;
            widths.push(movement_width::width::<D, _>(
                pricing,
                constants,
                geometry.lane_cap(),
                summary.working_set as u128,
                summary.logical_traffic(key.reads_destination) as u128,
                || summary.counts.map(|count| count.elements as f64),
                |costs| {
                    let (setup, work) = movement_width::components(&summary.counts, costs);
                    let unit = geometry.unit_costs(setup, work, super::lanes::product_cost::<D>());
                    lane_costs.set(Some(unit));
                    move |q: usize| geometry.slowest_lane(q, unit)
                },
            ));
            Ok(())
        },
    )?;
    if built {
        let current = movement_memo.current_mut();
        current.serial = movement_width::fails_closed(pricing, constants);
        current.widens = movement_width::widens(pricing, gate_keys, key.replays_plans, bound);
        current.lane_plan.bounds.clear();
        current.lane_plan.parts.clear();
        current.lane_gemms.clear();
        current.lane_gemm_starts.clear();
        if let Some(geometry) = task.lane_geometry()?.filter(|_| current.widths[0] > 1) {
            // Unpriced (a forced width): balance the elements alone.
            let costs = lane_costs.get().unwrap_or(LaneCosts::ELEMENTS);
            geometry.plan(current.widths[0], costs, &mut current.lane_plan);
            // The lanes' tile products, sized to their shares: built with
            // the plan, so a call that hits this decision prepares none.
            super::lanes::lane_gemms::<D, C>(
                task,
                geometry,
                &current.lane_plan.bounds,
                current.widths[0],
                &mut current.lane_gemms,
                &mut current.lane_gemm_starts,
            )?;
        }
    }
    Ok(())
}
