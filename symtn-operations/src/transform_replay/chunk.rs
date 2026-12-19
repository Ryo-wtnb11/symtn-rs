//! The replay's route: the lane fork when the destination has a lane cut
//! and its width is above one, otherwise the width-one sequence on the
//! caller's token.

use symtn_dense::cost::Place;
use symtn_dense::lanes::{self, Cut, Split, SplitTables};

use super::lanes::LaneGroups;
use super::writers::DestinationWriter;
use super::*;
use crate::transform_structure::LaneCosts;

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
            #[cfg(test)]
            workspace.gate_keys.watch_as(gate);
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
            #[cfg(test)]
            workspace.gate_keys.watch_as(gate);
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
        workspace.packed.destination().len(),
        workspace.packed.destination().capacity(),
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
                |_, _| false,
                |costs| {
                    let (setup, work) = movement_width::components(&summary.counts, costs);
                    let unit = geometry.unit_costs(setup, work, super::lanes::product_cost::<D>());
                    lane_costs.set(Some(unit));
                    move |q: usize, _: usize, _: &movement_width::Prices<'_>| {
                        geometry.slowest_lane(q, unit)
                    }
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
