//! The replay route's contracts: every destination element is written
//! once, a one-worker replay writes Singles in the destination kind's order,
//! serial replays skip the movement model, a panicking lane breaks the
//! engine, and a forced batch policy a custom executor cannot honor is
//! refused before any coefficient preparation or write.

use super::recording::*;
use super::*;
use symtn_dense::{CpuEngine, Pool};
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy};

/// What: on four workers, under `Auto` (the eager engine's free dispatch
/// admits every phase on all four), a forced `Sequential` and, where the
/// built-in executor honors it, a forced `Outer`, every destination element
/// of the interleaved fixture is written exactly once and nothing else is.
#[test]
fn every_destination_element_is_written_once() {
    let (blocks, dst, _, transform) = interleaved_blocks(true);
    let len = dst.required_len();
    let source = (0..len).map(|v| v as f64).collect::<Vec<_>>();
    let task = transform.task_view().unwrap();
    for strategy in [
        CpuBatchStrategy::Auto,
        CpuBatchStrategy::Outer,
        CpuBatchStrategy::Sequential,
    ] {
        if strategy == CpuBatchStrategy::Outer
            && !DefaultDenseExecutor::new().honors_forced_batch_policy()
        {
            continue;
        }
        let mut engine = engine(4, strategy);
        let mut workspace = TreeTransformWorkspace::default();
        ensure_recoupling_coefficients(&mut workspace, task, transform.identity_marker()).unwrap();
        let mut marks = vec![Mark::default(); len];
        let recorder = Recorder::new(task);
        super::super::replay(
            &mut engine,
            &mut workspace,
            task,
            transform.parallel_schedule(),
            &mut marks,
            &source,
            &recorder,
            &mut (),
            None,
        )
        .unwrap();
        assert_written_once(&blocks, &marks);
    }
}

/// What: two Singles whose block order (destination block 1, then 0) is
/// not their destination order. On one worker, and under a forced
/// `Sequential` on four, a caller-provided destination is written in block
/// order and an owned one in destination order.
#[test]
fn one_worker_singles_follow_the_destination_kinds_order() {
    let blocks = vec![vec![2, 3]; 2];
    let dst = Arc::new(BlockStructure::packed_column_major(2, blocks.clone()).unwrap());
    let src = Arc::new(BlockStructure::packed_column_major(2, blocks).unwrap());
    let transform = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[
            TreeTransformBlockSpec::single(1, 0, 2.0),
            TreeTransformBlockSpec::single(0, 1, -1.5),
        ],
    )
    .unwrap();
    let source = (0..12).map(f64::from).collect::<Vec<_>>();
    fn visits<const FIRST_TOUCH: bool>(
        mut engine: CpuEngine,
        transform: &TreeTransformStructure<f64>,
        source: &[f64],
    ) -> Vec<isize> {
        let task = transform.task_view().unwrap();
        let recorder = Recorder::<FIRST_TOUCH>::of_kind(task);
        super::super::replay(
            &mut engine,
            &mut TreeTransformWorkspace::default(),
            task,
            transform.parallel_schedule(),
            &mut [Mark::default(); 12],
            source,
            &recorder,
            &mut (),
            None,
        )
        .unwrap();
        recorder.visits()
    }
    for sequential in [false, true] {
        let make = || {
            if sequential {
                engine(4, CpuBatchStrategy::Sequential)
            } else {
                CpuEngine::serial()
            }
        };
        let what = if sequential {
            "forced Sequential"
        } else {
            "one worker"
        };
        assert_eq!(
            visits::<false>(make(), &transform, &source),
            [6, 0],
            "{what}"
        );
        assert_eq!(
            visits::<true>(make(), &transform, &source),
            [0, 6],
            "{what}"
        );
    }
}

/// Purpose: serial, Sequential and Inner direct replay skip movement-model
/// preparation; a wider Auto replay is the control that prepares the model.
#[test]
fn serial_replay_skips_movement_model_preparation() {
    let (dst, src, transform) = two_lane_fixture();
    let task = transform.task_view().unwrap();
    let source = vec![1.0; src.required_len()];
    for (budget, strategy) in [
        (1, CpuBatchStrategy::Auto),
        (4, CpuBatchStrategy::Sequential),
        (4, CpuBatchStrategy::Inner),
        (4, CpuBatchStrategy::Auto),
    ] {
        let mut workspace = TreeTransformWorkspace::default();
        let recorder = Recorder::new(task);
        super::super::chunk::direct(
            &mut engine(budget, strategy),
            &mut workspace,
            task,
            transform.parallel_schedule(),
            &mut vec![Mark::default(); dst.required_len()],
            &source,
            &recorder,
            &mut (),
            &mut LeafGate::new(task.layouts().max_planned_elements()),
        )
        .unwrap();
        assert_eq!(
            recorder
                .model_prepared
                .load(std::sync::atomic::Ordering::Relaxed),
            budget > 1 && strategy == CpuBatchStrategy::Auto,
        );
    }
}

/// What: a movement panic in the lane fork (the last destination element
/// of a canonical destination of Singles, which the last of two forced
/// lanes writes) unwinds out of the replay after the fork joined, leaves
/// the engine broken, and the engine refuses its next entry.
#[test]
fn a_lane_panic_breaks_the_engine() {
    let (structure, _, _, _) = super::threaded::canonical_runs();
    let specs = (0..structure.block_count())
        .map(|b| TreeTransformBlockSpec::single(b, b, Panicking(2.0)))
        .collect::<Vec<_>>();
    let transform =
        TreeTransformStructure::compile_structures(&structure, &structure, &specs).unwrap();
    assert!(transform.lane_geometry().unwrap().unwrap().lane_cap() >= 2);
    let len = structure.required_len();
    let mut source = vec![1.0; len];
    source[len - 1] = 40.0;
    let mut engine = engine(2, CpuBatchStrategy::Outer);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tree_transform_structure_overwrite_with_structural_recoupling_raw(
            &mut engine,
            &mut StridedHostKernelAdapter::default(),
            &mut DefaultDenseExecutor::new(),
            &mut TreeTransformWorkspace::default(),
            &transform,
            &structure,
            &structure,
            &mut vec![0.0; len],
            &source,
            1.0,
            &[],
        )
    }));
    assert!(unwind.is_err());
    assert!(engine.is_broken());
    assert!(engine.with_exec(|exec| exec.budget()).is_err());
}

/// What: a forced `Inner`, `Outer` or `Split` policy, which a custom
/// executor cannot honor, is refused with a typed `Unsupported` before any
/// coefficient preparation, write or executor call: on the initialized
/// replay, the owned overwrite, a two-member batch and a one-member batch; on a serial engine with the policy installed and
/// on four workers; for a call `Auto` would replay on one worker (one tiny
/// Multi group), a provider-free one (Singles only) and one with several
/// Multi groups. The initialized destination keeps its bits, the owned
/// overwrite publishes nothing and the executor sees no GEMM.
#[test]
fn a_forced_policy_a_custom_executor_cannot_honor_is_refused_before_any_write() {
    let tiny = identity_multi_fixture();
    let singles = {
        let blocks = Arc::new(BlockStructure::packed_column_major(1, vec![vec![32]; 2]).unwrap());
        let transform = TreeTransformStructure::compile_structures(
            &blocks,
            &blocks,
            &[
                TreeTransformBlockSpec::single(0, 0, 2.0),
                TreeTransformBlockSpec::single(1, 1, 3.0),
            ],
        )
        .unwrap();
        (blocks.clone(), blocks, transform)
    };
    let groups = two_lane_fixture();
    let forced = [
        CpuBatchStrategy::Inner,
        CpuBatchStrategy::Outer,
        CpuBatchStrategy::Split {
            lanes: core::num::NonZeroUsize::new(2).unwrap(),
        },
    ];
    let unsupported = |error: OperationError| {
        matches!(
            error,
            OperationError::Dense(DenseError::Unsupported {
                op: "tree_transform_replay",
                ..
            })
        )
    };
    for (dst, src, transform) in [&tiny, &singles, &groups] {
        let (dst_len, src_len) = (dst.required_len(), src.required_len());
        for strategy in forced {
            for threads in [1, 4] {
                let what = format!("dst {dst_len}, {strategy:?}, {threads} threads");
                let mut engine = if threads == 1 {
                    CpuEngine::serial()
                } else {
                    CpuEngine::new(Pool::builder().threads(threads).build().unwrap())
                }
                .with_batch_policy(CpuBatchPolicy::new(strategy));
                let mut dense = Forwarding::default();
                let source = (0..2 * src_len).map(|v| v as f64 + 1.0).collect::<Vec<_>>();
                let initial = (0..2 * dst_len).map(|v| v as f64 - 7.5).collect::<Vec<_>>();

                let mut out = initial[..dst_len].to_vec();
                let mut cold = TreeTransformWorkspace::default();
                let error = tree_transform_structure_with_structural_recoupling_raw(
                    &mut engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut dense,
                    &mut cold,
                    transform,
                    dst,
                    src,
                    &mut out,
                    &source[..src_len],
                    1.25,
                    -0.5,
                )
                .unwrap_err();
                assert!(unsupported(error), "{what}, initialized");
                assert_eq!(out, initial[..dst_len], "{what}, initialized");
                assert_eq!(cold.coefficient_pack_builds(), 0, "{what}, initialized");

                let owned = try_tree_transform_structure_overwrite_owned_raw(
                    &mut engine,
                    &mut dense,
                    &mut TreeTransformWorkspace::default(),
                    transform,
                    dst,
                    src,
                    dst.rank(),
                    &source[..src_len],
                    1.25,
                    None,
                );
                assert!(unsupported(owned.unwrap_err()), "{what}, owned");

                let mut out = initial.clone();
                let mut cold = TreeTransformWorkspace::default();
                let error = tree_transform_members_raw(
                    &mut engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut dense,
                    &mut cold,
                    transform,
                    dst,
                    src,
                    &mut out,
                    &source,
                    2,
                    &[],
                    num_traits::One::one(),
                    num_traits::Zero::zero(),
                )
                .unwrap_err();
                assert!(unsupported(error), "{what}, members");
                assert_eq!(out, initial, "{what}, members");
                assert_eq!(cold.coefficient_pack_builds(), 0, "{what}, members");

                // One member delegates to the initialized overwrite.
                let mut out = initial[..dst_len].to_vec();
                let mut cold = TreeTransformWorkspace::default();
                let error = tree_transform_members_raw(
                    &mut engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut dense,
                    &mut cold,
                    transform,
                    dst,
                    src,
                    &mut out,
                    &source[..src_len],
                    1,
                    &[],
                    num_traits::One::one(),
                    num_traits::Zero::zero(),
                )
                .unwrap_err();
                assert!(unsupported(error), "{what}, one member");
                assert_eq!(out, initial[..dst_len], "{what}, one member");
                assert_eq!(cold.coefficient_pack_builds(), 0, "{what}, one member");
                assert!(dense.attempts().is_empty(), "{what}");
            }
        }
    }
}
