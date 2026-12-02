//! The chunk replay's contracts, through a custom executor on the default
//! batch entry: its values equal the built-in executor's replay, every
//! destination element is written once, its first failing GEMM in plan
//! order stops it, a panicking worker breaks the engine, and a forced batch
//! policy it cannot honor is refused before any coefficient preparation or
//! write.

use super::recording::*;
use super::*;
use symtn_dense::{CpuEngine, Pool};
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy};

/// `alpha T(src) + beta dst` on `budget` workers under `strategy`.
#[allow(clippy::too_many_arguments)]
fn update<E: DenseExecutor>(
    dense: &mut E,
    budget: usize,
    strategy: CpuBatchStrategy,
    transform: &TreeTransformStructure<f64>,
    dst: &Arc<BlockStructure>,
    src: &Arc<BlockStructure>,
    initial: &[f64],
    source: &[f64],
) -> Vec<f64> {
    let mut out = initial.to_vec();
    tree_transform_structure_with_structural_recoupling_raw(
        &mut engine(budget, strategy),
        &mut StridedHostKernelAdapter::default(),
        dense,
        &mut TreeTransformWorkspace::default(),
        transform,
        dst,
        src,
        &mut out,
        source,
        1.25,
        -0.5,
    )
    .unwrap();
    out
}

/// What: on the joint fixture, the SU(2) fixture and the interleaved
/// family, at budgets 1, 2, 3 and 8 under `Auto`, the custom
/// executor's replay writes the built-in executor's: its movement-only
/// elements (Singles and inactive blocks) bit for bit, the recoupled ones
/// within GEMM rounding; the SU(2) update and owned overwrite also match
/// the hand oracle.
#[test]
fn custom_executor_values_equal_the_built_in_replay() {
    let (joint_dst, joint_src, joint) = super::threaded::joint_fixture();
    let (su2_structure, su2) = su2_interleaved_fixture();
    let (interleaved_layout, interleaved_dst, interleaved_src, interleaved) =
        interleaved_blocks(false);
    let su2_moved = super::su2_interleaved::SINGLES
        .iter()
        .flat_map(|&(offset, _)| super::su2_interleaved::addresses(offset))
        .collect::<Vec<_>>();
    let (offset, dims, strides) = interleaved_layout[0];
    let cases = [
        (&joint, &joint_dst, &joint_src, vec![0, 3, 2, 5, 6, 7]),
        (&su2, &su2_structure, &su2_structure, su2_moved),
        (
            &interleaved,
            &interleaved_dst,
            &interleaved_src,
            addresses(offset, &dims, &strides),
        ),
    ];
    let close = |expected: f64, actual: f64| {
        (expected - actual).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0)
    };
    for (transform, dst, src, moved) in cases {
        let len = dst.required_len().unwrap();
        let source = (0..src.required_len().unwrap())
            .map(|v| v as f64 * 0.375 - 7.0)
            .collect::<Vec<_>>();
        let initial = (0..len).map(|v| v as f64 - 30.0).collect::<Vec<_>>();
        for budget in [1, 2, 3, 8] {
            {
                let strategy = CpuBatchStrategy::Auto;
                let what = format!("len {len}, budget {budget}, {strategy:?}");
                let args = (transform, dst, src, &initial[..], &source[..]);
                let built_in = update(
                    &mut DefaultDenseExecutor::new(),
                    budget,
                    strategy,
                    args.0,
                    args.1,
                    args.2,
                    args.3,
                    args.4,
                );
                let barrier = update(
                    &mut Forwarding::default(),
                    budget,
                    strategy,
                    args.0,
                    args.1,
                    args.2,
                    args.3,
                    args.4,
                );
                for at in 0..len {
                    if moved.contains(&at) {
                        assert_eq!(built_in[at].to_bits(), barrier[at].to_bits(), "{what}");
                    } else {
                        assert!(close(built_in[at], barrier[at]), "{what}, element {at}");
                    }
                }
                if std::ptr::eq(transform, &su2) {
                    let oracle = su2_oracle(&source, 1.25);
                    for at in 0..len {
                        assert!(close(oracle[at] - 0.5 * initial[at], barrier[at]), "{what}");
                    }
                    let owned = try_tree_transform_structure_overwrite_owned_raw(
                        &mut engine(budget, strategy),
                        &mut Forwarding::default(),
                        &mut TreeTransformWorkspace::default(),
                        &su2,
                        &su2_structure,
                        &su2_structure,
                        2,
                        &source,
                        1.25,
                        None,
                    )
                    .unwrap()
                    .unwrap();
                    for at in 0..len {
                        assert!(close(oracle[at], owned[at]), "{what}");
                    }
                }
            }
        }
    }
}

/// What: on four workers, under `Auto` (the eager engine's free dispatch
/// admits every phase on all four), a forced `Sequential` and, where the
/// built-in executor honors it, a forced `Outer`, every destination element
/// of the interleaved fixture is written exactly once and nothing else is.
#[test]
fn every_destination_element_is_written_once() {
    let (blocks, dst, _, transform) = interleaved_blocks(true);
    let len = dst.required_len().unwrap();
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
            &mut DefaultDenseExecutor::new(),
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
/// order (main's one-worker replay) and an owned one in destination order
/// (main's `split_join_uninit`).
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
            &mut DefaultDenseExecutor::new(),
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
    let source = vec![1.0; src.required_len().unwrap()];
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
            &mut vec![Mark::default(); dst.required_len().unwrap()],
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

/// What: two of three Multi groups' GEMMs fail. On one worker and on two,
/// three and four (`Auto` on free dispatch: chunks of two, three and three
/// groups), the replay stops at the first failing GEMM in plan order: the
/// executor saw exactly the plan's GEMMs up to it, and its error is
/// returned; no failed GEMM is submitted twice.
#[test]
fn the_first_failing_gemm_in_plan_order_stops_the_replay() {
    let (dst, src, transform) = two_lane_fixture();
    let source = (1..=192).map(f64::from).collect::<Vec<_>>();
    // Each plan job's label: its Multi block's spec position plus one.
    let label: Vec<usize> = transform
        .recoupling_plan()
        .entries()
        .map(|(block, _)| block + 1)
        .collect();
    let failing = [label[1], label[2]];
    for budget in [1, 2, 3, 4] {
        let mut engine = if budget == 1 {
            CpuEngine::serial()
        } else {
            engine(budget, CpuBatchStrategy::Auto)
        };
        let mut dense = Forwarding {
            fail: failing.to_vec(),
            ..Forwarding::default()
        };
        let error = tree_transform_structure_overwrite_with_structural_recoupling_raw(
            &mut engine,
            &mut StridedHostKernelAdapter::default(),
            &mut dense,
            &mut TreeTransformWorkspace::default(),
            &transform,
            &dst,
            &src,
            &mut [f64::NAN; 96],
            &source,
            1.0,
            &[],
        )
        .unwrap_err();
        assert_eq!(dense.attempts(), label[..=1], "budget {budget}");
        assert_eq!(
            group_of(error),
            format!("group {}", label[1]),
            "budget {budget}"
        );
    }
}

/// What: a movement panic on a split worker (the second of two
/// slice-disjoint Singles, split over two workers of a free-dispatch
/// engine) unwinds out of the replay after the fork joined, leaves the
/// engine broken, and the engine refuses its next entry.
#[test]
fn a_split_worker_panic_breaks_the_engine() {
    let structure = Arc::new(BlockStructure::packed_column_major(1, vec![vec![32]; 2]).unwrap());
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[
            TreeTransformBlockSpec::single(0, 0, Panicking(2.0)),
            TreeTransformBlockSpec::single(1, 1, Panicking(3.0)),
        ],
    )
    .unwrap();
    assert!(transform.parallel_schedule().singles_slice_disjoint());
    let source = (1..=64).map(f64::from).collect::<Vec<_>>();
    let mut engine = engine(2, CpuBatchStrategy::Auto);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tree_transform_structure_overwrite_with_structural_recoupling_raw(
            &mut engine,
            &mut StridedHostKernelAdapter::default(),
            &mut DefaultDenseExecutor::new(),
            &mut TreeTransformWorkspace::default(),
            &transform,
            &structure,
            &structure,
            &mut [0.0; 64],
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
        let (dst_len, src_len) = (dst.required_len().unwrap(), src.required_len().unwrap());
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

/// Purpose: a one-column inline pack keeps the serial column loop and its
/// scatter keeps the movement runner; a public Split policy over two groups
/// splits a multi-column pack through the pack runner instead.
#[test]
fn inline_pack_and_scatter_keep_their_item_paths() {
    let structure = |columns| {
        let leg = |degeneracy| {
            symtn_core::SectorLeg::new(
                (0..columns).map(|sector| (symtn_core::SectorId::new(sector), degeneracy)),
                false,
            )
        };
        symtn_core::FusionTreeHomSpace::new(
            symtn_core::FusionProductSpace::new([leg(2)]),
            symtn_core::FusionProductSpace::new([leg(1)]),
        )
        .coupled_subblock_structure_from_leg_degeneracies(&su2_rule())
        .unwrap()
    };
    let destination = structure(2);
    for (columns, strategy, specs, expected) in [
        (
            1,
            CpuBatchStrategy::Auto,
            vec![TreeTransformBlockSpec::multi(
                vec![0, 1],
                vec![0],
                vec![2.0, -1.0],
            )],
            [2.0, 4.0, -1.0, -2.0],
        ),
        (
            2,
            CpuBatchStrategy::Split {
                lanes: core::num::NonZeroUsize::new(2).unwrap(),
            },
            vec![
                TreeTransformBlockSpec::multi(vec![0], vec![0, 1], vec![2.0, 3.0]),
                TreeTransformBlockSpec::multi(vec![1], vec![0, 1], vec![-1.0, 4.0]),
            ],
            [11.0, 16.0, 11.0, 14.0],
        ),
    ] {
        let source_structure = structure(columns);
        let transform =
            TreeTransformStructure::compile_structures(&destination, &source_structure, &specs)
                .unwrap();
        let source = (1..=2 * columns)
            .map(|value| value as f64)
            .collect::<Vec<_>>();
        super::super::chunk::replay_paths::take();
        let out = try_tree_transform_structure_overwrite_owned_raw(
            &mut engine(2, strategy),
            &mut DefaultDenseExecutor::new(),
            &mut TreeTransformWorkspace::default(),
            &transform,
            &destination,
            &source_structure,
            1,
            &source,
            1.0,
            None,
        )
        .unwrap()
        .unwrap();
        let (pack, moves) = super::super::chunk::replay_paths::take();
        assert_eq!(out, expected);
        if columns == 1 {
            assert_eq!(pack, 0);
        } else {
            assert!(pack > 0, "a split pack enters its runner");
        }
        assert!(moves > 0, "scatter enters the movement runner");
    }
}

/// Purpose: a replay's split phases cut at equal shares of their jobs'
/// elements, read from the right part of the compiled prefix. Singles of
/// 8, 2, 2, 2, 1 and 1 elements (one hull run each) on two lanes are cut
/// before run 1 (8 against 8), where a count cut would take run 3. Four
/// recoupling groups (two pairs of 1-element columns, a pair of 6-element
/// columns, four 1-element columns) on two lanes make two chunks in plan
/// order (by element count): the first packs four 1-element columns, cut
/// at column 2; the second packs columns 4 to 9 of the plan, weighing 1, 1,
/// 1, 1, 6, 6, and is cut before its column 5 (10 against 6), where a count
/// cut, or weights read from the plan's first columns (all 1), would take
/// column 3.
#[test]
fn replay_splits_cut_at_equal_shares_of_their_elements() {
    use super::super::chunk::replay_paths::{self, Phase};
    let lanes = CpuBatchStrategy::Split {
        lanes: core::num::NonZeroUsize::new(2).unwrap(),
    };
    let replay = |sizes: &[usize], specs: &[TreeTransformBlockSpec<f64>]| {
        let blocks = Arc::new(
            BlockStructure::packed_column_major(1, sizes.iter().map(|&n| vec![n])).unwrap(),
        );
        let transform =
            TreeTransformStructure::compile_structures(&blocks, &blocks, specs).unwrap();
        let len = sizes.iter().sum::<usize>();
        let source = (0..len).map(|v| v as f64).collect::<Vec<_>>();
        replay_paths::record_cuts();
        let out = update(
            &mut DefaultDenseExecutor::new(),
            2,
            lanes,
            &transform,
            &blocks,
            &blocks,
            &vec![0.0; len],
            &source,
        );
        (out, source, replay_paths::take_cuts())
    };

    let singles = [8, 2, 2, 2, 1, 1];
    let specs = (0..singles.len())
        .map(|b| TreeTransformBlockSpec::single(b, b, 1.0))
        .collect::<Vec<_>>();
    let (out, source, cuts) = replay(&singles, &specs);
    assert_eq!(out, source.iter().map(|v| 1.25 * v).collect::<Vec<_>>());
    assert_eq!(cuts, [(Phase::Moves, 1)]);

    let grouped = [1, 1, 1, 1, 6, 6, 1, 1, 1, 1];
    let pair = vec![2.0, 1.0, 1.0, -1.0];
    let specs = [
        TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], pair.clone()),
        TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], pair.clone()),
        TreeTransformBlockSpec::multi(vec![4, 5], vec![4, 5], pair),
        TreeTransformBlockSpec::multi(
            (6..10).collect(),
            (6..10).collect(),
            (1..=16).map(f64::from).collect(),
        ),
    ];
    let packs = replay(&grouped, &specs)
        .2
        .into_iter()
        .filter(|&(phase, _)| phase == Phase::Pack)
        .collect::<Vec<_>>();
    assert_eq!(packs, [(Phase::Pack, 2), (Phase::Pack, 5)]);
}
