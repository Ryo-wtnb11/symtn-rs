use super::*;
use crate::{StridedHostKernelAdapter, TreeTransformBlockSpec};
use symtn_dense::DefaultDenseExecutor;

#[test]
fn warm_wide_replay_has_no_owned_allocations() {
    let block_structure = Arc::new(
        BlockStructure::packed_column_major(1, [vec![4], vec![4], vec![4], vec![4]]).unwrap(),
    );
    let structure = TreeTransformStructure::compile_structures(
        &block_structure,
        &block_structure,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 0.0, 0.0, 1.0]),
            TreeTransformBlockSpec::single(2, 2, 1.0),
            TreeTransformBlockSpec::single(3, 3, -1.0),
        ],
    )
    .unwrap();
    let src = (1..=16).map(f64::from).collect::<Vec<_>>();
    let expected = (1..=16)
        .map(|value| {
            if value <= 12 {
                f64::from(value)
            } else {
                -f64::from(value)
            }
        })
        .collect::<Vec<_>>();
    let mut dst = vec![0.0; 16];
    let mut kernels = StridedHostKernelAdapter::default();
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let mut pool = crate::host_pool::test_pool(3);

    let mut replay = |engine: &mut dyn Engine| {
        tree_transform_structure_with_structural_recoupling_raw(
            engine,
            &mut kernels,
            &mut dense,
            &mut workspace,
            &structure,
            &block_structure,
            &block_structure,
            &mut dst,
            &src,
            1.0,
            0.0,
        )
        .unwrap();
    };

    pool.install(|engine| {
        super::super::movement_width::settle_movement_calibration(engine, &mut replay)
    });
    let ((), allocations) =
        pool.install(|engine| crate::counting_alloc::measure(|| replay(engine)));
    assert_eq!(allocations.calls, 0);
    assert_eq!(dst, expected);
}

#[test]
fn warm_wide_overwrite_has_no_owned_allocations() {
    let block_structure = Arc::new(
        BlockStructure::packed_column_major(1, [vec![4], vec![4], vec![4], vec![4]]).unwrap(),
    );
    let structure = TreeTransformStructure::compile_structures(
        &block_structure,
        &block_structure,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 0.0, 0.0, 1.0]),
            TreeTransformBlockSpec::single(2, 2, 1.0),
            TreeTransformBlockSpec::single(3, 3, -1.0),
        ],
    )
    .unwrap();
    let src = (1..=16).map(f64::from).collect::<Vec<_>>();
    let expected = (1..=16)
        .map(|value| {
            if value <= 12 {
                f64::from(value)
            } else {
                -f64::from(value)
            }
        })
        .collect::<Vec<_>>();
    let mut dst = vec![f64::NAN; 16];
    let mut kernels = StridedHostKernelAdapter::default();
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let mut pool = crate::host_pool::test_pool(3);

    let mut replay = |engine: &mut dyn Engine| {
        dst.fill(f64::NAN);
        tree_transform_structure_overwrite_with_structural_recoupling_raw(
            engine,
            &mut kernels,
            &mut dense,
            &mut workspace,
            &structure,
            &block_structure,
            &block_structure,
            &mut dst,
            &src,
            1.0,
            &[],
        )
        .unwrap();
    };

    pool.install(|engine| {
        super::super::movement_width::settle_movement_calibration(engine, &mut replay)
    });
    let ((), allocations) =
        pool.install(|engine| crate::counting_alloc::measure(|| replay(engine)));
    assert_eq!(allocations.calls, 0);
    assert_eq!(dst, expected);
}

#[test]
fn warm_wide_overwrite_of_a_rank_nine_single_has_no_owned_allocations() {
    // What: a Single whose permutation leaves nine unfusable axes,
    // above Strided's inline fused rank, replays warm without an
    // allocation on an engine wide enough to widen it, and matches the
    // index oracle `dst(c) = -1.5 * src(reversed c)`.
    const RANK: usize = 9;
    let shape = [2; RANK];
    let block_structure =
        Arc::new(BlockStructure::packed_column_major(RANK, vec![shape.to_vec()]).unwrap());
    let structure = TreeTransformStructure::compile_structures(
        &block_structure,
        &block_structure,
        &[TreeTransformBlockSpec::single(0, 0, -1.5).with_source_axes((0..RANK).rev())],
    )
    .unwrap();
    assert_eq!(structure.layouts().max_fused_rank(), RANK);

    let elements = 1 << RANK;
    let src = (0..elements)
        .map(|value| value as f64 + 0.25)
        .collect::<Vec<_>>();
    let expected = (0..elements)
        .map(|dst_linear| {
            let src_linear = (0..RANK).fold(0usize, |offset, axis| {
                offset + ((dst_linear >> axis) & 1) * (1 << (RANK - 1 - axis))
            });
            -1.5 * src[src_linear]
        })
        .collect::<Vec<_>>();
    let mut dst = vec![f64::NAN; elements];
    let mut kernels = StridedHostKernelAdapter::default();
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let mut pool = crate::host_pool::eager_test_pool(3);

    let mut replay = |engine: &mut dyn Engine| {
        dst.fill(f64::NAN);
        tree_transform_structure_overwrite_with_structural_recoupling_raw(
            engine,
            &mut kernels,
            &mut dense,
            &mut workspace,
            &structure,
            &block_structure,
            &block_structure,
            &mut dst,
            &src,
            1.0,
            &[],
        )
        .unwrap();
    };

    pool.install(|engine| {
        super::super::movement_width::settle_movement_calibration(engine, &mut replay)
    });
    let ((), allocations) =
        pool.install(|engine| crate::counting_alloc::measure(|| replay(engine)));
    assert_eq!(allocations.calls, 0);
    assert_eq!(dst, expected);
}

#[test]
fn rank_ten_multi_replay_matches_literal_oracle_without_owned_allocations() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    const RANK: usize = 10;
    const GROUPS: usize = 4;
    const BLOCKS: usize = 2 * GROUPS;
    let shape = [2, 2, 2, 2, 2, 2, 2, 2, 2, 1];
    let axes = [8, 7, 6, 5, 4, 3, 2, 1, 0, 9];
    let block_structure =
        Arc::new(BlockStructure::packed_column_major(RANK, vec![shape.to_vec(); BLOCKS]).unwrap());
    let specs = (0..GROUPS)
        .map(|group| {
            let first = 2 * group;
            TreeTransformBlockSpec::multi(
                vec![first, first + 1],
                vec![first, first + 1],
                vec![1.0, 0.0, 0.0, 1.0],
            )
            .with_source_axes(axes)
        })
        .collect::<Vec<_>>();
    let structure =
        TreeTransformStructure::compile_structures(&block_structure, &block_structure, &specs)
            .unwrap();
    assert!(structure.has_pack_gemm_scatter_blocks());
    assert_eq!(structure.recoupling_plan().jobs().len(), GROUPS);

    let elements = shape.iter().product::<usize>();
    let src = (0..BLOCKS * elements)
        .map(|value| value as f64 + 0.25)
        .collect::<Vec<_>>();
    let strides = block_structure.block(0).unwrap().strides();
    let mut expected = vec![0.0; src.len()];
    for block in 0..BLOCKS {
        let base = block * elements;
        for dst_linear in 0..elements {
            let src_linear = (0..RANK).fold(0usize, |offset, axis| {
                let coordinate = (dst_linear / strides[axis]) % shape[axis];
                offset + coordinate * strides[axes[axis]]
            });
            expected[base + dst_linear] = src[base + src_linear];
        }
    }

    let mut serial = vec![0.0; src.len()];
    tree_transform_structure_with_structural_recoupling_raw(
        engine,
        &mut StridedHostKernelAdapter::default(),
        &mut DefaultDenseExecutor::new(),
        &mut TreeTransformWorkspace::default(),
        &structure,
        &block_structure,
        &block_structure,
        &mut serial,
        &src,
        1.0,
        0.0,
    )
    .unwrap();
    assert_eq!(serial, expected);

    let mut threaded = vec![0.0; src.len()];
    let mut kernels = StridedHostKernelAdapter::default();
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let mut pool = crate::host_pool::test_pool(3);
    pool.install(|engine| {
        super::super::movement_width::settle_movement_calibration(engine, |engine| {
            tree_transform_structure_with_structural_recoupling_raw(
                engine,
                &mut kernels,
                &mut dense,
                &mut workspace,
                &structure,
                &block_structure,
                &block_structure,
                &mut threaded,
                &src,
                1.0,
                0.0,
            )
            .unwrap();
        })
    });

    assert_eq!(threaded, expected);
    threaded.fill(0.0);
    let ((), allocations) = pool.install(|engine| {
        crate::counting_alloc::measure(|| {
            tree_transform_structure_with_structural_recoupling_raw(
                engine,
                &mut kernels,
                &mut dense,
                &mut workspace,
                &structure,
                &block_structure,
                &block_structure,
                &mut threaded,
                &src,
                1.0,
                0.0,
            )
            .unwrap();
        })
    });
    assert_eq!(allocations.calls, 0);
    assert_eq!(threaded, expected);
}
