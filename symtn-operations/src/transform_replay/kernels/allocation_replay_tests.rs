use super::*;
use crate::{StridedHostKernelAdapter, TreeTransformBlockSpec};
use symtn_dense::{DenseDotConfig, DenseError, DenseRead, DenseScalar, DenseTensor, DenseWrite};

#[derive(Default)]
struct NoAllocDenseExecutor;

impl DenseExecutor for NoAllocDenseExecutor {
    fn svd(
        &mut self,
        _engine: &mut dyn Engine,
        _input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        unreachable!("tree replay does not call SVD")
    }

    fn qr(
        &mut self,
        _engine: &mut dyn Engine,
        _input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        unreachable!("tree replay does not call QR")
    }

    fn eigh(
        &mut self,
        _engine: &mut dyn Engine,
        _input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        unreachable!("tree replay does not call EIGH")
    }

    fn dot_general_into(
        &mut self,
        _engine: &mut dyn Engine,
        _output: DenseWrite<'_>,
        _lhs: DenseRead<'_>,
        _rhs: DenseRead<'_>,
        _config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        unreachable!("tree replay uses the accumulate-form matmul")
    }

    fn matmul_axpby_into(
        &mut self,
        _engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        _alpha: DenseScalar,
        _beta: DenseScalar,
    ) -> Result<(), DenseError> {
        let (mut output, lhs, rhs) = match (output, lhs, rhs) {
            (DenseWrite::F64(output), DenseRead::F64(lhs), DenseRead::F64(rhs)) => {
                (output, lhs, rhs)
            }
            _ => unreachable!("allocation oracle uses f64"),
        };
        let [rows, contracted] = *lhs.shape() else {
            unreachable!("a matrix product")
        };
        let cols = rhs.shape()[1];
        let (output_offset, lhs_offset, rhs_offset) = (output.offset(), lhs.offset(), rhs.offset());
        let output_data = output.data_mut();
        for col in 0..cols {
            for row in 0..rows {
                let mut value = 0.0;
                for k in 0..contracted {
                    value += lhs.data()[lhs_offset + row + k * rows]
                        * rhs.data()[rhs_offset + k + col * contracted];
                }
                output_data[output_offset + row + col * rows] = value;
            }
        }
        Ok(())
    }
}

#[test]
fn warm_custom_executor_replay_on_a_wide_engine_has_no_owned_allocations() {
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
    let mut dense = NoAllocDenseExecutor;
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
fn warm_custom_executor_overwrite_on_a_wide_engine_has_no_owned_allocations() {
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
    let mut dense = NoAllocDenseExecutor;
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
    let mut dense = NoAllocDenseExecutor;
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
        &mut NoAllocDenseExecutor,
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
    let mut dense = NoAllocDenseExecutor;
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
