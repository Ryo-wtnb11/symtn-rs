use super::*;
use crate::{StridedHostKernelAdapter, TreeTransformBlockSpec};
use num_complex::Complex64;
use symtn_dense::{DenseDotConfig, DenseError, DenseRead, DenseScalar, DenseTensor, DenseWrite};

fn fixture() -> (Arc<BlockStructure>, TreeTransformStructure<f64>) {
    let blocks = Arc::new(
        BlockStructure::packed_column_major(1, [vec![1], vec![1], vec![1], vec![1]]).unwrap(),
    );
    let transform = TreeTransformStructure::compile_structures(
        &blocks,
        &blocks,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 2.0, 3.0, 4.0]),
            TreeTransformBlockSpec::single(2, 2, -2.0),
        ],
    )
    .unwrap();
    (blocks, transform)
}

/// The built-in executor, counting the products it is handed (the
/// default batch entry submits each job through the single product).
struct CountingDense {
    inner: DefaultDenseExecutor,
    products: usize,
}

impl Default for CountingDense {
    fn default() -> Self {
        Self {
            inner: DefaultDenseExecutor::new(),
            products: 0,
        }
    }
}

/// The engines a member batch runs on: one worker, and four workers
/// whose token its moves take.
fn routes() -> [(symtn_dense::CpuEngine, CountingDense); 2] {
    [
        (symtn_dense::CpuEngine::serial(), CountingDense::default()),
        (
            crate::host_pool::eager_test_engine(4),
            CountingDense::default(),
        ),
    ]
}

/// The member overwrite of `source` into a destination filled with
/// NaN on each of [`routes`].
fn on_every_route(
    transform: &TreeTransformStructure<f64>,
    blocks: &Arc<BlockStructure>,
    source: &[Complex64],
    members: usize,
) -> Vec<Vec<Complex64>> {
    routes()
        .into_iter()
        .map(|(mut engine, mut dense)| {
            let mut workspace = TreeTransformWorkspace::default();
            let mut destination = vec![Complex64::new(f64::NAN, f64::NAN); source.len()];
            tree_transform_members_raw(
                &mut engine,
                &mut StridedHostKernelAdapter::default(),
                &mut dense,
                &mut workspace,
                transform,
                blocks,
                blocks,
                &mut destination,
                source,
                members,
                &[],
                num_traits::One::one(),
                num_traits::Zero::zero(),
            )
            .unwrap();
            destination
        })
        .collect()
}

impl DenseExecutor for CountingDense {
    fn svd(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        self.inner.svd(engine, input)
    }
    fn qr(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        self.inner.qr(engine, input)
    }
    fn eigh(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        self.inner.eigh(engine, input)
    }
    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        self.inner
            .dot_general_into(engine, output, lhs, rhs, config)
    }
    fn matmul_axpby_into(
        &mut self,
        engine: &mut dyn Engine,
        output: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        alpha: DenseScalar,
        beta: DenseScalar,
    ) -> Result<(), DenseError> {
        self.products += 1;
        self.inner
            .matmul_axpby_into(engine, output, lhs, rhs, alpha, beta)
    }
}

#[test]
fn member_overwrite_matches_hand_recoupling_and_clears_inactive() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (blocks, transform) = fixture();
    let mut workspace = TreeTransformWorkspace::<f64>::default();
    for members in [1, 2, 17, 2] {
        let source: Vec<f64> = (0..members)
            .flat_map(|member| {
                let base = member as f64 + 1.0;
                [base, base + 2.0, base + 4.0, base + 6.0]
            })
            .collect();
        let mut destination = vec![f64::NAN; source.len()];
        let mut dense = CountingDense::default();
        tree_transform_members_raw(
            engine,
            &mut StridedHostKernelAdapter::default(),
            &mut dense,
            &mut workspace,
            &transform,
            &blocks,
            &blocks,
            &mut destination,
            &source,
            members,
            &[],
            num_traits::One::one(),
            num_traits::Zero::zero(),
        )
        .unwrap();
        for member in 0..members {
            let [a, b, c, _] = source[4 * member..][..4].try_into().unwrap();
            assert_eq!(
                &destination[4 * member..4 * member + 4],
                &[a + 2.0 * b, 3.0 * a + 4.0 * b, -2.0 * c, 0.0]
            );
        }
    }
}

#[test]
fn complex_members_keep_real_structural_scale_and_grouped_rhs() {
    let (blocks, transform) = fixture();
    let source = [
        Complex64::new(1.0, 2.0),
        Complex64::new(3.0, -1.0),
        Complex64::new(5.0, 4.0),
        Complex64::new(7.0, 1.0),
        Complex64::new(2.0, -3.0),
        Complex64::new(-1.0, 5.0),
        Complex64::new(4.0, 2.0),
        Complex64::new(6.0, 2.0),
    ];
    for dst in on_every_route(&transform, &blocks, &source, 2) {
        for member in 0..2 {
            let a = source[4 * member];
            let b = source[4 * member + 1];
            let c = source[4 * member + 2];
            let expected = [
                a + 2.0 * b,
                3.0 * a + 4.0 * b,
                -2.0 * c,
                Complex64::new(0.0, 0.0),
            ];
            assert_eq!(&dst[4 * member..4 * member + 4], &expected);
        }
    }
}

#[test]
fn short_last_member_rejects_before_any_write_or_dense_submission() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (blocks, transform) = fixture();
    let source = [1.0; 7];
    let mut dst = [f64::NAN; 8];
    let mut dense = CountingDense::default();
    let error = tree_transform_members_raw(
        engine,
        &mut StridedHostKernelAdapter::default(),
        &mut dense,
        &mut TreeTransformWorkspace::default(),
        &transform,
        &blocks,
        &blocks,
        &mut dst,
        &source,
        2,
        &[],
        num_traits::One::one(),
        num_traits::Zero::zero(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        OperationError::ElementCountMismatch {
            expected: 8,
            actual: 7
        }
    ));
    assert!(dst.iter().all(|value| value.is_nan()));
    assert_eq!(dense.products, 0);
}

#[test]
fn heterogeneous_multi_blocks_recouple_every_member() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let blocks = Arc::new(
        BlockStructure::packed_column_major(
            1,
            [vec![2], vec![2], vec![1], vec![1], vec![1], vec![1]],
        )
        .unwrap(),
    );
    let transform = TreeTransformStructure::compile_structures(
        &blocks,
        &blocks,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0, 2.0, -1.0, 3.0]),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], vec![2.0, -1.0, 4.0, 1.0]),
            TreeTransformBlockSpec::single(4, 4, 5.0),
        ],
    )
    .unwrap();
    let members = 17;
    let source: Vec<f64> = (0..members)
        .flat_map(|member| {
            let t = member as f64;
            [
                1.0 + t,
                2.0 + t,
                3.0 + t,
                4.0 + t,
                5.0 + t,
                6.0 + t,
                7.0 + t,
                8.0 + t,
            ]
        })
        .collect();
    let mut destination = vec![f64::NAN; source.len()];
    let mut dense = CountingDense::default();
    tree_transform_members_raw(
        engine,
        &mut StridedHostKernelAdapter::default(),
        &mut dense,
        &mut TreeTransformWorkspace::default(),
        &transform,
        &blocks,
        &blocks,
        &mut destination,
        &source,
        members,
        &[],
        num_traits::One::one(),
        num_traits::Zero::zero(),
    )
    .unwrap();
    for member in 0..members {
        let [a, b, c, d, e, f, g, _] = source[8 * member..8 * member + 8].try_into().unwrap();
        assert_eq!(
            &destination[8 * member..8 * member + 8],
            &[
                a + 2.0 * c,
                b + 2.0 * d,
                -a + 3.0 * c,
                -b + 3.0 * d,
                2.0 * e - f,
                4.0 * e + f,
                5.0 * g,
                0.0,
            ]
        );
    }
}

#[test]
fn conjugated_complex_source_uses_the_task_view_flag() {
    let blocks = Arc::new(BlockStructure::packed_column_major(1, [vec![1]]).unwrap());
    let transform = TreeTransformStructure::compile_structures_with_storage_conjugation(
        &blocks,
        &blocks,
        &[TreeTransformBlockSpec::single(0, 0, -2.0_f64)],
        true,
    )
    .unwrap();
    let source = [Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.0)];
    let mut destination = [Complex64::new(f64::NAN, f64::NAN); 2];
    tree_transform_members_raw(
        &mut symtn_dense::CpuEngine::serial(),
        &mut StridedHostKernelAdapter::default(),
        &mut CountingDense::default(),
        &mut TreeTransformWorkspace::default(),
        &transform,
        &blocks,
        &blocks,
        &mut destination,
        &source,
        2,
        &[],
        num_traits::One::one(),
        num_traits::Zero::zero(),
    )
    .unwrap();
    assert_eq!(
        destination,
        [Complex64::new(-2.0, 4.0), Complex64::new(6.0, 8.0)]
    );
}

#[test]
fn conjugated_complex_multi_pack_matches_hand_matrix_action() {
    let blocks = Arc::new(BlockStructure::packed_column_major(1, [vec![1], vec![1]]).unwrap());
    let transform = TreeTransformStructure::compile_structures_with_storage_conjugation(
        &blocks,
        &blocks,
        &[TreeTransformBlockSpec::multi(
            vec![0, 1],
            vec![0, 1],
            vec![1.0_f64, 2.0, 3.0, 4.0],
        )],
        true,
    )
    .unwrap();
    let source = [
        Complex64::new(1.0, 2.0),
        Complex64::new(3.0, -1.0),
        Complex64::new(-2.0, 4.0),
        Complex64::new(5.0, 3.0),
    ];
    for destination in on_every_route(&transform, &blocks, &source, 2) {
        for member in 0..2 {
            let a = source[2 * member].conj();
            let b = source[2 * member + 1].conj();
            assert_eq!(
                &destination[2 * member..2 * member + 2],
                &[a + 2.0 * b, 3.0 * a + 4.0 * b]
            );
        }
    }
}

#[test]
fn invalid_batch_count_rejects_before_writes() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (blocks, transform) = fixture();
    let mut destination = [f64::NAN; 8];
    let mut dense = CountingDense::default();
    for members in [0, usize::MAX] {
        assert!(tree_transform_members_raw(
            engine,
            &mut StridedHostKernelAdapter::default(),
            &mut dense,
            &mut TreeTransformWorkspace::default(),
            &transform,
            &blocks,
            &blocks,
            &mut destination,
            &[1.0; 8],
            members,
            &[],
            num_traits::One::one(),
            num_traits::Zero::zero()
        )
        .is_err());
    }
    assert!(destination.iter().all(|value| value.is_nan()));
    assert_eq!(dense.products, 0);
}
