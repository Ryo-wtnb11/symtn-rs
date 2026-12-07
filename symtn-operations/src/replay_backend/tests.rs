use super::*;

fn overwrite_fixture() -> (
    Arc<BlockStructure>,
    Arc<BlockStructure>,
    TreeTransformStructure<f64>,
) {
    let src = Arc::new(BlockStructure::packed_column_major(1, [vec![1]]).unwrap());
    let dst = Arc::new(BlockStructure::packed_column_major(1, [vec![1], vec![1]]).unwrap());
    let structure = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[crate::TreeTransformBlockSpec::single(0, 0, 2.0)],
    )
    .unwrap();
    (dst, src, structure)
}

struct RequiredMethodsOnlyBackend;

impl TreeTransformBackend<f64, f64> for RequiredMethodsOnlyBackend {
    type Workspace = TreeTransformWorkspace<f64>;

    fn tree_transform_structure_into_raw(
        &mut self,
        engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        structure: &TreeTransformStructure<f64>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_data: &mut [f64],
        src_data: &[f64],
        alpha: f64,
        beta: f64,
    ) -> Result<(), OperationError> {
        DenseTreeTransformOperations::default_executor().tree_transform_structure_into_raw(
            engine,
            workspace,
            structure,
            dst_structure,
            src_structure,
            dst_data,
            src_data,
            alpha,
            beta,
        )
    }
}

#[test]
fn provided_overwrite_keeps_existing_backend_implementations_source_compatible() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (dst_structure, src_structure, structure) = overwrite_fixture();
    let mut dst = [f64::NAN; 2];

    RequiredMethodsOnlyBackend
        .tree_transform_structure_overwrite_into_raw(
            engine,
            &mut TreeTransformWorkspace::default(),
            &structure,
            &dst_structure,
            &src_structure,
            &mut dst,
            &[3.0],
            1.0,
            &[],
        )
        .unwrap();

    assert_eq!(dst, [6.0, 0.0]);
}

#[test]
fn provided_overwrite_scales_listed_blocks_as_a_folding_backend_does() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: the provided overwrite's explicit scale pass gives the same
    // destination as the structural backend folding θ_b into its moves,
    // for a Single and both destinations of a Multi block; an unsorted
    // list is rejected before the destination is touched.
    let src = Arc::new(BlockStructure::packed_column_major(2, vec![vec![2, 2]; 3]).unwrap());
    let dst = Arc::new(BlockStructure::packed_column_major(2, vec![vec![2, 2]; 4]).unwrap());
    let structure = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[
            crate::TreeTransformBlockSpec::single(0, 0, 2.0).with_source_axes([1, 0]),
            crate::TreeTransformBlockSpec::multi(vec![1, 2], vec![1, 2], vec![1.0, 2.0, 3.0, 4.0]),
        ],
    )
    .unwrap();
    let source: Vec<f64> = (0..12).map(|index| 0.5 * index as f64 + 1.0).collect();
    let scales = [(0, -1.0), (4, -1.0), (8, -1.0)];
    let mut run = |provided: bool, scales: &[(usize, f64)]| {
        let mut out = vec![f64::NAN; 16];
        let mut workspace = TreeTransformWorkspace::default();
        if provided {
            RequiredMethodsOnlyBackend.tree_transform_structure_overwrite_into_raw(
                engine,
                &mut workspace,
                &structure,
                &dst,
                &src,
                &mut out,
                &source,
                1.0,
                scales,
            )
        } else {
            DenseTreeTransformOperations::default_executor()
                .tree_transform_structure_overwrite_into_raw(
                    engine,
                    &mut workspace,
                    &structure,
                    &dst,
                    &src,
                    &mut out,
                    &source,
                    1.0,
                    scales,
                )
        }
        .unwrap();
        out
    };
    let expected = run(false, &scales);
    assert_ne!(expected[..12], run(false, &[])[..12], "vacuous scales");
    assert_eq!(run(true, &scales), expected);

    let mut untouched = [5.0; 16];
    let error = RequiredMethodsOnlyBackend
        .tree_transform_structure_overwrite_into_raw(
            engine,
            &mut TreeTransformWorkspace::default(),
            &structure,
            &dst,
            &src,
            &mut untouched,
            &source,
            1.0,
            &[(4, -1.0), (0, -1.0)],
        )
        .unwrap_err();
    assert!(
        matches!(error, OperationError::InvalidArgument { message } if message.contains("strictly increasing"))
    );
    assert_eq!(untouched, [5.0; 16]);
}

#[test]
fn provided_profiled_methods_keep_required_only_backends_correct() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (dst_structure, src_structure, structure) = overwrite_fixture();
    let mut workspace = TreeTransformWorkspace::default();
    let mut backend = RequiredMethodsOnlyBackend;
    let mut generic_dst = [10.0, 20.0];
    let mut generic_profile = TreeTransformReplayProfile::default();
    backend
        .tree_transform_structure_into_raw_profiled(
            engine,
            &mut workspace,
            &structure,
            &dst_structure,
            &src_structure,
            &mut generic_dst,
            &[3.0],
            1.0,
            0.5,
            &mut generic_profile,
        )
        .unwrap();
    assert_eq!(generic_dst, [11.0, 10.0]);

    let mut overwrite_dst = [f64::NAN; 2];
    let mut overwrite_profile = TreeTransformReplayProfile::default();
    backend
        .tree_transform_structure_overwrite_into_raw_profiled(
            engine,
            &mut workspace,
            &structure,
            &dst_structure,
            &src_structure,
            &mut overwrite_dst,
            &[3.0],
            1.0,
            &[],
            &mut overwrite_profile,
        )
        .unwrap();
    assert_eq!(overwrite_dst, [6.0, 0.0]);
}

#[test]
fn builtin_overwrite_backends_execute_raw_and_profiled_one_pass_routes() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (dst_structure, src_structure, structure) = overwrite_fixture();
    let mut workspace = TreeTransformWorkspace::default();

    let mut dense = DenseTreeTransformOperations::default();
    let mut dense_dst = [f64::NAN; 2];
    dense
        .tree_transform_structure_overwrite_into_raw(
            engine,
            &mut workspace,
            &structure,
            &dst_structure,
            &src_structure,
            &mut dense_dst,
            &[3.0],
            1.0,
            &[],
        )
        .unwrap();
    assert_eq!(dense_dst, [6.0, 0.0]);

    dense_dst.fill(f64::NAN);
    let mut profile = TreeTransformReplayProfile::default();
    dense
        .tree_transform_structure_overwrite_into_raw_profiled(
            engine,
            &mut workspace,
            &structure,
            &dst_structure,
            &src_structure,
            &mut dense_dst,
            &[3.0],
            1.0,
            &[],
            &mut profile,
        )
        .unwrap();
    assert_eq!(dense_dst, [6.0, 0.0]);
    assert_eq!(profile.single_blocks, 1);
}
