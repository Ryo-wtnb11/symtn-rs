use super::*;

fn assert_tensor_contract_backend<B, D, C>()
where
    B: TensorContractBackend<D, C>,
    D: DenseBlockScalar + ConjugateValue + RecouplingCoefficientAction<C>,
    C: Copy + One,
{
}

#[test]
fn dense_tree_transform_operations_implements_contract_backend() {
    assert_tensor_contract_backend::<DenseTreeTransformOperations, f64, f64>();
}

#[test]
fn dense_tree_backend_executes_op_bearing_batch() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: the built-in backend forwards matrix operations to its dense
    // executor.
    let jobs = [Rank2GemmBatchJob {
        dst_offset: 0,
        lhs_offset: 0,
        rhs_offset: 0,
        rows: 1,
        contracted: 1,
        cols: 1,
    }];
    let mut backend = DenseTreeTransformOperations::default();
    let mut workspace = TensorContractWorkspace::default();
    let mut dst = [0.0];
    <DenseTreeTransformOperations as TensorContractBackend<f64, f64>>::matmul_rank2_batch_axpby_into_raw(
            &mut backend, engine,
            &mut workspace,
            &mut dst,
            &[2.0],
            &[3.0],
            &jobs,
            &[1],
            1,
            [0; 3],
            [MatrixOp::Adjoint, MatrixOp::Identity],
            1.0,
            symtn_operations::ContractDestinationInit::Axpby(0.0),
        )
        .unwrap();
    assert_eq!(dst, [6.0]);
}
