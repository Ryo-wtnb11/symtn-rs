use super::*;

struct DefaultBatchBackend;

impl TensorContractBackend<f64, f64> for DefaultBatchBackend {
    type Workspace = usize;

    fn tensorcontract_structure_into_raw(
        &mut self,
        _engine: &mut dyn Engine,
        _workspace: &mut Self::Workspace,
        _structure: &TensorContractStructure<f64>,
        _dst_structure: &Arc<BlockStructure>,
        _lhs_structure: &Arc<BlockStructure>,
        _rhs_structure: &Arc<BlockStructure>,
        _dst_data: &mut [f64],
        _lhs_data: &[f64],
        _rhs_data: &[f64],
        _alpha: f64,
        _beta: f64,
    ) -> Result<(), OperationError> {
        unreachable!("default batch tests do not execute structure replay")
    }

    fn matmul_rank2_into_raw(
        &mut self,
        _engine: &mut dyn Engine,
        workspace: &mut Self::Workspace,
        dst_data: &mut [f64],
        lhs_data: &[f64],
        rhs_data: &[f64],
        rows: usize,
        contracted: usize,
        cols: usize,
    ) -> Result<(), OperationError> {
        *workspace += 1;
        for col in 0..cols {
            for row in 0..rows {
                dst_data[row + rows * col] = (0..contracted)
                    .map(|inner| lhs_data[row + rows * inner] * rhs_data[inner + contracted * col])
                    .sum();
            }
        }
        Ok(())
    }
}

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
fn default_op_batch_delegates_identity_and_rejects_matrix_views() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: the backend-neutral default preserves existing Identity batches
    // and declines transpose/adjoint unless a backend opts into them.
    let jobs = [Rank2GemmBatchJob {
        dst_offset: 0,
        lhs_offset: 0,
        rhs_offset: 0,
        rows: 1,
        contracted: 1,
        cols: 1,
    }];
    let mut backend = DefaultBatchBackend;
    let mut calls = 0;
    let mut dst = [0.0];
    backend
        .matmul_rank2_batch_with_ops_axpby_into_raw(
            engine,
            &mut calls,
            &mut dst,
            &[2.0],
            &[3.0],
            &jobs,
            &[1],
            MatrixOp::Identity,
            MatrixOp::Identity,
            1.0,
            0.0,
        )
        .unwrap();
    assert_eq!(dst, [6.0]);
    assert_eq!(calls, 1);

    let error = backend
        .matmul_rank2_batch_with_ops_axpby_into_raw(
            engine,
            &mut calls,
            &mut dst,
            &[2.0],
            &[3.0],
            &jobs,
            &[1],
            MatrixOp::Adjoint,
            MatrixOp::Identity,
            1.0,
            0.0,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        OperationError::Internal {
            message: "contract backend does not implement transpose/adjoint rank-2 batches"
        }
    ));
    assert_eq!(calls, 1);
}

#[test]
fn dense_tree_backend_executes_op_bearing_batch() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: the built-in backend forwards matrix operations to its dense
    // executor instead of taking the backend-neutral rejection path.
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
    <DenseTreeTransformOperations as TensorContractBackend<f64, f64>>::matmul_rank2_batch_with_ops_axpby_into_raw(
            &mut backend, engine,
            &mut workspace,
            &mut dst,
            &[2.0],
            &[3.0],
            &jobs,
            &[1],
            MatrixOp::Adjoint,
            MatrixOp::Identity,
            1.0,
            0.0,
        )
        .unwrap();
    assert_eq!(dst, [6.0]);
}
