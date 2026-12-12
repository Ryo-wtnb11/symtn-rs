use super::*;
use crate::sector::{U1FusionRule, U1Irrep};
use crate::typed::GradedSpace;

#[test]
fn a_failure_after_the_output_is_taken_keeps_it_unobservable() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: on the direct Core and the CopyC route, an error inside the
    // replay, after the output buffer is taken (forced by an operand
    // whose layout and payload are consistently one entry short, which
    // only a corrupted stack carries), leaves no observable output; the
    // buffer is kept and the next call recovers.
    let runtime = Runtime::new();
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::try_new(
        Arc::clone(&rule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 3),
        ],
    )
    .unwrap();
    let w = GradedSpace::try_new(
        rule,
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&v, &v], [&w], 5).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&w], [&v], 6).unwrap();
    let lhs = StackedTensorMap::pack(&[&a, &a]).unwrap();
    let rhs = StackedTensorMap::pack(&[&b, &b]).unwrap();
    let mut corrupt = StackedTensorMap::pack(&[&a, &a]).unwrap();
    corrupt.member_len -= 1;
    corrupt
        .storage
        .truncate(corrupt.member_len * corrupt.members);
    for (codomain, copy_c) in [([0, 1], false), ([1, 0], true)] {
        let spec = super::super::super::ContractSpec {
            lhs: &[2],
            rhs: &[0],
            codomain: &codomain,
            domain: &[2],
        };
        let plan = ContractPlan::new(engine, &lhs, &rhs, &spec).unwrap();
        assert_eq!(plan.copy_c().is_some(), copy_c);
        let mut workspace = plan.workspace().unwrap();
        let expected = plan
            .execute(engine, &lhs, &rhs, &mut workspace)
            .unwrap()
            .storage
            .clone();
        let bytes = workspace.retained_bytes();

        // Only the route executor compares the payload with the plan's
        // operand structure.
        let Err(crate::error::Error::Operation(error)) = plan
            .execute(engine, &corrupt, &rhs, &mut workspace)
            .map(|_| ())
        else {
            panic!("the corrupted stack must fail as an operation error");
        };
        assert!(
            matches!(
                *error,
                symtn_tensors::OperationError::ElementCountMismatch { .. }
            ),
            "{error:?}"
        );
        assert!(
            workspace.output.spare.is_some(),
            "the error is after the take"
        );
        assert!(workspace.take_output().is_none());
        assert_eq!(workspace.retained_bytes(), bytes);
        assert_eq!(
            plan.execute(engine, &lhs, &rhs, &mut workspace)
                .unwrap()
                .storage,
            expected
        );
        assert!(workspace.take_output().is_some());
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_copy_c_failure_keeps_the_temporary_and_the_output() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    // What: on the CUDA CopyC route, an error after the core GEMMs have
    // written the temporary and before the output transform (injected:
    // the member replay checks every operand length before its first
    // submission, so a corrupted stack never reaches the device)
    // keeps the temporary and the output in the workspace, so the next
    // call uploads neither and recovers.
    let runtime = Runtime::new();
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::try_new(
        Arc::clone(&rule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 3),
        ],
    )
    .unwrap();
    let w = GradedSpace::try_new(
        rule,
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&v, &v], [&w], 5).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&w], [&v], 6).unwrap();
    let lhs = StackedTensorMap::pack(&[&a, &a])
        .unwrap()
        .place(cuda)
        .unwrap();
    let rhs = StackedTensorMap::pack(&[&b, &b])
        .unwrap()
        .place(cuda)
        .unwrap();
    let spec = super::super::super::ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[1, 0],
        domain: &[2],
    };
    let plan = ContractPlan::new(cuda, &lhs, &rhs, &spec).unwrap();
    assert!(plan.copy_c().is_some());
    let mut workspace = plan.workspace().unwrap();
    let expected = plan
        .execute(cuda, &lhs, &rhs, &mut workspace)
        .unwrap()
        .place(&mut crate::typed::CpuEngine::serial())
        .unwrap()
        .storage;
    let bytes = workspace.retained_bytes();

    workspace.members_cuda.fail_next_before_output();
    let before = symtn_dense::cuda_transfer_stats();
    let error = plan
        .execute(cuda, &lhs, &rhs, &mut workspace)
        .map(|_| ())
        .unwrap_err();
    let failed = symtn_dense::cuda_transfer_stats();
    eprintln!("cuda CopyC error after the core: {error:?}");
    assert!(
        failed.gemm_calls + failed.grouped_gemm_launches
            > before.gemm_calls + before.grouped_gemm_launches,
        "the core ran before the error"
    );
    assert_eq!(failed.copy_calls, before.copy_calls, "no output move ran");
    assert!(workspace.output.spare.is_some(), "the output is kept");
    assert!(workspace.take_output().is_none());
    assert_eq!(workspace.retained_bytes(), bytes, "the temporary is kept");
    let output = plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
    let recovered = symtn_dense::cuda_transfer_stats();
    assert_eq!(recovered.h2d_calls, failed.h2d_calls, "nothing re-uploaded");
    assert_eq!(
        output
            .place(&mut crate::typed::CpuEngine::serial())
            .unwrap()
            .storage,
        expected
    );
}
