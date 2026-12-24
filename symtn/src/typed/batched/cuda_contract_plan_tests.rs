use super::*;
use crate::sector::{charge, U1FusionRule};
use crate::typed::{ContractSpec, GradedSpace};

#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_copy_c_failure_keeps_the_temporary_and_the_output() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda = &mut crate::typed::CudaEngine::open(crate::CudaDeviceId::from_ordinal(0)).unwrap();
    // What: on the CUDA CopyC route, an error after the core GEMMs have
    // written the temporary and before the output transform (injected:
    // the member replay checks every operand length before its first
    // submission, so a corrupted stack never reaches the device)
    // keeps the temporary and the output in the workspace, so the next
    // call uploads neither and recovers.
    let rule = Arc::new(U1FusionRule);
    let v = GradedSpace::new(
        Arc::clone(&rule),
        [(charge(-1), 2), (charge(0), 1), (charge(1), 3)],
    )
    .unwrap();
    let w = GradedSpace::new(rule, [(charge(0), 2), (charge(1), 1)]).unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(cpu, [&v, &v], [&w], 5).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(cpu, [&w], [&v], 6).unwrap();
    let lhs = StackedTensorMap::pack(&[&a, &a])
        .unwrap()
        .place(cuda)
        .unwrap();
    let rhs = StackedTensorMap::pack(&[&b, &b])
        .unwrap()
        .place(cuda)
        .unwrap();
    let spec = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let plan = ContractPlan::new(cuda, &lhs, &rhs, spec).unwrap();
    assert!(plan.resolution.copy_c().is_some());
    let mut workspace = plan.workspace().unwrap();
    let expected = plan
        .execute(cuda, &lhs, &rhs, &mut workspace)
        .unwrap()
        .place(&mut crate::typed::CpuEngine::serial())
        .unwrap()
        .storage;
    let bytes = workspace.retained_bytes();

    workspace.members.fail_next_before_output();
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

/// The CopyC temporary is born zero and only the core GEMMs write it,
/// at member offsets that do not depend on `B`: its
/// inactive block stays zero across `B` changes and warm
/// replays without a refill, so a warm call submits exactly what the
/// first call on a fresh temporary did.
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_copy_c_inactive_temporary_stays_zero_without_refill() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda = &mut crate::typed::CudaEngine::open(crate::CudaDeviceId::from_ordinal(0)).unwrap();
    let v = GradedSpace::new(
        U1FusionRule,
        [(charge(0), 1), (charge(1), 2), (charge(2), 1)],
    )
    .unwrap();
    let w = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)]).unwrap();
    let a = TensorMap::<_, f64>::rand_with_seed(cpu, [&v, &v], [&w], 55).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(cpu, [&w], [&v], 56).unwrap();
    let spec = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let pack = |cuda: &mut crate::typed::CudaEngine, tensors: &[TensorMap<_, f64>]| {
        StackedTensorMap::pack(&tensors.iter().collect::<Vec<_>>())
            .unwrap()
            .place(cuda)
            .unwrap()
    };
    let (a_stack, b_stack) = (
        pack(cuda, std::slice::from_ref(&a)),
        pack(cuda, std::slice::from_ref(&b)),
    );
    let plan = ContractPlan::new(cuda, &a_stack, &b_stack, spec).unwrap();
    assert!(plan.resolution.copy_c().is_some());
    assert_eq!(
        plan.resolution
            .core_plan()
            .inactive_destination_regions()
            .len(),
        1
    );
    let mut workspace = plan.workspace().unwrap();
    let mut first_submissions = None;
    for (call, count) in [2, 1, 2].into_iter().enumerate() {
        let lhs: Vec<_> = (0..count)
            .map(|i| a.scale(cpu, 1.0 + (call * 2 + i) as f64 / 8.0).unwrap())
            .collect();
        let rhs: Vec<_> = (0..count)
            .map(|i| b.scale(cpu, 1.0 - (call + i) as f64 / 16.0).unwrap())
            .collect();
        let expected: Vec<_> = lhs
            .iter()
            .zip(&rhs)
            .map(|(l, r)| l.contract(cpu, r, spec).unwrap())
            .collect();
        let (lhs, rhs) = (pack(cuda, &lhs), pack(cuda, &rhs));
        let before = symtn_dense::cuda_transfer_stats();
        plan.execute(cuda, &lhs, &rhs, &mut workspace).unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        let core =
            |stats: symtn_dense::CudaTransferStats| stats.gemm_calls + stats.grouped_gemm_launches;
        let submitted = core(after) - core(before);
        let first = *first_submissions.get_or_insert(submitted);
        assert_eq!(submitted, first, "call {call}: no temporary refill");
        let poisoned: Vec<_> = expected
            .iter()
            .map(|e| e.scale(cpu, f64::NAN).unwrap())
            .collect();
        let mut dst = pack(cuda, &poisoned);
        let before = symtn_dense::cuda_transfer_stats();
        plan.execute_into(cuda, &lhs, &rhs, &mut workspace, Dest::overwrite(&mut dst))
            .unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        assert_eq!(
            core(after) - core(before),
            first,
            "call {call}: no temporary refill"
        );
        let actual = dst.place(&mut crate::typed::CpuEngine::serial()).unwrap();
        for (i, expected) in expected.iter().enumerate() {
            for (&value, &reference) in actual
                .member(cpu, i)
                .unwrap()
                .dense_data()
                .unwrap()
                .iter()
                .zip(expected.dense_data().unwrap())
            {
                assert!(value.is_finite(), "call {call} member {i}");
                let tolerance = 128.0 * 64.0_f64.sqrt() * f64::EPSILON * reference.abs().max(1.0);
                assert!((value - reference).abs() <= tolerance);
            }
        }
    }
}
