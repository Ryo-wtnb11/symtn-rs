//! CopyC member tests: the direct core into the temporary (one
//! submission of one member's jobs), then one completed output transform over every
//! member.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::sector::{charge, U1FusionRule};
    use crate::su2::{su2_irrep, su2_rule};
    use crate::typed::{ContractSpec, GradedSpace, TensorMap};
    use std::sync::Arc;
    use symtn_dense::{
        DefaultDenseExecutor, DenseBackend, DenseDotConfig, DenseError, DenseExecutor,
        DenseFactorization, DenseGemmBatchJob, DenseRead, DenseScalar, DenseTensor, DenseWrite,
        FactorDest, FactorFailure, MatrixOp,
    };
    use symtn_operations::{
        tree_transform_members_raw, Rank2Gemm, StridedHostKernelAdapter, TreeTransformWorkspace,
    };

    #[derive(Default)]
    struct CoreCount {
        calls: usize,
        jobs: usize,
        members: usize,
    }

    impl Rank2Gemm<f64> for CoreCount {
        fn matmul_rank2_batch_axpby_into(
            &mut self,
            _engine: &mut dyn Engine,
            _: &mut [f64],
            _: &[f64],
            _: &[f64],
            jobs: &[symtn_operations::fusion_replay::Rank2GemmBatchJob],
            _: &[usize],
            members: usize,
            _: [usize; 3],
            _: [MatrixOp; 2],
            alpha: f64,
            beta: f64,
        ) -> Result<(), OperationError> {
            assert_eq!((alpha, beta), (1.0, 0.0));
            self.calls += 1;
            self.members = members;
            self.jobs += jobs.len();
            Ok(())
        }
    }

    include!("../../tests/common/spy_executor.rs");

    #[test]
    fn labeled_copy_c_routes_are_admitted_at_every_payload_precision() {
        let engine = &mut symtn_dense::CpuEngine::serial();
        macro_rules! cases {
            ($v:expr, $c:expr, $dtype:ty) => {{
                let v = $v;
                let c = $c;
                let mut tensor = |out: [&GradedSpace<_>; 2], input: [&GradedSpace<_>; 2], seed| {
                    TensorMap::<_, $dtype>::rand_with_seed(engine, out, input, seed).unwrap()
                };
                let a = tensor([v, v], [v, v], 61);
                let b = tensor([v, v], [v, v], 62);
                let cases = [
                    ("C1p", a.clone(), b.clone(), [3, 2], [1, 0], [1, 0, 3, 2]),
                    ("C2p", a, b, [0, 1], [2, 3], [3, 2, 1, 0]),
                    (
                        "S1",
                        tensor([c, c], [v, v], 101),
                        tensor([v, v], [c, c], 102),
                        [3, 2],
                        [1, 0],
                        [2, 3, 0, 1],
                    ),
                    (
                        "S2",
                        tensor([v, v], [c, c], 103),
                        tensor([c, c], [v, v], 104),
                        [0, 1],
                        [2, 3],
                        [3, 2, 1, 0],
                    ),
                ];
                for (name, lhs, rhs, lhs_axes, rhs_axes, output) in cases {
                    let spec = ContractSpec::new(&lhs_axes, &rhs_axes, &output[..2], &output[2..]);
                    let (route, _) = route(engine, &lhs, &rhs, Some(spec));
                    assert!(route.copy_c().is_some(), "{name}");
                    for members in [1, 2, 17] {
                        let left = StackedTensorMap::pack(&vec![&lhs; members]).unwrap();
                        let right = StackedTensorMap::pack(&vec![&rhs; members]).unwrap();
                        left.contract(engine, &right, spec).unwrap();
                    }
                }
            }};
        }
        let u1_v = GradedSpace::new(
            U1FusionRule,
            [(charge(-1), 8), (charge(0), 8), (charge(1), 8)],
        )
        .unwrap();
        let u1_c = GradedSpace::new(U1FusionRule, [(charge(0), 2), (charge(1), 1)]).unwrap();
        cases!(&u1_v, &u1_c, f64);
        cases!(&u1_v, &u1_c, crate::typed::Complex64);
        cases!(&u1_v, &u1_c, f32);
        cases!(&u1_v, &u1_c, crate::typed::Complex32);
        let su2_v = GradedSpace::new(
            su2_rule(),
            [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
        )
        .unwrap();
        let su2_c = GradedSpace::new(su2_rule(), [(su2_irrep(0), 1)]).unwrap();
        cases!(&su2_v, &su2_c, f64);
        cases!(&su2_v, &su2_c, crate::typed::Complex64);
        cases!(&su2_v, &su2_c, f32);
        cases!(&su2_v, &su2_c, crate::typed::Complex32);
    }

    #[test]
    fn su2_copy_c_orientations_are_unconjugated_scaled_single_tasks() {
        let engine = &mut symtn_dense::CpuEngine::serial();
        let v = GradedSpace::new(
            su2_rule(),
            [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
        )
        .unwrap();
        let a = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 61).unwrap();
        let b = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 62).unwrap();
        for (lhs_axes, rhs_axes, codomain, domain) in [
            ([3, 2], [1, 0], [1, 0], [3, 2]),
            ([0, 1], [2, 3], [3, 2], [1, 0]),
        ] {
            let spec = ContractSpec::new(&lhs_axes, &rhs_axes, &codomain, &domain);
            let (route, _) = route(engine, &a, &b, Some(spec));
            let transform = route.copy_c().expect("route must choose CopyC").transform();
            assert!(!transform.storage_conjugate());
            let coefficients: Vec<_> = transform
                .blocks()
                .iter()
                .map(|block| match *block {
                    symtn_operations::TreeTransformBlock::Single { coefficient, .. } => {
                        transform.single_coefficient(coefficient).unwrap()
                    }
                    symtn_operations::TreeTransformBlock::Multi { .. } => {
                        panic!("reached SU2 CopyC route must contain only Single moves")
                    }
                })
                .collect();
            assert!(coefficients.contains(&-1.0));
            assert!(coefficients
                .iter()
                .any(|&coefficient| coefficient != 1.0 && (coefficient - 1.0).abs() < 1e-12));
        }
    }

    /// What: the two primitives the executor replays a B > 1 CopyC route
    /// with: the planned core's signed stacked replay submits one member's
    /// jobs and the member count once, and the member output transform,
    /// whose selected route has no recoupling job, submits no product.
    /// Payload values are not checked here; the executor's member values
    /// are pinned against the base sequence and a dense oracle in
    /// `symtn-tensors` (`route_host_core_tests`).
    #[test]
    fn copy_c_core_and_transform_submit_once() {
        let engine = &mut symtn_dense::CpuEngine::serial();
        let v = GradedSpace::new(
            su2_rule(),
            [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
        )
        .unwrap();
        let a = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 61).unwrap();
        let b = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v, &v], 62).unwrap();
        let spec = ContractSpec::new(&[3, 2], &[1, 0], &[1, 0], &[3, 2]);
        let (route, space) = route(engine, &a, &b, Some(spec));
        let copy = route.copy_c().expect("C1p must choose CopyC");
        let mut core_jobs_per_member = 0;
        let mut transform_jobs_per_member = 0;
        for members in [1, 2, 17] {
            assert!(
                copy.transform().blocks().iter().any(|block| match *block {
                    symtn_operations::TreeTransformBlock::Single { coefficient, .. } =>
                        copy.transform().single_coefficient(coefficient).unwrap() != 1.0,
                    symtn_operations::TreeTransformBlock::Multi { .. } => true,
                }),
                "this selected SU2 CopyC route must contain a scaled Single move"
            );
            // The replay the executor runs at B > 1.
            let core = Arc::clone(route.direct_core().unwrap().0);
            let replay = StackedDirectReplay::new_signed(core, members).unwrap();
            let [dst_len, left_len, right_len] = replay.member_lens();
            let mut core_output = vec![f64::NAN; dst_len * members];
            let left = vec![1.0; left_len * members];
            let right = vec![1.0; right_len * members];
            let mut core = CoreCount::default();
            replay
                .execute_host(
                    engine,
                    &mut core,
                    &mut StackedStorageViewMut::new::<f64>(
                        &mut core_output,
                        dst_len,
                        members,
                        dst_len,
                    )
                    .unwrap(),
                    &StackedStorageView::new::<f64>(&left, left_len, members, left_len).unwrap(),
                    &StackedStorageView::new::<f64>(&right, right_len, members, right_len).unwrap(),
                    true,
                )
                .unwrap();
            assert_eq!(core.calls, 1);
            if members == 1 {
                core_jobs_per_member = core.jobs;
            }
            assert!(core_jobs_per_member > 0);
            assert_eq!((core.jobs, core.members), (core_jobs_per_member, members));

            let mut output = vec![f64::NAN; space.space().required_len() * members];
            let transform_counts = Arc::new(SpyCounts::default());
            let mut transform = SpyExecutor::counting(&transform_counts);
            tree_transform_members_raw(
                engine,
                &mut StridedHostKernelAdapter::default(),
                &mut transform,
                &mut TreeTransformWorkspace::default(),
                copy.transform(),
                space.space().structure(),
                copy.temporary_structure(),
                &mut output,
                &vec![1.0; copy.temporary_len() * members],
                members,
                &[],
                1.0,
                0.0,
            )
            .unwrap();
            if members == 1 {
                transform_jobs_per_member = transform_counts.batch_jobs();
            }
            assert_eq!(
                transform_jobs_per_member,
                copy.transform().recoupling_plan().jobs().len()
            );
            assert_eq!(transform_jobs_per_member, 0);
            assert_eq!(
                (
                    transform_counts.get(Kernel::MatmulBatch),
                    transform_counts.batch_jobs()
                ),
                (
                    usize::from(transform_jobs_per_member > 0),
                    transform_jobs_per_member * members
                )
            );
            assert!(output.iter().all(|value| value.is_finite()));
        }
    }
}
