use super::*;
use crate::sector::{
    FermionParityFusionRule, FermionParityIrrep, ProductFusionRule, ProductSector, U1FusionRule,
    U1Irrep,
};
use crate::typed::GradedSpace;
use symtn_operations::{fusion_replay::Rank2GemmBatchJob, Rank2Gemm, StridedHostKernelAdapter};

#[derive(Default)]
struct Count {
    calls: usize,
    jobs: usize,
    classes: Vec<(f64, usize)>,
    fail_negative: bool,
}

impl Rank2Gemm<f64> for Count {
    fn matmul_rank2(
        &mut self,
        _engine: &mut dyn Engine,
        _: &mut [f64],
        _: &[f64],
        _: &[f64],
        _: usize,
        _: usize,
        _: usize,
        _: f64,
        _: f64,
    ) -> Result<(), OperationError> {
        panic!("direct member replay must submit one batch")
    }

    fn matmul_rank2_batch(
        &mut self,
        _engine: &mut dyn Engine,
        _: &mut [f64],
        _: &[f64],
        _: &[f64],
        jobs: &[Rank2GemmBatchJob],
        _: &[usize],
        alpha: f64,
        beta: f64,
    ) -> Result<(), OperationError> {
        assert_eq!(beta, 0.0);
        self.calls += 1;
        self.jobs += jobs.len();
        self.classes.push((alpha, jobs.len()));
        if self.fail_negative && alpha < 0.0 {
            return Err(OperationError::InvalidArgument {
                message: "recording negative-class backend failure",
            });
        }
        Ok(())
    }
}

#[test]
fn fermionic_unit_routes_submit_one_member_expanded_core_batch() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)
                .unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    let su2 = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), su2_rule()).unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, su2_irrep(0)),
                2,
            ),
            (ProductSector::new(FermionParityIrrep::ODD, su2_irrep(1)), 2),
            (
                ProductSector::new(FermionParityIrrep::EVEN, su2_irrep(2)),
                1,
            ),
        ],
    )
    .unwrap();
    check_routes(engine, &runtime, &u1);
    check_routes(engine, &runtime, &su2);
}

fn check_routes<R>(engine: &mut dyn Engine, runtime: &Runtime, v: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let a = TensorMap::<_, f64>::rand_with_seed(engine, runtime, [v, v], [v, v], 61).unwrap();
    let b = TensorMap::<_, f64>::rand_with_seed(engine, runtime, [v, v], [v, v], 62).unwrap();
    let cases = [
        ("C0", [2, 3], [0, 1], [0, 1, 2, 3], 2, false, false),
        ("C1", [3, 2], [1, 0], [0, 1, 2, 3], 2, false, false),
        ("C2", [0, 1], [2, 3], [2, 3, 0, 1], 2, false, true),
        ("C1p", [3, 2], [1, 0], [1, 0, 3, 2], 1, true, false),
        ("C2p", [0, 1], [2, 3], [3, 2, 1, 0], 1, true, false),
    ];
    for (name, lhs_axes, rhs_axes, output, split, copy_c, swapped_expected) in cases {
        let spec = super::super::super::ContractSpec {
            lhs: &lhs_axes,
            rhs: &rhs_axes,
            codomain: &output[..split],
            domain: &output[split..],
        };
        let left = StackedTensorMap::pack(&[&a]).unwrap();
        let right = StackedTensorMap::pack(&[&b]).unwrap();
        let plan = ContractPlan::new(engine, &left, &right, &spec).unwrap();
        assert_eq!(plan.copy_c().is_some(), copy_c, "{name}");
        assert!(!plan.resolution.is_dynamic_tree(), "{name}");
        let mut jobs_per_member = 0;
        for members in [1, 2, 17] {
            let (core, swapped) = plan.resolution.direct_core().expect("unit direct core");
            core.require_identity_direct_replay().unwrap();
            let replay = StackedDirectReplay::new_signed(Arc::clone(core), members).unwrap();
            if !copy_c {
                assert_eq!(swapped, swapped_expected, "{name}");
            }
            let [dst_len, lhs_len, rhs_len] = replay.member_lens();
            let mut dst = vec![f64::NAN; dst_len * members];
            let lhs = vec![1.0; lhs_len * members];
            let rhs = vec![1.0; rhs_len * members];
            let mut count = Count::default();
            replay
                .execute_host(
                    engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut count,
                    &mut StackedStorageViewMut::new::<f64>(&mut dst, dst_len, members, dst_len)
                        .unwrap(),
                    &StackedStorageView::new::<f64>(&lhs, lhs_len, members, lhs_len).unwrap(),
                    &StackedStorageView::new::<f64>(&rhs, rhs_len, members, rhs_len).unwrap(),
                    true,
                )
                .unwrap();
            if members == 1 {
                jobs_per_member = count.jobs;
                assert!(jobs_per_member > 0, "{name}");
            }
            assert_eq!(
                (count.calls, count.jobs),
                (1, jobs_per_member * members),
                "{name}"
            );
            assert_eq!(count.classes, [(1.0, jobs_per_member * members)]);
        }
    }
}

#[test]
fn signed_direct_submits_one_batch_per_present_sign_class() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)
                .unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    let u1_full = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)
                .unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                1,
            ),
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(1).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    let su2 = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), su2_rule()).unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, su2_irrep(0)),
                2,
            ),
            (ProductSector::new(FermionParityIrrep::ODD, su2_irrep(1)), 2),
            (
                ProductSector::new(FermionParityIrrep::EVEN, su2_irrep(2)),
                1,
            ),
        ],
    )
    .unwrap();
    let odd_only = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)
                .unwrap(),
        ),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(0).unwrap()),
            2,
        )],
    )
    .unwrap();
    for swapped in [false, true] {
        check_signed_classes(engine, &runtime, &u1, 1, 2, swapped);
        check_signed_classes(engine, &runtime, &u1_full, 1, 2, swapped);
        check_signed_classes(engine, &runtime, &su2, 2, 1, swapped);
        check_signed_classes(engine, &runtime, &odd_only, 0, 1, swapped);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn signed_direct_can_leave_inactive_destination_blocks() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let rule = Arc::new(
        ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap(),
    );
    let v = GradedSpace::try_new(
        Arc::clone(&rule),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    let w = GradedSpace::try_new(
        rule,
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
        ],
    )
    .unwrap();
    let wd = w.dual().unwrap();
    let lhs =
        TensorMap::<_, f64>::from_subblock_fn(cpu, &runtime, [&v], [&wd], |_, _| 1.0).unwrap();
    let rhs =
        TensorMap::<_, f64>::from_subblock_fn(cpu, &runtime, [&wd], [&v], |_, _| 1.0).unwrap();
    let left = StackedTensorMap::pack(&[&lhs]).unwrap();
    let right = StackedTensorMap::pack(&[&rhs]).unwrap();
    let spec = super::super::super::ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[0],
        domain: &[1],
    };
    let plan = ContractPlan::new(cpu, &left, &right, &spec).unwrap();
    let core = plan.resolution.direct_core().unwrap().0;
    core.require_identity_signed_direct_replay().unwrap();
    assert!(core.require_identity_direct_replay().is_err());
    assert!(!core.inactive_destination_regions().is_empty());
    assert!(core.distinct_direct_gemm_shapes() > 0);
    // Member Core and CopyC admit the signed core; only a DynamicTree
    // core must be unit.
    plan.resolution.admit_cuda_members().unwrap();
    let reversed = super::super::super::ContractSpec {
        codomain: &[1],
        domain: &[0],
        ..spec
    };
    let copy_c = ContractPlan::new(cpu, &left, &right, &reversed).unwrap();
    assert!(copy_c.copy_c().is_some());
    copy_c.resolution.admit_cuda_members().unwrap();
}

#[cfg(feature = "cuda")]
fn cuda_dynamic_admission<R>(
    runtime: &Runtime,
    codomains: [&[&GradedSpace<R>]; 2],
    domains: [&[&GradedSpace<R>]; 2],
    lhs_axes: &[usize],
    rhs_axes: &[usize],
    output: &[usize],
) -> (bool, Result<(), OperationError>)
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let [a, b] = [0, 1].map(|i| {
        TensorMap::<_, f64>::from_subblock_fn(
            &mut *cpu,
            runtime,
            codomains[i].iter().copied(),
            domains[i].iter().copied(),
            |_, _| 1.0,
        )
        .unwrap()
    });
    let split = codomains[0].len() + domains[0].len() - lhs_axes.len();
    let spec = super::super::super::ContractSpec {
        lhs: lhs_axes,
        rhs: rhs_axes,
        codomain: &output[..split],
        domain: &output[split..],
    };
    let plan = ContractPlan::new(
        cpu,
        &StackedTensorMap::pack(&[&a]).unwrap(),
        &StackedTensorMap::pack(&[&b]).unwrap(),
        &spec,
    )
    .unwrap();
    (
        plan.resolution.is_dynamic_tree(),
        plan.resolution.admit_cuda_members(),
    )
}

/// Device-free pin of the public CUDA fixtures: U(1) and fermionic
/// transformed-tree routes have Single-only transforms, SU(2) recoupling
/// has a Multi transform and stays a typed capability error.
#[cfg(feature = "cuda")]
#[test]
fn cuda_dynamic_tree_admission_is_single_only() {
    let runtime = Runtime::new();
    let u1 = |charges: &[(i32, usize)]| {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            charges
                .iter()
                .map(|&(charge, degeneracy)| (U1Irrep::new(charge).unwrap(), degeneracy)),
        )
        .unwrap()
    };
    let v = u1(&[(0, 1), (1, 2), (2, 1)]);
    let w = u1(&[(0, 2), (1, 1)]);
    let x = u1(&[(-1, 1), (0, 2), (1, 2)]);
    for (name, codomains, domains, lhs_axes, rhs_axes, output) in [
        (
            "U(1) transformed lhs, inactive block",
            [&[&v][..], &[&w]],
            [&[&w, &v][..], &[&v]],
            &[1][..],
            &[0][..],
            &[0, 1, 2][..],
        ),
        (
            "U(1) reordered whole-side",
            [&[&v, &v], &[&x, &x]],
            [&[&x, &x], &[&v]],
            &[3, 2],
            &[0, 1],
            &[1, 0, 2],
        ),
    ] {
        let (dynamic, admitted) =
            cuda_dynamic_admission(&runtime, codomains, domains, lhs_axes, rhs_axes, output);
        assert!(dynamic, "{name}");
        admitted.unwrap_or_else(|err| panic!("{name}: {err}"));
    }
    let f = GradedSpace::try_new(
        Arc::new(
            ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)
                .unwrap(),
        ),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
                1,
            ),
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(1).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    let fd = f.dual().unwrap();
    // contract_cases::fermionic_twist_roles "A": the copied A carries the twist.
    let (dynamic, admitted) = cuda_dynamic_admission(
        &runtime,
        [&[&f, &f], &[&fd]],
        [&[&f], &[&f, &f]],
        &[1],
        &[0],
        &[0, 1, 2, 3],
    );
    assert!(dynamic);
    admitted.unwrap();
    let s = GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
    )
    .unwrap();
    let (dynamic, admitted) = cuda_dynamic_admission(
        &runtime,
        [&[&s, &s], &[&s]],
        [&[&s], &[&s, &s]],
        &[0],
        &[2],
        &[3, 0, 2, 1],
    );
    assert!(dynamic);
    assert!(matches!(
        admitted,
        Err(OperationError::UnsupportedDeviceTreeTransform { .. })
    ));
}

fn check_signed_classes<R>(
    engine: &mut dyn Engine,
    runtime: &Runtime,
    v: &GradedSpace<R>,
    positive: usize,
    negative: usize,
    swapped_expected: bool,
) where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let dual = v.dual().unwrap();
    let a =
        TensorMap::<_, f64>::from_subblock_fn(engine, runtime, [v], [&dual], |_, _| 1.0).unwrap();
    let b =
        TensorMap::<_, f64>::from_subblock_fn(engine, runtime, [&dual], [v], |_, _| 1.0).unwrap();
    let (lhs, rhs) = if swapped_expected { (b, a) } else { (a, b) };
    let left = StackedTensorMap::pack(&[&lhs]).unwrap();
    let right = StackedTensorMap::pack(&[&rhs]).unwrap();
    let lhs_axes = [usize::from(!swapped_expected)];
    let rhs_axes = [usize::from(swapped_expected)];
    let output = if swapped_expected { [1, 0] } else { [0, 1] };
    let spec = super::super::super::ContractSpec {
        lhs: &lhs_axes,
        rhs: &rhs_axes,
        codomain: &output[..1],
        domain: &output[1..],
    };
    let plan = ContractPlan::new(engine, &left, &right, &spec).unwrap();
    assert!(plan.copy_c().is_none());
    assert!(!plan.resolution.is_dynamic_tree());
    let (core, swapped) = plan.resolution.direct_core().unwrap();
    assert_eq!(core.require_identity_direct_replay().is_ok(), negative == 0);
    core.require_identity_signed_direct_replay().unwrap();
    for members in [1, 2, 17] {
        let replay = StackedDirectReplay::new_signed(Arc::clone(core), members).unwrap();
        assert_eq!(swapped, swapped_expected);
        let [dst_len, lhs_len, rhs_len] = replay.member_lens();
        let mut dst = vec![f64::NAN; dst_len * members];
        let lhs = vec![1.0; lhs_len * members];
        let rhs = vec![1.0; rhs_len * members];
        let mut count = Count::default();
        if negative > 0 && members == 1 {
            assert!(matches!(
                replay.execute_host(
                    engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut count,
                    &mut StackedStorageViewMut::new::<f64>(&mut dst, dst_len, members, dst_len)
                        .unwrap(),
                    &StackedStorageView::new::<f64>(&lhs, lhs_len, members, lhs_len).unwrap(),
                    &StackedStorageView::new::<f64>(&rhs, rhs_len, members, rhs_len).unwrap(),
                    true,
                ),
                Err(OperationError::Internal { .. })
            ));
            assert!(dst.iter().all(|value| value.is_nan()));
            assert_eq!(count.calls, 0);
        }
        replay
            .execute_signed_host(
                engine,
                &mut StridedHostKernelAdapter::default(),
                &mut count,
                &mut StackedStorageViewMut::new::<f64>(&mut dst, dst_len, members, dst_len)
                    .unwrap(),
                &StackedStorageView::new::<f64>(&lhs, lhs_len, members, lhs_len).unwrap(),
                &StackedStorageView::new::<f64>(&rhs, rhs_len, members, rhs_len).unwrap(),
                true,
                1.0,
                0.0,
            )
            .unwrap();
        let expected: Vec<_> = [(1.0, positive), (-1.0, negative)]
            .into_iter()
            .filter(|(_, jobs)| *jobs > 0)
            .map(|(alpha, jobs)| (alpha, jobs * members))
            .collect();
        assert_eq!(count.classes, expected);
        assert_eq!(
            count.calls,
            usize::from(positive > 0) + usize::from(negative > 0)
        );
        assert_eq!(count.jobs, (positive + negative) * members);
        if negative > 0 && members == 1 {
            count.fail_negative = true;
            let error = replay
                .execute_signed_host(
                    engine,
                    &mut StridedHostKernelAdapter::default(),
                    &mut count,
                    &mut StackedStorageViewMut::new::<f64>(&mut dst, dst_len, members, dst_len)
                        .unwrap(),
                    &StackedStorageView::new::<f64>(&lhs, lhs_len, members, lhs_len).unwrap(),
                    &StackedStorageView::new::<f64>(&rhs, rhs_len, members, rhs_len).unwrap(),
                    true,
                    1.0,
                    0.0,
                )
                .unwrap_err();
            assert!(matches!(
                error,
                OperationError::InvalidArgument {
                    message: "recording negative-class backend failure"
                }
            ));
        }
    }
}
