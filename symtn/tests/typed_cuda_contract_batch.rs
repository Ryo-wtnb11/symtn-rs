//! Stacked `contract` / `contract_into` on CUDA against oracles that share no
//! code with the replay, the refusals, and the `Dest` modes. The counters of
//! every route are in `typed_cuda_contract_stages.rs`, `compose` in
//! `stacked_compose_cuda.rs`. Run on a CUDA host with
//! `cargo test -p symtn --no-default-features --features cuda,cpu-faer
//! --test serial typed_cuda_contract_batch:: -- --ignored --test-threads=1`.
#![cfg(feature = "cuda")]

use crate::braiding_probe;
use crate::common;
use symtn::Dest;

use crate::contract_cases;
use crate::fixtures::counted_with;
use crate::numerics;

use braiding_probe::{ProbeSector, RealBraidingProbe};
use common::{DevicePayload, DeviceRule};
use contract_cases::{
    blas_contract_oracle, candidate_core_probes, fermion_su2, fermion_u1,
    fermionic_blas_contract_oracle, fermionic_blas_contract_oracle_partitioned,
    fermionic_canonical_nonuniform, fermionic_twist_roles, fill, poisoned_destination, su2,
    su2_bent, su2_reordered, u1, u1_inactive_cases, u1_non_self_dual, u1_reordered, Case,
    FermionU1, TwistRole,
};
use num_complex::{Complex32, Complex64};
use std::sync::Arc;
use symtn::expert::CudaTransferStats;
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, ProductSector, U1FusionRule, U1Irrep,
};
use symtn::{
    ContractSpec, CpuEngine, CudaEngine, CudaStorage, Direction, Engine, Error, GradedSpace,
    StackedTensorMap, TensorMap,
};

type DeviceStack<R, D> = StackedTensorMap<R, D, CudaStorage<D>>;

fn stack<'a, R: DeviceRule, D: DevicePayload>(
    cuda: &mut CudaEngine,
    members: impl IntoIterator<Item = &'a TensorMap<R, D>>,
) -> DeviceStack<R, D> {
    StackedTensorMap::pack(&members.into_iter().collect::<Vec<_>>())
        .unwrap()
        .place(cuda)
        .unwrap()
}

/// Every member's payload.
fn payloads<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn Engine,
    stack: &DeviceStack<R, D>,
) -> Vec<Vec<D>> {
    let host = stack.place(&mut CpuEngine::serial()).unwrap();
    (0..host.len())
        .map(|i| {
            host.member(engine, i)
                .unwrap()
                .dense_data()
                .unwrap()
                .to_vec()
        })
        .collect()
}

/// `[h2d_calls, d2h_calls, device_allocs]`.
fn transfers(stats: &CudaTransferStats) -> [u64; 3] {
    [stats.h2d_calls, stats.d2h_calls, stats.device_allocs]
}

/// Kernel submissions: core GEMMs (grouped launches and individual calls),
/// copies, elementwise kernels and region moves.
fn launches(stats: &CudaTransferStats) -> [u64; 4] {
    [
        stats.gemm_calls + stats.grouped_gemm_launches,
        stats.copy_calls,
        stats.elementwise_calls,
        stats.move_launches,
    ]
}

/// Both call forms at several member counts, with values of their own per
/// call and member: every member equals `oracle`, the eager device result
/// and the Host stacked one, over a NaN-poisoned destination too. A repeated
/// call transfers nothing and allocates at most its output, and its
/// submissions do not depend on the member count.
fn check<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn Engine,
    cuda: &mut CudaEngine,
    case: &Case<R, D>,
    oracle: impl Fn(&mut dyn Engine, &Case<R, D>) -> TensorMap<R, D>,
) {
    let spec = case.spec();
    let mut submissions = Vec::new();
    for (call, count) in [1, 2, 17, 3].into_iter().enumerate() {
        let what = format!("{} {} B={count}", case.name, D::NAME);
        let members: Vec<_> = (0..count).map(|i| case.rescaled(engine, call, i)).collect();
        let lhs = stack(cuda, members.iter().map(|m| &m.lhs));
        let rhs = stack(cuda, members.iter().map(|m| &m.rhs));
        let poison: Vec<_> = members
            .iter()
            .map(|member| poisoned_destination(engine, member))
            .collect();

        let first = lhs.contract(cuda, &rhs, spec).unwrap();
        let (returned, owned) = counted_with(|| lhs.contract(cuda, &rhs, spec).unwrap());
        assert_eq!(transfers(&owned), [0, 0, 1], "{what}: contract");
        let mut into = None;
        let mut written = Vec::new();
        for _ in 0..2 {
            let mut dst = stack(cuda, &poison);
            let (result, stats) =
                counted_with(|| lhs.contract_into(cuda, &rhs, spec, Dest::overwrite(&mut dst)));
            result.unwrap();
            into = Some(stats);
            written.push(dst);
        }
        let into = into.unwrap();
        assert_eq!(transfers(&into), [0, 0, 0], "{what}: contract_into");
        submissions.push([launches(&owned), launches(&into)]);

        let host = StackedTensorMap::pack(&members.iter().map(|m| &m.lhs).collect::<Vec<_>>())
            .unwrap()
            .contract(
                engine,
                &StackedTensorMap::pack(&members.iter().map(|m| &m.rhs).collect::<Vec<_>>())
                    .unwrap(),
                spec,
            )
            .unwrap();
        let actual =
            [&first, &returned, &written[0], &written[1]].map(|stack| payloads(engine, stack));
        for (i, member) in members.iter().enumerate() {
            let rhs = member.rhs.place(cuda).unwrap();
            let eager = member.lhs.place(cuda).unwrap().contract(cuda, &rhs, spec);
            let eager = eager.unwrap().place(&mut CpuEngine::serial()).unwrap();
            let references = [
                oracle(engine, member),
                eager,
                host.member(engine, i).unwrap(),
            ];
            for actual in &actual {
                for reference in &references {
                    numerics::assert_nonzero_slices_close(
                        &format!("{what} member {i}"),
                        &actual[i],
                        reference.dense_data().unwrap(),
                        member.terms(),
                    );
                }
            }
        }
    }
    assert!(submissions[0][0][0] > 0, "{}: the core submits", case.name);
    assert!(
        submissions.iter().all(|row| row == &submissions[0]),
        "{} {}: [contract, contract_into] submissions per member count {submissions:?}",
        case.name,
        D::NAME
    );
}

/// `member` of [`signed_core_case`] by the TensorKit sequence in the order its
/// core GEMM runs, `A · B` whichever operand the caller passed first, with the
/// supertrace twist on `role`.
fn signed_core_oracle<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn Engine,
    member: &Case<R, D>,
    swapped: bool,
    role: TwistRole,
) -> TensorMap<R, D> {
    let (a, b) = if swapped {
        (&member.rhs, &member.lhs)
    } else {
        (&member.lhs, &member.rhs)
    };
    let core = Case {
        name: member.name,
        lhs: a.clone(),
        rhs: b.clone(),
        lhs_axes: vec![1],
        rhs_axes: vec![0],
        output_axes: vec![0, 1],
        dense: false,
    };
    fermionic_blas_contract_oracle_partitioned(engine, &core, role, 1, |engine, tensor, legs| {
        tensor.twist(engine, legs, Direction::Forward).unwrap()
    })
}

/// A contraction whose core GEMMs carry the twist as signs: the core's `B`
/// contracts a dual leg. `swapped` passes `(B, A)`, where the caller's order
/// contracts no dual leg, so only the core order shows the twist. The twist
/// changes the result, and the Host contraction equals the twisted oracle.
fn signed_core_case<R: DeviceRule, D: DevicePayload>(
    engine: &mut dyn Engine,
    space: &GradedSpace<R>,
    swapped: bool,
) -> Case<R, D> {
    let dual = space.dual().unwrap();
    let a = TensorMap::<R, D>::from_subblock_fn(engine, [space], [&dual], fill(201)).unwrap();
    let b = TensorMap::<R, D>::from_subblock_fn(engine, [&dual], [space], fill(202)).unwrap();
    let (lhs, rhs) = if swapped { (b, a) } else { (a, b) };
    let case = Case {
        name: "signed core",
        lhs,
        rhs,
        lhs_axes: vec![usize::from(!swapped)],
        rhs_axes: vec![usize::from(swapped)],
        output_axes: if swapped { vec![1, 0] } else { vec![0, 1] },
        dense: false,
    };
    let what = format!("signed core {} swapped={swapped}", D::NAME);
    let [signed, untwisted] = [TwistRole::B, TwistRole::None]
        .map(|role| signed_core_oracle(engine, &case, swapped, role));
    let (signed, untwisted) = (
        signed.dense_data().unwrap(),
        untwisted.dense_data().unwrap(),
    );
    assert!(
        signed
            .iter()
            .zip(untwisted)
            .any(|(&x, &y)| x.distance(y) > 1e-3),
        "{what}: the twist must change the result"
    );
    numerics::assert_nonzero_slices_close(
        &what,
        case.host(engine).dense_data().unwrap(),
        signed,
        case.terms(),
    );
    case
}

#[test]
#[ignore = "requires a real CUDA device"]
fn signed_core_and_swapped_core_all_device_dtypes() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    fn run<D: DevicePayload>(engine: &mut dyn Engine, cuda: &mut CudaEngine) {
        for swapped in [false, true] {
            let case = signed_core_case::<_, D>(engine, &fermion_u1(), swapped);
            check(engine, cuda, &case, |engine, member| {
                signed_core_oracle(engine, member, swapped, TwistRole::B)
            });
            let case = signed_core_case::<_, D>(engine, &fermion_su2(), swapped);
            check(engine, cuda, &case, |engine, member| {
                signed_core_oracle(engine, member, swapped, TwistRole::B)
            });
        }
    }
    run::<f32>(engine, cuda);
    run::<Complex32>(engine, cuda);
    run::<f64>(engine, cuda);
    run::<Complex64>(engine, cuda);
}

#[test]
fn signed_fixture_twist_is_nonvacuous_without_a_device() {
    let engine = &mut symtn::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    fn run<D: DevicePayload>(engine: &mut dyn Engine) {
        for swapped in [false, true] {
            signed_core_case::<_, D>(engine, &fermion_u1(), swapped);
            signed_core_case::<_, D>(engine, &fermion_su2(), swapped);
        }
    }
    run::<f32>(engine);
    run::<Complex32>(engine);
    run::<f64>(engine);
    run::<Complex64>(engine);
    let odd = GradedSpace::new(
        symtn_sectors::ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(0).unwrap()),
            2,
        )],
    )
    .unwrap();
    let dual = odd.dual().unwrap();
    let case = Case {
        name: "negative-only signed core",
        lhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&odd], [&dual], |_, _| 1.0).unwrap(),
        rhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&dual], [&odd], |_, _| 1.0).unwrap(),
        lhs_axes: vec![1],
        rhs_axes: vec![0],
        output_axes: vec![0, 1],
        dense: false,
    };
    let twist = |engine: &mut dyn symtn::Engine, tensor: &TensorMap<_, f64>, legs: &[usize]| {
        tensor.twist(engine, legs, Direction::Forward).unwrap()
    };
    let signed = fermionic_blas_contract_oracle_partitioned(engine, &case, TwistRole::B, 1, twist);
    let absent =
        fermionic_blas_contract_oracle_partitioned(engine, &case, TwistRole::None, 1, twist);
    assert!(signed
        .dense_data()
        .unwrap()
        .iter()
        .zip(absent.dense_data().unwrap())
        .any(|(&x, &y)| (x - y).abs() > 1e-10));
    numerics::assert_nonzero_slices_close(
        case.name,
        case.host(engine).dense_data().unwrap(),
        signed.dense_data().unwrap(),
        case.terms(),
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_signed_core_keeps_inactive_blocks_zero() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let rule = Arc::new(
        symtn_sectors::ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
    );
    let v = GradedSpace::new(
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
    let w = GradedSpace::new(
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
    let case = Case {
        name: "signed inactive",
        lhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&v], [&wd], fill(201)).unwrap(),
        rhs: TensorMap::<_, f64>::from_subblock_fn(engine, [&wd], [&v], fill(202)).unwrap(),
        lhs_axes: vec![1],
        rhs_axes: vec![0],
        output_axes: vec![0, 1],
        dense: false,
    };
    assert!(case.host(engine).dense_data().unwrap().contains(&0.0));
    check(engine, cuda, &case, |engine, member| {
        fermionic_blas_contract_oracle_partitioned(
            engine,
            member,
            TwistRole::B,
            1,
            |engine, tensor, legs| tensor.twist(engine, legs, Direction::Forward).unwrap(),
        )
    });
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_negative_only_signed_core_matches_the_oracle() {
    let engine = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let odd = symtn::GradedSpace::new(
        symtn_sectors::ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(0).unwrap()),
            2,
        )],
    )
    .unwrap();
    let odd_dual = odd.dual().unwrap();
    let lhs =
        TensorMap::<_, f64>::from_subblock_fn(engine, [&odd], [&odd_dual], |_, _| 1.0).unwrap();
    let rhs =
        TensorMap::<_, f64>::from_subblock_fn(engine, [&odd_dual], [&odd], |_, _| 1.0).unwrap();
    let case = Case {
        name: "negative-only signed core",
        lhs,
        rhs,
        lhs_axes: vec![1],
        rhs_axes: vec![0],
        output_axes: vec![0, 1],
        dense: false,
    };
    check(engine, cuda, &case, |engine, member| {
        fermionic_blas_contract_oracle_partitioned(
            engine,
            member,
            TwistRole::B,
            1,
            |engine, tensor, legs| tensor.twist(engine, legs, Direction::Forward).unwrap(),
        )
    });
}

#[test]
#[ignore = "requires a real CUDA device"]
fn public_core_and_swapped_core_match_independent_oracle() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    fn run<R: DeviceRule, D: DevicePayload>(
        engine: &mut dyn Engine,
        cuda: &mut CudaEngine,
        space: &GradedSpace<R>,
    ) {
        for (case, _) in candidate_core_probes::<_, D>(engine, space) {
            if matches!(case.name, "C1" | "C2") {
                check(engine, cuda, &case, blas_contract_oracle);
            }
        }
    }
    run::<_, f64>(engine, cuda, &u1_non_self_dual());
    run::<_, Complex64>(engine, cuda, &u1_non_self_dual());
    run::<_, f64>(engine, cuda, &su2());
    run::<_, Complex64>(engine, cuda, &su2());
}

/// The operands swap in the core, whose output split is the `rhs` rank's.
#[test]
#[ignore = "requires a real CUDA device"]
fn swapped_core_uses_rhs_stride_and_nondefault_split() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let v = u1(&[(0, 2), (1, 1)]);
    let w = u1(&[(0, 1), (1, 2)]);
    let x = u1(&[(0, 2), (1, 3)]);
    let lhs = TensorMap::<_, f64>::from_subblock_fn(engine, [&v], [&w], fill(171)).unwrap();
    let rhs = TensorMap::<_, f64>::from_subblock_fn(engine, [&x, &x], [&v], fill(172)).unwrap();
    let spec = ContractSpec::new(&[0], &[2], &[1, 2], &[0]);
    let (left, right) = (stack(cuda, [&lhs, &lhs]), stack(cuda, [&rhs, &rhs]));
    let actual = left.contract(cuda, &right, spec).unwrap();
    let oracle = rhs.compose(engine, &lhs).unwrap();
    let host = actual.place(&mut CpuEngine::serial()).unwrap();
    assert_eq!(host.member(engine, 0).unwrap().codomain_rank(), 2);
    for member in payloads(engine, &actual) {
        numerics::assert_nonzero_slices_close(
            "swapped stride",
            &member,
            oracle.dense_data().unwrap(),
            64,
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn copy_c_routes_match_the_oracle() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    fn run<D: DevicePayload>(engine: &mut dyn Engine, cuda: &mut CudaEngine) {
        let v = su2();
        let a = TensorMap::<_, D>::from_subblock_fn(engine, [&v, &v], [&v, &v], fill(3)).unwrap();
        let b = TensorMap::<_, D>::from_subblock_fn(engine, [&v, &v], [&v, &v], fill(4)).unwrap();
        for (lhs_axes, rhs_axes, output_axes) in [
            ([2, 3], [0, 1], [1, 0, 2, 3]),
            ([0, 1], [2, 3], [3, 2, 1, 0]),
        ] {
            let case = Case {
                name: "SU(2) output transform",
                lhs: a.clone(),
                rhs: b.clone(),
                lhs_axes: lhs_axes.to_vec(),
                rhs_axes: rhs_axes.to_vec(),
                output_axes: output_axes.to_vec(),
                dense: false,
            };
            check(engine, cuda, &case, blas_contract_oracle);
        }
    }
    run::<f32>(engine, cuda);
    run::<Complex32>(engine, cuda);
    run::<f64>(engine, cuda);
    run::<Complex64>(engine, cuda);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn dynamic_tree_routes_match_the_oracle() {
    let cuda = &mut crate::common::cuda_engine();
    let engine = &mut symtn::CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    fn bosonic<D: DevicePayload>(cuda: &mut symtn::CudaEngine, engine: &mut dyn symtn::Engine) {
        // The second inactive fixture has a source transform and is pinned as
        // DynamicTree by storage_contract_tests::each_way_a_device_overwrite;
        // u1_reordered adds an output transform.
        let inactive = u1_inactive_cases::<D>(engine).into_iter().nth(1).unwrap();
        for case in [inactive, u1_reordered::<D>(engine)] {
            check(engine, cuda, &case, blas_contract_oracle);
        }
    }
    fn fermionic<D: DevicePayload>(cuda: &mut symtn::CudaEngine, engine: &mut dyn symtn::Engine) {
        let twist =
            |engine: &mut dyn symtn::Engine, tensor: &TensorMap<FermionU1, D>, legs: &[usize]| {
                tensor.twist(engine, legs, Direction::Forward).unwrap()
            };
        let roles = fermionic_twist_roles::<FermionU1, D>(
            engine,
            &fermion_u1(),
            [
                "fZ2xU1 A copied",
                "fZ2xU1 canonical",
                "fZ2xU1 B copied",
                "fZ2xU1 both",
            ],
            71,
        )
        .into_iter()
        .zip([TwistRole::A, TwistRole::A, TwistRole::B, TwistRole::A])
        .chain([(
            fermionic_canonical_nonuniform::<FermionU1, D>(
                engine,
                &fermion_u1(),
                "fZ2xU1 canonical nonuniform",
                39,
            ),
            TwistRole::A,
        )]);
        for (case, role) in roles {
            check(engine, cuda, &case, |engine, member| {
                fermionic_blas_contract_oracle(engine, member, role, twist)
            });
        }
    }
    bosonic::<f32>(cuda, engine);
    bosonic::<num_complex::Complex32>(cuda, engine);
    bosonic::<f64>(cuda, engine);
    bosonic::<Complex64>(cuda, engine);
    fermionic::<f32>(cuda, engine);
    fermionic::<num_complex::Complex32>(cuda, engine);
    fermionic::<f64>(cuda, engine);
    fermionic::<Complex64>(cuda, engine);
}

/// Eager and stacked calls of routes with different inactive core blocks
/// share the engine's core destination: none reads what another left there.
/// The output transform of `A · B` with its open legs exchanged, and the
/// operand transform of a `B` that keeps both legs in its codomain, over a leg
/// of `sectors` charges: one move per charge.
fn transformed_cases(engine: &mut dyn Engine, sectors: i32) -> [Case<U1FusionRule, f64>; 2] {
    let v = u1(&(0..sectors).map(|charge| (charge, 2)).collect::<Vec<_>>());
    let dual = v.dual().unwrap();
    let a = TensorMap::from_subblock_fn(engine, [&v], [&v], fill(301)).unwrap();
    let b = TensorMap::from_subblock_fn(engine, [&v], [&v], fill(302)).unwrap();
    let none: [&GradedSpace<U1FusionRule>; 0] = [];
    let bent = TensorMap::from_subblock_fn(engine, [&v, &dual], none, fill(303)).unwrap();
    let case = |name, rhs, output_axes| Case {
        name,
        lhs: a.clone(),
        rhs,
        lhs_axes: vec![1],
        rhs_axes: vec![0],
        output_axes,
        dense: false,
    };
    [
        case("output transform", b, vec![1, 0]),
        case("operand transform", bent, vec![0, 1]),
    ]
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_transform_is_one_launch_whatever_the_number_of_blocks() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    for sectors in [1, 40] {
        for case in transformed_cases(engine, sectors) {
            check(engine, cuda, &case, blas_contract_oracle);
            let lhs = stack(cuda, [&case.lhs, &case.lhs]);
            let rhs = stack(cuda, [&case.rhs, &case.rhs]);
            let spec = case.spec();
            lhs.contract(cuda, &rhs, spec).unwrap();
            let (_, stats) = counted_with(|| lhs.contract(cuda, &rhs, spec).unwrap());
            assert_eq!(
                launches(&stats)[1..],
                [0, 0, 1],
                "{} of {sectors} sectors: [copies, elementwise, moves]",
                case.name
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn routes_sharing_the_core_destination_keep_their_inactive_blocks_zero() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let [_, a, b] = u1_inactive_cases::<f64>(engine);
    let c = u1_reordered::<f64>(engine);
    // `(case, member count)`; no count is an eager call.
    let calls = [
        (&a, Some(3)),
        (&b, Some(2)),
        (&a, Some(3)),
        (&c, None),
        (&a, Some(1)),
        (&b, None),
        (&b, Some(3)),
        (&c, Some(2)),
        (&b, Some(2)),
        (&b, Some(3)),
        (&c, None),
        (&b, Some(2)),
    ];
    for (call, (case, count)) in calls.into_iter().enumerate() {
        let members: Vec<_> = (0..count.unwrap_or(1))
            .map(|i| case.rescaled(engine, call, i))
            .collect();
        let actual = if count.is_some() {
            let lhs = stack(cuda, members.iter().map(|m| &m.lhs));
            let rhs = stack(cuda, members.iter().map(|m| &m.rhs));
            let output = lhs.contract(cuda, &rhs, case.spec()).unwrap();
            payloads(engine, &output)
        } else {
            let rhs = members[0].rhs.place(cuda).unwrap();
            let lhs = members[0].lhs.place(cuda).unwrap();
            let output = lhs.contract(cuda, &rhs, case.spec()).unwrap();
            let output = output.place(&mut CpuEngine::serial()).unwrap();
            vec![output.dense_data().unwrap().to_vec()]
        };
        for (actual, member) in actual.iter().zip(&members) {
            numerics::assert_nonzero_slices_close(
                &format!("call {call}: {}", case.name),
                actual,
                blas_contract_oracle(engine, member).dense_data().unwrap(),
                member.terms(),
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn refused_calls_submit_nothing_and_keep_the_destination() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let case = u1_reordered::<f64>(engine);
    let host = case.host(engine);
    let (lhs, rhs) = (stack(cuda, [&case.lhs; 2]), stack(cuda, [&case.rhs; 2]));
    let mut dst = stack(cuda, [&host; 2]);
    let one_rhs = stack(cuda, [&case.rhs]);
    let mut one_dst = stack(cuda, [&host]);
    // The space of the operand, not of the output.
    let mut other_dst = stack(cuda, [&case.lhs; 2]);
    let spec = case.spec();
    let (refusals, stats) = counted_with(|| {
        [
            lhs.contract(cuda, &one_rhs, spec).map(drop),
            lhs.contract_into(cuda, &one_rhs, spec, Dest::overwrite(&mut dst)),
            lhs.contract_into(cuda, &rhs, spec, Dest::overwrite(&mut one_dst)),
            lhs.contract_into(cuda, &rhs, spec, Dest::overwrite(&mut other_dst)),
        ]
    });
    assert_eq!((transfers(&stats), launches(&stats)), ([0; 3], [0; 4]));
    let [operands, operands_into, destination, space] = refusals;
    for refusal in [operands, operands_into, destination] {
        assert!(
            matches!(refusal, Err(Error::InvalidArgument(_))),
            "{refusal:?}"
        );
    }
    let rhs_one = case.rhs.place(cuda).unwrap();
    let mut other = case.lhs.place(cuda).unwrap();
    let eager = case.lhs.place(cuda).unwrap().contract_into(
        cuda,
        &rhs_one,
        spec,
        Dest::overwrite(&mut other),
    );
    assert_eq!(
        format!("{:?}", space.unwrap_err()),
        format!("{:?}", eager.unwrap_err()),
        "a destination of another space fails as the eager call"
    );
    for (dst, before) in [(&dst, &host), (&one_dst, &host), (&other_dst, &case.lhs)] {
        for member in payloads(engine, dst) {
            assert_eq!(member, before.dense_data().unwrap());
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn recoupling_transforms_match_the_oracle_on_every_route() {
    // What: SU(2) operand and output transforms with recoupling blocks, on
    // each route of those blocks. The core submits the same GEMMs on the two
    // forced routes, so more of them means recouplings by GEMM.
    let engine = &mut CpuEngine::serial();
    let _serial = crate::counting_alloc::serial();
    let real = su2_bent::<f64>(engine);
    let complex = su2_bent::<Complex64>(engine);
    let gemms = common::recoupling_routes(16.0).map(|(_, costs)| {
        let cuda = &mut common::routed_cuda_engine(costs);
        check(engine, cuda, &real, blas_contract_oracle);
        check(engine, cuda, &complex, blas_contract_oracle);
        let (lhs, rhs) = (stack(cuda, [&real.lhs; 3]), stack(cuda, [&real.rhs; 3]));
        let (result, stats) = counted_with(|| lhs.contract(cuda, &rhs, real.spec()));
        result.unwrap();
        launches(&stats)[0]
    });
    let [_, direct, buffered, _] = gemms;
    assert!(direct < buffered, "GEMMs per route {gemms:?}");
}

#[test]
#[ignore = "requires a real CUDA device"]
fn nonsymmetric_braiding_is_rejected_before_cuda_execution() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let _serial = crate::counting_alloc::serial();
    let leg = GradedSpace::new(RealBraidingProbe::<true>, [(ProbeSector, 2)]).unwrap();
    let tensor = TensorMap::<_, f64>::zeros(engine, [&leg], [&leg]).unwrap();
    let stack = StackedTensorMap::pack(&[tensor])
        .unwrap()
        .place(cuda)
        .unwrap();
    let spec = ContractSpec::new(&[1], &[0], &[0], &[1]);
    assert!(matches!(stack.contract(cuda, &stack, spec),
    Err(Error::Operation(error)) if matches!(*error,
        symtn::error::OperationError::UnsupportedContractionBraiding {
            operation: symtn::error::BraidingOp::Contraction,
            style,
        } if !style.is_symmetric())));
}

/// The device form of `assert_dest_modes` (typed_contract_batch.rs): one
/// `contract_into` per `(alpha, beta)` on device stacks, each element against
/// `alpha · op + beta · before` per member with `op` the eager Host
/// contraction. A `beta = 0` destination starts as NaN, and `alpha = 0` drops
/// the `op` term exactly, so a NaN operand must not reach the result. Each
/// mode runs once to warm the engine and is measured on a second, already
/// uploaded destination: the warm call transfers and allocates nothing.
/// Returns each mode's warm submissions.
fn assert_dest_modes_on_device<R: DeviceRule, D: DevicePayload>(
    engine: &mut CpuEngine,
    cuda: &mut CudaEngine,
    what: &str,
    lhs: &[TensorMap<R, D>],
    rhs: &[TensorMap<R, D>],
    spec: ContractSpec<'_>,
    modes: &[(D, D)],
) -> Vec<[u64; 4]> {
    let (zero, one) = (D::entry(0.0, 0.0), D::entry(1.0, 0.0));
    let nan = D::entry(f64::NAN, f64::NAN);
    let eager: Vec<_> = lhs
        .iter()
        .zip(rhs)
        .map(|(a, b)| a.contract(engine, b, spec).unwrap())
        .collect();
    let before: Vec<_> = eager
        .iter()
        .enumerate()
        .map(|(i, out)| {
            let (codomain, domain) = (out.codomain(), out.domain());
            TensorMap::<R, D>::rand_with_seed(engine, codomain.iter(), domain.iter(), 90 + i as u64)
                .unwrap()
        })
        .collect();
    let (lhs, rhs) = (stack(cuda, lhs), stack(cuda, rhs));
    let mut submissions = Vec::new();
    for &(alpha, beta) in modes {
        let initial: Vec<_> = if beta == zero {
            before
                .iter()
                .map(|t| t.scale(engine, nan).unwrap())
                .collect()
        } else {
            before.clone()
        };
        let run = |cuda: &mut CudaEngine, dst: &mut DeviceStack<R, D>| {
            let dest = if (alpha, beta) == (one, zero) {
                Dest::overwrite(dst)
            } else if (alpha, beta) == (one, one) {
                Dest::accumulate(dst)
            } else {
                Dest::scaled(dst, alpha, beta)
            };
            lhs.contract_into(cuda, &rhs, spec, dest).unwrap();
        };
        let mut warm_up = stack(cuda, &initial);
        run(cuda, &mut warm_up);
        let mut dst = stack(cuda, &initial);
        let ((), stats) = counted_with(|| run(cuda, &mut dst));
        assert_eq!(
            transfers(&stats),
            [0; 3],
            "{what} ({alpha:?}, {beta:?}): a warm call transfers and allocates nothing"
        );
        submissions.push(launches(&stats));
        for (i, actual) in payloads(engine, &dst).iter().enumerate() {
            let (op, before) = (
                eager[i].dense_data().unwrap(),
                before[i].dense_data().unwrap(),
            );
            assert_eq!(actual.len(), op.len(), "{what}");
            for k in 0..actual.len() {
                let term = if alpha == zero { zero } else { alpha * op[k] };
                let prior = if beta == zero { zero } else { beta * before[k] };
                let want = term + prior;
                assert!(
                    actual[k].distance(want) <= 1e-12 * (1.0 + want.magnitude()),
                    "{what} ({alpha:?}, {beta:?}) member {i} element {k}: {:?} != {want:?}",
                    actual[k]
                );
            }
        }
    }
    submissions
}

/// Every `Dest` mode on device stacks over the Host test's geometry except
/// its recoupling scatter, which a CUDA stack refuses: the U(1)
/// inactive-block routes, an SU(2) reordering, a composition's geometry, real
/// and complex dtypes, and a NaN operand under `alpha = 0`; warm calls
/// transfer nothing and submit as many kernels at every member count.
#[test]
#[ignore = "requires a real CUDA device"]
fn contract_into_applies_every_dest_mode_per_member_on_device() {
    let _serial = crate::counting_alloc::serial();
    fn check<R: DeviceRule, D: DevicePayload>(
        engine: &mut CpuEngine,
        cuda: &mut CudaEngine,
        case: &Case<R, D>,
        modes: &[(D, D)],
    ) {
        let nan = D::entry(f64::NAN, f64::NAN);
        let zero_alpha: Vec<_> = modes
            .iter()
            .filter(|(alpha, _)| *alpha == D::entry(0.0, 0.0))
            .copied()
            .collect();
        let per_count = [1, 3].map(|count| {
            let (lhs, rhs): (Vec<_>, Vec<_>) = (0..count)
                .map(|i| case.rescaled(engine, 0, i))
                .map(|member| (member.lhs, member.rhs))
                .unzip();
            let submissions = assert_dest_modes_on_device(
                engine,
                cuda,
                case.name,
                &lhs,
                &rhs,
                case.spec(),
                modes,
            );
            let poisoned: Vec<_> = lhs.iter().map(|t| t.scale(engine, nan).unwrap()).collect();
            assert_dest_modes_on_device(
                engine,
                cuda,
                case.name,
                &poisoned,
                &rhs,
                case.spec(),
                &zero_alpha,
            );
            submissions
        });
        assert_eq!(
            per_count[0], per_count[1],
            "{}: warm submissions per mode at B = 1 and B = 3",
            case.name
        );
    }
    fn run<D: DevicePayload>(cuda: &mut CudaEngine, modes: &[(D, D)]) {
        let engine = &mut CpuEngine::serial();
        for case in u1_inactive_cases::<D>(engine) {
            check(engine, cuda, &case, modes);
        }
        let su2 = su2_reordered::<D>(engine);
        check(engine, cuda, &su2, modes);
        let v = u1(&[(0, 2), (1, 2)]);
        let w = u1(&[(0, 1), (1, 3)]);
        let compose = Case {
            name: "U(1) composition",
            lhs: TensorMap::from_subblock_fn(engine, [&v, &v], [&w], fill(301)).unwrap(),
            rhs: TensorMap::from_subblock_fn(engine, [&w], [&v], fill(302)).unwrap(),
            lhs_axes: vec![2],
            rhs_axes: vec![0],
            output_axes: vec![0, 1, 2],
            dense: false,
        };
        check(engine, cuda, &compose, modes);
    }
    let cuda = &mut crate::common::cuda_engine();
    run::<f64>(
        cuda,
        &[
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.5, 2.0),
            (2.5, -0.5),
            (0.75, 0.0),
            (0.0, 0.5),
            (0.0, 1.0),
            (0.0, 0.0),
        ],
    );
    let c = Complex64::new;
    run::<Complex64>(
        cuda,
        &[
            (c(1.0, 0.0), c(0.0, 0.0)),
            (c(1.0, 0.0), c(1.0, 0.0)),
            (c(0.5, -1.25), c(-0.75, 0.5)),
            (c(-1.0, 0.0), c(0.0, 1.0)),
            (c(0.0, 0.0), c(0.25, 0.5)),
        ],
    );
}

/// The Host-storage empty-product accumulation of `engine_ownership.rs` with
/// a CUDA engine: no GEMM runs and every destination block is kept, yet the
/// call refuses the engine before any write.
#[test]
#[ignore = "requires a real CUDA device"]
fn stacked_host_empty_product_accumulate_refuses_a_cuda_engine() {
    let good = &mut symtn::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let (q0, q1) = (u1(&[(0, 2)]), u1(&[(1, 2)]));
    let a: TensorMap<_, f64> = TensorMap::rand_with_seed(good, [&q0], [&q1], 7).unwrap();
    let b: TensorMap<_, f64> = TensorMap::rand_with_seed(good, [&q1], [&q0], 8).unwrap();
    assert_eq!((a.subblock_count(), b.subblock_count()), (0, 0));
    let lhs = StackedTensorMap::pack(&[&a, &a]).unwrap();
    let rhs = StackedTensorMap::pack(&[&b, &b]).unwrap();
    let spec = symtn::ContractSpec::new(&[1], &[0], &[0], &[1]);
    let member = TensorMap::<_, f64>::rand_with_seed(good, [&q0], [&q0], 9).unwrap();
    let mut dst = StackedTensorMap::pack(&[&member, &member]).unwrap();
    let before = member.dense_data().unwrap().to_vec();
    assert!(lhs
        .contract_into(cuda, &rhs, spec, Dest::accumulate(&mut dst))
        .is_err());
    for i in 0..2 {
        assert_eq!(dst.member(good, i).unwrap().dense_data().unwrap(), before);
    }
}
