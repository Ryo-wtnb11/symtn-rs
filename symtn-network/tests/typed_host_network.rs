//! Typed Host network contraction through `Network::contract`:
//! provider and dtype matrix, high-rank and permuted outputs, `conj`
//! operands, rejections, and the typed workspace pools of the plan cache.

use std::sync::Arc;
use symtn::typed::ContractSpec;
use symtn::typed::Engine;

use symtn::sector::{
    charge, FermionParityFusionRule, FermionParityIrrep, ProductSector, U1FusionRule, U1Irrep,
};
use symtn::sector::{
    CheckedFusionAlgebra, MultiplicityFreeAdmissionMode, MultiplicityFreeRigidSymbols, SectorCodec,
    TypedSectorAdmission,
};
use symtn::typed::FusionAlgebraError;
use symtn::typed::{Complex64, Error, TensorScalar};
use symtn::typed::{GradedSpace, Runtime, TensorMap};
use symtn_network::plan_cache;

use crate::network_support;
use network_support::{conj, net, op};

use crate::braiding_probe;

use crate::numerics;

use crate::legs::{su2_leg_2_2_1, u1_leg_2_3_2};

fn assert_close(lhs: &[f64], rhs: &[f64], tol: f64) {
    assert_eq!(lhs.len(), rhs.len(), "data lengths differ");
    for (index, (a, b)) in lhs.iter().zip(rhs).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
            "element {index} differs: {a} vs {b}"
        );
    }
}

fn assert_pair<R, D>(engine: &mut dyn Engine, a: &TensorMap<R, D>, b: &TensorMap<R, D>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
    D: TensorScalar + Send + Sync + numerics::Numeric + 'static,
{
    // The cached plan may group the contraction differently from the direct call,
    // so the payloads agree under the tolerance rule; the contracted length is
    // bounded by the weighted dimension of the shared leg.
    let terms = a.domain()[0].dim().unwrap().ceil() as usize;
    let actual = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[a, b])
        .unwrap();
    let expected = a
        .contract(engine, b, ContractSpec::new(&[1], &[0], &[0], &[1]))
        .unwrap();
    numerics::assert_slices_close(
        "cached vs direct contract",
        actual.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        terms,
    );
}

fn assert_pair_case<R, D>(
    engine: &mut dyn Engine,
    runtime: &Runtime,
    space: &GradedSpace<R>,
    seed: u64,
) where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
    D: TensorScalar + Send + Sync + numerics::Numeric + 'static,
{
    let lhs = TensorMap::<R, D>::rand_with_seed(engine, runtime, [space], [space], seed).unwrap();
    let rhs =
        TensorMap::<R, D>::rand_with_seed(engine, runtime, [space], [space], seed + 1).unwrap();
    assert_pair(engine, &lhs, &rhs);
}

#[test]
fn typed_host_network_provider_dtype_matrix_matches_direct_contract() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let u1 = u1_leg_2_3_2();
    assert_pair_case::<_, f64>(engine, &runtime, &u1, 750_100);
    assert_pair_case::<_, Complex64>(engine, &runtime, &u1, 750_102);

    let su2 = su2_leg_2_2_1();
    assert_pair_case::<_, f64>(engine, &runtime, &su2, 750_110);
    assert_pair_case::<_, Complex64>(engine, &runtime, &su2, 750_112);

    let fz2 = GradedSpace::new(
        FermionParityFusionRule,
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .unwrap();
    assert_pair_case::<_, f64>(engine, &runtime, &fz2, 750_120);
    assert_pair_case::<_, Complex64>(engine, &runtime, &fz2, 750_122);

    let product = GradedSpace::new(
        symtn_core::ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap(),
        [
            (
                ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(0).unwrap()),
                2,
            ),
            (
                ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(0).unwrap()),
                1,
            ),
        ],
    )
    .unwrap();
    assert_pair_case::<_, f64>(engine, &runtime, &product, 750_130);
    assert_pair_case::<_, Complex64>(engine, &runtime, &product, 750_132);

    assert_eq!(
        plan_cache::stats().entries,
        1,
        "one structural topology is shared"
    );
    let workspaces = plan_cache::workspace_stats(engine);
    assert_eq!(
        (workspaces.workspaces_created, workspaces.idle_workspaces),
        (8, 8),
        "the engine keeps one downcast-safe workspace per (provider, dtype)"
    );
}

#[test]
fn typed_workspaces_are_kept_per_payload_type_and_reused() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let u1 = u1_leg_2_3_2();
    assert_pair_case::<_, f64>(engine, &runtime, &u1, 750_200);
    assert_pair_case::<_, Complex64>(engine, &runtime, &u1, 750_202);

    let su2 = su2_leg_2_2_1();
    assert_pair_case::<_, f64>(engine, &runtime, &su2, 750_210);

    // A later visit of the first payload type reuses its own workspace,
    // whatever ran in between.
    assert_pair_case::<_, f64>(engine, &runtime, &u1, 750_230);

    assert_eq!(plan_cache::stats().entries, 1);
    let workspaces = plan_cache::workspace_stats(engine);
    assert_eq!(
        (
            workspaces.workspaces_created,
            workspaces.workspace_reuses,
            workspaces.idle_workspaces
        ),
        (3, 1, 3)
    );
}

fn assert_high_rank_pairwise<R>(engine: &mut dyn Engine, runtime: &Runtime, space: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
{
    let lhs =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space, space], [space, space], 101)
            .unwrap();
    let rhs =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space, space], [space, space], 102)
            .unwrap();
    let actual = net(
        &[op(&["i", "j"], &["k", "l"]), op(&["k", "l"], &["m", "n"])],
        &["i", "j"],
        &["m", "n"],
    )
    .contract(engine, &[&lhs, &rhs])
    .unwrap();
    let expected = lhs
        .contract(
            engine,
            &rhs,
            ContractSpec::new(&[2, 3], &[0, 1], &[0, 1], &[2, 3]),
        )
        .unwrap();
    assert_close(
        actual.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        1e-12,
    );
    assert_eq!(actual.codomain_rank(), 2);
    assert_eq!(actual.domain_rank(), 2);
}

#[test]
fn pairwise_network_matches_direct_high_rank_contract() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_high_rank_pairwise(engine, &runtime, &u1_leg_2_3_2());
    assert_high_rank_pairwise(engine, &runtime, &su2_leg_2_2_1());
}

fn assert_permuted_output<R>(engine: &mut dyn Engine, runtime: &Runtime, space: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
{
    let lhs =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space, space], [space, space], 111)
            .unwrap();
    let rhs =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space, space], [space, space], 112)
            .unwrap();
    let actual = net(
        &[op(&["i", "j"], &["k", "l"]), op(&["k", "l"], &["m", "n"])],
        &["j", "i"],
        &["m", "n"],
    )
    .contract(engine, &[&lhs, &rhs])
    .unwrap();
    let expected = lhs
        .contract(
            engine,
            &rhs,
            ContractSpec::new(&[2, 3], &[0, 1], &[1, 0], &[2, 3]),
        )
        .unwrap();
    assert_close(
        actual.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        1e-12,
    );
}

#[test]
fn permuted_output_labels_match_ordered_contract() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_permuted_output(engine, &runtime, &u1_leg_2_3_2());
    assert_permuted_output(engine, &runtime, &su2_leg_2_2_1());
}

fn assert_single_permute<R>(engine: &mut dyn Engine, runtime: &Runtime, space: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
{
    let tensor =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space], [space], 121).unwrap();
    let actual = net(&[op(&["i"], &["j"])], &["j"], &["i"])
        .contract(engine, &[&tensor])
        .unwrap();
    let expected = tensor.permute(engine, &[1], &[0]).unwrap();
    assert_close(
        actual.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        1e-12,
    );
}

#[test]
fn single_tensor_network_is_a_permute() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_single_permute(engine, &runtime, &u1_leg_2_3_2());
    assert_single_permute(engine, &runtime, &su2_leg_2_2_1());
}

fn assert_conj_norm<R>(engine: &mut dyn Engine, runtime: &Runtime, space: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
{
    let tensor =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space, space], [space, space], 131)
            .unwrap();
    let actual = net(
        &[
            conj(op(&["i", "j"], &["k", "l"])),
            op(&["i", "j"], &["k", "l"]),
        ],
        &[],
        &[],
    )
    .contract(engine, &[&tensor, &tensor])
    .unwrap()
    .scalar(engine)
    .unwrap();
    let norm = tensor.norm(engine).unwrap();
    assert!((actual - norm * norm).abs() <= 1e-10 * (1.0 + norm * norm));
}

#[test]
fn scalar_output_with_conj_matches_norm_squared() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_conj_norm(engine, &runtime, &u1_leg_2_3_2());
    assert_conj_norm(engine, &runtime, &su2_leg_2_2_1());
}

fn assert_three_tensor_chain<R>(engine: &mut dyn Engine, runtime: &Runtime, space: &GradedSpace<R>)
where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + Send,
{
    let psi =
        TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space], [space, space], 141).unwrap();
    let h = TensorMap::<R, f64>::rand_with_seed(engine, runtime, [space], [space], 142).unwrap();
    let actual = net(
        &[
            conj(op(&["p"], &["l", "r"])),
            op(&["p"], &["q"]),
            op(&["q"], &["l", "r"]),
        ],
        &[],
        &[],
    )
    .contract(engine, &[&psi, &h, &psi])
    .unwrap()
    .scalar(engine)
    .unwrap();
    let h_psi = h
        .contract(engine, &psi, ContractSpec::new(&[1], &[0], &[0], &[1, 2]))
        .unwrap();
    let manual = psi
        .adjoint(engine)
        .unwrap()
        .contract(
            engine,
            &h_psi,
            ContractSpec::new(&[2, 0, 1], &[0, 1, 2], &[], &[]),
        )
        .unwrap()
        .scalar(engine)
        .unwrap();
    assert!((actual - manual).abs() <= 1e-10 * (1.0 + manual.abs()));
}

#[test]
fn three_tensor_chain_with_conj_matches_manual_contraction() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_three_tensor_chain(engine, &runtime, &u1_leg_2_3_2());
    assert_three_tensor_chain(engine, &runtime, &su2_leg_2_2_1());
}

#[test]
fn wrong_input_codomain_split_is_rejected() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let space = u1_leg_2_3_2();
    let lhs =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&space], [&space], 161)
            .unwrap();
    let rhs =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&space], [&space], 162)
            .unwrap();
    let result = net(&[op(&["i", "j"], &[]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&lhs, &rhs]);
    assert!(
        matches!(result, Err(Error::InvalidArgument(message)) if message.contains("operand 0 puts"))
    );
}

/// Operands of two Runtimes are refused with the typed `RuntimeMismatch`
/// every other facade operation returns, both by the eager preflight and by
/// a plan executed on operands it was not planned with.
#[test]
fn operands_of_different_runtimes_are_a_runtime_mismatch() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let other = Runtime::new();
    let space = u1_leg_2_3_2();
    let lhs =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&space], [&space], 165)
            .unwrap();
    let rhs =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&space], [&space], 166)
            .unwrap();
    let foreign =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &other, [&space], [&space], 167)
            .unwrap();
    let network = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"]);
    assert!(matches!(
        network.contract(engine, &[&lhs, &foreign]),
        Err(Error::RuntimeMismatch)
    ));
    let planned = network
        .plan(&[&lhs, &rhs], &symtn_network::GreedyDenseOptimizer)
        .unwrap();
    assert!(matches!(
        planned.execute(engine, &[&lhs, &foreign], &mut Default::default()),
        Err(Error::RuntimeMismatch)
    ));
}

#[test]
fn contracted_leg_degeneracy_mismatch_spells_out_both_legs() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let lhs_space = GradedSpace::new(
        Arc::clone(&provider),
        [(charge(-1), 2), (charge(0), 3), (charge(1), 2)],
    )
    .unwrap();
    let rhs_space =
        GradedSpace::new(provider, [(charge(-1), 2), (charge(0), 4), (charge(1), 2)]).unwrap();
    let lhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&lhs_space],
        [&lhs_space],
        163,
    )
    .unwrap();
    let rhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&rhs_space],
        [&rhs_space],
        164,
    )
    .unwrap();
    let message = net(&[op(&["i"], &["j"]), op(&["j"], &["k"])], &["i"], &["k"])
        .contract(engine, &[&lhs, &rhs])
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("space mismatch for contracted label `j`"),
        "{message}"
    );
    assert!(message.contains("operand 0 leg 1"), "{message}");
    assert!(message.contains("operand 1 leg 0"), "{message}");
}

/// The Host `Network::contract` pairwise step is the typed `contract`, so a
/// non-symmetric (unbraided or anyonic) rule is rejected with its one error
/// even for the canonical, crossing-free network, which is exactly `compose`
/// (still admitted).
fn assert_host_network_contraction_rejects_non_symmetric<const ANYONIC: bool>(
    engine: &mut dyn Engine,
) {
    let runtime = Runtime::new();
    let leg = GradedSpace::new(
        braiding_probe::RealBraidingProbe::<ANYONIC>,
        [(braiding_probe::ProbeSector, 2)],
    )
    .unwrap();
    let lhs =
        TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&leg], [&leg], 1_372_000).unwrap();
    let rhs =
        TensorMap::<_, f64>::rand_with_seed(engine, &runtime, [&leg], [&leg], 1_372_001).unwrap();
    let error = net(&[op(&["a"], &["k"]), op(&["k"], &["b"])], &["a"], &["b"])
        .contract(engine, &[&lhs, &rhs])
        .unwrap_err();
    assert!(
        matches!(
            &error,
            Error::Operation(operation)
                if matches!(
                    **operation,
                    symtn::typed::OperationError::UnsupportedContractionBraiding {
                        operation: symtn::typed::BraidingOp::Contraction,
                        style,
                    } if !style.is_symmetric()
                )
        ),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        lhs.contract(engine, &rhs, ContractSpec::new(&[1], &[0], &[0], &[1]))
            .unwrap_err()
            .to_string()
    );
    assert!(lhs.compose(engine, &rhs).is_ok());
}

#[test]
fn host_network_contraction_requires_symmetric_braiding() {
    let _cache = crate::plan_cache_serial();
    let engine = &mut symtn::typed::CpuEngine::serial();
    assert_host_network_contraction_rejects_non_symmetric::<false>(engine);
    assert_host_network_contraction_rejects_non_symmetric::<true>(engine);
}

#[test]
fn network_contract_agrees_across_engine_widths() {
    let _cache = crate::plan_cache_serial();
    // A three-tensor chain on legs whose sectors have different degeneracies:
    // each pairwise step has several unequal blocks for the scheduler to split.
    let runtime = Runtime::new();
    let leg = u1_leg_2_3_2();
    let make = |seed| {
        TensorMap::<_, f64>::rand_with_seed(
            &mut symtn::typed::CpuEngine::serial(),
            &runtime,
            [&leg],
            [&leg],
            seed,
        )
        .unwrap()
    };
    let (a, b, c) = (make(750_200), make(750_201), make(750_202));
    let network = net(
        &[op(&["i"], &["j"]), op(&["j"], &["k"]), op(&["k"], &["l"])],
        &["i"],
        &["l"],
    );
    let serial = network
        .contract(&mut symtn::typed::CpuEngine::serial(), &[&a, &b, &c])
        .unwrap();
    let pool = symtn::typed::Pool::builder().threads(4).build().unwrap();
    let wide = network
        .contract(&mut symtn::typed::CpuEngine::new(pool), &[&a, &b, &c])
        .unwrap();
    let terms = leg.dim().unwrap().ceil() as usize;
    numerics::assert_slices_close(
        "width 4 vs 1",
        wide.dense_data().unwrap(),
        serial.dense_data().unwrap(),
        terms * terms,
    );
}
