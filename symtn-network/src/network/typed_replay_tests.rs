use std::sync::Arc;

use symtn::expert::SectorLeg;
use symtn::sector::FusionRule;
#[cfg(feature = "cuda")]
use symtn::sector::ProductSector;
use symtn::sector::{
    FermionParityFusionRule, FermionParityIrrep, U1FusionRule, U1Irrep, ZNFusionRule,
};
use symtn::typed::Complex64;
use symtn::typed::{GradedSpace, SectorSpectrum, TensorMap, TensorScalar};

use super::*;
use crate::optimizer::ContractionStep;
use crate::{plan_cache_stats, GreedyDenseOptimizer, Optimizer};

/// The sliced path of [`PlannedNetwork::execute`] with its measured stats.
fn execute_sliced<R, D>(
    engine: &mut dyn symtn::typed::Engine,
    planned: &PlannedNetwork,
    tensors: &[&TensorMap<R, D>],
    payload_ceiling: usize,
) -> std::result::Result<(TensorMap<R, D>, SymmetricSliceStats), FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar + Send + Sync + 'static,
{
    let mut workspace = NetworkExecutionWorkspace::with_payload_ceiling(payload_ceiling);
    let result = planned.execute(engine, tensors, &mut workspace)?;
    Ok((result, workspace.last_slice_stats().expect("a sliced plan")))
}

/// A sliced plan over hand-built slices, which no public planner produces.
fn hand_sliced<R, D>(
    network: &Network,
    tensors: &[&TensorMap<R, D>],
    plan: ContractionPlan,
    slices: SymmetricSlicePlan,
) -> PlannedNetwork
where
    R: TypedSectorAdmission,
    R::Mode: NetworkModeDispatch<R, D>,
    D: TensorScalar,
{
    let mut planned = network.plan_with(tensors, plan.clone()).unwrap();
    planned.sliced = Some(Box::new(SlicedExecution {
        network: network.copy_topology(),
        plan: SymmetricSlicedPlan::new(plan, slices),
    }));
    planned
}

fn label(name: &str) -> TemporaryLabel {
    TemporaryLabel::from(name)
}

#[expect(
    clippy::type_complexity,
    reason = "the test fixture returns the three network inputs and its independent oracle"
)]
fn rank_four_orientation_inputs<D>(
    engine: &mut dyn symtn::typed::Engine,
    runtime: &Runtime,
    provider: &Arc<U1FusionRule>,
    dimensions: [usize; 6],
    bias: f64,
    value: fn(f64, f64) -> D,
) -> (
    TensorMap<U1FusionRule, D>,
    TensorMap<U1FusionRule, D>,
    TensorMap<U1FusionRule, D>,
    TensorMap<U1FusionRule, D>,
)
where
    D: TensorScalar + Copy + std::ops::Add<Output = D> + std::ops::Mul<Output = D>,
{
    let [a_dim, f_dim, c_dim, b_dim, d_dim, e_dim] = dimensions;
    let make_space = |degeneracy| {
        GradedSpace::try_new(
            Arc::clone(provider),
            [(U1Irrep::new(0).unwrap(), degeneracy)],
        )
        .unwrap()
    };
    let a = make_space(a_dim);
    let f = make_space(f_dim);
    let c = make_space(c_dim);
    let b = make_space(b_dim);
    let d = make_space(d_dim);
    let e = make_space(e_dim);
    let a_dual = a.dual().unwrap();
    let f_dual = f.dual().unwrap();
    let e_dual = e.dual().unwrap();
    let x = TensorMap::from_subblock_fn(engine, runtime, [&a, &f], [&c], |_, ijk| {
        value(
            1.0 + bias + ijk[0] as f64 + 2.0 * ijk[1] as f64 + 3.0 * ijk[2] as f64,
            1.0 + ijk[0] as f64 + ijk[2] as f64,
        )
    })
    .unwrap();
    let y = TensorMap::from_subblock_fn(engine, runtime, [&c], [&b, &d], |_, ijk| {
        value(
            2.0 + 2.0 * bias + 2.0 * ijk[0] as f64 + 3.0 * ijk[1] as f64 + 5.0 * ijk[2] as f64,
            2.0 + ijk[0] as f64 + 2.0 * ijk[1] as f64 + ijk[2] as f64,
        )
    })
    .unwrap();
    let z =
        TensorMap::from_subblock_fn(engine, runtime, [&a_dual, &f_dual, &d], [&e], |_, ijkl| {
            value(
                3.0 + 3.0 * bias
                    + 2.0 * ijkl[0] as f64
                    + 3.0 * ijkl[1] as f64
                    + 5.0 * ijkl[2] as f64
                    + 7.0 * ijkl[3] as f64,
                3.0 + ijkl[0] as f64 + ijkl[1] as f64 + ijkl[2] as f64 + 2.0 * ijkl[3] as f64,
            )
        })
        .unwrap();
    let expected = TensorMap::from_subblock_fn(engine, runtime, [&e_dual], [&b], |_, eb| {
        let mut sum = value(0.0, 0.0);
        for ai in 0..a_dim {
            for fi in 0..f_dim {
                for ci in 0..c_dim {
                    for di in 0..d_dim {
                        let x = value(
                            1.0 + bias + ai as f64 + 2.0 * fi as f64 + 3.0 * ci as f64,
                            1.0 + ai as f64 + ci as f64,
                        );
                        let y = value(
                            2.0 + 2.0 * bias
                                + 2.0 * ci as f64
                                + 3.0 * eb[1] as f64
                                + 5.0 * di as f64,
                            2.0 + ci as f64 + 2.0 * eb[1] as f64 + di as f64,
                        );
                        let z = value(
                            3.0 + 3.0 * bias
                                + 2.0 * ai as f64
                                + 3.0 * fi as f64
                                + 5.0 * di as f64
                                + 7.0 * eb[0] as f64,
                            3.0 + ai as f64 + fi as f64 + di as f64 + 2.0 * eb[0] as f64,
                        );
                        sum = sum + x * y * z;
                    }
                }
            }
        }
        sum
    })
    .unwrap();
    (x, y, z, expected)
}

fn rank_four_orientation_network() -> Network {
    Network::new(
        vec![
            vec![label("a"), label("f"), label("c")],
            vec![label("c"), label("b"), label("d")],
            vec![label("a"), label("f"), label("d"), label("e")],
        ],
        vec![false; 3],
        vec![2, 1, 3],
        vec![label("e"), label("b")],
        Some(1),
    )
    .unwrap()
}

fn assert_rank_four_orientation_replay<D>(
    engine: &mut dyn symtn::typed::Engine,
    runtime: &Runtime,
    provider: &Arc<U1FusionRule>,
    make: fn(f64, f64) -> D,
) where
    D: TensorScalar
        + Copy
        + std::ops::Add<Output = D>
        + std::ops::Mul<Output = D>
        + PartialEq
        + std::fmt::Debug,
{
    let first =
        rank_four_orientation_inputs(engine, runtime, provider, [2, 2, 3, 2, 3, 5], 0.0, make);
    let second =
        rank_four_orientation_inputs(engine, runtime, provider, [3, 3, 4, 3, 4, 7], 7.0, make);
    let returned =
        rank_four_orientation_inputs(engine, runtime, provider, [2, 2, 3, 2, 3, 5], 11.0, make);
    assert_eq!(first.3.codomain(), returned.3.codomain());
    assert_eq!(first.3.domain(), returned.3.domain());
    assert_ne!(
        first.3.dense_data().unwrap(),
        returned.3.dense_data().unwrap()
    );

    let network = rank_four_orientation_network();
    let first_refs = [&first.0, &first.1, &first.2];
    let planned = network.plan(&first_refs, &GreedyDenseOptimizer).unwrap();
    assert_eq!(
        (
            planned.plan().steps()[0].lhs(),
            planned.plan().steps()[0].rhs()
        ),
        (TensorId::new(0), TensorId::new(1))
    );
    assert_eq!(
        (
            &planned.schedule.steps[0].codomain[..],
            &planned.schedule.steps[0].domain[..]
        ),
        (&[2][..], &[0, 1, 3][..])
    );

    let cached = Network::new(
        [
            vec!["a", "f", "c"],
            vec!["c", "b", "d"],
            vec!["a", "f", "d", "e"],
        ],
        [false; 3],
        [2, 1, 3],
        ["e", "b"],
        Some(1),
    )
    .unwrap();
    let execute = |engine: &mut dyn symtn::typed::Engine, x, y, z| {
        cached.contract(engine, &[x, y, z]).unwrap()
    };
    for (x, y, z, expected) in [
        (&first.0, &first.1, &first.2, &first.3),
        (&second.0, &second.1, &second.2, &second.3),
        (&returned.0, &returned.1, &returned.2, &returned.3),
    ] {
        let actual = execute(engine, x, y, z);
        assert_eq!(actual.codomain(), expected.codomain());
        assert_eq!(actual.domain(), expected.domain());
        assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());

        let refs = [x, y, z];
        let fresh = network
            .plan(&refs, &GreedyDenseOptimizer)
            .unwrap()
            .execute(engine, &refs, &mut Default::default())
            .unwrap();
        assert_eq!(fresh.codomain(), expected.codomain());
        assert_eq!(fresh.domain(), expected.domain());
        assert_eq!(fresh.dense_data().unwrap(), expected.dense_data().unwrap());
    }
    let stats = plan_cache_stats(runtime);
    assert_eq!(
        (stats.misses, stats.hits, stats.replans, stats.entries),
        (1, 2, 0, 1)
    );
    assert_eq!((stats.workspaces_created, stats.workspace_reuses), (1, 2));
}

fn intermediate_payload_snapshot_calls<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    let recording = crate::probe::record();
    let result = operation();
    (
        result,
        recording.get(crate::probe::Event::IntermediatePayloadSnapshot),
    )
}

#[test]
fn ordinary_workspace_replay_skips_payload_meter_snapshots() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let bond =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let mut make = |shift| {
        TensorMap::from_subblock_fn(engine, &runtime, [&bond], [&bond], move |_, indices| {
            shift + indices[0] as f64 + 2.0 * indices[1] as f64
        })
        .unwrap()
    };
    let tensors = [make(1.0), make(2.0), make(3.0)];
    let network = Network::new(
        vec![
            vec![label("a"), label("x")],
            vec![label("x"), label("y")],
            vec![label("y"), label("c")],
        ],
        vec![false; 3],
        vec![1; 3],
        vec![label("a"), label("c")],
        Some(1),
    )
    .unwrap();
    let refs = tensors.iter().collect::<Vec<_>>();
    let planned = network.plan(&refs, &GreedyDenseOptimizer).unwrap();
    assert!(planned.schedule.steps.len() > 1);
    let mut workspace = NetworkExecutionWorkspace::default();

    let steps = crate::probe::record();
    let (cold, cold_calls) = intermediate_payload_snapshot_calls(|| {
        planned.execute(engine, &refs, &mut workspace).unwrap()
    });
    let (warm, warm_calls) = intermediate_payload_snapshot_calls(|| {
        planned.execute(engine, &refs, &mut workspace).unwrap()
    });

    // The step probe fires on the CPU path too, so the device rejection
    // tests' zero-step assertions are not vacuous.
    assert!(steps.get(crate::probe::Event::ContractStep) > 0);
    assert_eq!(cold_calls, 0);
    assert_eq!(warm_calls, 0);
    assert_eq!(cold.dense_data().unwrap(), &[109.0, 160.0, 169.0, 248.0]);
    assert_eq!(warm.dense_data().unwrap(), &[109.0, 160.0, 169.0, 248.0]);
}

#[test]
fn symmetric_slice_binding_checks_adjoint_orientation_leg_and_rule() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let codomain =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(2).unwrap(), 1)]).unwrap();
    let domain = GradedSpace::try_new(provider, [(U1Irrep::new(-1).unwrap(), 2)]).unwrap();
    let tensor = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&codomain],
        [&domain],
        10_280,
    )
    .unwrap();
    let written = vec![label("p"), label("x")];
    let effective = vec![label("x"), label("p")];
    let network = Network::new(
        vec![written],
        vec![true],
        vec![1],
        effective.clone(),
        Some(1),
    )
    .unwrap();
    let ir = NetworkIR::from_labels(vec![effective.clone()], effective.clone()).unwrap();
    let order = ContractionPlan::from_steps(&ir, Vec::new()).unwrap();
    let cost = DenseCostModel::from_network(&ir, &[DenseTensorInfo::new(vec![2, 1])]).unwrap();
    let dense = SlicedPlan::new(
        order,
        crate::slice_plan_for(
            &ir,
            &ContractionPlan::from_steps(&ir, Vec::new()).unwrap(),
            &cost,
            &[label("x")],
        ),
    );
    let valid = network.plan(&[&tensor], &dense).unwrap();
    network
        .bind_symmetric_sliced_plan(&[&tensor], valid.sliced_execution().plan.clone())
        .unwrap();

    let index = &valid.slices().unwrap().indices()[0];
    assert_eq!(
        index.authority_leg().sectors(),
        &[U1Irrep::new(-1).unwrap().into()]
    );
    assert!(!index.authority_leg().is_dual());
    let forged_leg = SectorLeg::new(index.authority_leg().iter(), true);
    let forged = SymmetricSlicePlan::try_new(
        &ir,
        U1FusionRule.rule_identity(),
        vec![SymmetricSliceSpec::new(
            label("x"),
            index.authority(),
            forged_leg,
            index.pieces().to_vec(),
        )],
    )
    .unwrap();
    assert!(matches!(
        network.bind_symmetric_sliced_plan(
            &[&tensor],
            SymmetricSlicedPlan::new(valid.plan().clone(), forged)
        ),
        Err(SymmetricSliceLowerError::AuthorityLegMismatch { .. })
    ));

    let wrong_rule = SymmetricSlicePlan::try_new(
        &ir,
        ZNFusionRule::new(2).unwrap().rule_identity(),
        vec![SymmetricSliceSpec::new(
            label("x"),
            index.authority(),
            index.authority_leg().clone(),
            index.pieces().to_vec(),
        )],
    )
    .unwrap();
    assert!(matches!(
        network.bind_symmetric_sliced_plan(
            &[&tensor],
            SymmetricSlicedPlan::new(valid.plan().clone(), wrong_rule)
        ),
        Err(SymmetricSliceLowerError::RuleMismatch { .. })
    ));
}

// The sliced-vs-unsliced tests below use small-integer payloads under
// abelian and fermion-parity rules (every coefficient is +-1), so each
// partial sum is an exactly representable integer and every accumulation
// order gives the same bits. Exact equality there checks slice
// selection and scatter without freezing an order.
#[test]
fn internal_symmetric_slices_match_unsliced_multisector_and_meter_cold_warm() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let bond = GradedSpace::try_new(
        provider,
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let mut make = |shift| {
        TensorMap::from_subblock_fn(engine, &runtime, [&bond], [&bond], move |trees, indices| {
            shift
                + trees.codomain_uncoupled()[0].charge() as f64
                + indices[0] as f64
                + 2.0 * indices[1] as f64
        })
        .unwrap()
    };
    let a = make(1.0);
    let b = make(2.0);
    let c = make(3.0);
    let inputs = vec![
        vec![label("a"), label("x")],
        vec![label("x"), label("y")],
        vec![label("y"), label("c")],
    ];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 3],
        vec![1; 3],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&a, &b, &c];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![4, 4]),
            DenseTensorInfo::new(vec![4, 4]),
            DenseTensorInfo::new(vec![4, 4]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("x"), label("y")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    assert_eq!(sliced.slices().unwrap().nslices(), 16);

    let ((cold, cold_stats), snapshot_calls) = intermediate_payload_snapshot_calls(|| {
        execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap()
    });
    assert!(snapshot_calls > 0);
    let (warm, warm_stats) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    for actual in [&cold, &warm] {
        assert_eq!(actual.subblock_count(), expected.subblock_count());
        for index in 0..actual.subblock_count() {
            assert_eq!(
                actual.subblock(index).unwrap(),
                expected.subblock(index).unwrap()
            );
        }
        assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    }
    assert_eq!(cold_stats, warm_stats);
    assert!(cold_stats.peak_total_bytes() > 0);
    assert_eq!(
        cold_stats.peak_total_bytes(),
        cold_stats
            .destination_bytes()
            .checked_add(cold_stats.peak_workspace_bytes())
            .unwrap()
    );
    assert!(cold_stats.peak_workspace_bytes() > 0);
    execute_sliced(engine, &sliced, &tensors, cold_stats.peak_total_bytes()).unwrap();
    assert!(matches!(
        execute_sliced(engine, &sliced, &tensors, cold_stats.peak_total_bytes() - 1),
        Err(Error::WorkspaceLimitExceeded { .. })
    ));

    let mut saw_late_limit = false;
    for ceiling in 0..cold_stats.peak_total_bytes() {
        let jobs = crate::probe::record();
        if matches!(
            execute_sliced(engine, &sliced, &tensors, ceiling),
            Err(Error::WorkspaceLimitExceeded { .. })
        ) && jobs.get(crate::probe::Event::SliceJobCompleted) > 0
        {
            saw_late_limit = true;
            break;
        }
    }
    assert!(
        saw_late_limit,
        "fixture must reject after a completed partial"
    );
}

#[test]
fn output_and_mixed_slices_scatter_by_output_position() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let leg = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 3)]).unwrap();
    let lhs = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, ij| {
        (1 + ij[0] + 3 * ij[1]) as f64
    })
    .unwrap();
    let rhs = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, ij| {
        (2 + 2 * ij[0] + ij[1]) as f64
    })
    .unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    // Canonical slice-label order is a,c,x, while final logical output
    // order is c,a. A positional zip would scatter into the wrong axes.
    let output = vec![label("c"), label("a")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 2],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&lhs, &rhs];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![3, 3]),
            DenseTensorInfo::new(vec![3, 3]),
        ],
    )
    .unwrap();

    for sliced_labels in [vec![label("a")], vec![label("a"), label("c"), label("x")]] {
        let dense = SlicedPlan::new(
            planned.plan().clone(),
            crate::slice_plan_for(&ir, planned.plan(), &cost, &sliced_labels),
        );
        let sliced = network.plan(&tensors, &dense).unwrap();
        let (actual, stats) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
        assert_eq!(actual.codomain(), expected.codomain());
        assert_eq!(actual.domain(), expected.domain());
        assert_eq!(actual.subblock_count(), expected.subblock_count());
        for index in 0..actual.subblock_count() {
            assert_eq!(
                actual.subblock_fusion_trees(index).unwrap(),
                expected.subblock_fusion_trees(index).unwrap()
            );
            assert_eq!(
                actual.subblock(index).unwrap(),
                expected.subblock(index).unwrap()
            );
        }
        assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
        assert_eq!(
            stats.peak_total_bytes(),
            stats
                .destination_bytes()
                .checked_add(stats.peak_workspace_bytes())
                .unwrap()
        );
    }
}

#[test]
fn mixed_output_slice_keeps_structural_zero_jobs() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let leg = GradedSpace::try_new(
        provider,
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let lhs = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |trees, _| {
        1.0 + trees.codomain_uncoupled()[0].charge() as f64
    })
    .unwrap();
    let rhs = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |trees, _| {
        2.0 + trees.codomain_uncoupled()[0].charge() as f64
    })
    .unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 2],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&lhs, &rhs];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("a"), label("x")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    // Two of the four Cartesian (a,x) sector jobs have no lhs block.
    assert_eq!(sliced.slices().unwrap().nslices(), 4);
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_eq!(actual.subblock_count(), expected.subblock_count());
}

#[test]
fn greedy_output_slice_plan_executes_end_to_end() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let wide =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 6)]).unwrap();
    let unit = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 1)]).unwrap();
    let lhs = TensorMap::from_subblock_fn(engine, &runtime, [&wide], [&unit], |_, ij| {
        (1 + ij[0] + ij[1]) as f64
    })
    .unwrap();
    let middle =
        TensorMap::from_subblock_fn(engine, &runtime, [&unit], [&unit], |_, _| 2.0).unwrap();
    let rhs = TensorMap::from_subblock_fn(engine, &runtime, [&unit], [&wide], |_, ij| {
        (3 + ij[0] + ij[1]) as f64
    })
    .unwrap();
    let inputs = vec![
        vec![label("a"), label("b")],
        vec![label("b"), label("c")],
        vec![label("c"), label("d")],
    ];
    let output = vec![label("a"), label("d")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 3],
        vec![1; 3],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&lhs, &middle, &rhs];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![6, 1]),
            DenseTensorInfo::new(vec![1, 1]),
            DenseTensorInfo::new(vec![1, 6]),
        ],
    )
    .unwrap();
    let decision = crate::greedy_slice(
        &ir,
        planned.plan(),
        &cost,
        6,
        crate::SliceLabels::IncludeOutput,
    );
    assert!(decision.has_output_slices());
    assert!(decision.sliced_width() <= 6);
    let sliced = network
        .plan(&tensors, &SlicedPlan::new(planned.plan().clone(), decision))
        .unwrap();
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_eq!(actual.codomain(), expected.codomain());
    assert_eq!(actual.domain(), expected.domain());
}

#[test]
fn mixed_slice_accumulator_uses_final_contraction_authority() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let providers = [
        Arc::new(U1FusionRule),
        Arc::new(U1FusionRule),
        Arc::new(U1FusionRule),
    ];
    let legs = providers
        .iter()
        .map(|provider| {
            GradedSpace::try_new(Arc::clone(provider), [(U1Irrep::new(0).unwrap(), 2)]).unwrap()
        })
        .collect::<Vec<_>>();
    let tensors = legs
        .iter()
        .enumerate()
        .map(|(operand, leg)| {
            TensorMap::from_subblock_fn(engine, &runtime, [leg], [leg], move |_, ij| {
                (1 + operand + ij[0] + (operand + 2) * ij[1]) as f64
            })
            .unwrap()
        })
        .collect::<Vec<_>>();
    let inputs = vec![
        vec![label("a"), label("x")],
        vec![label("y"), label("c")],
        vec![label("x"), label("y")],
    ];
    let output = vec![label("c"), label("a")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 3],
        vec![1; 3],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let ir = NetworkIR::from_labels(inputs.clone(), output.clone()).unwrap();
    let order = ContractionPlan::from_steps(
        &ir,
        vec![
            ContractionStep::new(
                TensorId::new(1),
                TensorId::new(2),
                TensorId::new(3),
                0,
                vec![label("c"), label("x")],
            ),
            ContractionStep::new(
                TensorId::new(3),
                TensorId::new(0),
                TensorId::new(4),
                0,
                output.clone(),
            ),
        ],
    )
    .unwrap();
    let refs = tensors.iter().collect::<Vec<_>>();
    let planned = network.plan_with(&refs, order).unwrap();
    assert_eq!(
        planned.schedule.steps.last().unwrap().authority_input_slot,
        1
    );
    let expected = planned
        .execute(engine, &refs, &mut Default::default())
        .unwrap();
    assert!(std::ptr::eq(expected.provider(), providers[1].as_ref()));

    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("c"), label("x")]),
    );
    let sliced = network.plan(&refs, &dense).unwrap();
    let (actual, _) = execute_sliced(engine, &sliced, &refs, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert!(std::ptr::eq(actual.provider(), providers[1].as_ref()));
    assert!(!std::ptr::eq(actual.provider(), providers[0].as_ref()));
}

#[test]
fn mixed_symmetric_slice_legal_empty_returns_unsliced_zero_layout() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let open =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let empty = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 0)]).unwrap();
    let a = TensorMap::<_, f64>::zeros(engine, &runtime, [&open], [&empty]).unwrap();
    let b = TensorMap::<_, f64>::zeros(engine, &runtime, [&empty], [&open]).unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 2],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&a, &b];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let effective = typed_effective_spaces(&a, false).unwrap();
    let output_authority = ir.edge(&label("a")).unwrap().occurrences()[0];
    let output_leg = __network::network_sector_leg(&effective[output_authority.axis()]).clone();
    let output_sector = output_leg.sectors()[0];
    let authority = ir.edge(&label("x")).unwrap().occurrences()[0];
    let leg = __network::network_sector_leg(&effective[authority.axis()]).clone();
    let slices = SymmetricSlicePlan::try_new(
        &ir,
        U1FusionRule.rule_identity(),
        vec![
            SymmetricSliceSpec::new(
                label("a"),
                output_authority,
                output_leg,
                vec![
                    crate::SectorSlice::new(output_sector, crate::DegeneracyRange::new(0, 1)),
                    crate::SectorSlice::new(output_sector, crate::DegeneracyRange::new(1, 2)),
                ],
            ),
            SymmetricSliceSpec::new(label("x"), authority, leg, Vec::new()),
        ],
    )
    .unwrap();
    assert_eq!(slices.nslices(), 0);
    let (actual, stats) = execute_sliced(
        engine,
        &hand_sliced(&network, &tensors, planned.plan().clone(), slices),
        &tensors,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(actual.subblock_count(), expected.subblock_count());
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_eq!(
        stats.destination_bytes(),
        __network::network_owned_payload(&actual).unwrap().1
    );
    assert_eq!(stats.peak_workspace_bytes(), 0);
    assert_eq!(stats.peak_total_bytes(), stats.destination_bytes());
}

#[test]
fn internal_slice_maps_nonselfdual_partner_from_authority_leg() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let plus = GradedSpace::try_new(provider, [(U1Irrep::new(1).unwrap(), 2)]).unwrap();
    let a = TensorMap::from_subblock_fn(engine, &runtime, [&plus], [&plus], |_, ij| {
        (1 + ij[0] + 2 * ij[1]) as f64
    })
    .unwrap();
    let b = TensorMap::from_subblock_fn(engine, &runtime, [&plus], [&plus], |_, ij| {
        (2 + 2 * ij[0] + ij[1]) as f64
    })
    .unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 2],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&a, &b];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("x")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    let authority = &sliced.slices().unwrap().indices()[0];
    assert_eq!(
        authority.authority_leg().sectors(),
        &[U1Irrep::new(-1).unwrap().into()]
    );
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
}

#[test]
fn output_slice_scatter_uses_domain_side_nonselfdual_logical_leg() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let plus = GradedSpace::try_new(provider, [(U1Irrep::new(1).unwrap(), 3)]).unwrap();
    let tensor = TensorMap::from_subblock_fn(engine, &runtime, [&plus], [&plus], |_, ij| {
        (1 + ij[0] + 3 * ij[1]) as f64
    })
    .unwrap();
    let labels = vec![label("a"), label("b")];
    let network = Network::new(
        vec![labels.clone()],
        vec![false],
        vec![1],
        labels.clone(),
        Some(1),
    )
    .unwrap();
    let planned = network.plan(&[&tensor], &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &[&tensor], &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(vec![labels.clone()], labels).unwrap();
    let cost = DenseCostModel::from_network(&ir, &[DenseTensorInfo::new(vec![3, 3])]).unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("b")]),
    );
    let sliced = network.plan(&[&tensor], &dense).unwrap();
    let index = &sliced.slices().unwrap().indices()[0];
    assert_eq!(index.output_position(), Some(1));
    assert_eq!(
        index.authority_leg().sectors(),
        &[U1Irrep::new(-1).unwrap().into()]
    );
    let (actual, _) = execute_sliced(engine, &sliced, &[&tensor], usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_eq!(actual.codomain(), expected.codomain());
    assert_eq!(actual.domain(), expected.domain());
}

#[test]
fn zero_step_conjugated_output_slice_scatter_reads_lazy_adjoint() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let plus = U1Irrep::new(1).unwrap();
    let rows = GradedSpace::try_new(Arc::clone(&provider), [(plus, 2)]).unwrap();
    let columns = GradedSpace::try_new(provider, [(plus, 3)]).unwrap();
    let tensor = TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&columns], |_, ij| {
        Complex64::new((ij[0] + 2 * ij[1]) as f64, (1 + ij[0] + ij[1]) as f64)
    })
    .unwrap();
    let written = vec![label("p"), label("q")];
    let effective = vec![label("q"), label("p")];
    let network = Network::new(
        vec![written],
        vec![true],
        vec![1],
        effective.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&tensor];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    assert!(planned.plan().steps().is_empty());
    assert!(planned.schedule.final_permutation.is_none());

    let ir = NetworkIR::from_labels(vec![effective.clone()], effective).unwrap();
    let cost = DenseCostModel::from_network(&ir, &[DenseTensorInfo::new(vec![3, 2])]).unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("q")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    assert_eq!(
        sliced.slices().unwrap().indices()[0].output_position(),
        Some(0)
    );
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    let expected = (0..2)
        .flat_map(|column| {
            (0..3).map(move |row| {
                Complex64::new((column + 2 * row) as f64, -((1 + column + row) as f64))
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(actual.dense_data().unwrap(), expected);
}

#[test]
fn compact_input_preflight_applies_to_output_slices() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let leg = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let compact = TensorMap::<_, f64>::diagonal(
        engine,
        &runtime,
        &leg,
        [SectorSpectrum {
            sector: U1Irrep::new(0).unwrap(),
            values: vec![1.0, 1.0],
        }],
    )
    .unwrap();
    assert!(__network::network_has_compact_payload(&compact));
    let labels = vec![label("a"), label("b")];
    let network = Network::new(
        vec![labels.clone()],
        vec![false],
        vec![1],
        labels.clone(),
        Some(1),
    )
    .unwrap();
    let ir = NetworkIR::from_labels(vec![labels.clone()], labels.clone()).unwrap();
    let plan = ContractionPlan::from_steps(&ir, Vec::new()).unwrap();
    let authority = ir.edge(&label("a")).unwrap().occurrences()[0];
    let effective = typed_effective_spaces(&compact, false).unwrap();
    let authority_leg = __network::network_sector_leg(&effective[authority.axis()]).clone();
    let sector = authority_leg.sectors()[0];
    let slices = SymmetricSlicePlan::try_new(
        &ir,
        U1FusionRule.rule_identity(),
        vec![SymmetricSliceSpec::new(
            label("a"),
            authority,
            authority_leg,
            vec![crate::SectorSlice::new(
                sector,
                crate::DegeneracyRange::new(0, 2),
            )],
        )],
    )
    .unwrap();
    assert!(matches!(
        execute_sliced(
            engine,
            &hand_sliced(&network, &[&compact], plan, slices),
            &[&compact],
            usize::MAX
        ),
        Err(Error::Unsupported { .. })
    ));
    let empty = SymmetricSlicePlan::try_new(&ir, U1FusionRule.rule_identity(), Vec::new()).unwrap();
    assert!(matches!(
        execute_sliced(
            engine,
            &hand_sliced(
                &network,
                &[&compact],
                ContractionPlan::from_steps(&ir, Vec::new()).unwrap(),
                empty
            ),
            &[&compact],
            usize::MAX
        ),
        Err(Error::Unsupported { .. })
    ));
}

fn assert_fermionic_mixed_slice<D>(engine: &mut dyn symtn::typed::Engine)
where
    D: TensorScalar + PartialEq + std::fmt::Debug,
{
    let runtime = Runtime::new();
    let provider = Arc::new(FermionParityFusionRule::new());
    let odd = GradedSpace::try_new(provider, [(FermionParityIrrep::ODD, 2)]).unwrap();
    let a = TensorMap::from_subblock_fn(engine, &runtime, [&odd], [&odd], |_, ij| {
        D::from_real((1 + ij[0] + 2 * ij[1]) as f64)
    })
    .unwrap();
    let b = TensorMap::from_subblock_fn(engine, &runtime, [&odd], [&odd], |_, ij| {
        D::from_real((2 + 2 * ij[0] + ij[1]) as f64)
    })
    .unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 2],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&a, &b];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("a"), label("x")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
}

#[test]
fn fermionic_mixed_slices_match_unsliced_real_and_complex() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    assert_fermionic_mixed_slice::<f64>(engine);
    assert_fermionic_mixed_slice::<Complex64>(engine);
}

#[test]
fn fermionic_complex_conjugated_operand_mixed_slice_matches_unsliced() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(FermionParityFusionRule::new());
    let odd = GradedSpace::try_new(provider, [(FermionParityIrrep::ODD, 2)]).unwrap();
    let a = TensorMap::from_subblock_fn(engine, &runtime, [&odd], [&odd], |_, ij| {
        Complex64::new(
            (1 + ij[0] + 2 * ij[1]) as f64,
            (2 + 3 * ij[0] + ij[1]) as f64,
        )
    })
    .unwrap();
    let b = TensorMap::from_subblock_fn(engine, &runtime, [&odd], [&odd], |_, ij| {
        Complex64::new(
            (2 + 2 * ij[0] + ij[1]) as f64,
            -((1 + ij[0] + 4 * ij[1]) as f64),
        )
    })
    .unwrap();

    // The first operand is written as [x; a]. Network lowering rotates it
    // to the effective adjoint order [a; x]. Both the output a and the
    // contracted x are sliced. Nonzero imaginary parts make a missed
    // conjugation observable.
    let written_inputs = vec![vec![label("x"), label("a")], vec![label("x"), label("c")]];
    let effective_inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let network = Network::new(
        written_inputs,
        vec![true, false],
        vec![1; 2],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let tensors = [&a, &b];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let expected = planned
        .execute(engine, &tensors, &mut Default::default())
        .unwrap();
    let ir = NetworkIR::from_labels(effective_inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("a"), label("x")]),
    );
    let sliced = network.plan(&tensors, &dense).unwrap();
    let (actual, _) = execute_sliced(engine, &sliced, &tensors, usize::MAX).unwrap();
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert!(actual
        .dense_data()
        .unwrap()
        .iter()
        .any(|value| value.im != 0.0));
}

fn crossed_plan() -> PlannedNetwork {
    let inputs = vec![
        vec![label("a"), label("b")],
        vec![label("b"), label("c")],
        vec![label("a"), label("d")],
    ];
    let output = vec![label("c"), label("d")];
    let ir = NetworkIR::from_labels(inputs.clone(), output.clone()).unwrap();
    let plan = ContractionPlan::from_steps(
        &ir,
        vec![
            ContractionStep::new(
                TensorId::new(0),
                TensorId::new(1),
                TensorId::new(3),
                0,
                vec![label("a"), label("c")],
            ),
            ContractionStep::new(
                TensorId::new(3),
                TensorId::new(2),
                TensorId::new(4),
                0,
                vec![label("c"), label("d")],
            ),
        ],
    )
    .unwrap();
    let schedule = compile_schedule(&ir, &plan, Some(1), &[1, 1, 1]).unwrap();
    assert_eq!(
        (
            &schedule.steps[0].codomain[..],
            &schedule.steps[0].domain[..]
        ),
        (&[1][..], &[0][..])
    );
    PlannedNetwork {
        owner_token: NEXT_PLAN_OWNER_TOKEN.fetch_add(1, Ordering::Relaxed),
        plan,
        conj: vec![false; 3],
        input_codomain_ranks: vec![1; 3],
        schedule,
        sliced: None,
    }
}

#[test]
fn device_operand_admission_decides_each_class_from_metadata() {
    use symtn::sector::BraidingStyleKind;
    let dense = [
        NetworkReuseClass::OwnedDense,
        NetworkReuseClass::LazyAdjoint,
    ];
    for braiding in [BraidingStyleKind::Bosonic, BraidingStyleKind::Fermionic] {
        // What: symmetric braiding, fermionic included since the device
        // contraction carries the core-right twist, is admitted with or
        // without contraction steps.
        for contracts in [false, true] {
            assert!(device_operand_admission(contracts, braiding, dense).is_ok());
        }
    }
    // What: non-symmetric braiding (unbraided as well as anyonic)
    // is the contraction's boundary only, with the typed error.
    for braiding in [BraidingStyleKind::NoBraiding, BraidingStyleKind::Anyonic] {
        assert!(device_operand_admission(false, braiding, dense).is_ok());
        match device_operand_admission(true, braiding, dense) {
            Err(Error::Operation(error)) => assert!(matches!(
                error.as_ref(),
                OperationError::UnsupportedContractionBraiding {
                    operation: symtn::typed::BraidingOp::Contraction,
                    style,
                } if !style.is_symmetric()
            )),
            other => panic!("{braiding:?} contraction must be unsupported, got {other:?}"),
        }
    }
    // What: a compact operand is rejected whatever the schedule, and
    // before the braiding check.
    for (contracts, braiding) in [
        (false, BraidingStyleKind::Bosonic),
        (true, BraidingStyleKind::Anyonic),
    ] {
        assert!(matches!(
            device_operand_admission(
                contracts,
                braiding,
                [NetworkReuseClass::OwnedDense, NetworkReuseClass::Compact],
            ),
            Err(Error::UnsupportedOnDevice(_))
        ));
    }
}

#[test]
fn host_diagonal_operands_classify_as_compact_for_device_admission() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    // Why: the device preflight reads only `network_reuse_class`; this
    // pins that a diagonal payload reports `Compact` through it.
    let runtime = Runtime::new();
    let space =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let dense = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&space],
        [&space],
        748_200,
    )
    .unwrap();
    let symtn::typed::Svd { s: compact, .. } = dense.svd_compact(engine, &[0], &[1]).unwrap();
    assert!(device_operand_admission(
        true,
        symtn::sector::FusionRule::braiding_style(dense.provider()),
        [
            __network::network_reuse_class(&dense, false),
            __network::network_reuse_class(&dense, true)
        ],
    )
    .is_ok());
    assert!(matches!(
        device_operand_admission(
            true,
            symtn::sector::FusionRule::braiding_style(compact.provider()),
            [__network::network_reuse_class(&compact, false)],
        ),
        Err(Error::UnsupportedOnDevice(_))
    ));
}

#[cfg(feature = "cuda")]
#[test]
fn device_network_admission_refuses_a_cpu_engine_before_any_operand_check() {
    // What: a device network runs on the caller's CUDA engine; a CPU engine
    // is a typed refusal decided from the engine alone, before operand
    // metadata or any step. No GPU is needed.
    let cpu = &mut symtn::typed::CpuEngine::serial();
    let error = cuda_operand_admission::<U1FusionRule, f64>(
        &mut symtn::typed::ExecContext::engines(cpu),
        &[],
        true,
    )
    .unwrap_err();
    let mut chain = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        chain.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    assert!(
        chain.contains("unsupported") && chain.contains("CUDA engine"),
        "{chain}"
    );
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn assert_asymmetric_cuda_plan_parity<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    runtime: &Runtime,
    x0: &GradedSpace<R>,
    x1: &GradedSpace<R>,
    y: &GradedSpace<R>,
    z0: &GradedSpace<R>,
    z1: &GradedSpace<R>,
    seed: u64,
) where
    R: TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let a = TensorMap::<R, f64>::rand_with_seed(engine, runtime, [x0, x1], [y], seed).unwrap();
    let b = TensorMap::rand_with_seed(engine, runtime, [x1], [z0, z1], seed + 1).unwrap();
    let a_cuda = a.place(cuda).unwrap();
    let b_cuda = b.place(cuda).unwrap();
    let network = Network::new(
        vec![
            vec![label("i0"), label("i1"), label("j")],
            vec![label("i1"), label("k0"), label("k1")],
        ],
        vec![true, false],
        vec![2, 1],
        vec![label("j"), label("i0"), label("k0"), label("k1")],
        Some(2),
    )
    .unwrap();
    let host_refs = [&a, &b];
    let cuda_refs = [&a_cuda, &b_cuda];
    let host = network.plan(&host_refs, &GreedyDenseOptimizer).unwrap();
    let cuda = network.plan(&cuda_refs, &GreedyDenseOptimizer).unwrap();

    assert_eq!(host.plan.steps(), cuda.plan.steps());
    assert_eq!(host.schedule.input_ranks, cuda.schedule.input_ranks);
    assert_eq!(
        host.schedule.contracted_input_pairs,
        cuda.schedule.contracted_input_pairs
    );
    for (host_step, cuda_step) in host.schedule.steps.iter().zip(&cuda.schedule.steps) {
        assert_eq!(host_step.lhs_contract_axes, cuda_step.lhs_contract_axes);
        assert_eq!(host_step.rhs_contract_axes, cuda_step.rhs_contract_axes);
        assert_eq!(host_step.codomain, cuda_step.codomain);
        assert_eq!(host_step.domain, cuda_step.domain);
    }
    assert_eq!(
        host.schedule.final_permutation,
        cuda.schedule.final_permutation
    );
    for ((host_tensor, cuda_tensor), conj) in [(&a, &a_cuda), (&b, &b_cuda)]
        .into_iter()
        .zip([true, false])
    {
        assert_eq!(
            typed_effective_spaces(host_tensor, conj).unwrap(),
            typed_effective_spaces(cuda_tensor, conj).unwrap()
        );
        assert_eq!(
            host_tensor.leg_dims().unwrap(),
            cuda_tensor.leg_dims().unwrap()
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_network_plans_match_host_and_reject_before_the_first_contract() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda =
        &mut symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let runtime = Runtime::new();
    let u1_rule = Arc::new(U1FusionRule);
    let u1_x0 =
        GradedSpace::try_new(Arc::clone(&u1_rule), [(U1Irrep::new(2).unwrap(), 2)]).unwrap();
    let u1_x1 = GradedSpace::try_new(Arc::clone(&u1_rule), [(U1Irrep::new(-1).unwrap(), 1)])
        .unwrap()
        .dual()
        .unwrap();
    let u1_y = GradedSpace::try_new(Arc::clone(&u1_rule), [(U1Irrep::new(1).unwrap(), 3)]).unwrap();
    let u1_z0 =
        GradedSpace::try_new(Arc::clone(&u1_rule), [(U1Irrep::new(-2).unwrap(), 2)]).unwrap();
    let u1_z1 = GradedSpace::try_new(u1_rule, [(U1Irrep::new(0).unwrap(), 1)]).unwrap();
    assert_asymmetric_cuda_plan_parity(
        engine, cuda, &runtime, &u1_x0, &u1_x1, &u1_y, &u1_z0, &u1_z1, 748_210,
    );

    let product_rule = Arc::new(
        symtn_core::ProductFusionRule::<_, _>::try_new(
            FermionParityFusionRule::new(),
            U1FusionRule,
        )
        .unwrap(),
    );
    let product_x0 = GradedSpace::try_new(
        Arc::clone(&product_rule),
        [(
            ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(2).unwrap()),
            1,
        )],
    )
    .unwrap();
    let product_x1 = GradedSpace::try_new(
        Arc::clone(&product_rule),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-1).unwrap()),
            2,
        )],
    )
    .unwrap()
    .dual()
    .unwrap();
    let product_y = GradedSpace::try_new(
        Arc::clone(&product_rule),
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(1).unwrap()),
            2,
        )],
    )
    .unwrap();
    let product_z0 = GradedSpace::try_new(
        Arc::clone(&product_rule),
        [(
            ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(-2).unwrap()),
            1,
        )],
    )
    .unwrap();
    let product_z1 = GradedSpace::try_new(
        product_rule,
        [(
            ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(0).unwrap()),
            1,
        )],
    )
    .unwrap();
    assert_asymmetric_cuda_plan_parity(
        engine,
        cuda,
        &runtime,
        &product_x0,
        &product_x1,
        &product_y,
        &product_z0,
        &product_z1,
        748_212,
    );

    let provider = Arc::new(U1FusionRule);
    let good =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let bad = GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(1).unwrap(), 2)]).unwrap();
    let host_tensors = (0..3)
        .map(|seed| {
            TensorMap::<U1FusionRule, f64>::rand_with_seed(
                engine,
                &runtime,
                [&good],
                [&good],
                748_220 + seed,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let tensors = host_tensors
        .iter()
        .map(|tensor| tensor.place(cuda).unwrap())
        .collect::<Vec<_>>();
    let labels = |names: &[&str]| names.iter().copied().map(label).collect::<Vec<_>>();
    let network = Network::new(
        vec![
            labels(&["a", "b"]),
            labels(&["b", "c"]),
            labels(&["c", "d"]),
        ],
        vec![false; 3],
        vec![1; 3],
        labels(&["a", "d"]),
        Some(1),
    )
    .unwrap();
    let refs = [&tensors[0], &tensors[1], &tensors[2]];
    let ir = NetworkIR::from_labels(
        vec![
            labels(&["a", "b"]),
            labels(&["b", "c"]),
            labels(&["c", "d"]),
        ],
        labels(&["a", "d"]),
    )
    .unwrap();
    let canonical_order = || {
        ContractionPlan::from_steps(
            &ir,
            vec![
                ContractionStep::new(
                    TensorId::new(0),
                    TensorId::new(1),
                    TensorId::new(3),
                    0,
                    labels(&["a", "c"]),
                ),
                ContractionStep::new(
                    TensorId::new(3),
                    TensorId::new(2),
                    TensorId::new(4),
                    0,
                    labels(&["a", "d"]),
                ),
            ],
        )
        .unwrap()
    };
    let host_refs = [&host_tensors[0], &host_tensors[1], &host_tensors[2]];
    let host_plan = network.plan_with(&host_refs, canonical_order()).unwrap();
    let cuda_plan = network.plan_with(&refs, canonical_order()).unwrap();
    assert_eq!(host_plan.plan.steps(), cuda_plan.plan.steps());
    assert_eq!(
        host_plan.schedule.input_ranks,
        cuda_plan.schedule.input_ranks
    );
    assert_eq!(
        host_plan.schedule.contracted_input_pairs,
        cuda_plan.schedule.contracted_input_pairs
    );
    for (host, cuda) in host_plan
        .schedule
        .steps
        .iter()
        .zip(&cuda_plan.schedule.steps)
    {
        assert_eq!(host.lhs_contract_axes, cuda.lhs_contract_axes);
        assert_eq!(host.rhs_contract_axes, cuda.rhs_contract_axes);
        assert_eq!(host.codomain, cuda.codomain);
        assert_eq!(host.domain, cuda.domain);
    }
    assert_eq!(
        host_plan.schedule.final_permutation,
        cuda_plan.schedule.final_permutation
    );
    assert_eq!(
        typed_effective_spaces(&host_tensors[0], true).unwrap(),
        typed_effective_spaces(&tensors[0], true).unwrap()
    );
    assert_eq!(
        host_tensors[0].leg_dims().unwrap(),
        tensors[0].leg_dims().unwrap()
    );
    // A schedule the canonical predicate refused — a split-changing step
    // orientation, a non-identity pAB, a final permutation — is an ordinary
    // device schedule now: each edit runs the Host step sequence on the
    // device and equals the Host run of the same edited plan.
    type Edit = fn(&mut CompiledSchedule);
    let edits: [(&str, Edit); 3] = [
        ("split-changing step orientation", |schedule| {
            (schedule.steps[1].codomain, schedule.steps[1].domain) = (vec![0, 1], vec![]);
        }),
        ("non-identity pAB", |schedule| {
            (schedule.steps[1].codomain, schedule.steps[1].domain) = (vec![1], vec![0]);
        }),
        ("final permutation", |schedule| {
            schedule.final_permutation = Some((vec![1], vec![0]));
        }),
    ];
    for (what, edit) in edits {
        let mut host_edited = network.plan_with(&host_refs, canonical_order()).unwrap();
        edit(&mut host_edited.schedule);
        let mut cuda_edited = network.plan_with(&refs, canonical_order()).unwrap();
        edit(&mut cuda_edited.schedule);
        let host = host_edited
            .execute(engine, &host_refs, &mut Default::default())
            .unwrap();
        let device = cuda_edited
            .execute(cuda, &refs, &mut NetworkExecutionWorkspace::default())
            .unwrap()
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap();
        assert_eq!(device.codomain(), host.codomain(), "{what}");
        assert_eq!(device.domain(), host.domain(), "{what}");
        assert_eq!(
            device.dense_data().unwrap().len(),
            host.dense_data().unwrap().len(),
            "{what}"
        );
        for (&got, &want) in device
            .dense_data()
            .unwrap()
            .iter()
            .zip(host.dense_data().unwrap())
        {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()), "{what}");
        }
    }

    let bad_rhs =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&bad], [&good], 748_230)
            .unwrap()
            .place(cuda)
            .unwrap();
    let pair = Network::new(
        vec![labels(&["a", "b"]), labels(&["b", "c"])],
        vec![false; 2],
        vec![1; 2],
        labels(&["a", "c"]),
        Some(1),
    )
    .unwrap();
    let planned = pair
        .plan(&[&tensors[0], &tensors[1]], &GreedyDenseOptimizer)
        .unwrap();
    let steps = crate::probe::record();
    assert!(planned
        .execute(
            cuda,
            &[&tensors[0], &bad_rhs],
            &mut NetworkExecutionWorkspace::default()
        )
        .is_err());
    assert_eq!(steps.get(crate::probe::Event::ContractStep), 0);

    let other_runtime = Runtime::new();
    let other_space =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let foreign = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &other_runtime,
        [&other_space],
        [&other_space],
        748_231,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let steps = crate::probe::record();
    assert!(planned
        .execute(
            cuda,
            &[&tensors[0], &foreign],
            &mut NetworkExecutionWorkspace::default()
        )
        .is_err());
    assert_eq!(steps.get(crate::probe::Event::ContractStep), 0);

    // A second engine on the same device is another allocation domain: its
    // buffer is refused before the first step, and so is a CPU engine.
    let other_engine =
        &mut symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let other_domain = host_tensors[1].place(other_engine).unwrap();
    for (what, engine) in [
        (
            "foreign engine operand",
            &mut *cuda as &mut dyn symtn::typed::Engine,
        ),
        ("CPU engine", engine as &mut dyn symtn::typed::Engine),
    ] {
        let steps = crate::probe::record();
        let operands = if what == "CPU engine" {
            [&tensors[0], &tensors[1]]
        } else {
            [&tensors[0], &other_domain]
        };
        assert!(
            planned
                .execute(engine, &operands, &mut NetworkExecutionWorkspace::default())
                .is_err(),
            "{what}"
        );
        assert_eq!(steps.get(crate::probe::Event::ContractStep), 0, "{what}");
    }
}

#[test]
fn typed_crossed_schedule_reuses_the_actual_first_step_destination() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let other_provider = Arc::new(U1FusionRule);
    let space = |provider: &Arc<U1FusionRule>, degeneracy| {
        GradedSpace::try_new(
            Arc::clone(provider),
            [(U1Irrep::new(0).unwrap(), degeneracy)],
        )
        .unwrap()
    };
    let left = space(&provider, 9);
    let bond = space(&provider, 8);
    let right = space(&provider, 10);
    let tail = space(&provider, 11);
    let left_dual = left.dual().unwrap();
    let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&left], [&bond], 1)
        .unwrap();
    let b = TensorMap::rand_with_seed(engine, &runtime, [&bond], [&right], 2).unwrap();
    let c = TensorMap::rand_with_seed(engine, &runtime, [&left_dual], [&tail], 3).unwrap();
    let planned = crossed_plan();
    let mut workspace = NetworkExecutionWorkspace::default();
    let refs = [&a, &b, &c];
    let oracle = a
        .contract(
            engine,
            &b,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[1],
                domain: &[0],
            },
        )
        .unwrap()
        .contract(
            engine,
            &c,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap();
    drop(planned.execute(engine, &refs, &mut workspace).unwrap());
    let before = workspace.intermediates[0]
        .output
        .as_ref()
        .map(|tensor| {
            (
                tensor.dense_data().unwrap().as_ptr(),
                tensor.dense_data().unwrap().len(),
            )
        })
        .unwrap();
    let output = planned.execute(engine, &refs, &mut workspace).unwrap();
    let after = workspace.intermediates[0]
        .output
        .as_ref()
        .map(|tensor| {
            (
                tensor.dense_data().unwrap().as_ptr(),
                tensor.dense_data().unwrap().len(),
            )
        })
        .unwrap();
    assert_eq!(before, after);
    assert_ne!(after.0, output.dense_data().unwrap().as_ptr());
    // The crossed schedule groups the bond-8 and left-9 contractions
    // differently from the chained direct calls: 8 * 9 terms per entry.
    crate::test_numerics::numerics::assert_slices_close(
        "crossed schedule vs chained contract",
        output.dense_data().unwrap(),
        oracle.dense_data().unwrap(),
        8 * 9,
    );

    let other_bond = space(&other_provider, 8);
    let other_right = space(&other_provider, 10);
    let rhs_drift =
        TensorMap::rand_with_seed(engine, &runtime, [&other_bond], [&other_right], 4).unwrap();
    drop(
        planned
            .execute(engine, &[&a, &rhs_drift, &c], &mut workspace)
            .unwrap(),
    );
    let rhs_only = workspace.intermediates[0].output.as_ref().unwrap();
    assert_eq!(
        (
            rhs_only.dense_data().unwrap().as_ptr(),
            rhs_only.dense_data().unwrap().len()
        ),
        before
    );
    assert!(std::ptr::eq(rhs_only.provider(), provider.as_ref()));

    let retained = rhs_only.clone();
    assert!(matches!(
        planned.execute(engine, &refs[..2], &mut workspace),
        Err(symtn::typed::Error::InvalidArgument(reason)) if reason.contains("operands but 2 tensors")
    ));
    assert_eq!(
        workspace.intermediates[0]
            .output
            .as_ref()
            .unwrap()
            .dense_data()
            .unwrap()
            .as_ptr(),
        retained.dense_data().unwrap().as_ptr()
    );
    let bad_bond = space(&provider, 7);
    let bad_rhs = TensorMap::rand_with_seed(engine, &runtime, [&bad_bond], [&right], 5).unwrap();
    assert!(matches!(
        planned.execute(engine, &[&a, &bad_rhs, &c], &mut workspace),
        Err(symtn::typed::Error::InvalidArgument(reason))
            if reason.contains("contracted input spaces mismatch")
    ));
    assert_eq!(
        workspace.intermediates[0]
            .output
            .as_ref()
            .unwrap()
            .dense_data()
            .unwrap()
            .as_ptr(),
        retained.dense_data().unwrap().as_ptr()
    );

    let other_left = space(&other_provider, 9);
    let lhs_drift =
        TensorMap::rand_with_seed(engine, &runtime, [&other_left], [&other_bond], 6).unwrap();
    drop(
        planned
            .execute(engine, &[&lhs_drift, &b, &c], &mut workspace)
            .unwrap(),
    );
    let replaced = workspace.intermediates[0].output.as_ref().unwrap();
    assert_ne!(
        replaced.dense_data().unwrap().as_ptr(),
        retained.dense_data().unwrap().as_ptr()
    );
    assert!(std::ptr::eq(replaced.provider(), other_provider.as_ref()));

    let replaced = replaced.clone();
    let wide_left = space(&other_provider, 12);
    let other_tail = space(&other_provider, 11);
    let wide_c = TensorMap::rand_with_seed(
        engine,
        &runtime,
        [&wide_left.dual().unwrap()],
        [&other_tail],
        7,
    )
    .unwrap();
    let wide_a =
        TensorMap::rand_with_seed(engine, &runtime, [&wide_left], [&other_bond], 8).unwrap();
    drop(
        planned
            .execute(engine, &[&wide_a, &rhs_drift, &wide_c], &mut workspace)
            .unwrap(),
    );
    let widened = workspace.intermediates[0].output.as_ref().unwrap();
    assert_ne!(
        widened.dense_data().unwrap().len(),
        replaced.dense_data().unwrap().len()
    );

    let widened = widened.clone();
    let other_runtime = Runtime::new();
    let foreign_a =
        TensorMap::rand_with_seed(engine, &other_runtime, [&other_left], [&other_bond], 9).unwrap();
    let foreign_b =
        TensorMap::rand_with_seed(engine, &other_runtime, [&other_bond], [&other_right], 10)
            .unwrap();
    let foreign_c = TensorMap::rand_with_seed(
        engine,
        &other_runtime,
        [&other_left.dual().unwrap()],
        [&other_tail],
        11,
    )
    .unwrap();
    drop(
        planned
            .execute(
                engine,
                &[&foreign_a, &foreign_b, &foreign_c],
                &mut workspace,
            )
            .unwrap(),
    );
    assert_ne!(
        workspace.intermediates[0]
            .output
            .as_ref()
            .unwrap()
            .dense_data()
            .unwrap()
            .as_ptr(),
        widened.dense_data().unwrap().as_ptr()
    );

    let previous = workspace.intermediates[0].output.as_ref().unwrap().clone();
    let other_plan = crossed_plan();
    drop(
        other_plan
            .execute(
                engine,
                &[&foreign_a, &foreign_b, &foreign_c],
                &mut workspace,
            )
            .unwrap(),
    );
    assert_eq!(workspace.owner_token, Some(other_plan.owner_token));
    assert_ne!(
        workspace.intermediates[0]
            .output
            .as_ref()
            .unwrap()
            .dense_data()
            .unwrap()
            .as_ptr(),
        previous.dense_data().unwrap().as_ptr()
    );
}

#[test]
fn typed_replay_restores_buffers_after_injected_failures() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let space = |degeneracy| {
        GradedSpace::try_new(
            Arc::clone(&provider),
            [(U1Irrep::new(0).unwrap(), degeneracy)],
        )
        .unwrap()
    };
    let left = space(5);
    let bond = space(4);
    let right = space(6);
    let tail = space(7);
    let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&left], [&bond], 11)
        .unwrap();
    let b = TensorMap::rand_with_seed(engine, &runtime, [&bond], [&right], 12).unwrap();
    let c =
        TensorMap::rand_with_seed(engine, &runtime, [&left.dual().unwrap()], [&tail], 13).unwrap();
    let refs = [&a, &b, &c];
    let mut planned = crossed_plan();
    let mut workspace = NetworkExecutionWorkspace::default();
    drop(planned.execute(engine, &refs, &mut workspace).unwrap());

    // A failure inside the step that owns the retained destination keeps
    // that exact allocation.
    let retained = |workspace: &NetworkExecutionWorkspace<U1FusionRule, f64>| {
        workspace.intermediates[0]
            .output
            .as_ref()
            .unwrap()
            .dense_data()
            .unwrap()
            .as_ptr()
    };
    let before = retained(&workspace);
    let codomain = std::mem::replace(&mut planned.schedule.steps[0].codomain, vec![usize::MAX]);
    assert!(matches!(
        planned.execute(engine, &refs, &mut workspace),
        Err(symtn::typed::Error::Operation(operation))
            if matches!(
                *operation,
                symtn::typed::OperationError::InvalidPermutation { .. }
                    | symtn::typed::OperationError::InvalidAxisSet { .. }
            )
    ));
    assert_eq!(retained(&workspace), before);
    planned.schedule.steps[0].codomain = codomain;
    drop(planned.execute(engine, &refs, &mut workspace).unwrap());
    assert_eq!(retained(&workspace), before);

    let rhs_axes = std::mem::replace(
        &mut planned.schedule.steps[1].rhs_contract_axes,
        vec![usize::MAX],
    );
    assert!(matches!(
        planned.execute(engine, &refs, &mut workspace),
        Err(symtn::typed::Error::Operation(operation))
            if matches!(
                *operation,
                symtn::typed::OperationError::InvalidPermutation { .. }
                    | symtn::typed::OperationError::InvalidAxisSet { .. }
            )
    ));
    assert!(workspace.slots[planned.schedule.steps[0].result_slot].is_some());
    planned.schedule.steps[1].rhs_contract_axes = rhs_axes;
    drop(planned.execute(engine, &refs, &mut workspace).unwrap());

    planned.schedule.final_permutation = Some((vec![usize::MAX], vec![0]));
    assert!(matches!(
        planned.execute(engine, &refs, &mut workspace),
        Err(symtn::typed::Error::Operation(operation))
            if matches!(
                *operation,
                symtn::typed::OperationError::InvalidPermutation { .. }
                    | symtn::typed::OperationError::InvalidAxisSet { .. }
            )
    ));
    assert!(workspace.slots[planned.schedule.final_slot].is_some());
    planned.schedule.final_permutation = None;
    drop(planned.execute(engine, &refs, &mut workspace).unwrap());
}

#[test]
fn typed_split_moving_step_is_one_contract_equal_to_contract_then_permute() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let space = GradedSpace::try_new(provider, [(U1Irrep::new(0).unwrap(), 3)]).unwrap();
    let a =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&space], [&space], 31)
            .unwrap();
    let b = TensorMap::rand_with_seed(engine, &runtime, [&space], [&space, &space], 32).unwrap();
    let c = TensorMap::rand_with_seed(engine, &runtime, [&space, &space], [&space], 33).unwrap();
    let network = Network::new(
        vec![
            vec![label("a"), label("c")],
            vec![label("c"), label("b"), label("d")],
            vec![label("b"), label("d"), label("e")],
        ],
        vec![false; 3],
        vec![1, 1, 2],
        vec![label("e"), label("a")],
        Some(1),
    )
    .unwrap();
    let refs = [&a, &b, &c];
    let planned = network
        .plan(
            &refs,
            &crate::LabelOrderDenseOptimizer::new(vec![label("c"), label("b"), label("d")]),
        )
        .unwrap();
    // Step 0 contracts `c` of a[a; c] and b[c; b, d] into (a | b, d); its
    // consumer takes it as rhs against c[b, d; e], so the next-use
    // orientation is (b, d | a) — a split move, the contract's own spec.
    let step = &planned.schedule.steps[0];
    assert_eq!((step.lhs_slot, step.rhs_slot), (0, 1));
    assert_eq!(
        (&step.codomain[..], &step.domain[..]),
        (&[1, 2][..], &[0][..])
    );
    assert!(planned.schedule.final_permutation.is_none());
    // The separate-permute lowering, spelled out: default-split contract, then the
    // orientation permute, per step.
    let ab = a
        .contract(
            engine,
            &b,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1, 2],
            },
        )
        .unwrap()
        .permute(engine, &[1, 2], &[0])
        .unwrap();
    let oracle = c
        .contract(
            engine,
            &ab,
            &ContractSpec {
                lhs: &[0, 1],
                rhs: &[0, 1],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap();
    let mut workspace = NetworkExecutionWorkspace::default();
    for _ in 0..2 {
        let output = planned.execute(engine, &refs, &mut workspace).unwrap();
        assert_eq!(output.codomain(), oracle.codomain());
        assert_eq!(output.domain(), oracle.domain());
        assert_eq!(output.dense_data().unwrap(), oracle.dense_data().unwrap());
    }
    assert!(workspace.intermediates[0].output.is_some());
}

#[test]
fn default_cached_contract_replays_rank_four_orientation_after_shape_drift_f64() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_eq!(
        crate::plan_cache_config(&runtime).optimizer,
        Optimizer::Greedy
    );
    let provider = Arc::new(U1FusionRule);
    assert_rank_four_orientation_replay(engine, &runtime, &provider, |real, _| real);
}

#[test]
fn default_cached_contract_replays_rank_four_orientation_after_shape_drift_c64() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    assert_eq!(
        crate::plan_cache_config(&runtime).optimizer,
        Optimizer::Greedy
    );
    let provider = Arc::new(U1FusionRule);
    assert_rank_four_orientation_replay(engine, &runtime, &provider, Complex64::new);
}

/// `A[i;j] * B[j;k]`, optionally times the closed pair `C[x;y] * D[y;x]`.
fn matrix_product_plan(with_closed_pair: bool, output: &[&str]) -> ContractionPlan {
    let mut inputs = vec![vec![label("i"), label("j")], vec![label("j"), label("k")]];
    let output = output.iter().map(|name| label(name)).collect::<Vec<_>>();
    let step = |lhs, rhs, result, labels| {
        ContractionStep::new(
            TensorId::new(lhs),
            TensorId::new(rhs),
            TensorId::new(result),
            0,
            labels,
        )
    };
    let steps = if with_closed_pair {
        inputs.push(vec![label("x"), label("y")]);
        inputs.push(vec![label("y"), label("x")]);
        vec![
            step(2, 3, 4, vec![]),
            step(0, 1, 5, vec![label("i"), label("k")]),
            step(5, 4, 6, output.clone()),
        ]
    } else {
        vec![step(0, 1, 2, output.clone())]
    };
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    ContractionPlan::from_steps(&ir, steps).unwrap()
}

#[test]
fn plan_with_rejects_a_plan_that_does_not_cover_the_network() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let space = |degeneracy| {
        GradedSpace::try_new(
            Arc::clone(&provider),
            [(U1Irrep::new(0).unwrap(), degeneracy)],
        )
        .unwrap()
    };
    let (i, j, k, x, y) = (space(2), space(3), space(4), space(2), space(3));
    let a =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&i], [&j], 31).unwrap();
    let b = TensorMap::rand_with_seed(engine, &runtime, [&j], [&k], 32).unwrap();
    let c = TensorMap::rand_with_seed(engine, &runtime, [&x], [&y], 33).unwrap();
    let d = TensorMap::rand_with_seed(engine, &runtime, [&y], [&x], 34).unwrap();
    let s = Network::new(
        vec![
            vec![TemporaryLabel::from("x"), TemporaryLabel::from("y")],
            vec![TemporaryLabel::from("y"), TemporaryLabel::from("x")],
        ],
        vec![false, false],
        vec![1, 1],
        Vec::new(),
        Some(0),
    )
    .unwrap()
    .contract(engine, &[&c, &d])
    .unwrap();
    let network = |inputs: Vec<Vec<&str>>, splits: Vec<usize>| {
        let n = inputs.len();
        Network::new(inputs, vec![false; n], splits, ["i", "k"], Some(1)).unwrap()
    };
    let ab = matrix_product_plan(false, &["i", "k"]);
    let rejects = |result: Result<PlannedNetwork, Error>| {
        assert!(
            matches!(result, Err(Error::InvalidArgument(message)) if message.contains("plan topology"))
        );
    };

    // A rank-0 operand is a closed scalar subnetwork: a 2-tensor A*B plan
    // would otherwise drop it and return A*B.
    let with_scalar = network(vec![vec!["i", "j"], vec!["j", "k"], vec![]], vec![1, 1, 0]);
    rejects(with_scalar.plan_with(&[&a, &b, &s], ab.clone()));

    // A pair contracted only with each other is the same closed subnetwork.
    let with_pair = network(
        vec![
            vec!["i", "j"],
            vec!["j", "k"],
            vec!["x", "y"],
            vec!["y", "x"],
        ],
        vec![1; 4],
    );
    let abcd = [&a, &b, &c, &d];
    rejects(with_pair.plan_with(&abcd, ab.clone()));

    // A plan for more tensors than the network has is rejected up front.
    let product = network(vec![vec!["i", "j"], vec!["j", "k"]], vec![1; 2]);
    rejects(product.plan_with(&[&a, &b], matrix_product_plan(true, &["i", "k"])));

    // A plan for the same tensor count but another output is rejected.
    rejects(product.plan_with(&[&a, &b], matrix_product_plan(false, &["k", "i"])));

    // A single operand needs no search, but a supplied plan is still checked.
    let single = network(vec![vec!["i", "k"]], vec![1]);
    rejects(single.plan(&[&a], &ab));
    assert!(single.plan(&[&a], &GreedyDenseOptimizer).is_ok());

    // A matching plan still wraps and executes to the searched result.
    let supplied = with_pair
        .plan_with(&abcd, matrix_product_plan(true, &["i", "k"]))
        .unwrap()
        .execute(engine, &abcd, &mut Default::default())
        .unwrap();
    let searched = with_pair
        .plan(&abcd, &GreedyDenseOptimizer)
        .unwrap()
        .execute(engine, &abcd, &mut Default::default())
        .unwrap();
    assert_eq!(supplied.codomain(), searched.codomain());
    assert_eq!(supplied.domain(), searched.domain());
    let (supplied, searched) = (
        supplied.dense_data().unwrap(),
        searched.dense_data().unwrap(),
    );
    assert!(supplied
        .iter()
        .zip(searched)
        .all(|(lhs, rhs)| (lhs - rhs).abs() <= 1e-12 * rhs.abs().max(1.0)));
}

/// What: one execution workspace driven A -> B -> A with the same chain
/// uploaded on each engine returns the Host value every time: the device
/// intermediates retained for one engine are dropped and rebuilt on the
/// other instead of being refused or submitted.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn a_network_workspace_follows_the_engine_of_each_call() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let open =
        || symtn::typed::CudaEngine::open(symtn::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let (first, second) = (&mut open(), &mut open());
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let host = (0..3)
        .map(|seed| {
            TensorMap::<U1FusionRule, f64>::rand_with_seed(
                engine,
                &runtime,
                [&leg],
                [&leg],
                748_240 + seed,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let labels = |names: &[&str]| names.iter().copied().map(label).collect::<Vec<_>>();
    let network = Network::new(
        vec![
            labels(&["a", "b"]),
            labels(&["b", "c"]),
            labels(&["c", "d"]),
        ],
        vec![false; 3],
        vec![1; 3],
        labels(&["a", "d"]),
        Some(1),
    )
    .unwrap();
    let planned = network
        .plan(&[&host[0], &host[1], &host[2]], &GreedyDenseOptimizer)
        .unwrap();
    let expected = planned
        .execute(
            engine,
            &[&host[0], &host[1], &host[2]],
            &mut NetworkExecutionWorkspace::default(),
        )
        .unwrap();
    let on = |cuda: &mut symtn::typed::CudaEngine| {
        host.iter()
            .map(|tensor| tensor.place(cuda).unwrap())
            .collect::<Vec<_>>()
    };
    let (on_a, on_b) = (on(first), on(second));
    let mut workspace = NetworkExecutionWorkspace::default();
    for (what, on_b_engine) in [("A", false), ("B", true), ("A again", false)] {
        let (cuda, tensors): (&mut dyn symtn::typed::Engine, _) = if on_b_engine {
            (&mut *second, &on_b)
        } else {
            (&mut *first, &on_a)
        };
        let result = planned
            .execute(
                cuda,
                &[&tensors[0], &tensors[1], &tensors[2]],
                &mut workspace,
            )
            .unwrap_or_else(|error| panic!("{what}: {error}"))
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap();
        for (&got, &want) in result
            .dense_data()
            .unwrap()
            .iter()
            .zip(expected.dense_data().unwrap())
        {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()), "{what}");
        }
    }

    // A failing call on another engine keeps no device intermediate of the
    // old engine: first with too few inputs (rejected by the operand count),
    // then, after A refills the workspace, with inputs of another rank
    // (rejected by the topology check).
    assert!(workspace
        .intermediates
        .iter()
        .any(|buffers| buffers.output.is_some()));
    assert!(planned
        .execute(second, &[&on_b[0], &on_b[1]], &mut workspace)
        .is_err());
    assert!(workspace
        .intermediates
        .iter()
        .all(|buffers| buffers.output.is_none()));
    assert!(workspace.slots.iter().all(Option::is_none));
    planned
        .execute(first, &[&on_a[0], &on_a[1], &on_a[2]], &mut workspace)
        .unwrap();
    assert!(workspace
        .intermediates
        .iter()
        .any(|buffers| buffers.output.is_some()));
    let wrong_rank = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&leg, &leg],
        [&leg],
        748_250,
    )
    .unwrap()
    .place(second)
    .unwrap();
    assert!(planned
        .execute(second, &[&wrong_rank, &on_b[1], &on_b[2]], &mut workspace)
        .is_err());
    assert!(workspace
        .intermediates
        .iter()
        .all(|buffers| buffers.output.is_none()));
    assert!(workspace.slots.iter().all(Option::is_none));

    // A sliced plan refused on another engine drops the old engine's
    // intermediates as well.
    planned
        .execute(first, &[&on_a[0], &on_a[1], &on_a[2]], &mut workspace)
        .unwrap();
    let ir = NetworkIR::from_labels(
        vec![
            labels(&["a", "b"]),
            labels(&["b", "c"]),
            labels(&["c", "d"]),
        ],
        labels(&["a", "d"]),
    )
    .unwrap();
    let cost =
        DenseCostModel::from_network(&ir, &vec![DenseTensorInfo::new(vec![5, 5]); 3]).unwrap();
    let slice = crate::greedy_slice(
        &ir,
        planned.plan(),
        &cost,
        5,
        crate::SliceLabels::IncludeOutput,
    );
    let sliced = network
        .plan(
            &[&host[0], &host[1], &host[2]],
            &SlicedPlan::new(planned.plan().clone(), slice),
        )
        .unwrap();
    assert!(matches!(
        sliced.execute(second, &[&on_b[0], &on_b[1], &on_b[2]], &mut workspace),
        Err(Error::UnsupportedOnDevice(_))
    ));
    assert!(workspace
        .intermediates
        .iter()
        .all(|buffers| buffers.output.is_none()));
    assert!(workspace.slots.iter().all(Option::is_none));
}

/// A provider failure after a completed slice is the typed provider error,
/// and the next execution recovers. A one-slice plan over the same rectangle
/// locates the decode that follows the first completed output slice.
#[cfg(feature = "cgc-gen")]
#[test]
fn checked_generic_sliced_late_provider_failure_is_typed_and_recovers() {
    use crate::injected_generic::{InjectedError, InjectedGeneric};
    use std::sync::atomic::Ordering;
    use symtn::typed::{CheckedGenericStructureError, GenericTensorError};

    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(InjectedGeneric::new());
    let octet = symtn_core::testing::su_lie_rule(3)
        .category()
        .irrep(&[1, 1])
        .unwrap();
    let leg = GradedSpace::try_new(Arc::clone(&provider), [(octet, 2)]).unwrap();
    let lhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, ij| {
            (1 + ij[0] + 3 * ij[1]) as f64
        })
        .unwrap();
    let rhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, ij| {
            (2 + 2 * ij[0] + ij[1]) as f64
        })
        .unwrap();
    let inputs = vec![vec![label("a"), label("x")], vec![label("x"), label("c")]];
    let output = vec![label("a"), label("c")];
    let ir = NetworkIR::from_labels(inputs.clone(), output.clone()).unwrap();
    let network = Network::new(inputs, vec![false; 2], vec![1; 2], output, Some(1)).unwrap();
    let tensors = [&lhs, &rhs];
    let planned = network.plan(&tensors, &GreedyDenseOptimizer).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let dense = SlicedPlan::new(
        planned.plan().clone(),
        crate::slice_plan_for(&ir, planned.plan(), &cost, &[label("a")]),
    );
    let multi = network.plan(&tensors, &dense).unwrap();
    let slices = multi.slices().unwrap();
    let index = &slices.indices()[0];
    assert_eq!(index.output_position(), Some(0));
    assert_eq!(index.pieces().len(), 2);
    let sector = index.pieces()[0].sector();
    assert!(index.pieces().iter().all(|piece| piece.sector() == sector));
    let single_slice = SymmetricSlicePlan::try_new(
        &ir,
        slices.rule_identity().clone(),
        vec![SymmetricSliceSpec::new(
            index.label().clone(),
            index.authority(),
            index.authority_leg().clone(),
            vec![crate::SectorSlice::new(
                sector,
                crate::DegeneracyRange::new(0, 2),
            )],
        )],
    )
    .unwrap();
    let single = hand_sliced(&network, &tensors, multi.plan().clone(), single_slice);

    // Warm provider-owned catalogs, then use the one-job output execution to
    // locate the first checked decode after a completed output rectangle. The
    // two-rectangle run has the same bind/compile/first-job sequence and
    // strictly more decode calls.
    execute_sliced(engine, &multi, &tensors, usize::MAX).unwrap();
    provider.reset_decodes();
    execute_sliced(engine, &single, &tensors, usize::MAX).unwrap();
    let first_rectangle_end = provider.decode_calls.load(Ordering::SeqCst);
    provider.reset_decodes();
    let (expected, _) = execute_sliced(engine, &multi, &tensors, usize::MAX).unwrap();
    let all_jobs_end = provider.decode_calls.load(Ordering::SeqCst);
    assert!(first_rectangle_end > 0);
    assert!(all_jobs_end > first_rectangle_end);

    provider.arm_decode(first_rectangle_end + 1);
    let error = execute_sliced(engine, &multi, &tensors, usize::MAX).unwrap_err();
    assert!(matches!(
        error,
        GenericTensorError::Structure(CheckedGenericStructureError::Provider(
            InjectedError::Decode
        ))
    ));
    assert_eq!(
        provider.decode_calls.load(Ordering::SeqCst),
        first_rectangle_end + 1
    );

    provider.reset_decodes();
    let (recovered, _) = execute_sliced(engine, &multi, &tensors, usize::MAX).unwrap();
    assert_eq!(
        recovered.dense_data().unwrap(),
        expected.dense_data().unwrap()
    );
}

#[test]
fn a_reported_sliced_plan_is_the_planned_order() {
    struct Split {
        sliced: SlicedPlan,
    }
    impl DenseContractionOptimizer for Split {
        fn optimize(
            &self,
            _: &NetworkIR,
            _: &DenseCostModel,
        ) -> crate::Result<Vec<ContractionStep>> {
            panic!("optimize ran although sliced_plan reported an order");
        }
        fn sliced_plan(&self) -> Option<&SlicedPlan> {
            Some(&self.sliced)
        }
    }
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let space =
        |d| GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), d)]).unwrap();
    let (a, b, c, d) = (space(2), space(3), space(4), space(5));
    let x =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(engine, &runtime, [&a], [&b], 41).unwrap();
    let y = TensorMap::rand_with_seed(engine, &runtime, [&b], [&c], 42).unwrap();
    let z = TensorMap::rand_with_seed(engine, &runtime, [&c], [&d], 43).unwrap();
    let inputs = vec![
        vec![label("a"), label("b")],
        vec![label("b"), label("c")],
        vec![label("c"), label("d")],
    ];
    let output = vec![label("a"), label("d")];
    let network = Network::new(
        inputs.clone(),
        vec![false; 3],
        vec![1; 3],
        output.clone(),
        Some(1),
    )
    .unwrap();
    let ir = NetworkIR::from_labels(inputs, output).unwrap();
    let cost = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 3]),
            DenseTensorInfo::new(vec![3, 4]),
            DenseTensorInfo::new(vec![4, 5]),
        ],
    )
    .unwrap();
    // (y z) first: not the greedy (x y) order, so the two authorities differ.
    let pairs = [crate::ActivePair::new(1, 2), crate::ActivePair::new(0, 1)];
    let steps = crate::plan::dense_steps_from_active_pair_path(&ir, &pairs, &cost).unwrap();
    let order = ContractionPlan::from_steps(&ir, steps).unwrap();
    let slice = crate::greedy_slice(
        &ir,
        &order,
        &cost,
        usize::MAX,
        crate::SliceLabels::IncludeOutput,
    );
    let tensors = [&x, &y, &z];
    let planned = network
        .plan(
            &tensors,
            &Split {
                sliced: SlicedPlan::new(order.clone(), slice),
            },
        )
        .unwrap();
    assert_eq!(planned.plan(), &order);
    assert_eq!(planned.plan().active_pair_path().unwrap(), pairs);
}

/// A kept step destination survives only operands on the residencies it was
/// made from: a different or a missing record drops it, and the step
/// records the current pair either way.
#[test]
fn parked_follows_operands() {
    let (mut recorded, mut kept) = (Some((1, 2)), Some("kept"));
    follow_operands(&mut recorded, &mut kept, (1, 2));
    assert_eq!((recorded, kept), (Some((1, 2)), Some("kept")));
    follow_operands(&mut recorded, &mut kept, (1, 3));
    assert_eq!((recorded, kept), (Some((1, 3)), None));
    let (mut recorded, mut kept) = (None, Some("kept"));
    follow_operands(&mut recorded, &mut kept, (1, 2));
    assert_eq!((recorded, kept), (Some((1, 2)), None));
}

/// Networks on [`Mixed`] payloads whose blocks all live on the Host, which
/// a device-free build can construct.
#[cfg(feature = "cuda")]
mod mixed_host {
    use super::*;
    use symtn::expert::Device;
    use symtn::typed::{CpuEngine, HeteroEngine, Mixed};

    type Host = TensorMap<U1FusionRule, f64>;

    fn u1(pairs: [(i32, usize); 3]) -> GradedSpace<U1FusionRule> {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            pairs.map(|(q, n)| (U1Irrep::new(q).unwrap(), n)),
        )
        .unwrap()
    }

    /// `Q: W ← V`, `N: W ← U`, `P: U ← X` with three U(1) sectors of
    /// distinct sizes.
    fn operands(cpu: &mut CpuEngine) -> [Host; 3] {
        let runtime = Runtime::new();
        let v = u1([(-1, 2), (0, 3), (1, 2)]);
        let w = u1([(-1, 4), (0, 1), (1, 1)]);
        let u = u1([(-1, 1), (0, 5), (1, 3)]);
        let x = u1([(-1, 2), (0, 1), (1, 3)]);
        [
            TensorMap::rand_with_seed(cpu, &runtime, [&w], [&v], 5).unwrap(),
            TensorMap::rand_with_seed(cpu, &runtime, [&w], [&u], 6).unwrap(),
            TensorMap::rand_with_seed(cpu, &runtime, [&u], [&x], 7).unwrap(),
        ]
    }

    /// `[a; c] = conj(Q)[k; a] · N[k; b] · P[b; c]`: two steps, the first
    /// through a lazy adjoint.
    fn chain() -> Network {
        Network::new(
            [["k", "a"], ["k", "b"], ["b", "c"]],
            [true, false, false],
            [1, 1, 1],
            ["a", "c"],
            Some(1),
        )
        .unwrap()
    }

    fn on_host(hx: &mut HeteroEngine, tensor: &Host) -> TensorMap<U1FusionRule, f64, Mixed<f64>> {
        tensor.place(&mut hx.by(|_| Device::Host)).unwrap()
    }

    fn assert_close(
        cpu: &mut CpuEngine,
        got: &TensorMap<U1FusionRule, f64, Mixed<f64>>,
        want: &Host,
    ) {
        let got = got.place(cpu).unwrap();
        assert_eq!(got.codomain(), want.codomain());
        assert_eq!(got.domain(), want.domain());
        for (&got, &want) in got
            .dense_data()
            .unwrap()
            .iter()
            .zip(want.dense_data().unwrap())
        {
            assert!((got - want).abs() <= 1e-12 * (1.0 + want.abs()));
        }
    }

    /// `Network::contract` on all-Host `Mixed` operands equals the Host
    /// network, through a conjugated operand and through the final
    /// permutation of a zero-step relabel.
    #[test]
    fn host_mixed_network_matches_host() {
        let cpu = &mut CpuEngine::serial();
        let mut hx = HeteroEngine::new(CpuEngine::serial(), []).unwrap();
        let host = operands(cpu);
        let mixed = host.each_ref().map(|tensor| on_host(&mut hx, tensor));
        let network = chain();
        let want = network
            .contract(cpu, &[&host[0], &host[1], &host[2]])
            .unwrap();
        let got = network
            .contract(&mut hx, &[&mixed[0], &mixed[1], &mixed[2]])
            .unwrap();
        assert_close(cpu, &got, &want);

        let relabel = Network::new([["k", "b"]], [false], [1], ["b", "k"], Some(1)).unwrap();
        let want = relabel.contract(cpu, &[&host[1]]).unwrap();
        let got = relabel.contract(&mut hx, &[&mixed[1]]).unwrap();
        assert_close(cpu, &got, &want);
    }

    /// `[a; d] = conj(Q)[k; a] · N[k; b] · P[b; c] · Y[c; d]` with `Y: X ← V`,
    /// planned in the label order (k, b, c): step 1's result feeds step 2,
    /// so both non-final steps keep a destination.
    fn long_chain(cpu: &mut CpuEngine, host: &[Host; 3]) -> (Network, Host) {
        let v = host[0].domain()[0].clone();
        let x = host[2].domain()[0].clone();
        let y = TensorMap::rand_with_seed(cpu, host[0].runtime(), [&x], [&v], 8).unwrap();
        let network = Network::new(
            [["k", "a"], ["k", "b"], ["b", "c"], ["c", "d"]],
            [true, false, false, false],
            [1, 1, 1, 1],
            ["a", "d"],
            Some(1),
        )
        .unwrap();
        (network, y)
    }

    /// A warm call on re-placed operands (equal residencies in new `Arc`s,
    /// so compared by value) overwrites both kept destinations.
    #[test]
    fn host_mixed_warm_reuses_destinations() {
        let cpu = &mut CpuEngine::serial();
        let mut hx = HeteroEngine::new(CpuEngine::serial(), []).unwrap();
        let host = operands(cpu);
        let (network, y) = long_chain(cpu, &host);
        let mut place = || {
            let [q, n, p] = host.each_ref().map(|tensor| on_host(&mut hx, tensor));
            [q, n, p, on_host(&mut hx, &y)]
        };
        let (first, second) = (place(), place());
        let order = crate::LabelOrderDenseOptimizer::new(vec![label("k"), label("b"), label("c")]);
        let first = [&first[0], &first[1], &first[2], &first[3]];
        let second = [&second[0], &second[1], &second[2], &second[3]];
        let planned = network.plan(&first, &order).unwrap();
        let mut workspace = NetworkExecutionWorkspace::default();
        planned.execute(&mut hx, &first, &mut workspace).unwrap();
        let overwrites = crate::probe::record();
        planned.execute(&mut hx, &second, &mut workspace).unwrap();
        assert_eq!(
            overwrites.get(crate::probe::Event::DestinationOverwritten),
            2
        );
    }

    /// An idle workspace's retained bytes charge every recorded operand
    /// residency, which may be the last owner of an input's layout.
    #[test]
    fn idle_bytes_charge_records() {
        let cpu = &mut CpuEngine::serial();
        let mut hx = HeteroEngine::new(CpuEngine::serial(), []).unwrap();
        let host = operands(cpu);
        let mixed = host.each_ref().map(|tensor| on_host(&mut hx, tensor));
        let refs = [&mixed[0], &mixed[1], &mixed[2]];
        let planned = chain().plan(&refs, &GreedyDenseOptimizer).unwrap();
        let mut workspace = NetworkExecutionWorkspace::default();
        planned.execute(&mut hx, &refs, &mut workspace).unwrap();
        workspace.park_runtime_owners();
        let records: usize = workspace
            .intermediates
            .iter()
            .filter_map(|buffers| buffers.operands.as_ref())
            .flat_map(|(lhs, rhs)| [lhs, rhs])
            .flatten()
            .map(<Mixed<f64> as NetworkPayloadStorage<f64>>::block_residency_bytes)
            .sum();
        let charged = workspace.retained_idle_bytes();
        for buffers in &mut workspace.intermediates {
            buffers.operands = None;
        }
        assert!(records > 0);
        assert_eq!(charged - workspace.retained_idle_bytes(), records);
    }

    /// A sliced plan is refused on `Mixed` operands.
    #[test]
    fn host_mixed_sliced_refused() {
        let cpu = &mut CpuEngine::serial();
        let mut hx = HeteroEngine::new(CpuEngine::serial(), []).unwrap();
        let host = operands(cpu);
        let mixed = host.each_ref().map(|tensor| on_host(&mut hx, tensor));
        let network = chain();
        let refs = [&mixed[0], &mixed[1], &mixed[2]];
        let order = network
            .plan(&refs, &GreedyDenseOptimizer)
            .unwrap()
            .plan()
            .clone();
        let ir = NetworkIR::from_labels(
            vec![
                vec![label("k"), label("a")],
                vec![label("k"), label("b")],
                vec![label("b"), label("c")],
            ],
            vec![label("a"), label("c")],
        )
        .unwrap();
        let cost = DenseCostModel::from_network(
            &ir,
            &[
                DenseTensorInfo::new(vec![6, 7]),
                DenseTensorInfo::new(vec![6, 9]),
                DenseTensorInfo::new(vec![9, 6]),
            ],
        )
        .unwrap();
        let slice = crate::greedy_slice(
            &ir,
            &order,
            &cost,
            usize::MAX,
            crate::SliceLabels::IncludeOutput,
        );
        let sliced = network.plan(&refs, &SlicedPlan::new(order, slice)).unwrap();
        assert!(matches!(
            sliced.execute(&mut hx, &refs, &mut NetworkExecutionWorkspace::default()),
            Err(Error::UnsupportedOnDevice(_))
        ));
    }
}
