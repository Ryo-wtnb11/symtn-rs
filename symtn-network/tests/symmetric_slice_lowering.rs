use std::sync::Arc;
use symtn::sector::charge;

use symtn::sector::{SectorId, U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, Error, Runtime};
use symtn::typed::{GradedSpace, TensorMap};
use symtn_network::{
    ContractError, ContractionPlan, ContractionStep, DenseContractionOptimizer, DenseCostModel,
    GreedyDenseOptimizer, Network, NetworkExecutionWorkspace, NetworkIR, SliceLabels, Sliced,
    SlicedPlan, TemporaryLabel, TensorId,
};

use crate::network_support::{net, op};

fn label(name: &str) -> TemporaryLabel {
    TemporaryLabel::from(name)
}

#[test]
fn common_lowering_is_unchanged_by_a_dense_plan_text_roundtrip() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let two = GradedSpace::new(Arc::clone(&provider), [(charge(0), 2), (charge(1), 1)]).unwrap();
    let vacuum = GradedSpace::new(provider, [(charge(0), 1)]).unwrap();
    let tensor = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&two, &two, &vacuum],
        std::iter::empty::<&GradedSpace<U1FusionRule>>(),
        1028,
    )
    .unwrap();
    let labels = vec![label("a"), label("b"), label("c")];
    let network = Network::new(
        vec![labels.clone()],
        vec![false],
        vec![3],
        labels.clone(),
        Some(3),
    )
    .unwrap();

    let lowered = network
        .plan(&[&tensor], &Sliced::labels(GreedyDenseOptimizer, labels))
        .unwrap();
    let dense = SlicedPlan::new(
        lowered.plan().clone(),
        lowered.slice_plan().unwrap().clone(),
    );
    let restored = SlicedPlan::from_text(&dense.to_text()).unwrap();
    let reconstructed = network.plan(&[&tensor], &restored).unwrap();

    let lowered = lowered.slices().unwrap();
    assert_eq!(Some(lowered), reconstructed.slices());
    assert_eq!(lowered.nslices(), 9);
    let first = lowered.indices()[0].pieces();
    assert_eq!((first[0].range().start(), first[0].range().end()), (0, 1));
    assert_eq!((first[1].range().start(), first[1].range().end()), (1, 2));
    let q1 = SectorId::from(U1Irrep::new(1).unwrap());
    let q0 = SectorId::from(U1Irrep::new(0).unwrap());
    assert!(lowered.combinations().any(|combination| {
        combination
            .iter()
            .map(|piece| piece.sector())
            .eq([q1, q1, q0])
    }));
}

#[test]
fn reconstruction_preserves_two_step_order_and_output_metadata() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let space = GradedSpace::new(U1FusionRule, [(charge(0), 2)]).unwrap();
    let tensors = (0..3)
        .map(|seed| {
            TensorMap::<U1FusionRule, f64>::rand_with_seed(
                engine,
                &runtime,
                [&space],
                [&space],
                20_280 + seed,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let inputs = vec![
        vec![label("a"), label("b")],
        vec![label("b"), label("c")],
        vec![label("c"), label("d")],
    ];
    let output = vec![label("d"), label("a")];
    let ir = NetworkIR::from_labels(inputs.clone(), output.clone()).unwrap();
    let order = ContractionPlan::from_steps(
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
                output.clone(),
            ),
        ],
    )
    .unwrap();
    let network = Network::new(inputs, vec![false; 3], vec![1; 3], output, Some(1)).unwrap();
    let refs = [&tensors[0], &tensors[1], &tensors[2]];

    let original = network.plan(&refs, &Sliced::labels(&order, ["b"])).unwrap();
    let dense = SlicedPlan::new(order.clone(), original.slice_plan().unwrap().clone());
    let restored = SlicedPlan::from_text(&dense.to_text()).unwrap();
    let reconstructed = network.plan(&refs, &restored).unwrap();

    assert_eq!(reconstructed.slices(), original.slices());
    assert_eq!(reconstructed.plan(), &order);
    assert_eq!(reconstructed.plan().steps(), order.steps());
    assert_eq!(
        reconstructed.plan().output_labels(),
        &[label("d"), label("a")]
    );
}

/// Operands `t_i: V(dims[i]) <- V(dims[i + 1])` of one U(1) sector, so each
/// leg's dense dimension is its degeneracy.
fn chain_operands(engine: &mut CpuEngine, dims: &[usize]) -> Vec<TensorMap<U1FusionRule, f64>> {
    let runtime = Runtime::new();
    let space = |dim| GradedSpace::new(U1FusionRule, [(charge(0), dim)]).unwrap();
    dims.windows(2)
        .zip(1..)
        .map(|(pair, seed)| {
            TensorMap::rand_with_seed(engine, &runtime, [&space(pair[0])], [&space(pair[1])], seed)
                .unwrap()
        })
        .collect()
}

/// The chain `a-b-c-d` with `a = d = 2`, `b = c = 8`, contracted `(t0 t1) t2`:
/// intermediates `ac` (16) and `ad` (4). Only slicing `c` shrinks the
/// largest, to `max(2, 4) = 4`. For `a[a; x] b[x; c]` with `a = 6`, `x = 2`,
/// `c = 3` the one intermediate is the output `ac` (18): slicing `a` or `c`
/// costs the same 36 multiplications, and `a` leaves the smaller width 3.
#[test]
fn to_width_picks_greedy_labels() {
    let engine = &mut CpuEngine::serial();
    let chain = chain_operands(engine, &[2, 8, 8, 2]);
    let chain = chain.iter().collect::<Vec<_>>();
    let network = net(
        &[op(&["a"], &["b"]), op(&["b"], &["c"]), op(&["c"], &["d"])],
        &["a"],
        &["d"],
    );
    let planned = network
        .plan(
            &chain,
            &Sliced::to_width(GreedyDenseOptimizer, 4, SliceLabels::InternalOnly),
        )
        .unwrap();
    let slice = planned.slice_plan().unwrap();
    assert_eq!(slice.sliced_indices(), &[label("c")]);
    assert!(slice.sliced_width() <= 4);

    let pair = chain_operands(engine, &[6, 2, 3]);
    let pair = pair.iter().collect::<Vec<_>>();
    let network = net(&[op(&["a"], &["x"]), op(&["x"], &["c"])], &["a"], &["c"]);
    let planned = network
        .plan(
            &pair,
            &Sliced::to_width(GreedyDenseOptimizer, 9, SliceLabels::IncludeOutput),
        )
        .unwrap();
    let slice = planned.slice_plan().unwrap();
    assert_eq!(slice.sliced_indices(), &[label("a")]);
    assert!(slice.sliced_width() <= 9);
}

/// Slicing the contracted `x` of `a[a; x] b[x; c]` (`a = 6`, `c = 3`) never
/// shrinks the output `ac` (18), so 17 is out of reach.
#[test]
fn unreachable_width_rejected() {
    let engine = &mut CpuEngine::serial();
    let pair = chain_operands(engine, &[6, 2, 3]);
    let pair = pair.iter().collect::<Vec<_>>();
    let network = net(&[op(&["a"], &["x"]), op(&["x"], &["c"])], &["a"], &["c"]);
    let result = network.plan(
        &pair,
        &Sliced::to_width(GreedyDenseOptimizer, 17, SliceLabels::InternalOnly),
    );
    let source = match &result {
        Err(error @ Error::External(_)) => std::error::Error::source(error),
        other => panic!("expected an external error, got {:?}", other.as_ref().err()),
    };
    assert!(matches!(
        source.and_then(|source| source.downcast_ref::<ContractError>()),
        Some(ContractError::SliceWidthUnreachable {
            target: 17,
            reached: 18,
        })
    ));
}

/// An order that already fits and an empty label list both plan and run
/// unsliced.
#[test]
fn nothing_to_slice_is_unsliced() {
    let engine = &mut CpuEngine::serial();
    let chain = chain_operands(engine, &[2, 8, 8, 2]);
    let chain = chain.iter().collect::<Vec<_>>();
    let network = net(
        &[op(&["a"], &["b"]), op(&["b"], &["c"]), op(&["c"], &["d"])],
        &["a"],
        &["d"],
    );
    let expected = network
        .plan(&chain, &GreedyDenseOptimizer)
        .unwrap()
        .execute(engine, &chain, &mut NetworkExecutionWorkspace::default())
        .unwrap();
    let fits = Sliced::to_width(GreedyDenseOptimizer, 16, SliceLabels::InternalOnly);
    let empty = Sliced::labels(GreedyDenseOptimizer, [] as [&str; 0]);
    for optimizer in [&fits, &empty] {
        let planned = network.plan(&chain, optimizer).unwrap();
        assert!(planned.slices().is_none() && planned.slice_plan().is_none());
        let mut workspace = NetworkExecutionWorkspace::default();
        let actual = planned.execute(engine, &chain, &mut workspace).unwrap();
        assert!(workspace.last_slice_stats().is_none());
        assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
    }
}

/// An optimizer that only searches orders plans unsliced; [`Sliced`] adds
/// slicing to it.
#[test]
fn sliced_wraps_any_optimizer() {
    struct OrderOnly;
    impl DenseContractionOptimizer for OrderOnly {
        fn optimize(
            &self,
            ir: &NetworkIR,
            cost_model: &DenseCostModel,
        ) -> symtn_network::Result<Vec<ContractionStep>> {
            GreedyDenseOptimizer.optimize(ir, cost_model)
        }
    }
    let engine = &mut CpuEngine::serial();
    let chain = chain_operands(engine, &[2, 8, 8, 2]);
    let chain = chain.iter().collect::<Vec<_>>();
    let network = net(
        &[op(&["a"], &["b"]), op(&["b"], &["c"]), op(&["c"], &["d"])],
        &["a"],
        &["d"],
    );
    assert!(network.plan(&chain, &OrderOnly).unwrap().slices().is_none());
    let planned = network
        .plan(&chain, &Sliced::labels(OrderOnly, ["b"]))
        .unwrap();
    assert_eq!(planned.slices().unwrap().indices()[0].label(), &label("b"));
}
