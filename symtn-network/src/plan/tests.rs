use super::*;
use crate::cost::DenseTensorInfo;
use crate::ir::test_ir;
use crate::optimizer::{DenseContractionOptimizer, GreedyDenseOptimizer};

fn label(s: &str) -> TemporaryLabel {
    TemporaryLabel::new(s)
}

#[test]
fn dense_active_pair_path_charges_intermediate_orientation_cost() {
    let ir = test_ir(&[&["x", "y"], &["x", "z"], &["y", "w"]], &["z", "w"]);
    let infos = vec![
        DenseTensorInfo::new(vec![2, 3]),
        DenseTensorInfo::new(vec![2, 5]),
        DenseTensorInfo::new(vec![3, 7]),
    ];
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    let steps = dense_steps_from_active_pair_path(
        &ir,
        &[ActivePair::new(0, 1), ActivePair::new(1, 0)],
        &cost,
    )
    .unwrap();
    let plan = ContractionPlan::from_steps(&ir, steps).unwrap();

    // Step 0 contracts xy with xz: contraction work 2*3*5 = 30.
    // Its raw result is y,z but the next parent needs it as lhs with y
    // contracted against yw, so execution materializes z <- y; add 3*5 = 15.
    assert_eq!(plan.steps()[0].cost(), 45);
    assert_eq!(plan.steps()[1].cost(), 105);
    assert_eq!(plan.total_cost(), 150);
}

#[test]
fn dense_plan_charges_final_output_permute_cost() {
    let ir = test_ir(&[&["a", "b"], &["b", "c"]], &["c", "a"]);
    let infos = vec![
        DenseTensorInfo::new(vec![2, 3]),
        DenseTensorInfo::new(vec![3, 5]),
    ];
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    let plan = ContractionPlan::from_steps(&ir, GreedyDenseOptimizer.optimize(&ir, &cost).unwrap())
        .unwrap();

    // Pair contraction work is a*b*c = 30. The raw tensor order is a,c, but
    // the requested output is c,a; charge one final 2*5 element permute.
    assert_eq!(plan.steps()[0].cost(), 40);
    assert_eq!(plan.total_cost(), 40);
}

fn chain_steps(first_cost: usize, second_cost: usize) -> Vec<ContractionStep> {
    vec![
        ContractionStep::new(
            TensorId::new(0),
            TensorId::new(1),
            TensorId::new(3),
            first_cost,
            vec![label("a"), label("c")],
        ),
        ContractionStep::new(
            TensorId::new(3),
            TensorId::new(2),
            TensorId::new(4),
            second_cost,
            vec![label("a"), label("d")],
        ),
    ]
}

#[test]
fn aggregate_costs_saturate_and_preserve_exact_totals() {
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let saturated = ContractionPlan::from_steps(&ir, chain_steps(usize::MAX, 1)).unwrap();
    assert_eq!(saturated.total_cost(), usize::MAX);
    assert_eq!(saturated.tree().unwrap().total_cost(), usize::MAX);

    let boundary = ContractionPlan::from_steps(&ir, chain_steps(usize::MAX - 1, 1)).unwrap();
    assert_eq!(boundary.total_cost(), usize::MAX);
    assert_eq!(boundary.tree().unwrap().total_cost(), usize::MAX);

    let ordinary = ContractionPlan::from_steps(&ir, chain_steps(20, 22)).unwrap();
    assert_eq!(ordinary.total_cost(), 42);
    assert_eq!(ordinary.tree().unwrap().total_cost(), 42);

    let leaf = ContractionPlan::from_steps(&test_ir(&[&["a"]], &["a"]), Vec::new()).unwrap();
    assert_eq!(leaf.total_cost(), 0);
    assert_eq!(leaf.tree().unwrap().total_cost(), 0);
}

#[test]
fn dense_cost_report_saturates_supplied_and_greedy_totals() {
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let small = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, 2]),
        ],
    )
    .unwrap();
    let supplied = ContractionPlan::from_steps(&ir, chain_steps(usize::MAX, 1)).unwrap();
    let report = supplied.dense_cost_report(&ir, &small).unwrap();
    assert_eq!(report.plan_cost(), usize::MAX);
    assert!(report.greedy_cost() < usize::MAX);
    assert!(report.is_suboptimal());

    let overflow = DenseCostModel::from_network(
        &ir,
        &[
            DenseTensorInfo::new(vec![usize::MAX, 2]),
            DenseTensorInfo::new(vec![2, 2]),
            DenseTensorInfo::new(vec![2, usize::MAX]),
        ],
    )
    .unwrap();
    let cheap = ContractionPlan::from_steps(&ir, chain_steps(1, 2)).unwrap();
    let report = cheap.dense_cost_report(&ir, &overflow).unwrap();
    assert_eq!(report.plan_cost(), 3);
    assert_eq!(report.greedy_cost(), usize::MAX);
    assert!(!report.is_suboptimal());
}

/// A permuted *intermediate* order is harmless (executor re-derives order);
/// the multiset of legs is what matters.
#[test]
fn hand_built_intermediate_permuted_order_validates() {
    // ab,bc,cd->ad : first contract tensors 1,2 (b? no) -> contract pair
    // (0,1) sharing b gives open {a,c}; declare it permuted as [c, a].
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let steps = vec![
        ContractionStep::new(
            TensorId::new(0),
            TensorId::new(1),
            TensorId::new(3),
            0,
            vec![label("c"), label("a")], // permuted open legs {a,c}
        ),
        ContractionStep::new(
            TensorId::new(3),
            TensorId::new(2),
            TensorId::new(4),
            0,
            vec![label("a"), label("d")], // final step in output order
        ),
    ];
    let plan = ContractionPlan::from_steps(&ir, steps);
    assert!(
        plan.is_ok(),
        "permuted intermediate order must validate: {plan:?}"
    );
}

/// A hand-built plan whose `result_labels` are mathematically wrong on an
/// *intermediate* (non-final) step — here it keeps the contracted label `b`
/// and drops the open leg `c` — must be rejected by the new label check.
/// (The existing final-step `== output_labels` check would not catch this,
/// since it only constrains the last step, so this exercises the new logic.)
#[test]
fn hand_built_plan_with_wrong_result_labels_is_rejected() {
    // ab,bc,cd->ad : first step contracts (0,1) sharing `b`; open legs {a,c}.
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let steps = vec![
        ContractionStep::new(
            TensorId::new(0),
            TensorId::new(1),
            TensorId::new(3),
            0,
            // WRONG: `b` is contracted away and `c` is open; declaring
            // [a, b] keeps the contracted leg and omits an open one.
            vec![label("a"), label("b")],
        ),
        ContractionStep::new(
            TensorId::new(3),
            TensorId::new(2),
            TensorId::new(4),
            0,
            vec![label("a"), label("d")],
        ),
    ];
    let err =
        ContractionPlan::from_steps(&ir, steps).expect_err("wrong result_labels must be rejected");
    match err {
        ContractError::InvalidContractionPlan(msg) => {
            assert!(
                msg.contains("ContractionStep 0") && msg.contains("result_labels"),
                "unexpected message: {msg}"
            );
        }
        other => panic!("expected InvalidContractionPlan, got {other:?}"),
    }
}

/// A spurious extra label that is on neither operand is rejected too.
#[test]
fn hand_built_plan_with_extra_label_is_rejected() {
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let steps = vec![
        ContractionStep::new(
            TensorId::new(0),
            TensorId::new(1),
            TensorId::new(3),
            0,
            vec![label("a"), label("c"), label("z")], // `z` is invented
        ),
        ContractionStep::new(
            TensorId::new(3),
            TensorId::new(2),
            TensorId::new(4),
            0,
            vec![label("a"), label("d")],
        ),
    ];
    assert!(matches!(
        ContractionPlan::from_steps(&ir, steps),
        Err(ContractError::InvalidContractionPlan(message)) if message.contains("result_labels")
    ));
}
