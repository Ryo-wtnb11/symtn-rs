use super::*;
use crate::cost::{DenseCostModel, DenseTensorInfo};
use crate::ir::test_ir;
use crate::optimizer::{
    charge_dense_orientation_costs, ContractionStep, DenseContractionOptimizer,
    GreedyDenseOptimizer,
};

/// The cost the real planner path (`charge_dense_orientation_costs`, run
/// inside the optimizer) charges per step must equal the orientation work
/// the compiled schedule actually performs: one result-sized charge per
/// intermediate the schedule orients away from the pairwise order, plus the
/// final permute when the last result is not already in output order.
#[test]
fn planner_charges_match_schedule_orientation() {
    let ir = test_ir(
        &[
            &["a", "b", "x"],
            &["x", "c", "y"],
            &["y", "d", "z"],
            &["z", "e", "a"],
        ],
        &["b", "c", "d", "e"],
    );
    let infos = [(2, 3, 4), (4, 5, 6), (6, 7, 8), (8, 9, 2)]
        .map(|(p, q, r)| DenseTensorInfo::new(vec![p, q, r]))
        .to_vec();
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    let steps = GreedyDenseOptimizer.optimize(&ir, &cost).unwrap();

    // Uncharged baseline: re-running the charge pass on zero-cost steps
    // yields exactly the orientation charges.
    let mut charged: Vec<_> = steps
        .iter()
        .map(|s| ContractionStep::new(s.lhs(), s.rhs(), s.result(), 0, s.result_labels().to_vec()))
        .collect();
    charge_dense_orientation_costs(&ir, &cost, &mut charged).unwrap();

    let plan = ContractionPlan::from_steps(&ir, steps).unwrap();
    let schedule = compile_schedule(&ir, &plan, None, &[1; 4]).unwrap();

    let mut labels: HashMap<usize, Vec<TemporaryLabel>> = ir
        .tensors()
        .iter()
        .enumerate()
        .map(|(slot, node)| (slot, node.labels().to_vec()))
        .collect();
    let mut oriented_any = false;
    let last = schedule.steps.len() - 1;
    for (index, compiled) in schedule.steps.iter().enumerate() {
        let lhs = labels.remove(&compiled.lhs_slot).unwrap();
        let rhs = labels.remove(&compiled.rhs_slot).unwrap();
        let raw = pair_result_labels(&lhs, &rhs);
        let oriented: Vec<_> = compiled
            .codomain
            .iter()
            .chain(&compiled.domain)
            .map(|&axis| raw[axis].clone())
            .collect();
        let mut expected = 0;
        if index < last {
            if oriented != raw {
                oriented_any = true;
                expected += cost.tensor_size(&raw);
            }
        } else if raw != ir.output_labels() {
            expected += cost.tensor_size(&raw);
        }
        assert_eq!(charged[index].cost(), expected, "step {index}");
        labels.insert(compiled.result_slot, oriented);
    }
    assert!(schedule.steps.len() >= 3);
    assert!(
        oriented_any,
        "fixture must exercise a non-trivial orientation"
    );
}
