use super::{
    contracted_axis_order_candidates, prepare_tensorcontract_fusion_candidate_facts_dyn_raw,
    prepare_tensorcontract_fusion_plan_dyn_prelowered_canonical,
    prepare_tensorcontract_fusion_plan_dyn_raw,
    prepare_tensorcontract_fusion_plan_dyn_raw_canonical,
    prepare_tensorcontract_fusion_plan_dyn_raw_with_axis_order_and_orientation,
    FusionContractOrientation,
};
use crate::contract::dynamic_space::{encoded_layout_primer, MetadataOutput, MetadataRequest};
use crate::contract::{DynamicFusionMapSpace, FusionOperand};
use crate::probe::{self, Event};
use crate::{TreeTransformOperation, TreeTransformOperationKind};
use symtn_core::{
    FermionParityFusionRule, FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg,
    U1FusionRule,
};
use symtn_operations::{OutputAxisOrder, TensorContractSpec};

std::thread_local! {
    static OPERAND_PREFLIGHT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn rejecting_contract_preflight(
    _rule: &U1FusionRule,
    request: MetadataRequest<'_>,
) -> Result<MetadataOutput, crate::OperationError> {
    OPERAND_PREFLIGHT_CALLS.set(OPERAND_PREFLIGHT_CALLS.get() + 1);
    if !matches!(request, MetadataRequest::ContractHomSpaceMatches { .. }) {
        return Err(crate::OperationError::InvalidArgument {
            message: "operand plan prepared a layout during preflight",
        });
    }
    Err(crate::OperationError::InvalidArgument {
        message: "operand plan called bound contract preflight",
    })
}

fn single_sector_space(rule: &U1FusionRule, dimensions: [usize; 4]) -> DynamicFusionMapSpace {
    let homspace = FusionTreeHomSpace::from_sector_ids(
        [(0, dimensions[0]), (0, dimensions[1])],
        [(0, dimensions[2]), (0, dimensions[3])],
    );
    DynamicFusionMapSpace::from_final_homspace(rule, homspace).unwrap()
}

fn selected_contract_axes(
    lhs_dimensions: [usize; 4],
    rhs_dimensions: [usize; 4],
) -> (Vec<usize>, Vec<usize>) {
    let rule = U1FusionRule;
    let lhs = single_sector_space(&rule, lhs_dimensions);
    let rhs = single_sector_space(&rule, rhs_dimensions);
    let dst = single_sector_space(
        &rule,
        [
            lhs_dimensions[0],
            lhs_dimensions[1],
            rhs_dimensions[2],
            rhs_dimensions[3],
        ],
    );
    let plan = prepare_tensorcontract_fusion_plan_dyn_raw(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        TensorContractSpec::with_default_output_order(&[2, 3], &[1, 0]),
    )
    .unwrap();
    assert_eq!(
        plan.lhs_transform().kind(),
        TreeTransformOperationKind::Permute,
        "lhs lowering must be a permutation"
    );
    assert_eq!(
        plan.rhs_transform().kind(),
        TreeTransformOperationKind::Permute,
        "rhs lowering must be a permutation"
    );
    (
        plan.lhs_transform().domain_permutation().to_vec(),
        plan.rhs_transform().codomain_permutation().to_vec(),
    )
}

#[test]
fn operand_plan_preserves_the_bound_layout_capability() {
    // What: prelowered candidate planning reaches the bound dispatcher
    // exactly once through an unprepared contraction-HomSpace request.
    let rule = U1FusionRule;
    let lhs_typed = single_sector_space(&rule, [2, 3, 4, 5]);
    let rhs_typed = single_sector_space(&rule, [5, 4, 6, 7]);
    let lhs = lhs_typed;
    let rhs = rhs_typed;
    let dst = single_sector_space(&rule, [2, 3, 6, 7]);
    let lhs_layout = FusionOperand::direct(&lhs)
        .prepare(&rule, encoded_layout_primer::<U1FusionRule>)
        .unwrap();
    let rhs_layout = FusionOperand::direct(&rhs)
        .prepare(&rule, encoded_layout_primer::<U1FusionRule>)
        .unwrap();
    let axes = || TensorContractSpec::with_default_output_order(&[2, 3], &[1, 0]);

    OPERAND_PREFLIGHT_CALLS.set(0);
    assert_eq!(
        prepare_tensorcontract_fusion_plan_dyn_prelowered_canonical(
            &rule,
            &dst,
            &lhs_layout,
            &rhs_layout,
            axes(),
            rejecting_contract_preflight,
        )
        .unwrap_err(),
        crate::OperationError::InvalidArgument {
            message: "operand plan called bound contract preflight",
        }
    );
    assert_eq!(OPERAND_PREFLIGHT_CALLS.get(), 1);
}

#[test]
fn candidates_keep_lhs_rhs_pairs_intact() {
    let candidates = contracted_axis_order_candidates(&[3, 1, 2], &[6, 8, 4]);
    assert_eq!(candidates[0].lhs(), &[1, 2, 3]);
    assert_eq!(candidates[0].rhs(), &[8, 4, 6]);
    assert_eq!(candidates[1].lhs(), &[2, 3, 1]);
    assert_eq!(candidates[1].rhs(), &[4, 6, 8]);
    assert_eq!(candidates.len(), 2);
}

#[test]
fn already_canonical_axes_do_not_duplicate_candidates() {
    let candidates = contracted_axis_order_candidates(&[0, 2], &[1, 3]);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].lhs(), &[0, 2]);
    assert_eq!(candidates[0].rhs(), &[1, 3]);
}

#[test]
fn duplicate_axis_values_use_stable_pair_order() {
    let candidates = contracted_axis_order_candidates(&[2, 1, 2], &[7, 3, 5]);
    assert_eq!(candidates[0].lhs(), &[1, 2, 2]);
    assert_eq!(candidates[0].rhs(), &[3, 7, 5]);
}

#[test]
fn lhs_sorted_candidate_wins_when_rhs_is_the_smaller_replay() {
    // What: crossed pairs lower to the LHS-sorted plan when only the small RHS is materialized.
    assert_eq!(
        selected_contract_axes([16, 16, 2, 3], [3, 2, 1, 1]),
        (vec![2, 3], vec![1, 0])
    );
}

#[test]
fn rhs_sorted_candidate_wins_when_lhs_is_the_smaller_replay() {
    // What: the same crossed pairs lower to the RHS-sorted plan after operand sizes reverse.
    assert_eq!(
        selected_contract_axes([1, 1, 2, 3], [3, 2, 16, 16]),
        (vec![3, 2], vec![0, 1])
    );
}

#[test]
fn canonical_selector_chooses_reverse_when_it_avoids_both_forward_transforms() {
    let rule = U1FusionRule;
    let lhs = single_sector_space(&rule, [2, 3, 5, 7]);
    let rhs = single_sector_space(&rule, [11, 13, 3, 2]);
    let dst = single_sector_space(&rule, [11, 13, 5, 7]);
    let axes = TensorContractSpec::new(&[1, 0], &[2, 3], OutputAxisOrder::from_axes(&[2, 3, 0, 1]));
    let facts = prepare_tensorcontract_fusion_candidate_facts_dyn_raw(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        axes,
    )
    .unwrap();
    let selected = super::prepare_tensorcontract_fusion_plan_dyn_raw_canonical(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        axes,
    )
    .unwrap();

    assert_eq!(facts.len(), 4);
    assert!(facts[..2]
        .iter()
        .all(|candidate| candidate.total_materialized_elements() > 0));
    assert!(
        facts[2..]
            .iter()
            .map(|candidate| candidate.total_materialized_elements())
            .min()
            .unwrap()
            < facts[..2]
                .iter()
                .map(|candidate| candidate.total_materialized_elements())
                .min()
                .unwrap()
    );
    assert_eq!(selected.orientation(), FusionContractOrientation::RhsLhs);
    assert_eq!(
        selected.lhs_transform(),
        &TreeTransformOperation::permute([1, 0], [2, 3])
    );
    assert_eq!(
        selected.rhs_transform(),
        &TreeTransformOperation::permute([0, 1], [2, 3])
    );
    assert!(selected.output_transform_is_identity());
}

#[test]
fn equal_cost_keeps_lhs_first_across_repeats_and_thread_counts() {
    // What: an equal allocation cost always selects the stable LHS-sorted candidate.
    for threads in [1, 2, 4] {
        let mut pool = symtn_operations::host_pool::test_pool(threads);
        for _ in 0..4 {
            assert_eq!(
                pool.install(|_engine| selected_contract_axes([1, 1, 2, 3], [3, 2, 1, 1])),
                (vec![2, 3], vec![1, 0])
            );
        }
    }
}

#[test]
fn complete_selector_skips_loser_layouts() {
    let rule = U1FusionRule;
    let lhs = single_sector_space(&rule, [16, 16, 2, 3]);
    let rhs = single_sector_space(&rule, [3, 2, 1, 1]);
    let dst = single_sector_space(&rule, [16, 16, 1, 1]);
    let axes = TensorContractSpec::with_default_output_order(&[2, 3], &[1, 0]);
    let scored_candidates = contracted_axis_order_candidates(&[2, 3], &[1, 0]).len()
        * crate::contract::fusion::CACHED_ORIENTATIONS.len();

    let candidate_score_calls_rec = probe::record();
    let candidate_build_calls_rec = probe::record();
    prepare_tensorcontract_fusion_plan_dyn_raw_canonical(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        axes,
    )
    .unwrap();
    // What: Complete cold selection performs one semantic HomSpace preflight
    // and scores all stable candidates without constructing their layouts.
    assert_eq!(
        candidate_score_calls_rec.get(Event::CandidateScore),
        scored_candidates
    );
    assert_eq!(
        (
            candidate_build_calls_rec.get(Event::ContractPreflight),
            candidate_build_calls_rec.get(Event::CandidateLayoutProbe)
        ),
        (1, 0)
    );
}

#[test]
fn complete_fz2_twist_cost_matches_exact_probe() {
    let rule = FermionParityFusionRule::new();
    let odd = SectorId::new(1);
    let space = |codomain_dual: bool, domain_dual: bool| {
        DynamicFusionMapSpace::from_final_homspace(
            &rule,
            FusionTreeHomSpace::new(
                FusionProductSpace::new([SectorLeg::new([(odd, 1)], codomain_dual)]),
                FusionProductSpace::new([SectorLeg::new([(odd, 1)], domain_dual)]),
            ),
        )
        .unwrap()
    };
    let lhs = space(false, true);
    let rhs = space(true, false);
    let dst = space(false, false);
    let axis_order = contracted_axis_order_candidates(&[1], &[0]).remove(0);
    let axes = TensorContractSpec::with_default_output_order(axis_order.lhs(), axis_order.rhs());
    let plan =
        super::compile_tensorcontract_fusion_plan_from_spaces(&dst, &lhs, &rhs, axes, false, false)
            .unwrap();

    let canonical = |space: &DynamicFusionMapSpace| {
        super::super::super::dynamic::storage_layout_is_canonical(&rule, space)
    };
    let complete = super::score_complete_fusion_contract_candidate(
        |homspace, axes| super::source_contract_homspace_requires_twist(&rule, homspace, axes),
        &super::CanonicalLayouts::new(&canonical),
        &dst,
        &lhs,
        &rhs,
        axis_order.clone(),
        &super::CandidatePlan::from_plan(&plan),
    )
    .unwrap();
    let exact = super::score_fusion_contract_candidate(
        &rule,
        &dst,
        &FusionOperand::direct(&lhs),
        &FusionOperand::direct(&rhs),
        axis_order,
        plan,
        super::encoded_layout_probe,
        None,
    )
    .unwrap()
    .facts;

    // What: Complete structural scoring observes the same odd RHS twist
    // and materialization cost as the exact transformed-layout probe.
    assert!(complete.rhs_requires_twist());
    assert_eq!(complete, exact);
}

#[test]
fn asymmetric_u1_candidates_expose_separate_source_components() {
    // What: each paired U1 candidate reports the exact source it must
    // materialize, rather than exposing only the winning total.
    let rule = U1FusionRule;
    let lhs = single_sector_space(&rule, [16, 16, 2, 3]);
    let rhs = single_sector_space(&rule, [3, 2, 1, 1]);
    let dst = single_sector_space(&rule, [16, 16, 1, 1]);
    let facts = prepare_tensorcontract_fusion_candidate_facts_dyn_raw(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        TensorContractSpec::with_default_output_order(&[2, 3], &[1, 0]),
    )
    .unwrap();

    assert_eq!(facts.len(), 4);
    assert_eq!(facts[0].axis_order().lhs(), &[2, 3]);
    assert_eq!(facts[0].axis_order().rhs(), &[1, 0]);
    assert_eq!(facts[0].orientation(), FusionContractOrientation::LhsRhs);
    assert!(!facts[0].lhs_conjugate());
    assert!(!facts[0].rhs_conjugate());
    assert!(facts[0].lhs_exact_identity_borrowable());
    assert!(!facts[0].rhs_exact_identity_borrowable());
    assert!(!facts[0].rhs_requires_twist());
    assert!(facts[0].output_exact_identity());
    assert_eq!(facts[0].lhs_materialized_elements(), 0);
    assert_eq!(facts[0].rhs_materialized_elements(), 6);
    assert_eq!(facts[0].output_materialized_elements(), 0);
    assert_eq!(facts[0].total_materialized_elements(), 6);

    assert_eq!(facts[1].axis_order().lhs(), &[3, 2]);
    assert_eq!(facts[1].axis_order().rhs(), &[0, 1]);
    assert!(!facts[1].lhs_exact_identity_borrowable());
    assert!(facts[1].rhs_exact_identity_borrowable());
    assert_eq!(facts[1].lhs_materialized_elements(), 1_536);
    assert_eq!(facts[1].rhs_materialized_elements(), 0);
    assert_eq!(facts[1].output_materialized_elements(), 0);
    assert_eq!(facts[1].total_materialized_elements(), 1_536);
    assert_eq!(facts[2].orientation(), FusionContractOrientation::RhsLhs);
    assert_eq!(facts[3].orientation(), FusionContractOrientation::RhsLhs);
}

#[test]
fn nonidentity_output_is_one_checked_score_component() {
    // What: a requested nonidentity output order contributes exactly one
    // complete destination buffer to every current candidate.
    let rule = U1FusionRule;
    let lhs = single_sector_space(&rule, [11, 13, 2, 3]);
    let rhs = single_sector_space(&rule, [3, 2, 5, 7]);
    let dst = single_sector_space(&rule, [13, 11, 7, 5]);
    let facts = prepare_tensorcontract_fusion_candidate_facts_dyn_raw(
        &rule,
        &dst,
        crate::FusionOperand::direct(&lhs),
        crate::FusionOperand::direct(&rhs),
        TensorContractSpec::new(&[2, 3], &[1, 0], OutputAxisOrder::from_axes(&[1, 0, 3, 2])),
    )
    .unwrap();
    let dst_elements = dst.required_len().unwrap();

    assert_eq!(facts.len(), 4);
    for candidate in facts {
        assert!(!candidate.output_exact_identity());
        assert_eq!(candidate.output_materialized_elements(), dst_elements);
        assert_eq!(
            candidate.total_materialized_elements(),
            candidate.lhs_materialized_elements()
                + candidate.rhs_materialized_elements()
                + dst_elements
        );
    }
}

#[test]
fn source_conjugation_is_an_explicit_candidate_fact() {
    // What: adjoint lowering records storage conjugation independently
    // from axis order and charges the affected source exactly once.
    let rule = U1FusionRule;
    let sector = SectorId::from(symtn_core::U1Irrep::new(0).unwrap());
    let vector_space = || {
        DynamicFusionMapSpace::from_final_homspace(
            &rule,
            FusionTreeHomSpace::new(
                FusionProductSpace::new([SectorLeg::new([(sector, 1)], false)]),
                FusionProductSpace::new(Vec::<SectorLeg>::new()),
            ),
        )
        .unwrap()
    };
    let lhs = vector_space();
    let rhs = vector_space();
    let dst = DynamicFusionMapSpace::from_final_homspace(
        &rule,
        FusionTreeHomSpace::new(
            FusionProductSpace::new([SectorLeg::new([(sector, 1)], true)]),
            FusionProductSpace::new([SectorLeg::new([(sector, 1)], true)]),
        ),
    )
    .unwrap();
    let facts = prepare_tensorcontract_fusion_candidate_facts_dyn_raw(
        &rule,
        &dst,
        crate::FusionOperand::adjoint(&lhs),
        crate::FusionOperand::direct(&rhs),
        TensorContractSpec::new(&[], &[], OutputAxisOrder::identity()),
    )
    .unwrap();

    assert_eq!(facts.len(), 2);
    assert!(facts[0].lhs_conjugate());
    assert!(!facts[0].rhs_conjugate());
    assert!(!facts[0].lhs_exact_identity_borrowable());
    assert_eq!(facts[0].lhs_materialized_elements(), 1);
    assert_eq!(
        facts[0].total_materialized_elements(),
        facts[0].lhs_materialized_elements()
            + facts[0].rhs_materialized_elements()
            + facts[0].output_materialized_elements()
    );
    assert_eq!(facts[1].orientation(), FusionContractOrientation::RhsLhs);
    assert!(!facts[1].lhs_exact_identity_borrowable());

    let candidate = contracted_axis_order_candidates(&[], &[]).remove(0);
    let reverse = prepare_tensorcontract_fusion_plan_dyn_raw_with_axis_order_and_orientation(
        &rule,
        &dst,
        crate::FusionOperand::adjoint(&lhs),
        crate::FusionOperand::direct(&rhs),
        TensorContractSpec::new(&[], &[], OutputAxisOrder::identity()),
        &candidate,
        FusionContractOrientation::RhsLhs,
    )
    .unwrap();
    assert_eq!(reverse.orientation(), FusionContractOrientation::RhsLhs);
    assert!(reverse.lhs_source_conjugate());
    assert!(!reverse.rhs_source_conjugate());
}
