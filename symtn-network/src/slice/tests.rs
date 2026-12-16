use super::*;
use crate::ir::test_ir;
use crate::plan::{dense_steps_from_active_pair_path, PairOrientation};
use crate::{ActivePair, DenseTensorInfo};

#[test]
fn symmetric_slice_count_overflow_is_typed() {
    assert_eq!(
        checked_slice_count([u128::MAX, 2]),
        Err(SliceError::SliceCountOverflow)
    );
    assert_eq!(checked_slice_count([u128::MAX, 2, 0]), Ok(0));
}

fn chain_abc(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
) -> (NetworkIR, ContractionPlan, DenseCostModel) {
    // "ab,bc,cd->ad" with the order fixed to create the intermediate "ac"
    // (= a*c). Internal index c lives in "ac", so slicing c shrinks the
    // peak intermediate; outputs a,d are not sliceable.
    let ir = test_ir(&[&["a", "b"], &["b", "c"], &["c", "d"]], &["a", "d"]);
    let infos = vec![
        DenseTensorInfo::new(vec![a, b]),
        DenseTensorInfo::new(vec![b, c]),
        DenseTensorInfo::new(vec![c, d]),
    ];
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    let path = vec![ActivePair::new(0, 1), ActivePair::new(0, 1)];
    let plan = ContractionPlan::from_steps(
        &ir,
        dense_steps_from_active_pair_path(&ir, &path, &cost, PairOrientation::AsGiven).unwrap(),
    )
    .unwrap();
    (ir, plan, cost)
}

/// By hand, for `ab,bc,cd->ad` with dims a=2, b=2, c=8, d=2 and the order
/// `(ab,bc)->ac`, then `(ac,cd)->ad`: the steps cost `a*b*c` and `a*c*d`
/// elements, so slicing `c` (internal, dim 8) leaves `2*2*1 + 2*1*2 = 8`
/// per slice over 8 slices. Slicing the output `a` too halves the work per
/// slice (`2*1*1 + 1*1*2 = 4`) and doubles the slices (16).
#[test]
fn flops_and_kinds_follow_sliced_labels() {
    let (ir, plan, cost) = chain_abc(2, 2, 8, 2);
    let (a, c) = (TemporaryLabel::new("a"), TemporaryLabel::new("c"));
    let kinds = |plan: &SlicePlan| {
        plan.sliced_with_kinds()
            .map(|(_, kind)| kind)
            .collect::<Vec<_>>()
    };

    let internal = slice_plan_for(&ir, &plan, &cost, std::slice::from_ref(&c));
    assert_eq!(kinds(&internal), [SliceKind::Internal]);
    assert_eq!(internal.per_slice_flops(), 8.0);
    assert_eq!(internal.nslices(), 8);

    let both = slice_plan_for(&ir, &plan, &cost, &[c, a]);
    assert_eq!(kinds(&both), [SliceKind::Output, SliceKind::Internal]);
    assert_eq!(both.per_slice_flops(), 4.0);
    assert_eq!(both.nslices(), 16);

    let none = slice_plan_for(&ir, &plan, &cost, &[]);
    assert!(kinds(&none).is_empty());
    assert_eq!(none.per_slice_flops(), 64.0);
    assert_eq!(none.nslices(), 1);
}

#[test]
fn greedy_slice_reaches_target_width() {
    // Intermediate "ac" = a*c = 2*8 = 16 is the peak; output "ad" = 4.
    // target 8 forces slicing the internal index c.
    let (ir, plan, cost) = chain_abc(2, 2, 8, 2);
    let sp = greedy_slice(&ir, &plan, &cost, 8, SliceLabels::InternalOnly);

    assert_eq!(sp.unsliced_width(), 16);
    assert!(!sp.is_empty(), "expected slicing to be required");
    assert!(
        sp.sliced_width() <= 8,
        "sliced width {} should be <= 8",
        sp.sliced_width()
    );
    // Only internal "c" can shrink the "ac" intermediate.
    assert_eq!(sp.sliced_indices(), &[TemporaryLabel::new("c")]);

    let expected: u128 = sp
        .sliced_indices()
        .iter()
        .map(|l| cost.dim(l).unwrap() as u128)
        .product();
    assert_eq!(sp.nslices(), expected);
}

#[test]
fn slice_plan_text_roundtrip_preserves_output_kinds() {
    let (ir, plan, cost) = chain_abc(6, 1, 1, 6);
    let sp = greedy_slice(&ir, &plan, &cost, 6, SliceLabels::IncludeOutput);
    assert!(sp.has_output_slices());

    let text = sp.to_text();
    let restored = SlicePlan::from_text(&text).unwrap();
    assert_eq!(restored, sp);
}
