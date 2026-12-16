use super::*;
use crate::ir::test_ir;

fn label(s: &str) -> TemporaryLabel {
    TemporaryLabel::new(s)
}

/// `tensor_size` (and thus `pair_cost`) must SATURATE on overflow instead of
/// wrapping. With five legs of dimension 2^14 the true element count is
/// 2^70, far beyond `usize::MAX` (2^64-1 on this target): a plain `.product()`
/// would wrap to a tiny value and mislead the optimizer; the saturating
/// fold must clamp at `usize::MAX`.
#[test]
fn dense_tensor_size_saturates_on_overflow() {
    let big = 1usize << 14; // 16384
                            // Five distinct legs, each dim 2^14 -> product 2^70 > usize::MAX.
    let ir = test_ir(&[&["a", "b", "c", "d", "e"]], &["a", "b", "c", "d", "e"]);
    let infos = vec![DenseTensorInfo::new(vec![big, big, big, big, big])];
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();

    let legs = [label("a"), label("b"), label("c"), label("d"), label("e")];
    assert_eq!(
        cost.tensor_size(&legs),
        usize::MAX,
        "overflowing tensor size must saturate, not wrap"
    );

    // A non-overflowing product is still exact (no behavior change).
    assert_eq!(cost.tensor_size(&[label("a"), label("b")]), big * big);
}

/// `pair_cost` builds on `tensor_size`, so it must saturate too rather than
/// wrap to a small (and misleading) number.
#[test]
fn dense_pair_cost_saturates_on_overflow() {
    let big = 1usize << 14;
    let ir = test_ir(&[&["a", "b", "c"], &["c", "d", "e"]], &["a", "b", "d", "e"]);
    let infos = vec![
        DenseTensorInfo::new(vec![big, big, big]),
        DenseTensorInfo::new(vec![big, big, big]),
    ];
    let cost = DenseCostModel::from_network(&ir, &infos).unwrap();
    // Union of {a,b,c} and {c,d,e} = {a,b,c,d,e}, five legs of 2^14 -> 2^70.
    let lhs = [label("a"), label("b"), label("c")];
    let rhs = [label("c"), label("d"), label("e")];
    assert_eq!(cost.pair_cost(&lhs, &rhs), usize::MAX);
}
