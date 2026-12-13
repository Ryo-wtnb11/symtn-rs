use super::*;

#[test]
fn declined_plan_is_an_internal_layout_error() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let plan = CatCopyPlan {
        required_len: 10,
        copies: vec![
            OwnedCatCopy::new(0, 2, 4, [2, 1], [1, 2], 2, 4..10, false),
            OwnedCatCopy::new(1, 2, 6, [2, 2], [2, 1], 2, 4..10, false),
            OwnedCatCopy::new(0, 0, 0, [2, 1], [1, 2], 2, 0..4, false),
            OwnedCatCopy::new(1, 0, 2, [2, 1], [1, 2], 2, 0..4, false),
        ],
        side: Side::Domain,
    };
    let error = plan
        .execute(
            &mut engine.engines(),
            [
                CatOperandData::Dense(&[1.0, 2.0, 3.0, 4.0]),
                CatOperandData::Dense(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            ],
        )
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Internal(what) if what.contains("declined by the fast-path prover")
    ));
}
