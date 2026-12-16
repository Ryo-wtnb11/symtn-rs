use super::*;

#[test]
fn checked_fusion_space_error_exposes_its_typed_source() {
    // What: callers can inspect either the structural or algebraic source
    // through the standard error chain without parsing display text.
    let core = CheckedFusionSpaceError::from(CoreError::DimensionMismatch {
        expected: 1,
        actual: 2,
    });
    assert!(std::error::Error::source(&core)
        .is_some_and(|source| source.downcast_ref::<CoreError>().is_some()));
    let algebra = CheckedFusionSpaceError::from(FusionAlgebraError::FusionNotRepresentable {
        left: u1(i32::MAX),
        right: u1(1),
    });
    assert!(std::error::Error::source(&algebra)
        .is_some_and(|source| source.downcast_ref::<FusionAlgebraError>().is_some()));
}
