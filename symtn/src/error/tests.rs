use super::*;

#[test]
fn lower_internal_invariants_are_the_facade_internal_error() {
    let message = "a lower invariant";
    assert_eq!(
        Error::from(OperationError::Internal { message }),
        Error::Internal(message)
    );
    assert!(matches!(
        Error::from(OperationError::StructureMismatch { tensor: "dst" }),
        Error::Internal(_)
    ));
}
