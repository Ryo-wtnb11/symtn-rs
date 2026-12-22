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

/// `?` moves a rule-construction error into `External` and keeps it as the
/// source, so `downcast_ref` recovers the original value.
#[test]
fn question_mark_keeps_the_source() {
    use crate::sector::{GroupError, GroupId};
    fn build() -> Result<GroupId, Error> {
        Ok(GroupId::su(0)?)
    }
    let want = GroupId::su(0).unwrap_err();
    let err = build().unwrap_err();
    assert!(matches!(err, Error::External(_)));
    let source = std::error::Error::source(&err).unwrap();
    assert_eq!(source.downcast_ref::<GroupError>(), Some(&want));
}

/// A wrapper whose payload is already the facade's error unwraps to it.
#[test]
fn batch_operation_error_is_itself() {
    let err = Error::from(crate::typed::BatchError::Operation(Error::RuleMismatch));
    assert_eq!(err, Error::RuleMismatch);
}
