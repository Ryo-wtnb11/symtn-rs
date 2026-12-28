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

#[test]
fn physical_provider_error_is_the_source() {
    use crate::sector::{GroupError, GroupId};
    let want = GroupId::su(0).unwrap_err();
    let err = physical_conversion_error(PhysicalConversionError::Provider(want.clone()));
    assert!(matches!(err, Error::External(_)));
    let source = std::error::Error::source(&err).unwrap();
    assert_eq!(source.downcast_ref::<GroupError>(), Some(&want));
}

/// A wrapper whose payload is already the facade's error unwraps to it.
#[test]
fn batch_operation_error_is_itself() {
    let err = Error::from(crate::error::BatchError::Operation(Error::RuleMismatch));
    assert_eq!(err, Error::RuleMismatch);
}

fn route(operation: OperationError) -> Error {
    CheckedGenericPlanError::<std::convert::Infallible>::Operation(operation).into()
}

#[test]
fn checked_plan_errors_reported_at_the_facade_leave_plan() {
    use symtn_core::BraidingStyleKind;
    use symtn_tensors::BraidingOp;

    for internal in [
        OperationError::Internal {
            message: "invariant",
        },
        OperationError::StructureMismatch { tensor: "dst" },
    ] {
        assert!(matches!(route(internal), Error::Internal(_)));
    }
    assert!(matches!(
        route(OperationError::UnsupportedContractionBraiding {
            operation: BraidingOp::Contraction,
            style: BraidingStyleKind::Fermionic,
        }),
        Error::Operation(operation)
            if matches!(*operation, OperationError::UnsupportedContractionBraiding { .. })
    ));
    let plan = route(OperationError::ElementCountOverflow);
    assert!(matches!(plan, Error::CheckedGenericPlan(_)));
    assert!(matches!(
        std::error::Error::source(&plan).and_then(
            |source| source.downcast_ref::<CheckedGenericPlanError<std::convert::Infallible>>()
        ),
        Some(CheckedGenericPlanError::Operation(
            OperationError::ElementCountOverflow
        ))
    ));
}
