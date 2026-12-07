use super::*;

/// The member count is checked without a device, before any workspace
/// or context is touched.
#[test]
fn member_admission_rejects_an_empty_stack_without_a_device() {
    assert!(admit_member_call(1).is_ok());
    assert!(matches!(
        admit_member_call(0),
        Err(OperationError::InvalidArgument { .. })
    ));
}
