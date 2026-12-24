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

/// A call skips the zero fill only for blocks the scratch holds as zeros:
/// the same blocks for no more members. Another block, another member length
/// or an unknown state needs the fill.
#[test]
fn zeros_cover_the_same_blocks_of_fewer_members() {
    let stack = |offset, member_len, members| {
        [CudaRegion::new(vec![2, members], vec![1, member_len], offset).unwrap()]
    };
    let known = stack(3, 5, 4);
    assert!(zeros_cover(&known, &stack(3, 5, 4)));
    assert!(zeros_cover(&known, &stack(3, 5, 1)));
    for needs in [stack(3, 5, 5), stack(0, 5, 4), stack(3, 6, 4)] {
        assert!(!zeros_cover(&known, &needs));
    }
    assert!(!zeros_cover(&[], &known));
    assert!(!zeros_cover(&known, &[]));
}
