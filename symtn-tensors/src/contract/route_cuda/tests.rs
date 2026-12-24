use symtn_operations::TreeTransformBlockSpec;

use super::*;

/// The member count is checked without a device.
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
    let narrower = [CudaRegion::new(vec![1, 4], vec![1, 5], 3).unwrap()];
    assert!(!zeros_cover(&known, &narrower));
    assert!(!zeros_cover(&narrower, &known));
    assert!(!zeros_cover(&[], &known));
    assert!(!zeros_cover(&known, &[]));
}

/// A call that must zero blocks, or whose buffer is new, leaves no record
/// until its core step finishes; a covered call fills nothing and keeps it.
#[test]
fn the_zero_record_holds_only_what_a_finished_core_step_left() {
    let block = |offset| vec![CudaRegion::new(vec![2, 4], vec![1, 9], offset).unwrap()];
    let (this, other) = (block(3), block(5));
    let mut record = Vec::new();
    assert_eq!(regions_to_zero(&mut record, false, &this), this);
    assert!(record.is_empty());
    record = this.clone();
    assert!(regions_to_zero(&mut record, false, &this).is_empty());
    assert_eq!(record, this);
    assert_eq!(regions_to_zero(&mut record, false, &other), other);
    assert!(record.is_empty());
    record = this.clone();
    assert!(regions_to_zero(&mut record, true, &this).is_empty());
    assert!(record.is_empty());
}

/// A member replay takes a Single move of any nonzero coefficient, and
/// refuses a zero coefficient, a zero θ, a recoupling and a conjugated read.
#[test]
fn member_admission_takes_nonzero_unconjugated_single_moves_only() {
    let structure = Arc::new(BlockStructure::packed_column_major(1, [vec![2], vec![2]]).unwrap());
    let compile = |specs: &[TreeTransformBlockSpec<f64>], conjugate| {
        TreeTransformStructure::compile_structures_with_storage_conjugation(
            &structure, &structure, specs, conjugate,
        )
        .unwrap()
    };
    let single = |coefficient| compile(&[TreeTransformBlockSpec::single(0, 0, coefficient)], false);
    for coefficient in [1.0, -1.0, 1.0000000000000002, f64::from_bits(1)] {
        admit_member_transform(&single(coefficient), &[(0, -1.0)]).unwrap();
    }
    let recoupling =
        TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![0.6, 0.8, -0.8, 0.6]);
    for (transform, scales) in [
        (single(0.0), &[][..]),
        (single(1.0), &[(0, 0.0)]),
        (compile(&[recoupling], false), &[]),
        (
            compile(&[TreeTransformBlockSpec::single(0, 0, 1.0)], true),
            &[],
        ),
    ] {
        assert!(matches!(
            admit_member_transform(&transform, scales),
            Err(OperationError::UnsupportedDeviceTreeTransform { .. })
        ));
    }
}
