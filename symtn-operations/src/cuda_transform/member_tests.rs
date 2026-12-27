use super::*;

#[test]
fn an_operand_holds_one_or_more_whole_members() {
    assert_eq!(member_len(12, 3).unwrap(), 4);
    assert_eq!(member_len(0, 3).unwrap(), 0);
    for (len, members) in [(12, 0), (0, 0), (12, 5), (2, 3)] {
        assert!(matches!(
            member_len(len, members),
            Err(OperationError::InvalidArgument { .. })
        ));
    }
}

#[test]
fn a_recoupling_gemm_beyond_its_index_range_is_refused() {
    // What: the rows of a buffered block's GEMM count its elements in every
    // member, and no size of it may exceed `i32::MAX`.
    const MAX: usize = i32::MAX as usize;
    let admit = |[rows, contracted, cols]: [usize; 3], members| {
        let job = |rows, contracted, cols| RecouplingJob {
            dst_offset: 0,
            lhs_offset: 0,
            matrix_offset: 0,
            rows,
            contracted,
            cols,
        };
        admit_recoupling_gemms(&[job(1, 1, 1), job(rows, contracted, cols)], members)
    };
    for (sizes, members) in [
        ([1_000_000, 2, 3], 2147),
        ([MAX, 2, 3], 1),
        ([1, MAX, MAX], 1),
    ] {
        admit(sizes, members).unwrap();
    }
    for (sizes, members) in [
        ([1_000_000, 2, 3], 2148),
        ([MAX + 1, 2, 3], 1),
        ([1, MAX + 1, 3], 1),
        ([1, 2, MAX + 1], 1),
        ([usize::MAX, 2, 3], 2),
    ] {
        assert!(matches!(
            admit(sizes, members),
            Err(OperationError::Dense(DenseError::Unsupported { .. }))
        ));
    }
}
