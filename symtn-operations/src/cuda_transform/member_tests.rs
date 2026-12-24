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
