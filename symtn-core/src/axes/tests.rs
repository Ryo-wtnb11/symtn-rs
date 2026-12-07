use super::*;

#[test]
fn permutation_accepts_bijections_and_rejects_each_misuse() {
    assert_eq!(validate_permutation(&[], 0), Ok(()));
    assert_eq!(validate_permutation(&[2, 0, 1], 3), Ok(()));
    assert_eq!(
        validate_permutation(&[0, 1], 3),
        Err(AxisError::Length {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        validate_permutation(&[0, 3, 1], 3),
        Err(AxisError::OutOfRange { axis: 3, rank: 3 })
    );
    assert_eq!(
        validate_permutation(&[1, 0, 1], 3),
        Err(AxisError::Duplicate { axis: 1 })
    );
}

#[test]
fn subset_mask_and_complement_cross_word_boundaries() {
    let rank = 130;
    let axes = [129, 0, 64, 63];
    let mask = validate_axis_subset(&axes, rank).unwrap();
    for axis in 0..rank {
        assert_eq!(mask.contains(axis), axes.contains(&axis), "axis {axis}");
    }
    assert!(!mask.contains(rank));
    assert_eq!(mask.complement().count(), rank - axes.len());
    assert!(!mask.is_full());
    assert_eq!(
        validate_axis_subset(&[64, 64], rank),
        Err(AxisError::Duplicate { axis: 64 })
    );
    assert_eq!(
        validate_axis_subset(&[130], rank),
        Err(AxisError::OutOfRange {
            axis: 130,
            rank: 130
        })
    );
    let mut full = AxisMask::new(3);
    full.insert_all(&[2, 1, 0]).unwrap();
    assert!(full.is_full());
    assert!(AxisMask::new(0).is_full());
}
