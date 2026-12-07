use super::*;

fn permutation_axes(
    permutation: OutputAxisOrder<'_>,
    rank: usize,
) -> Result<Vec<usize>, OperationError> {
    permutation_axes_inline(permutation, rank).map(AxisVec::into_vec)
}

fn vec_permutation_axes(
    permutation: OutputAxisOrder<'_>,
    rank: usize,
) -> Result<Vec<usize>, OperationError> {
    match permutation {
        OutputAxisOrder::Identity => Ok((0..rank).collect()),
        OutputAxisOrder::Axes(axes) => {
            if axes.len() != rank {
                return Err(OperationError::InvalidPermutation {
                    axes: axes.to_vec(),
                    rank,
                });
            }
            let mut seen = vec![false; rank];
            for &axis in axes {
                if axis >= rank || seen[axis] {
                    return Err(OperationError::InvalidPermutation {
                        axes: axes.to_vec(),
                        rank,
                    });
                }
                seen[axis] = true;
            }
            Ok(axes.to_vec())
        }
    }
}

#[test]
fn permutation_axes_identity_empty_inline_and_spilled_rank() {
    // rank <= 8 stays in inline SmallVec storage; rank > 8 spills to the heap.
    for rank in [0, 4, 12] {
        let axes = permutation_axes(OutputAxisOrder::identity(), rank).unwrap();
        assert_eq!(axes, (0..rank).collect::<Vec<_>>());
    }
}

#[test]
fn permutation_axes_explicit_inline_and_spilled_round_trip() {
    let inline = vec![3usize, 1, 0, 2];
    let spilled: Vec<usize> = (0..12).rev().collect();
    for requested in [inline, spilled] {
        let rank = requested.len();
        let axes = permutation_axes(OutputAxisOrder::from_axes(&requested), rank).unwrap();
        assert_eq!(axes, requested);
        assert_eq!(
            axes,
            vec_permutation_axes(OutputAxisOrder::from_axes(&requested), rank).unwrap()
        );
    }
}

#[test]
fn permutation_axes_wrong_length_errors() {
    let requested = [0usize, 1];
    let err = permutation_axes(OutputAxisOrder::from_axes(&requested), 3).unwrap_err();
    match err {
        OperationError::InvalidPermutation { axes, rank } => {
            assert_eq!(axes, requested.to_vec());
            assert_eq!(rank, 3);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn permutation_axes_out_of_range_errors() {
    let requested = [0usize, 1, 5];
    let err = permutation_axes(OutputAxisOrder::from_axes(&requested), 3).unwrap_err();
    assert!(matches!(err, OperationError::InvalidPermutation { .. }));
}

#[test]
fn permutation_axes_duplicate_errors() {
    let requested = [0usize, 1, 1];
    let err = permutation_axes(OutputAxisOrder::from_axes(&requested), 3).unwrap_err();
    assert!(matches!(err, OperationError::InvalidPermutation { .. }));
}

#[test]
fn permutation_axes_inline_matches_vec_variant_on_error() {
    let requested = [2usize, 2, 0];
    let inline_err =
        permutation_axes_inline(OutputAxisOrder::from_axes(&requested), 3).unwrap_err();
    let vec_err = vec_permutation_axes(OutputAxisOrder::from_axes(&requested), 3).unwrap_err();
    assert_eq!(inline_err, vec_err);
}

#[test]
fn from_axis_vecs_inline_round_trips_new() {
    let lhs = vec![0usize, 1];
    let rhs = vec![1usize, 0];
    let out = vec![2usize, 3];
    let via_new = TensorContractSpecOwned::new(lhs.clone(), rhs.clone(), out.clone());
    let via_axis_vecs = TensorContractSpecOwned::from_axis_vecs(
        AxisVec::from_vec(lhs.clone()),
        AxisVec::from_vec(rhs.clone()),
        AxisVec::from_vec(out.clone()),
    );
    assert_eq!(via_new, via_axis_vecs);
    assert_eq!(via_new.lhs_contracting_axes(), lhs.as_slice());
    assert_eq!(via_new.rhs_contracting_axes(), rhs.as_slice());
    assert_eq!(via_new.output_axes(), out.as_slice());
}

#[test]
fn from_axis_vecs_empty_axes() {
    let spec =
        TensorContractSpecOwned::from_axis_vecs(AxisVec::new(), AxisVec::new(), AxisVec::new());
    assert!(spec.lhs_contracting_axes().is_empty());
    assert!(spec.rhs_contracting_axes().is_empty());
    assert!(spec.output_axes().is_empty());
}

#[test]
fn from_axis_vecs_spilled_rank() {
    // rank > 8 forces the SmallVec to spill; as_spec() must still reflect
    // the stored axes faithfully.
    let lhs: Vec<usize> = (0..12).collect();
    let rhs: Vec<usize> = (0..10).collect();
    let out: Vec<usize> = (0..12).chain(0..10).collect();
    let spec = TensorContractSpecOwned::from_axis_vecs(
        AxisVec::from_vec(lhs.clone()),
        AxisVec::from_vec(rhs.clone()),
        AxisVec::from_vec(out.clone()),
    );
    assert_eq!(spec.lhs_contracting_axes(), lhs.as_slice());
    assert_eq!(spec.rhs_contracting_axes(), rhs.as_slice());
    assert_eq!(spec.output_axes(), out.as_slice());

    let as_spec = spec.as_spec();
    assert_eq!(as_spec.lhs_contracting_axes(), lhs.as_slice());
    assert_eq!(as_spec.rhs_contracting_axes(), rhs.as_slice());
    assert_eq!(
        as_spec.output_permutation(),
        OutputAxisOrder::from_axes(&out)
    );
}
