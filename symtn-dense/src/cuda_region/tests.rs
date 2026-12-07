use super::*;

#[test]
fn gather_rows_are_checked_for_bounds_and_overlap_before_any_work() {
    // What: every entry is inside the source and destination rows, and
    // no two destination slices share a row; a later bad entry rejects
    // the whole list.
    assert!(validate_gather_rows(4, 6, &[(0, 0, 2), (2, 3, 2), (0, 5, 1)]).is_ok());
    assert!(
        matches!(validate_gather_rows(4, 6, &[(0, 0, 2), (0, 5, 2)]), Err(message) if message.contains("row entry 1") && message.contains("exceeds"))
    );
    assert!(
        matches!(validate_gather_rows(4, 6, &[(0, 0, 2), (3, 2, 2)]), Err(message) if message.contains("row entry 1") && message.contains("exceeds"))
    );
    assert!(validate_gather_rows(4, 6, &[(0, 0, 3), (0, 2, 2)])
        .unwrap_err()
        .contains("write the same destination rows"));
    assert!(validate_gather_rows(4, 6, &[(0, 1, 0), (0, 1, 2)]).is_ok());
    assert!(
        matches!(validate_gather_rows(4, 6, &[(usize::MAX, 0, 2)]), Err(message) if message.contains("row entry 0") && message.contains("exceeds"))
    );
}

#[test]
fn region_rank_disagreement_is_a_typed_rank_mismatch() {
    assert!(matches!(
        CudaRegion::new(vec![2, 3], vec![1], 0),
        Err(DenseError::RankMismatch {
            shape: 2,
            strides: 1
        })
    ));
}

#[test]
fn an_assigned_region_equals_a_new_one_and_keeps_its_rank_check() {
    let mut region = CudaRegion::new(vec![2, 3, 4], vec![1, 2, 6], 5).unwrap();
    region.assign(&[3, 2], [2, 1], 9).unwrap();
    assert_eq!(region, CudaRegion::new(vec![3, 2], vec![2, 1], 9).unwrap());
    assert!(matches!(
        region.assign(&[2, 3], [1], 0),
        Err(DenseError::RankMismatch {
            shape: 2,
            strides: 1
        })
    ));
}

#[test]
fn packed_region_strides_are_column_major() {
    let region = CudaRegion::packed(&[2, 3, 4], 7).unwrap();
    assert_eq!(region.strides(), &[1, 2, 6]);
    assert_eq!(region.dims(), &[2, 3, 4]);
    assert_eq!(region.offset(), 7);
    assert_eq!(region.element_count().unwrap(), 24);
    assert!(!region.is_empty());
}

#[test]
fn the_injectivity_rule_is_the_one_the_host_proves_layouts_with() {
    // Every axis order of a dense block, which is what a baked tree
    // layout produces.
    for strides in [vec![1, 2, 6], vec![12, 1, 3], vec![6, 2, 1]] {
        let region = CudaRegion::new(vec![2, 3, 2], strides.clone(), 0).unwrap();
        assert!(region.is_injective(), "{strides:?} must be injective");
    }
    // A gapped sub-block of a wider parent: strides exceed the span of
    // the faster axes without being a multiple of them.
    let gapped = CudaRegion::new(vec![3, 2], vec![1, 8], 0).unwrap();
    assert!(gapped.is_injective());
    // Interleaved but injective: positions 0, 2, 3, 5. The host proves
    // this one, and so must the device — the strict "next stride is a
    // multiple of the previous span" rule would reject it.
    let interleaved = CudaRegion::new(vec![2, 2], vec![2, 3], 0).unwrap();
    assert!(interleaved.is_injective());
    // Genuinely non-injective: a repeated (stride 0) axis of extent > 1.
    let broadcast = CudaRegion::new(vec![4, 4], vec![1, 0], 0).unwrap();
    assert!(!broadcast.is_injective());
    // Genuinely non-injective: positions 0,1,2, 2,3,4, 4,5,6.
    let overlapping = CudaRegion::new(vec![3, 3], vec![1, 2], 0).unwrap();
    assert!(!overlapping.is_injective());
    // A stride 0 axis of extent 1 addresses one element, so it is fine.
    let unit = CudaRegion::new(vec![4, 1], vec![1, 0], 0).unwrap();
    assert!(unit.is_injective());
}

#[test]
fn region_bounds_are_checked_against_the_buffer_length() {
    let region = CudaRegion::new(vec![2, 3], vec![1, 4], 2).unwrap();
    // Last position is 2 + 1*1 + 2*4 = 11.
    assert_eq!(region.last_position().unwrap(), 11);
    assert!(validate_region(&region, 12).is_ok());
    assert!(matches!(
        validate_region(&region, 11),
        Err(DenseError::OutOfBounds)
    ));
}

#[test]
fn region_metadata_overflow_is_typed_rather_than_wrapping() {
    let huge = CudaRegion::new(vec![usize::MAX, 2], vec![1, 1], 0).unwrap();
    assert!(matches!(
        huge.element_count(),
        Err(DenseError::ElementCountOverflow)
    ));
    let far = CudaRegion::new(vec![3], vec![usize::MAX], 1).unwrap();
    assert!(matches!(
        far.last_position(),
        Err(DenseError::OffsetOverflow { value: 1 })
    ));
    let wide = CudaRegion::new(vec![2], vec![usize::MAX], 0).unwrap();
    assert!(matches!(
        wide.contraction_view_metadata(),
        Err(DenseError::StrideOverflow { value: usize::MAX })
    ));
    // A zero extent wins over an overflowing product, as it does on the
    // host: the region addresses nothing at all.
    let empty = CudaRegion::new(vec![usize::MAX, 2, 0], vec![1, 1, 1], 0).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn contraction_view_metadata_appends_the_contracted_unit_mode() {
    let region = CudaRegion::new(vec![2, 3], vec![3, 1], 5).unwrap();
    let (dims, strides) = region.contraction_view_metadata().unwrap();
    assert_eq!(dims, vec![2, 3, 1]);
    assert_eq!(strides, vec![3, 1, 1]);
    assert_eq!(region.offset_isize().unwrap(), 5);
}

#[test]
fn retained_heap_bytes_uses_vector_capacity() {
    let mut dims = Vec::with_capacity(7);
    dims.extend([2, 3]);
    let mut strides = Vec::with_capacity(9);
    strides.extend([1, 2]);
    let expected = dims
        .capacity()
        .saturating_add(strides.capacity())
        .saturating_mul(std::mem::size_of::<usize>());
    let region = CudaRegion::new(dims, strides, 0).unwrap();
    assert_eq!(region.retained_heap_bytes(), expected);
}

#[test]
fn the_destination_check_is_available_before_any_submission() {
    // What: a caller preparing regions ahead of time gets the same verdict
    // the submission would give, without a device.
    let interleaved = CudaRegion::new(vec![3, 2], vec![2, 3], 0).unwrap();
    assert!(interleaved
        .validate_as_destination("cuda_tree_transform")
        .is_err());
    let ok = CudaRegion::new(vec![3, 2], vec![1, 3], 0).unwrap();
    assert!(ok.validate_as_destination("cuda_tree_transform").is_ok());
    let empty = CudaRegion::new(vec![0, 2], vec![1, 0], 0).unwrap();
    assert!(empty.validate_as_destination("cuda_tree_transform").is_ok());
}

#[test]
fn a_layout_that_is_not_proven_injective_is_reported_as_unsupported() {
    let region = CudaRegion::new(vec![4, 4], vec![1, 0], 0).unwrap();
    let err = validate_destination_layout("cuda_region_axpby", &region).unwrap_err();
    assert!(matches!(
        err,
        DenseError::Unsupported {
            op: "cuda_region_axpby",
            ..
        }
    ));
    assert!(err.to_string().contains("injective"), "{err}");
}
