use super::*;

fn layout(shape: &[usize], strides: &[isize], offset: isize) -> FusionScaleBlockLayout {
    FusionScaleBlockLayout {
        block: FusionStridedBlockLayout {
            shape: shape.to_vec(),
            strides: strides.to_vec(),
            offset,
        },
    }
}

#[test]
fn member_zero_regions_append_the_member_axis_and_track_the_largest_block() {
    // What: each inactive block gains a trailing member axis of stride
    // member_len, keeps its own strides and offset, and the largest block
    // (before the member axis) sizes the zero template. No device needed.
    let layouts = [layout(&[2, 3], &[1, 2], 4), layout(&[5], &[1], 10)];
    let zeros = CudaMemberZeroRegions::prepare(&layouts, 16, 3).unwrap();
    let regions: Vec<_> = zeros
        .regions()
        .iter()
        .map(|region| {
            (
                region.dims().to_vec(),
                region.strides().to_vec(),
                region.offset(),
            )
        })
        .collect();
    assert_eq!(
        regions,
        vec![
            (vec![2, 3, 3], vec![1, 2, 16], 4),
            (vec![5, 3], vec![1, 16], 10),
        ]
    );
    assert_eq!(zeros.max_zero_len(), 6);
}

#[test]
fn single_zero_regions_are_the_member_free_case_written_in_place() {
    // What: the single-tensor fill yields the same blocks without the
    // member axis and reuses (truncates) the caller's vector.
    let layouts = [layout(&[2, 3], &[1, 2], 4)];
    let mut regions = vec![CudaRegion::packed(&[7], 0).unwrap(); 3];
    let filled = CudaMemberZeroRegions::fill_single(&mut regions, &layouts).unwrap();
    assert_eq!(filled.len(), 1);
    assert_eq!(filled[0].dims(), &[2, 3]);
    assert_eq!(filled[0].strides(), &[1, 2]);
    assert_eq!(filled[0].offset(), 4);
}

#[test]
fn zero_regions_reject_negative_strides_and_out_of_stack_blocks() {
    // What: a negatively strided block has no device region, and a block
    // reaching past its member slot is rejected before any device work.
    for layouts in [vec![layout(&[2], &[-1], 4)], vec![layout(&[2], &[1], -1)]] {
        assert!(matches!(
            CudaMemberZeroRegions::prepare(&layouts, 8, 2),
            Err(OperationError::Internal { .. })
        ));
        assert!(matches!(
            CudaMemberZeroRegions::fill_single(&mut Vec::new(), &layouts),
            Err(OperationError::Internal { .. })
        ));
        assert!(matches!(
            CudaMemberZeroRegions::admit(&layouts),
            Err(OperationError::Internal { message })
                if message == "device contraction cannot zero a negatively strided destination block"
        ));
    }
    assert!(matches!(
        CudaMemberZeroRegions::prepare(&[layout(&[4], &[1], 6)], 8, 2),
        Err(OperationError::Dense(symtn_dense::DenseError::OutOfBounds))
    ));
}
