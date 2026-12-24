use super::*;

/// What: an inactive sector listed as strided tree blocks is one range, and
/// ranges apart stay apart. Two 2x2 blocks of a 4x2 matrix at 10 tile
/// `10..18`; a row-major 2x3 block at 20 is `20..26`; `[2, 0]` holds nothing.
#[test]
fn inactive_layouts_merge_into_contiguous_ranges() {
    let block = |shape: &[usize], strides: &[isize], offset| FusionScaleBlockLayout {
        block: crate::fusion_replay::FusionStridedBlockLayout {
            shape: shape.to_vec(),
            strides: strides.to_vec(),
            offset,
        },
    };
    let layouts = [
        block(&[2, 3], &[3, 1], 20),
        block(&[2, 2], &[1, 4], 12),
        block(&[2, 0], &[1, 2], 3),
        block(&[2, 2], &[1, 4], 10),
        block(&[], &[], 5),
    ];
    assert_eq!(contiguous_ranges(&layouts).unwrap(), [5..6, 10..18, 20..26]);
}

#[test]
fn views_reject_overlap_and_out_of_bounds_members() {
    let storage = vec![0.0_f64; 10];
    assert!(StackedStorageView::new::<f64>(&storage, 3, 3, 3).is_ok());
    assert!(matches!(
        StackedStorageView::new::<f64>(&storage, 3, 3, 4),
        Err(OperationError::ElementCountMismatch { actual: 10, .. })
    ));
    assert!(
        matches!(StackedStorageView::new::<f64>(&storage, 3, 2, 2), Err(OperationError::InvalidArgument { message }) if message.contains("overlap"))
    );
    assert!(
        matches!(StackedStorageView::new::<f64>(&storage, 3, 0, 3), Err(OperationError::InvalidArgument { message }) if message.contains("at least one member"))
    );
    let view = StackedStorageView::new::<f64>(&storage, 3, 2, 7).unwrap();
    assert_eq!(TensorStorage::<f64>::len(&view), 3);
    let mut storage = storage;
    assert!(matches!(
        StackedStorageViewMut::new::<f64>(&mut storage, 4, 3, 4),
        Err(OperationError::ElementCountMismatch { actual: 10, .. })
    ));
}
