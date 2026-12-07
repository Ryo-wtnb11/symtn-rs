use super::*;

fn column<'a>(dims: &'a [usize], dst: &'a [isize], src: &'a [isize]) -> BakedFusedLayout<'a> {
    BakedFusedLayout::try_from_normalized_slices(dims, dst, src).unwrap()
}

#[test]
fn overwrite_exposes_values_only_after_every_slot_is_written() {
    // What: split writers that write every slot hand out exactly the
    // packed values (Miri checks no slot is read uninitialised); a pass
    // that leaves a slot unwritten, writes out of order, or uses a
    // non-dense column is refused and the buffer stays empty.
    let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut index = [0usize; 2];
    let transposed = column(&[2, 3], &[3, 1], &[1, 2]);
    let mut buffer = HostScratchBuffer::default();
    buffer
        .overwrite_with_columns(8, |mut left| {
            let mut right = left.split_off(6)?;
            left.write_column(0, transposed, &src, 0, &mut index, |v| v)?;
            right.write_column(0, column(&[2], &[1], &[1]), &src, 4, &mut index, |v| -v)
        })
        .unwrap();
    assert_eq!(
        buffer.as_slice(),
        [1.0, 3.0, 5.0, 2.0, 4.0, 6.0, -5.0, -6.0]
    );

    // A fill writes every remaining slot of its own range, after a
    // column or alone.
    buffer
        .overwrite_with_columns(8, |mut left| {
            let mut right = left.split_off(6)?;
            left.write_column(0, column(&[2], &[1], &[1]), &src, 0, &mut index, |v| v)?;
            left.fill(7.0);
            right.fill(-1.0);
            Ok(())
        })
        .unwrap();
    assert_eq!(
        buffer.as_slice(),
        [1.0, 2.0, 7.0, 7.0, 7.0, 7.0, -1.0, -1.0]
    );

    let partial = buffer.overwrite_with_columns(8, |mut writer| {
        writer.write_column(0, transposed, &src, 0, &mut index, |v| v)
    });
    assert!(partial.is_err());
    assert!(buffer.is_empty());

    let skipped = buffer.overwrite_with_columns(8, |mut writer| {
        writer.write_column(2, transposed, &src, 0, &mut index, |v| v)
    });
    assert!(skipped.is_err());
    assert!(buffer.is_empty());

    let gapped = buffer.overwrite_with_columns(12, |mut writer| {
        writer.write_column(
            0,
            column(&[2, 3], &[1, 4], &[1, 2]),
            &src,
            0,
            &mut index,
            |v| v,
        )
    });
    assert!(gapped.is_err());
    assert!(buffer.is_empty());
}
