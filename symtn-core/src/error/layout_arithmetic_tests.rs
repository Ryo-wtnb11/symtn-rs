use super::*;

#[test]
fn column_major_stride_walk_checks_every_running_product() {
    let mut pushed = Vec::new();
    let total = try_for_each_column_major_stride(
        3,
        &[2, 4, 5],
        |stride| {
            pushed.push(stride);
            Ok::<(), ()>(())
        },
        || (),
    );
    assert_eq!((total, pushed), (Ok(120), vec![3, 6, 24]));

    // The final product must fit even though no stride is pushed for it;
    // strides before the overflow are already pushed.
    let mut pushed = Vec::new();
    let total = try_for_each_column_major_stride(
        1,
        &[2, usize::MAX],
        |stride| {
            pushed.push(stride);
            Ok::<(), &str>(())
        },
        || "overflow",
    );
    assert_eq!((total, pushed), (Err("overflow"), vec![1, 2]));

    // A push error wins over a later overflow.
    let total = try_for_each_column_major_stride(
        1,
        &[usize::MAX, 4],
        |s| if s > 1 { Err(s) } else { Ok(()) },
        || 0,
    );
    assert_eq!(total, Err(usize::MAX));
}

#[test]
fn column_major_strides_does_not_require_the_element_count_to_fit() {
    assert_eq!(column_major_strides(&[]), Ok(vec![]));
    assert_eq!(column_major_strides(&[2, usize::MAX]), Ok(vec![1, 2]));
    assert_eq!(
        column_major_strides(&[usize::MAX, 2, 1]),
        Err(CoreError::ElementCountOverflow)
    );
    assert_eq!(checked_product(&[]), Ok(1));
    assert_eq!(
        checked_product(&[usize::MAX, 2]),
        Err(CoreError::ElementCountOverflow)
    );
}
