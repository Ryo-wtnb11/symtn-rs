use super::*;

/// The `(destination, source)` element pairs `layout` addresses from the two
/// offsets, axis 0 innermost.
fn walk(layout: BakedFusedLayout<'_>, dst: isize, src: isize) -> Vec<(isize, isize)> {
    let mut at = vec![(dst, src)];
    for ((&extent, &dst_stride), &src_stride) in layout
        .dims()
        .iter()
        .zip(layout.dst_strides())
        .zip(layout.src_strides())
    {
        at = at
            .iter()
            .flat_map(|&(d, s)| {
                (0..extent as isize).map(move |i| (d + i * dst_stride, s + i * src_stride))
            })
            .collect();
    }
    // The walk above is axis-0 outermost; reorder to axis-0 innermost.
    let mut order = (0..at.len()).collect::<Vec<_>>();
    order.sort_by_key(|&i| at[i].0);
    order.into_iter().map(|i| at[i]).collect()
}

/// What: for every range of a role and every cap, the boxes `next_box`
/// yields are nonempty, at most the cap, consecutive and cover the range,
/// and `role_box` of each addresses exactly the range's elements: by a dense
/// destination's strides the rows themselves, by a permuted source's strides
/// the rows' mixed-radix image.
#[test]
fn boxes_cover_any_range_exactly() {
    for dims in [
        vec![5],
        vec![2, 3],
        vec![3, 2, 4],
        vec![2, 2, 2, 2],
        vec![7, 3],
    ] {
        let mut levels = Vec::new();
        let mut total = 1;
        for &extent in &dims {
            levels.push(total);
            total *= extent;
        }
        let dst_strides = levels.iter().map(|&w| w as isize).collect::<Vec<_>>();
        // The source holds the axes in reverse order.
        let mut src_strides = vec![0isize; dims.len()];
        let mut weight = 1;
        for axis in (0..dims.len()).rev() {
            src_strides[axis] = weight;
            weight *= dims[axis] as isize;
        }
        let source_of = |mut row: usize| {
            let mut at = 0;
            for (axis, &extent) in dims.iter().enumerate() {
                at += (row % extent) as isize * src_strides[axis];
                row /= extent;
            }
            at
        };
        let role = BakedFusedLayout::from_compiled_normalized_slices(
            &dims,
            &dst_strides,
            &src_strides,
            None,
        );
        for start in 0..total {
            for end in start + 1..=total {
                for cap in [1, 2, 5, usize::MAX] {
                    let mut r = start;
                    let mut dims_box = BoxDims::new();
                    while r < end {
                        let len = next_box(&levels, total, r, end, cap);
                        assert!(
                            len >= 1 && len <= cap && r + len <= end,
                            "{dims:?} {r}..{end}"
                        );
                        let (part, dst, src) = role_box(role, r..r + len, &mut dims_box);
                        let expected = (r..r + len)
                            .map(|row| (row as isize, source_of(row)))
                            .collect::<Vec<_>>();
                        assert_eq!(walk(part, dst, src), expected, "{dims:?} box {r}+{len}");
                        r += len;
                    }
                }
            }
        }
    }
}
