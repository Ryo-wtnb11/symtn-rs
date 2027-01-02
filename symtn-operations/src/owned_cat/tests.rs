use num_complex::Complex64;

use super::*;

#[test]
fn mixed_compact_and_dense_cat_initializes_each_cell_once() {
    let copies = [
        copy(0, 0, 0, [2, 2], [1, 2], 2, 0..8, false),
        copy(1, 0, 4, [2, 2], [1, 2], 2, 0..8, false),
    ];
    let dense = [1.0, 2.0, 3.0, 4.0];
    let nan = f64::from_bits(0x7ff8_0000_0000_1617);
    let diagonal = [-0.0, nan];
    crate::probe::arm_writes(crate::probe::Writer::Cat, 8);
    let output = try_cat_owned_mixed_raw(
        strided_kernel::Exec::serial(),
        8,
        OwnedCatSide::Domain,
        &copies,
        [None, Some(&dense)],
        [4, dense.len()],
        &[Some(&diagonal), None],
    )
    .unwrap()
    .unwrap();
    let writes = crate::probe::take_writes(crate::probe::Writer::Cat);
    assert_eq!(writes, [1; 8]);
    assert_eq!(
        output
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [-0.0, 0.0, 0.0, nan, 1.0, 2.0, 3.0, 4.0].map(f64::to_bits)
    );
}

#[allow(clippy::too_many_arguments)]
fn copy(
    source: usize,
    source_offset: usize,
    destination_offset: usize,
    shape: [usize; 2],
    source_strides: [usize; 2],
    leading_dimension: usize,
    region: Range<usize>,
    conjugate: bool,
) -> OwnedCatCopy {
    OwnedCatCopy::new(
        source,
        source_offset,
        destination_offset,
        shape,
        source_strides,
        leading_dimension,
        region,
        conjugate,
    )
}

fn with_bitmap<D>(len: usize, operation: impl FnOnce() -> D) -> (D, Vec<usize>) {
    crate::probe::arm_writes(crate::probe::Writer::Cat, len);
    let output = operation();
    let bitmap = crate::probe::take_writes(crate::probe::Writer::Cat);
    (output, bitmap)
}

#[test]
fn domain_writer_covers_both_sides_and_one_sided_regions_once() {
    // What: ordered column slabs cover multiple canonical regions exactly
    // once when sectors exist on both inputs or only one input.
    let copies = [
        copy(0, 0, 0, [2, 1], [1, 2], 2, 0..6, false),
        copy(1, 0, 2, [2, 2], [1, 2], 2, 0..6, false),
        copy(0, 2, 6, [2, 1], [1, 2], 2, 6..8, false),
        copy(1, 4, 8, [2, 2], [1, 2], 2, 8..12, false),
    ];
    let (output, bitmap) = with_bitmap(12, || {
        try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            12,
            OwnedCatSide::Domain,
            &copies,
            [&[1., 2., 7., 8.], &[3., 4., 5., 6., 9., 10., 11., 12.]],
        )
        .unwrap()
        .unwrap()
    });
    assert_eq!(output, [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.]);
    assert_eq!(bitmap, [1; 12]);
}

#[test]
fn codomain_writer_covers_interleaved_row_slabs_once() {
    // What: row slabs partition every column of a canonical region without
    // overlap, including a following right-only sector.
    let copies = [
        copy(0, 0, 0, [1, 2], [1, 1], 3, 0..6, false),
        copy(1, 0, 1, [2, 2], [1, 2], 3, 0..6, false),
        copy(1, 4, 6, [2, 2], [1, 2], 2, 6..10, false),
    ];
    let (output, bitmap) = with_bitmap(10, || {
        try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            10,
            OwnedCatSide::Codomain,
            &copies,
            [&[1., 4.], &[2., 3., 5., 6., 7., 8., 9., 10.]],
        )
        .unwrap()
        .unwrap()
    });
    assert_eq!(output, [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]);
    assert_eq!(bitmap, [1; 10]);
}

#[test]
fn mapped_writer_transposes_and_conjugates_each_value_once() {
    // What: non-contiguous adjoint source traversal applies conjugation
    // exactly once while still overwriting every destination address once.
    let copies = [copy(0, 0, 0, [2, 2], [2, 1], 2, 0..4, true)];
    let source = [
        Complex64::new(1., 1.),
        Complex64::new(2., 2.),
        Complex64::new(3., 3.),
        Complex64::new(4., 4.),
    ];
    let (output, bitmap) = with_bitmap(4, || {
        try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            4,
            OwnedCatSide::Domain,
            &copies,
            [&source, &[]],
        )
        .unwrap()
        .unwrap()
    });
    assert_eq!(
        output,
        [
            Complex64::new(1., -1.),
            Complex64::new(3., -3.),
            Complex64::new(2., -2.),
            Complex64::new(4., -4.),
        ]
    );
    assert_eq!(bitmap, [1; 4]);
}

#[test]
fn row_strided_copies_are_bit_exact() {
    // What: non-conjugating copies whose source rows are strided (a real
    // or unconjugated adjoint) land in column-major order bit-exactly and
    // overwrite every address once, on both sides and next to a
    // contiguous slab.
    let lhs = [1., 4., 2., 5., 3., 6.]; // 2x3 read transposed: rows stride 2
    let rhs = [-0.0, f64::NAN, 7.5, f64::INFINITY];
    let copies = [
        copy(0, 0, 0, [3, 2], [2, 1], 3, 0..6, false),
        copy(1, 0, 6, [3, 1], [1, 3], 3, 6..9, false),
    ];
    let (output, bitmap) = with_bitmap(9, || {
        try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            9,
            OwnedCatSide::Domain,
            &copies,
            [&lhs, &rhs[..3]],
        )
        .unwrap()
        .unwrap()
    });
    let expected = [1., 2., 3., 4., 5., 6., -0.0, f64::NAN, 7.5];
    assert_eq!(
        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.map(f64::to_bits)
    );
    assert_eq!(bitmap, [1; 9]);

    // Codomain: a strided-row slab of 2 rows above a 1-row slab, with a
    // source offset and a column stride of 1.
    let copies = [
        copy(0, 1, 0, [2, 2], [2, 1], 3, 0..6, false),
        copy(1, 0, 2, [1, 2], [1, 1], 3, 0..6, false),
    ];
    let (output, bitmap) = with_bitmap(6, || {
        try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            6,
            OwnedCatSide::Codomain,
            &copies,
            [&lhs, &rhs[2..]],
        )
        .unwrap()
        .unwrap()
    });
    let expected = [4., 5., 7.5, 2., 3., f64::INFINITY];
    assert_eq!(
        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.map(f64::to_bits)
    );
    assert_eq!(bitmap, [1; 6]);
}

#[test]
fn empty_and_zero_extent_outputs_are_completed() {
    let mut exec = strided_kernel::Exec::serial();
    // What: empty canonical storage and explicit zero-extent copy geometry
    // complete without manufacturing a nonempty payload.
    assert_eq!(
        try_cat_owned_raw::<f64>(exec.reborrow(), 0, OwnedCatSide::Domain, &[], [&[], &[]]),
        Ok(Some(vec![]))
    );
    let zero = [copy(0, 0, 0, [0, 1], [1, 0], 0, 0..0, false)];
    assert_eq!(
        try_cat_owned_raw::<f64>(exec.reborrow(), 0, OwnedCatSide::Domain, &zero, [&[], &[]]),
        Ok(Some(vec![]))
    );
}

#[test]
fn invalid_geometry_declines_before_opening_the_transaction() {
    let mut exec = strided_kernel::Exec::serial();
    // What: overlap with equal total area, holes, padding, reordered or
    // nonmonotone slabs, source OOB, and checked overflow are all declined.
    let valid_sources = [&[1., 2.][..], &[3., 4.][..]];
    let invalid = [
        (
            4,
            vec![
                copy(0, 0, 0, [2, 1], [1, 2], 2, 0..4, false),
                copy(1, 0, 0, [2, 1], [1, 2], 2, 0..4, false),
            ],
        ),
        (
            6,
            vec![
                copy(0, 0, 0, [2, 1], [1, 2], 2, 0..6, false),
                copy(1, 0, 4, [2, 1], [1, 2], 2, 0..6, false),
            ],
        ),
        (4, vec![copy(0, 0, 0, [2, 1], [1, 2], 2, 0..2, false)]),
        (
            4,
            vec![
                copy(1, 0, 0, [2, 1], [1, 2], 2, 0..4, false),
                copy(0, 0, 2, [2, 1], [1, 2], 2, 0..4, false),
            ],
        ),
        (
            4,
            vec![
                copy(0, 0, 2, [2, 1], [1, 2], 2, 2..4, false),
                copy(1, 0, 0, [2, 1], [1, 2], 2, 0..2, false),
            ],
        ),
        (2, vec![copy(0, 1, 0, [2, 1], [1, 2], 2, 0..2, false)]),
        (
            2,
            vec![copy(
                0,
                usize::MAX,
                0,
                [2, 1],
                [usize::MAX, 1],
                2,
                0..2,
                false,
            )],
        ),
    ];
    for (required_len, copies) in invalid {
        assert!(try_cat_owned_raw(
            exec.reborrow(),
            required_len,
            OwnedCatSide::Domain,
            &copies,
            valid_sources
        )
        .unwrap()
        .is_none());
        assert!(!crate::probe::writes_armed(crate::probe::Writer::Cat));
    }
}

#[test]
fn codomain_overlapping_row_slabs_decline_before_writing() {
    // What: overlapping codomain row slabs are rejected before the owned
    // transaction writes any physical destination address.
    let copies = [
        copy(0, 0, 0, [2, 2], [1, 2], 3, 0..6, false),
        copy(1, 0, 1, [1, 2], [1, 1], 3, 0..6, false),
    ];
    crate::probe::arm_writes(crate::probe::Writer::Cat, 6);

    let output = try_cat_owned_raw(
        strided_kernel::Exec::serial(),
        6,
        OwnedCatSide::Codomain,
        &copies,
        [&[1., 2., 3., 4.], &[5., 6.]],
    );

    assert!(output.unwrap().is_none());
    let bitmap = crate::probe::take_writes(crate::probe::Writer::Cat);
    assert_eq!(bitmap, [0; 6]);
}

#[derive(Clone, Copy)]
struct PanicValue;

impl strided_kernel::ElementOpApply for PanicValue {}

impl ConjugateValue for PanicValue {
    fn maybe_conj(self, _conjugate: bool) -> Self {
        panic!("injected mapped-write panic")
    }
}

#[test]
fn panic_after_a_partial_mapped_write_cannot_return_a_vector() {
    // What: unwinding inside an accepted mapped write leaves the owned
    // transaction at length zero, so no partial output can escape.
    let copies = [copy(0, 0, 0, [2, 1], [1, 2], 2, 0..2, true)];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = try_cat_owned_raw(
            strided_kernel::Exec::serial(),
            2,
            OwnedCatSide::Domain,
            &copies,
            [&[PanicValue, PanicValue], &[]],
        );
    }));
    assert!(result.is_err());
}

/// Each domain or codomain copy list tiles 47 elements: a column taller than
/// a chunk, copies of several columns, and empty copies and regions.
fn chunked_cases() -> [(OwnedCatSide, Vec<OwnedCatCopy>); 2] {
    [
        (
            OwnedCatSide::Domain,
            vec![
                copy(0, 0, 0, [13, 1], [1, 13], 13, 0..13, false),
                copy(0, 0, 13, [0, 2], [1, 0], 0, 13..13, false),
                copy(0, 13, 13, [3, 3], [3, 1], 3, 13..28, false),
                copy(1, 0, 22, [3, 2], [1, 3], 3, 13..28, false),
                copy(0, 22, 28, [1, 0], [1, 1], 1, 28..31, false),
                copy(1, 6, 28, [1, 3], [1, 1], 1, 28..31, false),
                copy(0, 22, 31, [4, 2], [2, 1], 4, 31..47, true),
                copy(1, 9, 39, [4, 2], [1, 5], 4, 31..47, false),
            ],
        ),
        (
            OwnedCatSide::Codomain,
            vec![
                copy(0, 0, 0, [11, 1], [1, 11], 13, 0..13, false),
                copy(1, 0, 11, [2, 1], [1, 2], 13, 0..13, false),
                copy(0, 11, 13, [3, 3], [1, 3], 5, 13..28, false),
                copy(1, 2, 16, [2, 3], [3, 1], 5, 13..28, false),
                copy(0, 20, 28, [0, 1], [1, 0], 3, 28..31, false),
                copy(1, 8, 28, [3, 1], [1, 3], 3, 28..31, false),
                copy(0, 20, 31, [1, 4], [1, 1], 4, 31..47, false),
                copy(1, 11, 32, [3, 4], [4, 1], 4, 31..47, true),
            ],
        ),
    ]
}

/// `(copy, row, column)` of each element `copies` write, by address.
fn origins(copies: &[OwnedCatCopy], len: usize) -> Vec<(usize, usize, usize)> {
    let mut origins = vec![None; len];
    for (index, copy) in copies.iter().enumerate() {
        for column in 0..copy.cols {
            for row in 0..copy.rows {
                let address =
                    copy.destination_offset + column * copy.destination_leading_dimension + row;
                assert_eq!(origins[address].replace((index, row, column)), None);
            }
        }
    }
    origins.into_iter().map(Option::unwrap).collect()
}

#[test]
fn parts_of_every_chunk_write_each_element_once_from_its_own_origin() {
    for (side, copies) in chunked_cases() {
        let origins = origins(&copies, 47);
        for chunk in 1..=47 {
            for start in (0..47).step_by(chunk) {
                let range = start..(start + chunk).min(47);
                let mut seen = vec![None; range.len()];
                for (index, copy) in copies_in(&copies, &range) {
                    copy.for_parts_in(&range, |part, row, column| {
                        for c in 0..part.cols {
                            for r in 0..part.rows {
                                let source = part.source_offset
                                    + r * part.source_row_stride
                                    + c * part.source_column_stride;
                                let from = copy.source_offset
                                    + (row + r) * copy.source_row_stride
                                    + (column + c) * copy.source_column_stride;
                                assert_eq!(source, from);
                                let address = part.destination_offset
                                    + c * part.destination_leading_dimension
                                    + r;
                                let origin = (index, row + r, column + c);
                                assert_eq!(seen[address].replace(origin), None);
                            }
                        }
                    });
                }
                let seen: Vec<_> = seen.into_iter().map(Option::unwrap).collect();
                assert_eq!(seen, origins[range.clone()], "{side:?} {range:?}");
            }
        }
    }
}

#[test]
fn concatenation_is_bitwise_the_same_at_every_width() {
    let value = |k: usize| {
        Complex64::new(
            k as f64 - 7.0,
            if k.is_multiple_of(3) { -0.0 } else { k as f64 },
        )
    };
    let sources = [0, 100].map(|from| (from..from + 40).map(value).collect::<Vec<_>>());
    let bits = |data: &[Complex64]| -> Vec<_> {
        data.iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect()
    };
    for (side, copies) in chunked_cases() {
        let expected: Vec<_> = origins(&copies, 47)
            .into_iter()
            .map(|(index, row, column)| {
                let copy = &copies[index];
                let z = sources[copy.source][copy.source_offset
                    + row * copy.source_row_stride
                    + column * copy.source_column_stride];
                if copy.conjugate {
                    z.conj()
                } else {
                    z
                }
            })
            .collect();
        for threads in [1, 2, 3, 7, 96] {
            let output = crate::host_pool::eager_test_pool(threads)
                .with_exec(|exec| {
                    try_cat_owned_raw(exec, 47, side, &copies, [&sources[0], &sources[1]])
                })
                .unwrap()
                .unwrap();
            assert_eq!(bits(&output), bits(&expected), "{side:?} at {threads}");
        }
    }
}

#[test]
fn compact_diagonal_is_bitwise_the_same_at_every_width() {
    // A 5x5 diagonal beside a dense 5x2 block, then below a dense 2x5 block.
    let diagonal = [-0.0, 2.0, 3.0, 4.0, 5.0];
    let dense: [f64; 10] = core::array::from_fn(|k| 10.0 + k as f64);
    let on = |row: usize, column: usize| if row == column { diagonal[row] } else { 0.0 };
    let domain = [
        copy(0, 0, 0, [5, 5], [1, 5], 5, 0..35, false),
        copy(1, 0, 25, [5, 2], [1, 5], 5, 0..35, false),
    ];
    let codomain = [
        copy(0, 0, 0, [2, 5], [1, 2], 7, 0..35, false),
        copy(1, 0, 2, [5, 5], [1, 5], 7, 0..35, false),
    ];
    let beside: Vec<f64> = (0..35)
        .map(|k| {
            if k < 25 {
                on(k % 5, k / 5)
            } else {
                dense[k - 25]
            }
        })
        .collect();
    let below: Vec<f64> = (0..35)
        .map(|k| match k % 7 {
            row @ 0..2 => dense[row + k / 7 * 2],
            row => on(row - 2, k / 7),
        })
        .collect();
    let bits = |data: &[f64]| data.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for threads in [1, 2, 3, 7, 96] {
        let mut pool = crate::host_pool::eager_test_pool(threads);
        let mut cat = |side, copies: &[OwnedCatCopy], sources, lengths, diagonals: [_; 2]| {
            pool.with_exec(|exec| {
                try_cat_owned_mixed_raw(exec, 35, side, copies, sources, lengths, &diagonals)
            })
            .unwrap()
            .unwrap()
        };
        let output = cat(
            OwnedCatSide::Domain,
            &domain,
            [None, Some(&dense[..])],
            [25, 10],
            [Some(&diagonal[..]), None],
        );
        assert_eq!(bits(&output), bits(&beside), "beside at {threads}");
        let output = cat(
            OwnedCatSide::Codomain,
            &codomain,
            [Some(&dense[..]), None],
            [10, 25],
            [None, Some(&diagonal[..])],
        );
        assert_eq!(bits(&output), bits(&below), "below at {threads}");
    }
}
