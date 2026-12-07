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
fn strided_row_writer_copies_transposed_sources_bit_exactly() {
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
    });
    let expected = [4., 5., 7.5, 2., 3., f64::INFINITY];
    assert_eq!(
        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.map(f64::to_bits)
    );
    assert_eq!(bitmap, [1; 6]);
}

#[test]
fn strided_row_writer_does_not_conjugate_complex_values() {
    // What: the non-conjugating strided path moves complex values
    // unchanged (the conjugating one is covered by the mapped writer).
    let source = [
        Complex64::new(1., 1.),
        Complex64::new(2., 2.),
        Complex64::new(3., 3.),
        Complex64::new(4., 4.),
    ];
    let copies = [copy(0, 0, 0, [2, 2], [2, 1], 2, 0..4, false)];
    let output = try_cat_owned_raw(
        strided_kernel::Exec::serial(),
        4,
        OwnedCatSide::Domain,
        &copies,
        [&source, &[]],
    )
    .unwrap();
    assert_eq!(output, [source[0], source[2], source[1], source[3]]);
}

#[test]
fn mixed_writer_widens_and_conjugates_without_staging() {
    // What: mixed real/complex slabs write directly into the final complex
    // payload and complex conjugation is applied exactly once.
    let copies = [
        copy(0, 0, 0, [2, 1], [1, 2], 2, 0..4, false),
        copy(1, 0, 2, [2, 1], [1, 2], 2, 0..4, true),
    ];
    let complex = [Complex64::new(3., 4.), Complex64::new(5., 6.)];
    let (output, bitmap) = with_bitmap(4, || {
        try_cat_owned_c64_raw(
            strided_kernel::Exec::serial(),
            4,
            OwnedCatSide::Domain,
            &copies,
            [
                OwnedCatC64Source::F64(&[1., 2.]),
                OwnedCatC64Source::C64(&complex),
            ],
        )
        .unwrap()
    });
    assert_eq!(
        output,
        [
            Complex64::new(1., 0.),
            Complex64::new(2., 0.),
            Complex64::new(3., -4.),
            Complex64::new(5., -6.),
        ]
    );
    assert_eq!(bitmap, [1; 4]);
}

#[test]
fn empty_and_zero_extent_outputs_are_completed() {
    let mut exec = strided_kernel::Exec::serial();
    // What: empty canonical storage and explicit zero-extent copy geometry
    // complete without manufacturing a nonempty payload.
    assert_eq!(
        try_cat_owned_raw::<f64>(exec.reborrow(), 0, OwnedCatSide::Domain, &[], [&[], &[]]),
        Some(vec![])
    );
    let zero = [copy(0, 0, 0, [0, 1], [1, 0], 0, 0..0, false)];
    assert_eq!(
        try_cat_owned_raw::<f64>(exec.reborrow(), 0, OwnedCatSide::Domain, &zero, [&[], &[]]),
        Some(vec![])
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

    assert!(output.is_none());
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

/// Returns `None` unless the compiled mixed-dtype copies prove a complete overwrite.
pub(crate) fn try_cat_owned_c64_raw(
    mut exec: crate::host_pool::Exec<'_>,
    required_len: usize,
    side: OwnedCatSide,
    copies: &[OwnedCatCopy],
    sources: [OwnedCatC64Source<'_>; 2],
) -> Option<Vec<Complex64>> {
    let source_lengths = sources.map(|source| match source {
        OwnedCatC64Source::F64(values) => values.len(),
        OwnedCatC64Source::C64(values) => values.len(),
    });
    validate_owned_cat(required_len, side, copies, source_lengths)?;
    Some(initialize_infallible(required_len, |destination| {
        for copy in copies {
            match sources[copy.source] {
                OwnedCatC64Source::F64(source) => write_widened(destination, source, copy),
                OwnedCatC64Source::C64(source) => {
                    write_same(exec.reborrow(), destination, source, copy)
                }
            }
        }
    }))
}
