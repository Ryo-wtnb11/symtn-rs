use super::*;
use crate::test_numerics::numerics::nan_folded_bits;
use num_complex::Complex64;
use symtn_core::{BlockKey, BlockSpec, FusionTreePairKey};

#[test]
fn physical_write_bitmap_covers_each_address_once_before_commit() {
    // What: the real tiled scatter writes every physical address once
    // across sector blocks, including one structural-zero destination.
    let key = |sector| {
        BlockKey::from(
            FusionTreePairKey::try_pair_from_sector_ids(
                [sector],
                [sector],
                sector,
                [false],
                [false],
                [],
                [],
                [],
                [],
            )
            .unwrap(),
        )
    };
    let structure = BlockStructure::from_blocks_with_rank(
        2,
        vec![
            BlockSpec::with_key(key(1), vec![20, 20], vec![1, 20], 0).unwrap(),
            BlockSpec::with_key(key(2), vec![20, 20], vec![1, 20], 400).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        structure.coupled_sector_regions(1).unwrap().unwrap().len(),
        2
    );
    let source = (0..800).map(|value| value as f64).collect::<Vec<_>>();
    let producer_indices = [0usize];
    let producer_offsets = [0, 1, 1];
    crate::probe::arm_writes(crate::probe::Writer::Trace, 800);

    let output = try_tensortrace_owned_raw(
        &structure,
        1,
        &structure,
        &source,
        false,
        1,
        &producer_indices,
        &producer_offsets,
        |_| OwnedTraceTerm::new(0, 0, &[20, 20], &[], &[1, 20], &[], 1.0),
        1.0,
    )
    .unwrap()
    .unwrap();
    let bitmap = crate::probe::take_writes(crate::probe::Writer::Trace);

    assert_eq!(&output[..400], &source[..400]);
    assert_eq!(&output[400..], &[0.0; 400]);
    assert!(bitmap.into_iter().all(|writes| writes == 1));
}

fn sector_key(sector: usize) -> BlockKey {
    BlockKey::from(
        FusionTreePairKey::try_pair_from_sector_ids(
            [sector],
            [sector],
            sector,
            [false],
            [false],
            [],
            [],
            [],
            [],
        )
        .unwrap(),
    )
}

/// Two `2 x 1` destination blocks fed by three `2 x 2` source blocks (the
/// second destination has two producers), each traced over its column.
fn owned_trace<D, C>(src: &[D], coefficients: [C; 3], alpha: D) -> Vec<D>
where
    C: Copy,
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + RecouplingCoefficientAction<C>,
{
    let dst = BlockStructure::from_blocks_with_rank(
        2,
        (0..2)
            .map(|b| BlockSpec::with_key(sector_key(b + 1), vec![2, 1], vec![1, 2], 2 * b))
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    )
    .unwrap();
    let source = BlockStructure::from_blocks_with_rank(
        2,
        (0..3)
            .map(|b| BlockSpec::with_key(sector_key(b + 1), vec![2, 2], vec![1, 2], 4 * b))
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
    )
    .unwrap();
    let term_offsets = [(0, 0), (1, 4), (1, 8)];
    try_tensortrace_owned_raw(
        &dst,
        1,
        &source,
        src,
        false,
        3,
        &[0, 1, 2],
        &[0, 1, 3],
        |term| {
            let (dst_block, src_offset) = term_offsets[term];
            OwnedTraceTerm::new(
                dst_block,
                src_offset,
                &[2, 1],
                &[2],
                &[1, 0],
                &[2],
                coefficients[term],
            )
        },
        alpha,
    )
    .unwrap()
    .expect("canonical destination coverage")
}

fn special_source() -> Vec<Complex64> {
    [
        (f64::INFINITY, 1.0),
        (-0.0, -0.0),
        (-0.0, 0.5),
        (-0.0, -0.0),
        (f64::from_bits(0x7ff8_0000_0000_1407), 2.5),
        (1.5, f64::NEG_INFINITY),
        (0.0, -2.0),
        (-4.0, f64::from_bits(0xfff8_0000_0000_0042)),
        (2.0, f64::INFINITY),
        (-0.0, 3.0),
        (-1.25, 0.5),
        (f64::from_bits(1), -0.0),
    ]
    .map(|(re, im)| Complex64::new(re, im))
    .to_vec()
}

/// What: the owned trace applies a real coefficient to a complex traced
/// sum exactly as it acts on the traced real and imaginary components.
#[test]
fn real_coefficients_scale_traced_sums_componentwise() {
    let src = special_source();
    let re: Vec<f64> = src.iter().map(|v| v.re).collect();
    let im: Vec<f64> = src.iter().map(|v| v.im).collect();
    for coefficients in [[-0.5, 1.0, 2.0], [0.0, -1.0, 0.1]] {
        let got = owned_trace(&src, coefficients, Complex64::one());
        let want_re = owned_trace(&re, coefficients, 1.0);
        let want_im = owned_trace(&im, coefficients, 1.0);
        for (position, value) in got.iter().enumerate() {
            assert_eq!(
                (nan_folded_bits(value.re), nan_folded_bits(value.im)),
                (
                    nan_folded_bits(want_re[position]),
                    nan_folded_bits(want_im[position])
                ),
                "element {position} for {coefficients:?}"
            );
        }
    }
}

/// What: an exact `1 + 0i` anyonic coefficient does not multiply, so the
/// traced `(inf, 1.5)` is not turned into `(inf, NaN)`.
#[test]
fn complex_unit_coefficient_does_not_multiply() {
    let one = Complex64::new(1.0, 0.0);
    let got = owned_trace(&special_source(), [one, one, one], one);
    assert_eq!(
        (got[0].re, got[0].im.to_bits()),
        (f64::INFINITY, 1.5f64.to_bits())
    );
}

/// What: the owned trace follows TensorKit's scaling: a zero `α`
/// yields exact zeros for `±inf`/NaN sources (`scale(x, 0) = zero(x) * 0`;
/// Julia's `trace_permute!(tdst, tsrc, p, q, 0, 0)` returns zeros), a zero
/// coefficient term is skipped, and `α′ = α * coeff` scales every traced
/// element before the sum, so `α = 0.5` over `[1e308, 1e308]` gives
/// `1.0e308` (TensorOperations' `tensortrace!` output) rather than `inf`.
#[test]
fn zero_alpha_and_per_element_alpha_follow_tensorkit() {
    let got = owned_trace(&special_source(), [2.0, -1.0, 0.5], Complex64::zero());
    assert!(got.iter().all(|v| *v == Complex64::zero()), "{got:?}");

    let got = owned_trace(&special_source(), [0.0, 0.0, 0.0], Complex64::one());
    assert!(got.iter().all(|v| *v == Complex64::zero()), "{got:?}");

    let mut src = vec![0.0; 12];
    src[0] = 1e308;
    src[2] = 1e308;
    let got = owned_trace(&src, [1.0, 1.0, 1.0], 0.5);
    assert_eq!(got[0], 1e308);
}

/// What: an empty trace still bounds the source output positions, since the
/// writer forms each output's source base before the (empty) trace loop:
/// offset `0 + 1 * (-1)` is below the buffer, and `2 * isize::MAX`
/// overflows.
#[test]
fn empty_trace_still_bounds_source_output_positions() {
    let block = |shape: Vec<usize>, strides| {
        BlockStructure::from_blocks_with_rank(
            2,
            vec![BlockSpec::with_key(sector_key(1), shape, strides, 0).unwrap()],
        )
        .unwrap()
    };
    let dst = block(vec![2, 1], vec![1, 2]);
    let src = block(vec![2, 2], vec![1, 2]);
    let trace = |output_stride: isize| {
        let output_strides = [output_stride, 0];
        try_tensortrace_owned_raw(
            &dst,
            1,
            &src,
            &[0.0f64; 4],
            false,
            1,
            &[0],
            &[0, 1],
            |_| OwnedTraceTerm::new(0, 0, &[2, 1], &[0], &output_strides, &[1], 1.0),
            1.0,
        )
    };
    assert_eq!(trace(1).unwrap(), Some(vec![0.0, 0.0]));
    assert!(matches!(
        trace(-1),
        Err(OperationError::OffsetOverflow { value: usize::MAX })
    ));
    let dst = block(vec![3, 1], vec![1, 3]);
    let src = block(vec![3, 1], vec![1, 3]);
    let output_strides = [isize::MAX, 0];
    assert!(matches!(
        try_tensortrace_owned_raw(
            &dst,
            1,
            &src,
            &[0.0f64; 3],
            false,
            1,
            &[0],
            &[0, 1],
            |_| OwnedTraceTerm::new(0, 0, &[3, 1], &[0], &output_strides, &[1], 1.0),
            1.0,
        ),
        Err(OperationError::ElementCountOverflow)
    ));
}

/// `dst = alpha * trace(src) + beta * dst` for one term over one
/// column-major destination block; the source strides are free.
#[allow(clippy::too_many_arguments)]
fn one_term_into<D, C>(
    dst: &mut [D],
    src: &[D],
    (output_shape, trace_shape): (&[usize], &[usize]),
    (src_output_strides, src_trace_strides): (&[isize], &[isize]),
    src_offset: isize,
    source_conjugate: bool,
    (alpha, beta): (D, D),
    coefficient: C,
) -> Result<(), OperationError>
where
    C: Copy,
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + RecouplingCoefficientAction<C>,
{
    let dst_structure = BlockStructure::from_blocks_with_rank(
        output_shape.len(),
        vec![BlockSpec::column_major(output_shape.to_vec(), 0).unwrap()],
    )
    .unwrap();
    tensortrace_into_raw(
        &dst_structure,
        dst,
        src,
        source_conjugate,
        &[0],
        &[0, 1],
        |_| {
            OwnedTraceTerm::new(
                0,
                src_offset,
                output_shape,
                trace_shape,
                src_output_strides,
                src_trace_strides,
                coefficient,
            )
        },
        alpha,
        beta,
    )
}

/// What: a term whose strides do not fit its shapes or that reaches outside
/// the source is refused before the destination is written.
#[test]
fn malformed_term_refused_before_writing() {
    let rank = |expected, actual| OperationError::RankMismatch { expected, actual };
    let outside = |value| OperationError::OffsetOverflow { value };
    for (src_len, trace_shape, output_strides, trace_strides, src_offset, expected) in [
        (3, &[2][..], &[][..], &[1][..], 0, rank(1, 0)),
        (3, &[2], &[1, 1], &[1], 0, rank(1, 2)),
        (3, &[2], &[1], &[], 0, rank(1, 0)),
        (3, &[2], &[1], &[1, 1], 0, rank(1, 2)),
        (2, &[2], &[1], &[1], 0, outside(2)),
        (4, &[2], &[2], &[2], 0, outside(4)),
        (4, &[2], &[1], &[1], 2, outside(4)),
        (2, &[0], &[-2], &[1], 1, outside(usize::MAX)),
        (
            1,
            &[usize::MAX, 2],
            &[0],
            &[0, 0],
            0,
            OperationError::ElementCountOverflow,
        ),
    ] {
        let mut dst = [7.0, 8.0];
        let error = one_term_into(
            &mut dst,
            &vec![1.0; src_len],
            (&[2], trace_shape),
            (output_strides, trace_strides),
            src_offset,
            false,
            (1.0, 0.0),
            1.0,
        )
        .unwrap_err();
        assert_eq!(error, expected);
        assert_eq!(dst, [7.0, 8.0]);
    }
}

/// What: an empty trace adds nothing, as TensorOperations' `_mapreducedim!`
/// over an empty trace applies only `initop = Scaler(One())`: no `inf * 0`,
/// and the source offset is not read.
#[test]
fn empty_trace_leaves_kept_destination() {
    let mut dst = [1.0, 2.0];
    one_term_into(
        &mut dst,
        &[],
        (&[2], &[0]),
        (&[1], &[isize::MAX]),
        100,
        false,
        (f64::INFINITY, 1.0),
        1.0,
    )
    .unwrap();
    assert_eq!(dst, [1.0, 2.0]);
}

/// What: an accumulating trace applies a real coefficient to a complex
/// source exactly as to its real and imaginary components.
#[test]
fn real_coefficient_accumulates_componentwise() {
    let src = special_source();
    let re: Vec<f64> = src.iter().map(|v| v.re).collect();
    let im: Vec<f64> = src.iter().map(|v| v.im).collect();
    fn run<D>(src: &[D], start: D, offset: isize, coefficient: f64) -> [D; 2]
    where
        D: Copy
            + Add<D, Output = D>
            + Mul<D, Output = D>
            + Zero
            + One
            + PartialEq
            + ConjugateValue
            + RecouplingCoefficientAction<f64>,
    {
        let mut dst = [start; 2];
        let scales = (D::one(), D::one());
        let strides = (&[1isize][..], &[2isize][..]);
        let shapes = (&[2usize][..], &[2usize][..]);
        one_term_into(
            &mut dst,
            src,
            shapes,
            strides,
            offset,
            false,
            scales,
            coefficient,
        )
        .unwrap();
        dst
    }
    for coefficient in [-0.5, 1.0, 0.0, 0.1] {
        for offset in [0, 4, 8] {
            let got = run(&src, Complex64::new(-0.0, -0.0), offset, coefficient);
            let want_re = run(&re, -0.0, offset, coefficient);
            let want_im = run(&im, -0.0, offset, coefficient);
            for (got, (re, im)) in got.iter().zip(want_re.iter().zip(&want_im)) {
                assert_eq!(
                    (nan_folded_bits(got.re), nan_folded_bits(got.im)),
                    (nan_folded_bits(*re), nan_folded_bits(*im)),
                    "offset {offset} coefficient {coefficient}"
                );
            }
        }
    }
}

/// What: `α′ = α * coeff` is folded first (TensorKit) and multiplies every
/// traced, conjugated element before it is added (TensorOperations'
/// `C + scale(a₁, α′) + scale(a₂, α′)`).
#[test]
fn complex_coefficient_folds_alpha_and_conjugates() {
    let mut dst = [Complex64::new(1.0, 1.0)];
    one_term_into(
        &mut dst,
        &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
        (&[], &[2]),
        (&[], &[1]),
        0,
        true,
        (Complex64::new(2.0, -1.0), Complex64::one()),
        Complex64::new(0.0, 1.0),
    )
    .unwrap();
    assert_eq!(dst, [Complex64::new(1.0, 11.0)]);
}

/// What: a zero coefficient term is skipped (`iszero(coeff) && continue`), so
/// a kept `-0.0` stays; a zero `α` adds exact zeros for non-finite elements;
/// a coefficient scales each element before the sum, so `0.5` over
/// `[1e308, 1e308]` gives `1e308` rather than `inf`.
#[test]
fn zero_scales_keep_destination() {
    let run = |start: f64, src: &[f64], alpha, coefficient| {
        let mut dst = [start];
        one_term_into(
            &mut dst,
            src,
            (&[], &[2]),
            (&[], &[1]),
            0,
            false,
            (alpha, 1.0),
            coefficient,
        )
        .unwrap();
        dst[0].to_bits()
    };
    let non_finite = [f64::INFINITY, f64::NAN];
    assert_eq!(run(-0.0, &non_finite, 1.0, 0.0), (-0.0f64).to_bits());
    assert_eq!(run(-0.0, &non_finite, 3.0, 0.0), (-0.0f64).to_bits());
    assert_eq!(run(1.5, &non_finite, 0.0, 2.0), 1.5f64.to_bits());
    assert_eq!(run(0.0, &[1e308, 1e308], 1.0, 0.5), 1e308f64.to_bits());

    let start = Complex64::new(1.0, -2.0);
    let mut dst = [start];
    let non_finite = [
        Complex64::new(f64::INFINITY, f64::NAN),
        Complex64::new(1.0, f64::NEG_INFINITY),
    ];
    one_term_into(
        &mut dst,
        &non_finite,
        (&[], &[2]),
        (&[], &[1]),
        0,
        false,
        (Complex64::zero(), Complex64::one()),
        -2.0,
    )
    .unwrap();
    assert_eq!(dst, [start]);
}

/// What: `beta` acts on every block, also on one no term reaches, and on
/// nothing outside the blocks; a zero `beta` does not read the destination
/// and a `beta` of one does not write that block.
#[test]
fn beta_reaches_blocks_without_terms_but_not_padding() {
    let dst_structure = BlockStructure::from_blocks_with_rank(
        1,
        vec![
            BlockSpec::with_key(sector_key(1), vec![2], vec![2], 0).unwrap(),
            BlockSpec::with_key(sector_key(2), vec![2], vec![1], 4).unwrap(),
        ],
    )
    .unwrap();
    let run = |mut dst: [f64; 6], beta| {
        crate::probe::arm_writes(crate::probe::Writer::Trace, 6);
        tensortrace_into_raw(
            &dst_structure,
            &mut dst,
            &[10.0, 20.0],
            false,
            &[0],
            &[0, 1, 1],
            |_| OwnedTraceTerm::new(0, 0, &[2], &[], &[1], &[], 1.0),
            1.0,
            beta,
        )
        .unwrap();
        let idle = if beta == 1.0 { 0 } else { 1 };
        assert_eq!(
            crate::probe::take_writes(crate::probe::Writer::Trace),
            [1, 0, 1, 0, idle, idle]
        );
        dst.map(f64::to_bits)
    };
    let nan = f64::NAN;
    assert_eq!(
        run([nan; 6], 0.0),
        [10.0, nan, 20.0, nan, 0.0, 0.0].map(f64::to_bits)
    );
    assert_eq!(
        run([1.0, nan, 2.0, 5.0, -0.0, 4.0], 1.0),
        [11.0, nan, 22.0, 5.0, -0.0, 4.0].map(f64::to_bits)
    );
    assert_eq!(
        run([1.0, nan, 2.0, 5.0, -0.0, 4.0], -3.0),
        [7.0, nan, 14.0, 5.0, 0.0, -12.0].map(f64::to_bits)
    );
}

/// What: blocks longer than one tile, with no stride-one axis and two traced
/// pairs, receive the same rounded sums as nested loops over the coordinates.
#[test]
fn strided_block_over_several_tiles_sums_in_coordinate_order() {
    let (output, traced) = ([5usize, 13, 7], [3usize, 4]);
    let (dst_strides, src_output, src_trace) = ([2usize, 70, 10], [12isize, 420, 60], [1isize, 3]);
    let src: Vec<f64> = (0..12 * 5 * 7 * 13)
        .map(|k| ((k * 7919) % 1009) as f64 / 97.0 - 5.0)
        .collect();
    let start: Vec<f64> = (0..70 * 13).map(|k| k as f64 / 7.0).collect();
    let mut want = start.clone();
    for c in 0..7 {
        for b in 0..13 {
            for a in 0..5 {
                let slot = &mut want[a * 2 + b * 70 + c * 10];
                *slot *= 0.3;
                for q in 0..4 {
                    for p in 0..3 {
                        *slot += 1.7 * src[a * 12 + b * 420 + c * 60 + p + 3 * q];
                    }
                }
            }
        }
    }
    let dst_structure = BlockStructure::from_blocks_with_rank(
        3,
        vec![BlockSpec::new(output.to_vec(), dst_strides.to_vec(), 0).unwrap()],
    )
    .unwrap();
    let mut got = start;
    tensortrace_into_raw(
        &dst_structure,
        &mut got,
        &src,
        false,
        &[0],
        &[0, 1],
        |_| OwnedTraceTerm::new(0, 0, &output, &traced, &src_output, &src_trace, 1.7),
        1.0,
        0.3,
    )
    .unwrap();
    assert!(got
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}
