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
    let term_blocks = [(0, 0), (1, 1), (1, 2)];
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
            let (dst_block, src_block) = term_blocks[term];
            OwnedTraceTerm::new(
                dst_block,
                src_block,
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
