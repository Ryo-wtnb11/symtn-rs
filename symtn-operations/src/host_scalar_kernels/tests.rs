use super::*;
use crate::test_numerics::numerics::nan_folded_bits;
use num_complex::Complex64;

// What: the offset helper family's Result must stay pointer-small so the
// per-element non-contiguous combine/scale loop pays no 536-byte sret move
// + drop. Fails if OffsetError grows a field or OperationError
// is routed back onto these hot helpers.
#[test]
fn offset_error_result_stays_small() {
    assert!(std::mem::size_of::<Result<usize, OffsetError>>() <= 16);
}

// What: the offset helpers emit the exact OperationError variants their
// `?` call sites report.
#[test]
fn offset_helpers_map_to_original_operation_errors() {
    // isize::MAX * 2 overflows the checked_mul -> ElementCountOverflow.
    let err: OperationError = checked_strided_offset(0, 2, isize::MAX).unwrap_err().into();
    assert_eq!(err, OperationError::ElementCountOverflow);

    // A negative offset cannot be a usize index -> OffsetOverflow{usize::MAX}.
    let err: OperationError = checked_offset_to_index(-1).unwrap_err().into();
    assert_eq!(err, OperationError::OffsetOverflow { value: usize::MAX });
}

#[test]
fn tensortrace_raw_rejects_short_destination_stride_rank() {
    let mut dst = [0.0; 4];
    let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut dst,
        &[1.0, 2.0, 3.0, 4.0],
        &[2, 2],
        &[],
        &[1],
        &[1, 2],
        &[],
        0,
        0,
        false,
        1.0,
        0.0,
    )
    .unwrap_err();

    assert_eq!(
        error,
        OperationError::RankMismatch {
            expected: 2,
            actual: 1,
        }
    );
}

#[test]
fn tensortrace_raw_rejects_combined_source_range_before_writing() {
    let mut dst = [7.0, 8.0];
    let original = dst;
    let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut dst,
        &[1.0, 2.0, 3.0, 4.0],
        &[2],
        &[2],
        &[1],
        &[2],
        &[2],
        0,
        0,
        false,
        1.0,
        0.0,
    )
    .unwrap_err();

    assert_eq!(error, OperationError::OffsetOverflow { value: 4 });
    assert_eq!(dst, original);
}

#[test]
fn tensortrace_raw_exports_reject_all_stride_rank_mismatches() {
    let cases = [
        (&[][..], &[1isize][..], &[1isize][..], 1, 0),
        (&[1, 1], &[1], &[1], 1, 2),
        (&[1], &[], &[1], 1, 0),
        (&[1], &[1, 1], &[1], 1, 2),
        (&[1], &[1], &[], 1, 0),
        (&[1], &[1], &[1, 1], 1, 2),
    ];
    for (dst_strides, src_output_strides, src_trace_strides, expected, actual) in cases {
        let mut dst = [7.0, 8.0];
        let original = dst;
        let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            &mut dst,
            &[1.0, 2.0, 3.0],
            &[2],
            &[2],
            dst_strides,
            src_output_strides,
            src_trace_strides,
            0,
            0,
            false,
            1.0,
            1.0,
        )
        .unwrap_err();
        assert_eq!(error, OperationError::RankMismatch { expected, actual });
        assert_eq!(dst, original);
    }
}

#[test]
fn coefficient_tensortrace_raw_rejects_bounds_before_writing() {
    for (dst_len, src_len, src_output_stride, src_trace_stride, expected) in
        [(1, 4, 1, 1, 1), (2, 2, 1, 1, 2), (2, 4, 2, 2, 4)]
    {
        let mut dst = vec![7.0; dst_len];
        let original = dst.clone();
        let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            &mut dst,
            &vec![1.0; src_len],
            &[2],
            &[2],
            &[1],
            &[src_output_stride],
            &[src_trace_stride],
            0,
            0,
            false,
            1.0,
            1.0,
        )
        .unwrap_err();
        assert_eq!(error, OperationError::OffsetOverflow { value: expected });
        assert_eq!(dst, original);
    }
}

#[test]
fn tensortrace_raw_rejects_coordinate_and_intermediate_overflow() {
    for (output_shape, dst_strides, src_output_strides, src_offset) in [
        (&[usize::MAX][..], &[0][..], &[0][..], 0),
        (&[2, 2][..], &[0, 0][..], &[isize::MAX, -isize::MAX][..], 1),
    ] {
        let mut dst = [9.0];
        let original = dst;
        let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            &mut dst,
            &[1.0],
            output_shape,
            &[],
            dst_strides,
            src_output_strides,
            &[],
            0,
            src_offset,
            false,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert_eq!(error, OperationError::ElementCountOverflow);
        assert_eq!(dst, original);
    }
}

#[test]
fn tensortrace_raw_rejects_output_and_trace_element_count_overflow() {
    for (output_shape, trace_shape, dst_strides, src_output_strides, src_trace_strides) in [
        (
            &[usize::MAX, 2][..],
            &[][..],
            &[0, 0][..],
            &[0, 0][..],
            &[][..],
        ),
        (&[][..], &[usize::MAX, 2][..], &[][..], &[][..], &[0, 0][..]),
    ] {
        let mut dst = [9.0];
        let original = dst;
        let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            &mut dst,
            &[1.0],
            output_shape,
            trace_shape,
            dst_strides,
            src_output_strides,
            src_trace_strides,
            0,
            0,
            false,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert_eq!(error, OperationError::ElementCountOverflow);
        assert_eq!(dst, original);
    }
}

#[test]
fn tensortrace_raw_rejects_negative_reachable_offsets_before_writing() {
    for (trace_shape, dst_offset, src_output_stride, src_offset) in
        [(&[1][..], -1, 1, 0), (&[0][..], 0, -2, 1)]
    {
        let mut dst = [7.0, 8.0];
        let original = dst;
        let error = tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            &mut dst,
            &[1.0, 2.0],
            &[2],
            trace_shape,
            &[1],
            &[src_output_stride],
            &[1],
            dst_offset,
            src_offset,
            false,
            1.0,
            0.0,
        )
        .unwrap_err();
        assert_eq!(error, OperationError::OffsetOverflow { value: usize::MAX });
        assert_eq!(dst, original);
    }
}

#[test]
fn coefficient_tensortrace_raw_empty_trace_keeps_unread_base_and_scalar_action() {
    let mut dst = [1.0, 2.0];
    tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut dst,
        &[],
        &[2],
        &[0],
        &[1],
        &[1],
        &[isize::MAX],
        0,
        100,
        false,
        f64::INFINITY,
        1.0,
    )
    .unwrap();

    // TensorOperations' `_mapreducedim!` over an empty trace applies only
    // `initop = Scaler(One())`, so `C` is left as it was: no `inf * 0`.
    assert_eq!(dst, [1.0, 2.0]);
}

/// Three `output [2] x trace [2]` source blocks whose traced sums carry
/// `(inf, 1.5)`, `(-0, -0)`, NaN payloads and a subnormal.
fn special_trace_source() -> Vec<Complex64> {
    vec![
        Complex64::new(f64::INFINITY, 1.0),
        Complex64::new(-0.0, -0.0),
        Complex64::new(-0.0, 0.5),
        Complex64::new(-0.0, -0.0),
        Complex64::new(f64::from_bits(0x7ff8_0000_0000_1407), 2.5),
        Complex64::new(1.5, f64::NEG_INFINITY),
        Complex64::new(0.0, -2.0),
        Complex64::new(-4.0, f64::from_bits(0xfff8_0000_0000_0042)),
        Complex64::new(2.0, f64::INFINITY),
        Complex64::new(-0.0, 3.0),
        Complex64::new(-1.25, 0.5),
        Complex64::new(f64::from_bits(1), -0.0),
    ]
}

/// `(src_offset, dst_offset)` of each term; the last one accumulates a
/// second producer into the third destination block.
const TRACE_TERMS: [(isize, isize); 4] = [(0, 0), (4, 2), (8, 4), (0, 4)];

fn run_trace_terms<T, C: Copy>(dst: &mut [T], src: &[T], alpha: T, coefficients: [C; 4])
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + Zero
        + One
        + PartialEq
        + ConjugateValue
        + crate::RecouplingCoefficientAction<C>,
{
    for (&(src_offset, dst_offset), coefficient) in TRACE_TERMS.iter().zip(coefficients) {
        tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            dst,
            src,
            &[2],
            &[2],
            &[1],
            &[1],
            &[2],
            dst_offset,
            src_offset,
            false,
            alpha,
            coefficient,
        )
        .unwrap();
    }
}

/// What: the raw trace applies a real coefficient to a complex traced sum
/// componentwise, i.e. exactly as it acts on the traced real and
/// imaginary components, with `α = 1` and the coefficient applied to
/// the traced sum.
#[test]
fn coefficient_tensortrace_raw_scales_real_coefficients_componentwise() {
    let src = special_trace_source();
    let re: Vec<f64> = src.iter().map(|v| v.re).collect();
    let im: Vec<f64> = src.iter().map(|v| v.im).collect();
    for coefficients in [[-0.5, 1.0, 2.0, 0.25], [0.0, -1.0, 0.1, 1.0]] {
        let mut got = vec![Complex64::new(-0.0, -0.0); 6];
        let mut want_re = vec![-0.0; 6];
        let mut want_im = vec![-0.0; 6];
        run_trace_terms(&mut got, &src, Complex64::one(), coefficients);
        run_trace_terms(&mut want_re, &re, 1.0, coefficients);
        run_trace_terms(&mut want_im, &im, 1.0, coefficients);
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

/// What: an anyonic complex coefficient keeps the complex multiply, an
/// exact `1 + 0i` does not multiply, and a non-unit alpha is folded into
/// the coefficient first (TensorKit's `α′ = α * coeff`) and then applied
/// to every traced element before it is added (TensorOperations'
/// `C + scale(a₁, α′) + scale(a₂, α′)`).
#[test]
fn coefficient_tensortrace_raw_complex_coefficients_and_folded_alpha() {
    let src = special_trace_source();
    let one = Complex64::new(1.0, 0.0);
    let mut got = vec![Complex64::zero(); 6];
    run_trace_terms(&mut got, &src, one, [one, one, one, one]);
    // `(inf, 1.5)` survives only because `1 + 0i` does not multiply.
    assert_eq!(
        (got[0].re, got[0].im.to_bits()),
        (f64::INFINITY, 1.5f64.to_bits())
    );

    let coefficient = Complex64::new(0.6, 0.8);
    let mut got = vec![Complex64::zero(); 2];
    tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut got,
        &src,
        &[2],
        &[2],
        &[1],
        &[1],
        &[2],
        0,
        8,
        false,
        one,
        coefficient,
    )
    .unwrap();
    let want = [0, 1].map(|output| {
        Complex64::zero() + src[8 + output] * coefficient + src[10 + output] * coefficient
    });
    assert_eq!(got, want);

    let alpha = Complex64::new(0.5, -0.25);
    let finite: Vec<Complex64> = (0..12)
        .map(|k| Complex64::new(k as f64 * 0.37 - 2.0, 1.3 - k as f64 * 0.11))
        .collect();
    let mut got = vec![Complex64::zero(); 2];
    tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut got,
        &finite,
        &[2],
        &[2],
        &[1],
        &[1],
        &[2],
        0,
        4,
        false,
        alpha,
        3.0,
    )
    .unwrap();
    let folded = Complex64::new(alpha.re * 3.0, alpha.im * 3.0);
    let want = [0, 1].map(|output| {
        Complex64::zero() + folded * finite[4 + output] + folded * finite[6 + output]
    });
    // Two traced terms reach each entry.
    crate::test_numerics::numerics::assert_slices_close("folded alpha", &got, &want, 2);
}

#[test]
fn coefficient_tensortrace_raw_applies_conjugation_and_complex_coefficient() {
    let mut dst = [Complex64::new(1.0, 1.0)];
    tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
        &mut dst,
        &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
        &[],
        &[2],
        &[],
        &[],
        &[1],
        0,
        0,
        true,
        Complex64::new(2.0, -1.0),
        Complex64::new(0.0, 1.0),
    )
    .unwrap();

    assert_eq!(dst, [Complex64::new(1.0, 11.0)]);
}

#[test]
fn bilinear_kernel_handles_independent_conjugation_and_padding() {
    let lhs = [
        Complex64::new(99.0, 0.0),
        Complex64::new(1.0, 2.0),
        Complex64::new(3.0, -1.0),
        Complex64::new(98.0, 0.0),
        Complex64::new(-2.0, 0.5),
        Complex64::new(4.0, 3.0),
    ];
    let rhs = [
        Complex64::new(5.0, -1.0),
        Complex64::new(97.0, 0.0),
        Complex64::new(2.0, 4.0),
        Complex64::new(-3.0, 2.0),
        Complex64::new(96.0, 0.0),
        Complex64::new(1.0, -2.0),
    ];
    let shape = [2, 2];
    let lhs_strides = [1, 3];
    let rhs_strides = [2, 3];
    let lhs_values = [lhs[1], lhs[2], lhs[4], lhs[5]];
    let rhs_values = [rhs[0], rhs[2], rhs[3], rhs[5]];
    for (lhs_conjugate, rhs_conjugate) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let expected = lhs_values
            .iter()
            .copied()
            .zip(rhs_values)
            .fold(Complex64::new(0.0, 0.0), |sum, (lhs, rhs)| {
                sum + lhs.maybe_conj(lhs_conjugate) * rhs.maybe_conj(rhs_conjugate)
            });
        assert_eq!(
            bilinear_raw_strided_kernel_mapped(
                &lhs,
                &rhs,
                &shape,
                |axis| Ok(lhs_strides[axis]),
                |axis| Ok(rhs_strides[axis]),
                1,
                0,
                lhs_conjugate,
                rhs_conjugate,
            )
            .unwrap(),
            expected
        );
    }
}

#[test]
fn bilinear_kernel_validates_each_view_before_reading() {
    assert_eq!(
        bilinear_raw_strided_kernel_mapped(
            &[1.0],
            &[2.0],
            &[2],
            |_| Ok(1),
            |_| Ok(1),
            0,
            0,
            false,
            false,
        )
        .unwrap_err(),
        OperationError::OffsetOverflow { value: 1 }
    );
}

#[test]
fn bilinear_kernel_accepts_checked_negative_strides() {
    assert_eq!(
        bilinear_raw_strided_kernel_mapped(
            &[1.0, 2.0, 3.0],
            &[4.0, 5.0, 6.0],
            &[3],
            |_| Ok(-1),
            |_| Ok(1),
            2,
            0,
            false,
            false,
        )
        .unwrap(),
        3.0 * 4.0 + 2.0 * 5.0 + 1.0 * 6.0
    );
}

// TensorKit scaling parity for non-finite data. Every expected
// value below is an output observed in Julia 1.11 with TensorKit main
// f87ca7fe (version 0.17.1), TensorOperations 5.6.2 and VectorInterface
// 0.6.0, quoted beside it.

fn bit_pairs(values: &[Complex64]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// What: a zero `α` adds VectorInterface's `scale(x, 0) = zero(x) * 0`,
/// whatever the source holds, and `β` scales the destination the same way.
/// `A = [Inf NaN; -Inf 1.0]`, `C = [1.0 -0.0; 2.0 NaN]` (column-major
/// below) and `tensoradd!(C, A, ((2, 1), ()), false, α, β)` gives
/// `α = 0, β = 1`: `[1.0 0.0; 2.0 NaN]`; `α = 0, β = 0`: all `0.0`;
/// `α = 0, β = 2`: `[2.0 0.0; 4.0 NaN]`; `α = 2, β = 0`:
/// `[Inf -Inf; NaN 2.0]`.
#[test]
fn tensoradd_raw_zero_alpha_matches_tensoroperations() {
    let mut exec = strided_kernel::Exec::serial();
    let src = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.0];
    let initial = [1.0, 2.0, -0.0, f64::NAN];
    for (alpha, beta, want) in [
        (0.0, 1.0, [1.0, 2.0, 0.0, f64::NAN]),
        (0.0, 0.0, [0.0; 4]),
        (0.0, 2.0, [2.0, 4.0, 0.0, f64::NAN]),
        (2.0, 0.0, [f64::INFINITY, f64::NAN, f64::NEG_INFINITY, 2.0]),
    ] {
        let mut dst = initial;
        tensoradd_raw_strided_kernel(
            exec.reborrow(),
            &mut Vec::new(),
            &mut dst,
            &src,
            &[2, 2],
            &[1, 2],
            &[2, 1],
            0,
            0,
            false,
            alpha,
            beta,
        )
        .unwrap();
        // NaN bits are the kernel's own; compare NaN-ness, then bits.
        let canonical = |v: f64| if v.is_nan() { f64::NAN } else { v };
        assert_eq!(
            bits(&dst.map(canonical)),
            bits(&want.map(canonical)),
            "alpha {alpha}, beta {beta}"
        );
    }
}

/// What: a complex zero scale gives `0 + 0i` for a non-finite complex
/// source: `scale(complex(Inf, NaN), complex(0.0, 0.0))` is `0.0 + 0.0im`,
/// and `scale(complex(Inf, 1.0), 0.0)` is `0.0 + 0.0im`.
#[test]
fn complex_zero_scale_is_exact_zero() {
    let src = [
        Complex64::new(f64::INFINITY, f64::NAN),
        Complex64::new(f64::INFINITY, 1.0),
    ];
    let mut dst = [Complex64::new(f64::NAN, 1.0); 2];
    tensoradd_raw_strided_kernel(
        strided_kernel::Exec::serial(),
        &mut Vec::new(),
        &mut dst,
        &src,
        &[2],
        &[1],
        &[1],
        0,
        0,
        false,
        Complex64::zero(),
        Complex64::zero(),
    )
    .unwrap();
    assert_eq!(bit_pairs(&dst), bit_pairs(&[Complex64::zero(); 2]));
}

/// What: `β = 0` wipes a NaN destination (`scale(NaN, 0.0)` is `0.0`) and
/// a nonzero `β` still multiplies it.
#[test]
fn scale_raw_zero_beta_is_exact_zero() {
    let mut dst = [f64::NAN, f64::INFINITY, -1.0];
    scale_raw_strided_kernel_trusted(&mut dst, &[3], &[1], 0, 0.0).unwrap();
    assert_eq!(bits(&dst), bits(&[0.0; 3]));
    let mut dst = [f64::NAN, f64::INFINITY, -1.0];
    scale_raw_strided_kernel_trusted(&mut dst, &[3], &[1], 0, 2.0).unwrap();
    assert!(dst[0].is_nan());
    assert_eq!(dst[1..], [f64::INFINITY, -2.0]);
}

/// What: the coefficient trace skips a zero coefficient, as TensorKit's
/// `_trace_permute!` does (`iszero(coeff) && continue`), so even a `-0.0`
/// destination is untouched; a zero `α` with a nonzero coefficient adds
/// `α′ = 0` scaled elements; and `α′ = α * coeff` scales each element
/// before the sum, so `α = 1, coeff = 0.5` over `[1e308, 1e308]` gives
/// `1.0e308` rather than `inf`.
#[test]
fn coefficient_trace_zero_scales_and_per_element_alpha() {
    let run = |dst: &mut [f64], src: &[f64], alpha: f64, coefficient: f64| {
        tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            dst,
            src,
            &[],
            &[2],
            &[],
            &[],
            &[3],
            0,
            0,
            false,
            alpha,
            coefficient,
        )
        .unwrap();
    };
    let non_finite = [f64::INFINITY, 0.0, 0.0, f64::NAN];
    let mut dst = [-0.0];
    run(&mut dst, &non_finite, 1.0, 0.0);
    assert_eq!(bits(&dst), bits(&[-0.0]));
    let mut dst = [-0.0];
    run(&mut dst, &non_finite, 3.0, 0.0);
    assert_eq!(bits(&dst), bits(&[-0.0]));

    let mut dst = [1.5];
    run(&mut dst, &non_finite, 0.0, 2.0);
    assert_eq!(dst, [1.5]);

    let mut dst = [0.0];
    run(&mut dst, &[1e308, 0.0, 0.0, 1e308], 1.0, 0.5);
    assert_eq!(dst, [1e308]);

    // Complex payload, real coefficient: `α = 0 + 0i` still gives zero
    // contributions for `(inf, NaN)` entries.
    let run = |dst: &mut [Complex64], src: &[Complex64], alpha: Complex64| {
        tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            dst,
            src,
            &[],
            &[2],
            &[],
            &[],
            &[3],
            0,
            0,
            false,
            alpha,
            -2.0,
        )
        .unwrap();
    };
    let non_finite = [
        Complex64::new(f64::INFINITY, f64::NAN),
        Complex64::zero(),
        Complex64::zero(),
        Complex64::new(1.0, f64::NEG_INFINITY),
    ];
    let mut dst = [Complex64::new(1.0, -2.0)];
    run(&mut dst, &non_finite, Complex64::zero());
    assert_eq!(bit_pairs(&dst), bit_pairs(&[Complex64::new(1.0, -2.0)]));
}

trait BitPattern: Copy {
    fn pattern(self) -> (u64, u64);
}

impl BitPattern for f64 {
    fn pattern(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}

impl BitPattern for Complex64 {
    fn pattern(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

impl BitPattern for f32 {
    fn pattern(self) -> (u64, u64) {
        (f64::from(self).to_bits(), 0)
    }
}

impl BitPattern for num_complex::Complex32 {
    fn pattern(self) -> (u64, u64) {
        (f64::from(self.re).to_bits(), f64::from(self.im).to_bits())
    }
}

fn patterns<T: BitPattern>(values: &[T]) -> Vec<(u64, u64)> {
    values.iter().map(|&value| value.pattern()).collect()
}

/// Bit patterns with every NaN component collapsed to one pattern.
///
/// Why not compare NaN payloads of arithmetic results: Rust leaves the
/// payload and sign of a NaN produced by `+`/`*` unspecified, and LLVM
/// commutes operands, so with two NaN inputs the surviving payload differs
/// between optimization levels of the same kernel. Copies and
/// conjugation (a sign flip) are exact and keep full bit comparison.
fn arithmetic_patterns<T: BitPattern>(values: &[T]) -> Vec<(u64, u64)> {
    patterns(values)
        .into_iter()
        .map(|(re, im)| {
            (
                nan_folded_bits(f64::from_bits(re)),
                nan_folded_bits(f64::from_bits(im)),
            )
        })
        .collect()
}

const NAN_PAYLOAD: u64 = 0x7ff8_0000_0000_1234;

fn special_reals() -> [f64; 12] {
    [
        -0.0,
        0.0,
        f64::from_bits(NAN_PAYLOAD),
        f64::from_bits(NAN_PAYLOAD | (1 << 63)),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        -f64::MIN_POSITIVE / 3.0,
        f64::MAX,
        1.5,
        -2.25,
        1.0e-300,
    ]
}

fn special_values<T>(len: usize, seed: usize, make: impl Fn(f64, f64) -> T) -> Vec<T> {
    let reals = special_reals();
    (0..len)
        .map(|i| {
            make(
                reals[(i * 5 + seed) % reals.len()],
                reals[(i * 7 + seed + 3) % reals.len()],
            )
        })
        .collect()
}

/// Layouts of the given shape: column-major, reversed axis order,
/// negative strides, a stride-0 (broadcast) source axis, and a separated
/// but padded destination (column-major over extents `dim + 1`). Returns
/// `(dst_strides, dst_offset, src_strides, src_offset)` with offsets
/// making every reachable index nonnegative.
fn layouts(shape: &[usize]) -> Vec<(Vec<isize>, isize, Vec<isize>, isize)> {
    let column_major = |order: &[usize]| {
        let mut strides = vec![0isize; shape.len()];
        let mut stride = 1isize;
        for &axis in order {
            strides[axis] = stride;
            stride *= shape[axis] as isize;
        }
        strides
    };
    let forward: Vec<usize> = (0..shape.len()).collect();
    let reverse: Vec<usize> = (0..shape.len()).rev().collect();
    let negate_even = |strides: &[isize]| {
        let mut offset = 0isize;
        let strides: Vec<isize> = strides
            .iter()
            .enumerate()
            .map(|(axis, &stride)| {
                if axis % 2 == 0 {
                    offset += stride * (shape[axis].max(1) as isize - 1);
                    -stride
                } else {
                    stride
                }
            })
            .collect();
        (strides, offset)
    };
    let padded = {
        let mut strides = vec![0isize; shape.len()];
        let mut stride = 1isize;
        for (axis, slot) in strides.iter_mut().enumerate() {
            *slot = stride;
            stride *= shape[axis] as isize + 1;
        }
        strides
    };
    let (negative, negative_offset) = negate_even(&column_major(&forward));
    let mut broadcast = column_major(&reverse);
    if let Some(first) = broadcast.first_mut() {
        *first = 0;
    }
    vec![
        (column_major(&forward), 0, column_major(&forward), 0),
        (column_major(&forward), 0, column_major(&reverse), 0),
        (column_major(&reverse), 0, negative.clone(), negative_offset),
        (negative, negative_offset, broadcast, 0),
        (padded, 0, column_major(&reverse), 0),
    ]
}

fn assert_strided_matches_column_major_loop<T>(
    mut exec: crate::host_pool::Exec<'_>,
    make: impl Fn(f64, f64) -> T,
    scales: &[T],
) where
    T: BitPattern
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync
        + core::fmt::Debug,
{
    let shapes: Vec<Vec<usize>> = (0..=RAW_FUSED_RANK_LIMIT)
        .map(|rank| (0..rank).map(|axis| [2, 3, 1, 2][axis % 4]).collect())
        .chain([vec![2, 0, 3], vec![0]])
        .collect();
    let one = T::one();
    let mut actions = vec![RawStridedAction::Copy];
    for &alpha in scales {
        actions.push(RawStridedAction::CopyScale { alpha });
        actions.push(RawStridedAction::Axpy { alpha });
    }
    actions.push(RawStridedAction::Axpy { alpha: one });
    for shape in &shapes {
        // Covers the padded destination, whose extents are `dim + 1`.
        let len = shape.iter().map(|&dim| dim + 1).product::<usize>();
        for (dst_strides, dst_offset, src_strides, src_offset) in layouts(shape) {
            for &action in &actions {
                for conjugate in [false, true] {
                    let src = special_values(len, 1, &make);
                    let initial = special_values(len, 4, &make);
                    let mut expected = initial.clone();
                    naive_combine(
                        &mut expected,
                        &src,
                        shape,
                        &dst_strides,
                        &src_strides,
                        dst_offset,
                        src_offset,
                        conjugate,
                        action,
                    );
                    let mut actual = initial.clone();
                    let routed = strided_raw_action(
                        &mut actual,
                        &src,
                        shape,
                        &dst_strides,
                        &src_strides,
                        dst_offset,
                        src_offset,
                        conjugate,
                        action,
                        exec.reborrow(),
                    )
                    .unwrap();
                    assert!(routed, "shape {shape:?} {action:?}");
                    let compare = if matches!(action, RawStridedAction::Copy) {
                        patterns::<T>
                    } else {
                        arithmetic_patterns::<T>
                    };
                    assert_eq!(
                        compare(&actual),
                        compare(&expected),
                        "shape {shape:?} dst {dst_strides:?} src {src_strides:?} \
                         {action:?} conj {conjugate}"
                    );
                }
            }
        }
    }
}

/// What: `Copy`, nonzero `CopyScale` and nonzero `Axpy` through Strided
/// are bit-identical to an independent column-major scalar loop at ranks 0 through 8 over
/// permuted, negative, broadcast and zero-extent layouts, with and
/// without conjugation, for signed zeros, NaN payloads, infinities and
/// subnormals (NaN payloads compared exactly for copies, as NaN-ness for
/// arithmetic). `Copy` of `inf + 0i` stays `inf + 0i` (no multiply).
#[test]
fn strided_raw_actions_match_column_major_loop_bitwise() {
    let mut exec = strided_kernel::Exec::serial();
    assert_strided_matches_column_major_loop(
        exec.reborrow(),
        |re, _| re,
        &[-0.5, 3.0, f64::from_bits(1)],
    );
    assert_strided_matches_column_major_loop(
        exec.reborrow(),
        Complex64::new,
        &[
            Complex64::new(-0.5, 0.25),
            Complex64::new(0.0, -1.0),
            Complex64::new(3.0, 0.0),
        ],
    );
    let mut dst = [Complex64::zero()];
    let src = [Complex64::new(f64::INFINITY, 0.0)];
    tensoradd_raw_strided_kernel(
        exec.reborrow(),
        &mut Vec::new(),
        &mut dst,
        &src,
        &[1],
        &[1],
        &[1],
        0,
        0,
        false,
        Complex64::one(),
        Complex64::zero(),
    )
    .unwrap();
    assert_eq!(bit_pairs(&dst), bit_pairs(&src));
}

/// What: a zero `α` never reaches Strided, so a non-finite source still
/// follows TensorKit's `scale(x, 0) = zero(x) * 0` through both public
/// entries: `tensoradd!(C, A, (2, 1, 3), conj, 0, β)` with `A` all
/// `Inf`/`NaN` gives `C = zero * 0` for `β = 0` and `C + zero * 0` for
/// `β = 1` (so a `-0.0` component of `C` becomes `+0.0`).
#[test]
fn zero_alpha_keeps_tensorkit_rule_on_strided_route() {
    let mut exec = strided_kernel::Exec::serial();
    let shape = [2, 3, 2];
    let dst_strides = [3, 1, 6];
    let src_strides = [1, 2, 6];
    let src = [
        Complex64::new(f64::INFINITY, f64::NAN),
        Complex64::new(f64::NAN, f64::NEG_INFINITY),
    ]
    .repeat(6);
    let initial: Vec<Complex64> = (0..12)
        .map(|i| Complex64::new(i as f64 - 0.5, -(i as f64)))
        .collect();
    for conjugate in [false, true] {
        for (beta, want) in [
            (Complex64::zero(), vec![Complex64::zero(); 12]),
            (
                Complex64::one(),
                initial.iter().map(|&c| c + Complex64::zero()).collect(),
            ),
        ] {
            let alpha = Complex64::zero();
            let mut gated = initial.clone();
            assert!(!strided_raw_action(
                &mut gated,
                &src,
                &shape,
                &dst_strides,
                &src_strides,
                0,
                0,
                conjugate,
                raw_strided_action(alpha, beta),
                exec.reborrow(),
            )
            .unwrap());
            assert_eq!(bit_pairs(&gated), bit_pairs(&initial));

            let mut raw = initial.clone();
            tensoradd_raw_strided_kernel(
                exec.reborrow(),
                &mut Vec::new(),
                &mut raw,
                &src,
                &shape,
                &dst_strides,
                &src_strides,
                0,
                0,
                conjugate,
                alpha,
                beta,
            )
            .unwrap();
            assert_eq!(bit_pairs(&raw), bit_pairs(&want), "beta {beta}");

            let mut checked = initial.clone();
            crate::kernel_adapter::StridedHostKernelAdapter::default()
                .tensoradd_strided_checked(
                    exec.reborrow(),
                    &mut checked,
                    &src,
                    &shape,
                    &dst_strides,
                    &src_strides,
                    0,
                    0,
                    conjugate,
                    alpha,
                    beta,
                )
                .unwrap();
            assert_eq!(bit_pairs(&checked), bit_pairs(&want), "beta {beta}");
        }
    }
}

/// What: an aliasing destination keeps symtn's column-major accumulation
/// order. With `shape = [2, 3]` and destination strides `[2, 1]`, slot 2
/// receives `(1, 0)` then `(0, 2)`: `(1e-16 + 1) - 1 = 0`. Strided's
/// `axpy_raw` visits `(0, 2)` first and gives `(1e-16 - 1) + 1 ≠ 0`, which
/// is why such layouts stay on symtn's loop.
#[test]
fn aliasing_destination_keeps_column_major_accumulation() {
    let mut exec = strided_kernel::Exec::serial();
    let shape = [2, 3];
    let dst_strides = [2, 1];
    let src_strides = [1, 2];
    let mut src = [0.0; 6];
    src[1] = 1.0;
    src[4] = -1.0;
    let mut initial = [0.0; 5];
    initial[2] = 1.0e-16;
    assert!(!destination_axes_separated(&shape, &dst_strides));

    let mut expected = initial;
    naive_combine(
        &mut expected,
        &src,
        &shape,
        &dst_strides,
        &src_strides,
        0,
        0,
        false,
        RawStridedAction::Axpy { alpha: 1.0 },
    );
    assert_eq!(expected[2], 0.0);
    for (alpha, beta) in [(1.0, 1.0), (1.0, 0.0), (2.0, 0.0)] {
        let mut want = initial;
        naive_combine(
            &mut want,
            &src,
            &shape,
            &dst_strides,
            &src_strides,
            0,
            0,
            false,
            raw_strided_action(alpha, beta),
        );
        let mut actual = initial;
        tensoradd_raw_strided_kernel(
            exec.reborrow(),
            &mut Vec::new(),
            &mut actual,
            &src,
            &shape,
            &dst_strides,
            &src_strides,
            0,
            0,
            false,
            alpha,
            beta,
        )
        .unwrap();
        assert_eq!(bits(&actual), bits(&want), "alpha {alpha} beta {beta}");
    }

    let mut reordered = initial;
    axpy_raw(
        &mut RawStridedMut::new(&mut reordered, &shape, &dst_strides, 0).unwrap(),
        &RawStridedRef::new(&src, &shape, &src_strides, 0).unwrap(),
        1.0,
    )
    .unwrap();
    assert_ne!(reordered[2].to_bits(), expected[2].to_bits());
}

/// What: the checked adapter keeps the column-major overwrite winner on
/// an overlapping destination. With `shape = [2, 3]`, destination strides
/// `[2, 1]` and source strides `[1, 2]`, slot 2 receives `src[1]` at
/// `(1, 0)` and then `src[4]` at `(0, 2)`, so the copy is
/// `[0, 2, 4, 3, 5]`.
#[test]
fn checked_adapter_keeps_column_major_order_on_overlapping_destination() {
    let src: Vec<f64> = (0..6).map(f64::from).collect();
    let mut dst = [0.0; 5];
    crate::kernel_adapter::StridedHostKernelAdapter::default()
        .tensoradd_strided_checked(
            strided_kernel::Exec::serial(),
            &mut dst,
            &src,
            &[2, 3],
            &[2, 1],
            &[1, 2],
            0,
            0,
            false,
            1.0,
            0.0,
        )
        .unwrap();
    assert_eq!(dst, [0.0, 2.0, 4.0, 3.0, 5.0]);
}

/// What: every destination whose axes are not separated is updated in
/// the column-major order of its shape, bitwise as the per-element
/// oracle, for each run kind of the walk (contiguous, unit destination
/// with a strided source, zero destination stride, general), axes that
/// fuse in order, a unit axis with an extreme stride, every action, both
/// conjugations, and real and complex scalars.
#[test]
fn non_separated_destinations_update_in_column_major_order() {
    // (shape, destination strides, source strides, source offset)
    type Layout = (&'static [usize], &'static [isize], &'static [isize], isize);
    let layouts: [Layout; 6] = [
        (&[2, 3], &[2, 1], &[1, 2], 0),
        (&[4, 3], &[1, 1], &[1, 4], 0),
        (&[3, 3], &[1, 2], &[3, 1], 0),
        (&[3, 2], &[0, 1], &[-2, 1], 4),
        (&[2, 2, 3], &[1, 2, 2], &[1, 2, 4], 0),
        (&[3, 1, 2, 2], &[2, isize::MAX, 0, 1], &[1, 5, 3, 6], 0),
    ];
    let mut exec = strided_kernel::Exec::serial();
    for (shape, dst_strides, src_strides, src_offset) in layouts {
        assert!(!destination_axes_separated(shape, dst_strides));
        let src: Vec<Complex64> = (0..16)
            .map(|i| Complex64::new(1.0 / (i as f64 + 3.0), -0.1 * i as f64 + 1.0e-17))
            .collect();
        let initial: Vec<Complex64> = (0..12)
            .map(|i| Complex64::new(1.0e-16 * i as f64, 0.5 / (i as f64 + 1.0)))
            .collect();
        let alpha = Complex64::new(0.75, -1.25);
        for (a, b) in [
            (Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)),
            (alpha, Complex64::new(0.0, 0.0)),
            (alpha, Complex64::new(1.0, 0.0)),
            (alpha, Complex64::new(-0.5, 0.25)),
        ] {
            let action = raw_strided_action(a, b);
            for conjugate in [false, true] {
                let mut want = initial.clone();
                naive_combine(
                    &mut want,
                    &src,
                    shape,
                    dst_strides,
                    src_strides,
                    0,
                    src_offset,
                    conjugate,
                    action,
                );
                let mut actual = initial.clone();
                tensoradd_raw_strided_kernel(
                    exec.reborrow(),
                    &mut Vec::new(),
                    &mut actual,
                    &src,
                    shape,
                    dst_strides,
                    src_strides,
                    0,
                    src_offset,
                    conjugate,
                    a,
                    b,
                )
                .unwrap();
                let bits = |v: &[Complex64]| -> Vec<(u64, u64)> {
                    v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
                };
                assert_eq!(
                    bits(&actual),
                    bits(&want),
                    "{shape:?} {action:?} conj {conjugate}"
                );
            }
            let real = |v: &[Complex64]| v.iter().map(|z| z.re).collect::<Vec<f64>>();
            let (src, initial) = (real(&src), real(&initial));
            let action = raw_strided_action(a.re, b.re);
            let mut want = initial.clone();
            naive_combine(
                &mut want,
                &src,
                shape,
                dst_strides,
                src_strides,
                0,
                src_offset,
                false,
                action,
            );
            let mut actual = initial.clone();
            tensoradd_raw_strided_kernel(
                exec.reborrow(),
                &mut Vec::new(),
                &mut actual,
                &src,
                shape,
                dst_strides,
                src_strides,
                0,
                src_offset,
                false,
                a.re,
                b.re,
            )
            .unwrap();
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{shape:?} {action:?} real"
            );
        }
    }
}

/// What: the checked adapter refuses an overlapping destination whose
/// logical element count overflows `usize` before writing: shape
/// `[2^32, 2^32]` with zero strides over one slot gives
/// `ElementCountOverflow`.
#[test]
fn checked_adapter_rejects_element_count_overflow_on_overlapping_destination() {
    let shape = [1usize << 32, 1usize << 32];
    let mut dst = [0.0];
    let err = crate::kernel_adapter::StridedHostKernelAdapter::default()
        .tensoradd_strided_checked(
            strided_kernel::Exec::serial(),
            &mut dst,
            &[1.0],
            &shape,
            &[0, 0],
            &[0, 0],
            0,
            0,
            false,
            1.0,
            0.0,
        )
        .unwrap_err();
    assert_eq!(err, OperationError::ElementCountOverflow);
    assert_eq!(dst, [0.0]);
}

/// What: the separation test accepts exactly the layouts whose axes
/// never share an offset range and rejects broadcast, overlapping and
/// interleaved destinations.
#[test]
fn destination_separation_classifies_layouts() {
    assert!(destination_axes_separated(&[], &[]));
    assert!(destination_axes_separated(&[2, 3, 4], &[1, 2, 6]));
    assert!(destination_axes_separated(&[2, 3, 4], &[12, -4, 1]));
    assert!(destination_axes_separated(&[1, 5, 1], &[0, 1, 0]));
    assert!(!destination_axes_separated(&[2, 3], &[0, 1]));
    assert!(!destination_axes_separated(&[2, 2], &[1, 1]));
    // Injective but interleaved: kept on symtn's loop.
    assert!(!destination_axes_separated(&[3, 2], &[2, 3]));
    assert!(!destination_axes_separated(&[3, 3], &[1, isize::MAX]));
}

/// What: rank above `RAW_FUSED_RANK_LIMIT` stays on symtn's loop, which is
/// allocation-free at any rank; the result is unchanged.
#[test]
fn rank_above_fused_limit_keeps_symtn_loop() {
    let mut exec = strided_kernel::Exec::serial();
    let shape = [2usize; RAW_FUSED_RANK_LIMIT + 1];
    let strides: Vec<isize> = (0..shape.len()).map(|axis| 1 << axis).collect();
    let reversed: Vec<isize> = strides.iter().rev().copied().collect();
    let src: Vec<f64> = (0..512).map(f64::from).collect();
    let mut dst = vec![0.0; 512];
    assert!(!strided_raw_action(
        &mut dst,
        &src,
        &shape,
        &strides,
        &reversed,
        0,
        0,
        false,
        RawStridedAction::Copy,
        exec.reborrow(),
    )
    .unwrap());
    tensoradd_raw_strided_kernel(
        exec.reborrow(),
        &mut Vec::new(),
        &mut dst,
        &src,
        &shape,
        &strides,
        &reversed,
        0,
        0,
        false,
        1.0,
        0.0,
    )
    .unwrap();
    let mut want = vec![0.0; 512];
    naive_combine(
        &mut want,
        &src,
        &shape,
        &strides,
        &reversed,
        0,
        0,
        false,
        RawStridedAction::Copy,
    );
    assert_eq!(bits(&dst), bits(&want));
}

fn apply_raw_strided_action<T>(dst: &mut T, src: T, action: RawStridedAction<T>)
where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero,
{
    *dst = match action {
        RawStridedAction::Copy => src,
        RawStridedAction::CopyScale { alpha } => scale_value(src, alpha),
        RawStridedAction::Axpy { alpha } => *dst + scale_value(src, alpha),
        RawStridedAction::Axpby { alpha, beta } => beta * *dst + scale_value(src, alpha),
    };
}

/// Test-only oracle independent of every traversal under test: decode
/// each column-major linear index into raw coordinates and apply the
/// element action at the raw offsets.
#[allow(clippy::too_many_arguments)]
fn naive_combine<T>(
    dst: &mut [T],
    src: &[T],
    shape: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    dst_offset: isize,
    src_offset: isize,
    conjugate: bool,
    action: RawStridedAction<T>,
) where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero + ConjugateValue,
{
    for linear in 0..shape.iter().product::<usize>() {
        let (mut rest, mut d, mut s) = (linear, dst_offset, src_offset);
        for axis in 0..shape.len() {
            let coord = (rest % shape[axis]) as isize;
            rest /= shape[axis];
            d += coord * dst_strides[axis];
            s += coord * src_strides[axis];
        }
        let value = src[s as usize].maybe_conj(conjugate);
        apply_raw_strided_action(&mut dst[d as usize], value, action);
    }
}

/// xorshift64: deterministic layouts without a test-only dependency.
struct Rng(u64);

impl Rng {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }
}

/// Strides of a column-major layout over `order` with extent
/// `dim + pad` per axis, negating some axes; returns the strides, the
/// offset making every index nonnegative, and the buffer length.
fn random_strides(
    rng: &mut Rng,
    shape: &[usize],
    order: &[usize],
    pad_odds: usize,
) -> (Vec<isize>, isize, usize) {
    let mut strides = vec![0isize; shape.len()];
    let mut stride = 1isize;
    for &axis in order {
        strides[axis] = stride;
        let pad = usize::from(rng.below(pad_odds) == 0);
        stride *= (shape[axis] + pad) as isize;
    }
    let mut offset = 0isize;
    for (axis, slot) in strides.iter_mut().enumerate() {
        if shape[axis] == 1 {
            // A unit axis contributes no offset: any stride is valid.
            *slot = rng.below(9) as isize;
        } else if rng.below(4) == 0 {
            offset += *slot * (shape[axis] as isize - 1);
            *slot = -*slot;
        }
    }
    (strides, offset, stride as usize)
}

fn assert_fused_rank_matches_naive<T>(
    mut exec: crate::host_pool::Exec<'_>,
    make: impl Fn(f64, f64) -> T,
    alpha: T,
    beta: T,
) where
    T: BitPattern
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync
        + core::fmt::Debug,
{
    let mut rng = Rng(0x2230_9e37_79b9_7f4a);
    let mut fused_ranks = [0usize; 17];
    for case in 0..96 {
        let rank = 6 + case % 11;
        let mut shape = Vec::with_capacity(rank);
        let mut len = 1usize;
        for _ in 0..rank {
            let dim = [1, 1, 2, 2, 2, 3][rng.below(6)];
            let dim = if len * dim > 4096 { 1 } else { dim };
            len *= dim;
            shape.push(dim);
        }
        let mut dst_order: Vec<usize> = (0..rank).collect();
        for axis in (1..rank).rev() {
            dst_order.swap(axis, rng.below(axis + 1));
        }
        // Same order (fusable runs), reversed, or an independent shuffle.
        let src_order: Vec<usize> = match case % 3 {
            0 => dst_order.clone(),
            1 => dst_order.iter().rev().copied().collect(),
            _ => {
                let mut order = dst_order.clone();
                for axis in (1..rank).rev() {
                    order.swap(axis, rng.below(axis + 1));
                }
                order
            }
        };
        let (dst_strides, dst_offset, dst_len) = random_strides(&mut rng, &shape, &dst_order, 3);
        let (src_strides, src_offset, src_len) = random_strides(&mut rng, &shape, &src_order, 4);
        assert!(destination_axes_separated(&shape, &dst_strides));
        let mut layout = FusedLayoutScratch::default();
        normalize_fused_layout(&shape, &dst_strides, &src_strides, &mut layout).unwrap();
        fused_ranks[layout.dims().len()] += 1;

        let src = special_values(src_len, case, &make);
        let initial = special_values(dst_len, case + 2, &make);
        for (a, b) in [
            (T::one(), T::zero()),
            (alpha, T::zero()),
            (alpha, T::one()),
            (alpha, beta),
            (T::zero(), beta),
        ] {
            let action = raw_strided_action(a, b);
            let compare = if matches!(action, RawStridedAction::Copy) {
                patterns::<T>
            } else {
                arithmetic_patterns::<T>
            };
            for conjugate in [false, true] {
                let mut expected = initial.clone();
                naive_combine(
                    &mut expected,
                    &src,
                    &shape,
                    &dst_strides,
                    &src_strides,
                    dst_offset,
                    src_offset,
                    conjugate,
                    action,
                );
                let mut validated = initial.clone();
                tensoradd_raw_strided_kernel(
                    exec.reborrow(),
                    &mut Vec::new(),
                    &mut validated,
                    &src,
                    &shape,
                    &dst_strides,
                    &src_strides,
                    dst_offset,
                    src_offset,
                    conjugate,
                    a,
                    b,
                )
                .unwrap();
                assert_eq!(
                    compare(&validated),
                    compare(&expected),
                    "case {case} shape {shape:?} dst {dst_strides:?} src {src_strides:?} \
                     {action:?} conj {conjugate}"
                );
                if !conjugate {
                    let mut trusted = initial.clone();
                    axpby_raw_strided_kernel_trusted(
                        exec.reborrow(),
                        &mut trusted,
                        &src,
                        &shape,
                        &dst_strides,
                        &src_strides,
                        dst_offset,
                        src_offset,
                        a,
                        b,
                    )
                    .unwrap();
                    assert_eq!(compare(&trusted), compare(&expected), "case {case}");
                }
            }
        }
    }
    // The sample reaches both kernels: fused rank at most Strided's limit
    // from raw rank above it, and fused rank above the limit.
    assert!(fused_ranks[..=RAW_FUSED_RANK_LIMIT].iter().sum::<usize>() > 0);
    assert!(
        fused_ranks[RAW_FUSED_RANK_LIMIT + 1..]
            .iter()
            .sum::<usize>()
            > 0
    );
}

/// What: at raw rank 6 through 16, with unit axes of arbitrary stride,
/// padded, permuted, reversed and negative strides on separated
/// destinations, every action (copy, scale, axpy, axpby, zero alpha), with
/// and without conjugation, gives exactly the naive column-major result
/// for f32, f64, Complex32 and Complex64, whether the fused rank routes
/// the call to Strided or to the fused span walk.
#[test]
fn fused_rank_gate_matches_naive_oracle_bitwise() {
    let mut exec = strided_kernel::Exec::serial();
    assert_fused_rank_matches_naive(exec.reborrow(), |re, _| re, -0.5, 0.25);
    assert_fused_rank_matches_naive(exec.reborrow(), |re, _| re as f32, -0.5f32, 0.25);
    assert_fused_rank_matches_naive(
        exec.reborrow(),
        Complex64::new,
        Complex64::new(-0.5, 0.25),
        Complex64::new(0.0, -1.0),
    );
    assert_fused_rank_matches_naive(
        exec.reborrow(),
        |re, im| num_complex::Complex32::new(re as f32, im as f32),
        num_complex::Complex32::new(-0.5, 0.25),
        num_complex::Complex32::new(0.0, -1.0),
    );
}

/// Raw rank-12 layout `(shape, dst_strides, src_strides)` over logical
/// axes `[4, 3, 2, 2, 3, 2, 2, 4]` (padded destination, reversed source,
/// so no logical axes fuse): both extent-4 axes are split into
/// contiguous `(2, 2)` pairs and two unit axes are inserted. It fuses
/// back to rank 8.
fn raw_rank_twelve_fusing_to_eight() -> (Vec<usize>, Vec<isize>, Vec<isize>) {
    let logical = [4usize, 3, 2, 2, 3, 2, 2, 4];
    let mut dst = Vec::new();
    let mut stride = 1isize;
    for &dim in &logical {
        dst.push(stride);
        stride *= dim as isize + 1;
    }
    let mut src = vec![0isize; logical.len()];
    let mut stride = 1isize;
    for axis in (0..logical.len()).rev() {
        src[axis] = stride;
        stride *= logical[axis] as isize;
    }
    let mut layout = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..logical.len() {
        if logical[axis] == 4 {
            layout.0.extend([2, 2]);
            layout.1.extend([dst[axis], 2 * dst[axis]]);
            layout.2.extend([src[axis], 2 * src[axis]]);
        } else {
            layout.0.push(logical[axis]);
            layout.1.push(dst[axis]);
            layout.2.push(src[axis]);
        }
        if axis == 2 || axis == 5 {
            layout.0.push(1);
            layout.1.push(11);
            layout.2.push(3);
        }
    }
    layout
}

/// What: a raw rank-12 layout whose unit axes and contiguous axis pairs
/// fuse away normalizes to rank 8, Strided's limit, and every action
/// over it (through Strided, or symtn's walk for axpby) gives exactly the
/// naive column-major result.
#[test]
fn raw_rank_twelve_normalizes_to_strided_limit() {
    let mut exec = strided_kernel::Exec::serial();
    let (shape, dst_strides, src_strides) = raw_rank_twelve_fusing_to_eight();
    assert_eq!(shape.len(), 12);
    let mut layout = FusedLayoutScratch::default();
    normalize_fused_layout(&shape, &dst_strides, &src_strides, &mut layout).unwrap();
    assert_eq!(layout.dims().len(), RAW_FUSED_RANK_LIMIT);

    let len: usize = shape.iter().product();
    let dst_len = 5 * 4 * 3 * 3 * 4 * 3 * 3 * 5;
    let src = special_values(len, 3, Complex64::new);
    let initial = special_values(dst_len, 5, Complex64::new);
    let alpha = Complex64::new(-0.5, 0.25);
    for (a, b) in [
        (Complex64::one(), Complex64::zero()),
        (alpha, Complex64::one()),
        (alpha, alpha),
    ] {
        let action = raw_strided_action(a, b);
        let mut expected = initial.clone();
        naive_combine(
            &mut expected,
            &src,
            &shape,
            &dst_strides,
            &src_strides,
            0,
            0,
            true,
            action,
        );
        let mut actual = initial.clone();
        tensoradd_raw_strided_kernel(
            exec.reborrow(),
            &mut Vec::new(),
            &mut actual,
            &src,
            &shape,
            &dst_strides,
            &src_strides,
            0,
            0,
            true,
            a,
            b,
        )
        .unwrap();
        assert_eq!(
            arithmetic_patterns(&actual),
            arithmetic_patterns(&expected),
            "{action:?}"
        );
    }
}
