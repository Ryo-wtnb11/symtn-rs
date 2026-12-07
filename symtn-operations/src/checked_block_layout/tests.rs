use super::*;
use crate::kernel_adapter::{HostKernelAdapter, StridedHostKernelAdapter};
use crate::probe::{take_checked_block_passes, CheckedBlockPasses};
use crate::tensoradd_raw_strided_kernel;
use crate::test_numerics::numerics::nan_folded_bits;
use crate::{RecouplingCoefficientAction, TransformScale};
use num_complex::Complex64;

/// What: a zero-stride extent above `isize::MAX` still visits its first
/// element rather than walking an empty range. Tested at the walker: the
/// public two-source entries send a repeating destination to the two-walk
/// sequence, so only an impractically large write-once destination would
/// reach this walk with such an extent.
#[test]
#[should_panic(expected = "first element visited")]
fn triple_walk_visits_a_zero_stride_extent_above_isize_max() {
    let mut index = [0];
    apply_fused_triple_slices(
        &mut [7.0_f64],
        &[2.0_f64],
        &[3.0_f64],
        &[isize::MAX as usize + 1],
        [&[0], &[0], &[0]],
        [0, 0, 0],
        &mut index,
        |dst: &mut f64, lhs, rhs| {
            assert_eq!((*dst, lhs, rhs), (7.0, 2.0, 3.0));
            panic!("first element visited");
        },
    );
}

/// `(shape, [destination, lhs, rhs] strides, [destination, lhs, rhs]
/// offsets)`: windows of 5-wide parents, as restriction and lazy-adjoint
/// storage read them.
type Case = (Vec<usize>, [Vec<isize>; 3], [isize; 3]);

fn cases() -> Vec<Case> {
    vec![
        // Rank zero, and an empty block.
        (vec![], [vec![], vec![], vec![]], [2, 7, 3]),
        (
            vec![2, 0, 3],
            [vec![1, 2, 2], vec![1, 5, 5], vec![3, 1, 9]],
            [0, 0, 0],
        ),
        // Rank one, everything contiguous: the inner run fast path.
        (vec![6], [vec![1], vec![1], vec![1]], [1, 4, 0]),
        // Rank two: lhs transposed (adjoint storage), rhs a padded window.
        (vec![3, 4], [vec![1, 3], vec![5, 1], vec![1, 5]], [0, 2, 6]),
        // Negative strides: reversed reads and one reversed write axis.
        (
            vec![3, 4],
            [vec![-1, 3], vec![-1, -5], vec![5, 1]],
            [2, 40, 0],
        ),
        // Rank three, compact destination, windows of 5x7x2 parents.
        (
            vec![3, 4, 2],
            [vec![1, 3, 12], vec![1, 5, 35], vec![35, 1, 5]],
            [3, 11, 1],
        ),
        // Rank four with extent-one axes carrying arbitrary strides.
        (
            vec![1, 4, 1, 3],
            [vec![1, 1, 4, 4], vec![7, 5, 20, 20], vec![1, 1, 9, 4]],
            [1, 4, 0],
        ),
        // Rank five, permuted: nothing fuses across the three operands.
        (
            vec![2, 2, 1, 3, 2],
            [
                vec![1, 2, 4, 4, 12],
                vec![12, 6, 1, 2, 1],
                vec![1, 2, 7, 8, 4],
            ],
            [0, 5, 1],
        ),
    ]
}

/// Signed strides, which block structures cannot state but the walk
/// must handle, enter below the `usize` conversion.
fn fill_two(layout: &mut CheckedBlockLayout, shape: &[usize], strides: &[Vec<isize>; 3]) {
    let [dst, lhs, rhs] = strides;
    layout
        .fill(shape, true, |axis| Ok((dst[axis], lhs[axis], rhs[axis])))
        .unwrap();
}

/// Every slot starts initialized, so the uninitialized walks can be
/// compared on the slots they do not reach as well.
fn as_uninit<T: Copy>(values: &[T]) -> Vec<MaybeUninit<T>> {
    values.iter().copied().map(MaybeUninit::new).collect()
}

#[allow(unsafe_code)]
fn assume_all_init<T: Copy>(values: Vec<MaybeUninit<T>>) -> Vec<T> {
    // SAFETY: every element came from `as_uninit`, and the walks only
    // `write` initialized values over it.
    values
        .into_iter()
        .map(|value| unsafe { value.assume_init() })
        .collect()
}

fn check<T>(
    mut exec: strided_kernel::Exec<'_>,
    values: &[T],
    coefficients: &[(T, T)],
    bits: fn(T) -> u128,
) where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    let mut layout = CheckedBlockLayout::default();
    for (shape, strides, [dst_offset, lhs_offset, rhs_offset]) in cases() {
        for &(alpha, beta) in coefficients {
            for (lhs_conjugate, rhs_conjugate) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let lhs: Vec<T> = (0..80).map(|i| values[i % values.len()]).collect();
                let rhs: Vec<T> = (0..80)
                    .map(|i| values[(i * 5 + 1) % values.len()])
                    .collect();
                let initial: Vec<T> = (0..40)
                    .map(|i| values[(i * 7 + 3) % values.len()])
                    .collect();
                // Oracle: two independent per-element scalar-kernel
                // passes.
                let mut expected = initial.clone();
                for (source, strides_of, offset, conjugate, a, b) in [
                    (
                        &lhs,
                        &strides[1],
                        lhs_offset,
                        lhs_conjugate,
                        alpha,
                        T::zero(),
                    ),
                    (&rhs, &strides[2], rhs_offset, rhs_conjugate, beta, T::one()),
                ] {
                    tensoradd_raw_strided_kernel(
                        exec.reborrow(),
                        &mut Vec::new(),
                        &mut expected,
                        source,
                        &shape,
                        &strides[0],
                        strides_of,
                        dst_offset,
                        offset,
                        conjugate,
                        a,
                        b,
                    )
                    .unwrap();
                }
                fill_two(&mut layout, &shape, &strides);
                let mut actual = initial.clone();
                layout
                    .add_two_source(
                        &mut actual,
                        &lhs,
                        &rhs,
                        dst_offset,
                        lhs_offset,
                        rhs_offset,
                        lhs_conjugate,
                        rhs_conjugate,
                        alpha,
                        beta,
                    )
                    .unwrap();
                let expected: Vec<u128> = expected.into_iter().map(bits).collect();
                let actual: Vec<u128> = actual.into_iter().map(bits).collect();
                assert_eq!(actual, expected, "shape {shape:?}");

                // The uninitialized entry stores the same bits wherever
                // the layout reaches, and leaves the rest untouched; a
                // layout that could revisit an element is refused.
                let mut uninit = as_uninit(&initial);
                let result = layout.add_two_source_uninit(
                    &mut uninit,
                    &lhs,
                    &rhs,
                    dst_offset,
                    lhs_offset,
                    rhs_offset,
                    lhs_conjugate,
                    rhs_conjugate,
                    alpha,
                    beta,
                );
                if reaches_each_element_once(&layout.dims, &layout.dst_strides) {
                    result.unwrap();
                    let uninit: Vec<u128> = assume_all_init(uninit).into_iter().map(bits).collect();
                    assert_eq!(uninit, expected, "uninit, shape {shape:?}");
                } else {
                    assert!(matches!(
                        result,
                        Err(OperationError::InvalidArgument { message }) if message.contains("write-once")
                    ));
                }

                // The single-source entry against one scalar-kernel pass,
                // for every action of the pair.
                for b in [T::zero(), T::one(), beta] {
                    let mut expected = initial.clone();
                    tensoradd_raw_strided_kernel(
                        exec.reborrow(),
                        &mut Vec::new(),
                        &mut expected,
                        &lhs,
                        &shape,
                        &strides[0],
                        &strides[1],
                        dst_offset,
                        lhs_offset,
                        lhs_conjugate,
                        alpha,
                        b,
                    )
                    .unwrap();
                    let mut actual = initial.clone();
                    layout
                        .tensoradd(
                            &mut actual,
                            &lhs,
                            dst_offset,
                            lhs_offset,
                            lhs_conjugate,
                            alpha,
                            b,
                        )
                        .unwrap();
                    let expected: Vec<u128> = expected.into_iter().map(bits).collect();
                    let actual: Vec<u128> = actual.into_iter().map(bits).collect();
                    assert_eq!(actual, expected, "single source, shape {shape:?}");
                    if b.is_zero() {
                        let mut uninit = as_uninit(&initial);
                        layout
                            .copy_uninit(
                                &mut uninit,
                                &lhs,
                                dst_offset,
                                lhs_offset,
                                lhs_conjugate,
                                alpha,
                            )
                            .unwrap();
                        let uninit: Vec<u128> =
                            assume_all_init(uninit).into_iter().map(bits).collect();
                        assert_eq!(uninit, expected, "uninit copy, shape {shape:?}");
                    }
                }

                // Any source window past its end is rejected before the
                // destination is written.
                if shape.iter().all(|&extent| extent > 0) {
                    let mut untouched = initial.clone();
                    assert!(layout
                        .add_two_source(
                            &mut untouched,
                            &lhs,
                            &rhs[..rhs.len() - 60],
                            dst_offset,
                            lhs_offset,
                            rhs_offset + 60,
                            false,
                            false,
                            alpha,
                            beta,
                        )
                        .is_err());
                    assert!(layout
                        .add_two_source(
                            &mut untouched,
                            &lhs,
                            &rhs,
                            -1,
                            lhs_offset,
                            rhs_offset,
                            false,
                            false,
                            alpha,
                            beta,
                        )
                        .is_err());
                    let untouched: Vec<u128> = untouched.into_iter().map(bits).collect();
                    let initial: Vec<u128> = initial.into_iter().map(bits).collect();
                    assert_eq!(untouched, initial);
                }
            }
        }
    }
}

/// The fused walk is bit-identical to the two scalar-kernel passes it
/// replaces, including signed zeros, infinities, NaN-ness and subnormals,
/// where `1 * x`, `0 + x` or a skipped `beta = 1` scale would not be.
#[test]
fn two_source_walk_is_bit_identical_to_two_scalar_kernel_passes() {
    let reals = [
        1.5,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -2.25,
        7.0,
        f64::MIN_POSITIVE / 4.0,
    ];
    check(
        strided_kernel::Exec::serial(),
        &reals,
        &[
            (1.0, 1.0),
            (1.0, -3.0),
            (-2.0, 1.0),
            (0.5, -3.0),
            (0.0, 2.0),
        ],
        |value: f64| u128::from(nan_folded_bits(value)),
    );
    let complexes = [
        Complex64::new(1.5, -0.0),
        Complex64::new(-0.0, -1.0),
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(0.0, f64::NEG_INFINITY),
        Complex64::new(f64::NAN, 2.0),
        Complex64::new(-3.0, 4.5),
        Complex64::new(-0.0, 0.0),
    ];
    let one = Complex64::new(1.0, 0.0);
    check(
        strided_kernel::Exec::serial(),
        &complexes,
        &[
            (one, one),
            (one, Complex64::new(-1.0, 0.5)),
            (Complex64::new(0.5, -1.0), one),
            (Complex64::new(2.0, 0.0), Complex64::new(-1.0, 0.5)),
        ],
        |value: Complex64| {
            (u128::from(nan_folded_bits(value.re)) << 64) | u128::from(nan_folded_bits(value.im))
        },
    );
}

#[test]
fn aliased_sources_and_a_repeating_destination_match_two_passes() {
    let mut exec = strided_kernel::Exec::serial();
    let source: Vec<f64> = (0..12).map(|i| i as f64 * 0.75 - 2.0).collect();
    // A stride-zero destination axis visits each element three times, so
    // only the two-walk sequence reproduces the accumulation.
    for dst_strides in [vec![1isize, 4], vec![1, 0]] {
        let shape = [4usize, 3];
        let strides = [dst_strides.clone(), vec![3, 1], vec![1, 4]];
        let mut expected = vec![0.5; 12];
        for (src_strides, beta) in [(&strides[1], 0.0), (&strides[2], 1.0)] {
            let alpha = if beta == 0.0 { 2.0 } else { -3.0 };
            tensoradd_raw_strided_kernel(
                exec.reborrow(),
                &mut Vec::new(),
                &mut expected,
                &source,
                &shape,
                &dst_strides,
                src_strides,
                0,
                0,
                false,
                alpha,
                beta,
            )
            .unwrap();
        }
        let mut layout = CheckedBlockLayout::default();
        fill_two(&mut layout, &shape, &strides);
        let mut actual = vec![0.5; 12];
        take_checked_block_passes();
        layout
            .add_two_source(
                &mut actual,
                &source,
                &source,
                0,
                0,
                0,
                false,
                false,
                2.0,
                -3.0,
            )
            .unwrap();
        let walks = if dst_strides[1] == 0 { 2 } else { 1 };
        assert_eq!(take_checked_block_passes().span_walks, walks);
        assert_eq!(actual, expected, "destination strides {dst_strides:?}");
    }
}

/// The structural gate: one layout pass per block per operand
/// set, and one span walk for a two-source update.
#[test]
fn one_layout_pass_and_one_walk_per_two_source_block() {
    let mut layout = CheckedBlockLayout::default();
    let (shape, strides, _) = cases().swap_remove(5);
    let data = vec![1.0f64; 80];
    let mut dst = vec![0.0f64; 40];
    take_checked_block_passes();
    fill_two(&mut layout, &shape, &strides);
    layout
        .add_two_source(&mut dst, &data, &data, 3, 11, 1, false, false, 2.0, 0.5)
        .unwrap();
    assert_eq!(
        take_checked_block_passes(),
        CheckedBlockPasses {
            layout_passes: 1,
            span_walks: 1
        }
    );
}

#[test]
fn fill_converts_every_stride_and_normalizes_once() {
    let mut layout = CheckedBlockLayout::default();
    let too_wide = usize::MAX;
    // An unrepresentable stride on an extent-one axis is still an error.
    for strides in [(too_wide, 1, 1), (1, too_wide, 1), (1, 1, too_wide)] {
        assert!(matches!(
            layout.fill_two(&[1, 2], |_| Ok(strides)),
            Err(OperationError::ElementCountOverflow)
        ));
    }
    assert!(matches!(
        layout.fill_one(&[2], |_| Ok((too_wide, 1))),
        Err(OperationError::ElementCountOverflow)
    ));
    layout.fill_one(&[2], |_| Ok((1, 1))).unwrap();
    assert!(matches!(
        layout.fill_two(&[usize::MAX, 2], |_| Ok((1, 1, 1))),
        Err(OperationError::ElementCountOverflow)
    ));
    // A zero extent empties the block whatever the other extents.
    layout
        .fill_two(&[usize::MAX, 0, 2], |_| Ok((1, 1, 1)))
        .unwrap();
    assert_eq!(&layout.dims[..], &[0]);
    // Extent-one axes drop, axes sort by destination stride, and runs
    // fuse only where all three operands agree.
    let strides = [[6, 6, 6], [1, 1, 1], [7, 7, 7], [2, 2, 3]];
    layout
        .fill_two(&[2, 2, 1, 3], |axis| {
            let [dst, lhs, rhs] = strides[axis];
            Ok((dst, lhs, rhs))
        })
        .unwrap();
    assert_eq!(&layout.dims[..], &[2, 3, 2]);
    assert_eq!(&layout.dst_strides[..], &[1, 2, 6]);
    assert_eq!(&layout.lhs_strides[..], &[1, 2, 6]);
    assert_eq!(&layout.rhs_strides[..], &[1, 3, 6]);
    layout
        .fill_one(&[2, 2, 1, 3], |axis| {
            Ok((strides[axis][0], strides[axis][1]))
        })
        .unwrap();
    assert_eq!(&layout.dims[..], &[12]);
    assert!(layout.rhs_strides.is_empty());
    // A one-source layout cannot feed the two-source entry.
    assert!(matches!(
        layout.add_two_source(
            &mut [0.0; 12],
            &[0.0; 12],
            &[0.0; 12],
            0,
            0,
            0,
            false,
            false,
            1.0,
            1.0
        ),
        Err(OperationError::InvalidArgument { message }) if message.contains("filled for two sources")
    ));
}

/// The update a dense-destination oracle applies to each reached slot.
#[derive(Clone, Copy, Debug)]
enum Update<T> {
    Write,
    Accumulate,
    Axpby(T),
}

/// `[3, 2]` blocks whose destination runs are contiguous and whose source
/// runs are strided: `(destination strides, source strides, offsets)`.
/// Positive, negative and overlapping-run layouts.
type DenseRun = ([isize; 2], [isize; 2], (isize, isize));

const DENSE_RUNS: [DenseRun; 4] = [
    ([1, 3], [4, 1], (0, 0)),
    ([1, 3], [-2, 9], (0, 4)),
    ([1, 3], [-1, 5], (0, 2)),
    ([1, 1], [4, 1], (0, 0)),
];

/// Column-major affine decode with explicit arithmetic, axis 0 fastest.
#[allow(clippy::too_many_arguments)]
fn dense_runs_oracle<T>(
    out: &mut [T],
    src: &[T],
    (dst_strides, src_strides, (d0, s0)): DenseRun,
    conjugate: bool,
    conj: fn(T) -> T,
    alpha: Option<T>,
    update: Update<T>,
) where
    T: Copy + Add<T, Output = T> + Mul<T, Output = T>,
{
    for j in 0..2 {
        for i in 0..3 {
            let d = (d0 + i * dst_strides[0] + j * dst_strides[1]) as usize;
            let s = (s0 + i * src_strides[0] + j * src_strides[1]) as usize;
            let v = if conjugate { conj(src[s]) } else { src[s] };
            let m = alpha.map_or(v, |alpha| alpha * v);
            out[d] = match update {
                Update::Write => m,
                Update::Accumulate => out[d] + m,
                Update::Axpby(beta) => beta * out[d] + m,
            };
        }
    }
}

fn check_dense_runs<T>(
    make: fn(f64, f64) -> T,
    conj: fn(T) -> T,
    alpha: T,
    beta: T,
    bits: fn(T) -> u128,
) where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync
        + RecouplingCoefficientAction<f64>
        + core::fmt::Debug,
{
    let sign = |k: usize| if k.is_multiple_of(2) { 1.0 } else { -1.0 };
    let src: Vec<T> = (0..14)
        .map(|k| make(sign(k) * (k + 1) as f64 / 4.0, -((k + 2) as f64) / 8.0))
        .collect();
    let initial: Vec<T> = (0..8)
        .map(|k| make(-sign(k) * (k + 5) as f64 / 8.0, (k + 1) as f64 / 16.0))
        .collect();
    let as_bits = |values: &[T]| values.iter().map(|&v| bits(v)).collect::<Vec<_>>();
    let alphas = [None, Some(alpha)];
    let mut exec = strided_kernel::Exec::serial();
    let mut adapter = StridedHostKernelAdapter::default();
    let mut zero_strides = Vec::new();
    for layout in DENSE_RUNS {
        let (dst_strides, src_strides, (d0, s0)) = layout;
        let checked = src_strides.iter().all(|&stride| stride >= 0);
        for conjugate in [false, true] {
            for scale in alphas {
                for update in [Update::Write, Update::Accumulate, Update::Axpby(beta)] {
                    let context = format!("{layout:?}, conj {conjugate}, {update:?}");
                    let mut want = initial.clone();
                    dense_runs_oracle(&mut want, &src, layout, conjugate, conj, scale, update);
                    let mut got = initial.clone();
                    adapter
                        .transform_strided_baked(
                            exec.reborrow(),
                            &mut zero_strides,
                            &mut got,
                            &src,
                            &[3, 2],
                            &dst_strides,
                            &src_strides,
                            d0,
                            s0,
                            conjugate,
                            TransformScale::<T, f64>::Data(scale.unwrap_or(T::one())),
                            match update {
                                Update::Write => None,
                                Update::Accumulate => Some(T::one()),
                                Update::Axpby(beta) => Some(beta),
                            },
                            None,
                            None,
                        )
                        .unwrap();
                    assert_eq!(as_bits(&got), as_bits(&want), "adapter {context}");
                    if !checked {
                        continue;
                    }
                    let mut block = CheckedBlockLayout::default();
                    block
                        .fill_one(&[3, 2], |axis| {
                            Ok((dst_strides[axis] as usize, src_strides[axis] as usize))
                        })
                        .unwrap();
                    let (alpha, beta) = (
                        scale.unwrap_or(T::one()),
                        match update {
                            Update::Write => T::zero(),
                            Update::Accumulate => T::one(),
                            Update::Axpby(beta) => beta,
                        },
                    );
                    let mut got = initial.clone();
                    block
                        .tensoradd(&mut got, &src, d0, s0, conjugate, alpha, beta)
                        .unwrap();
                    assert_eq!(as_bits(&got), as_bits(&want), "tensoradd {context}");
                    if let Update::Write = update {
                        let mut got = as_uninit(&initial);
                        block
                            .copy_uninit(&mut got, &src, d0, s0, conjugate, alpha)
                            .unwrap();
                        assert_eq!(
                            as_bits(&assume_all_init(got)),
                            as_bits(&want),
                            "copy_uninit {context}"
                        );
                    }
                }
            }
        }
    }
}

/// What: every (destination, source) pair of a contiguous-destination,
/// strided-source layout receives exactly its action's arithmetic in
/// column-major order, for every action and map, real and complex,
/// with positive, negative and overlapping runs.
#[test]
fn dense_destination_runs_match_the_affine_oracle_for_every_action_and_map() {
    check_dense_runs(
        |re, _| re,
        |v: f64| v,
        -0.5,
        0.75,
        |v: f64| u128::from(v.to_bits()),
    );
    check_dense_runs(
        Complex64::new,
        |v: Complex64| v.conj(),
        Complex64::new(-0.5, 0.25),
        Complex64::new(0.75, -0.5),
        |v: Complex64| (u128::from(v.re.to_bits()) << 64) | u128::from(v.im.to_bits()),
    );

    // Overlapping runs (destination `(i + j)`, source `(4i + j)`), by hand.
    let src: Vec<f64> = (0..10).map(f64::from).collect();
    let mut block = CheckedBlockLayout::default();
    block
        .fill_one(&[3, 2], |axis| Ok(([1, 1][axis], [4, 1][axis])))
        .unwrap();
    let mut dst = [7.0; 4];
    block
        .tensoradd(&mut dst, &src, 0, 0, false, 1.0, 0.0)
        .unwrap();
    assert_eq!(dst, [0.0, 1.0, 5.0, 9.0]);
    let mut dst = [0.0; 4];
    block
        .tensoradd(&mut dst, &src, 0, 0, false, 1.0, 1.0)
        .unwrap();
    assert_eq!(dst, [0.0, 5.0, 13.0, 9.0]);
}
