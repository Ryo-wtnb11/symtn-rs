use super::*;

// symtn's default eigh admission tolerance, `eps^(3/4)`.
fn tolerance(epsilon: f64) -> f64 {
    epsilon.powf(0.75)
}

/// The single-precision tolerance hazard, as host arithmetic: a residual of a few `f32` roundings
/// relative to the input norm is accepted by the single-precision
/// tolerance and rejected by the double-precision one. Both are expressed
/// in epsilons of their own lane, so nothing here is a platform-dependent
/// absolute constant.
#[test]
fn a_single_precision_rounding_residual_needs_the_single_precision_lane() {
    let input_ss: f64 = 1.0;
    // Half the anti-Hermitian residual sits at 8 f32 epsilons of the input
    // norm: inside `eps(f32)^(3/4)`, and ~5e5 times outside
    // `eps(f64)^(3/4)`.
    let residual_scale = 2.0 * 8.0 * f64::from(f32::EPSILON);
    assert!(scaled_hermitian_residual_accepts(
        input_ss,
        residual_scale,
        1.0,
        tolerance(f64::from(f32::EPSILON)),
    ));
    assert!(!scaled_hermitian_residual_accepts(
        input_ss,
        residual_scale,
        1.0,
        tolerance(f64::EPSILON),
    ));

    // A clearly non-Hermitian block is rejected in either lane: the same
    // residual grown past the single-precision threshold.
    let asymmetric = 2.0 * 256.0 * f64::from(f32::EPSILON);
    assert!(!scaled_hermitian_residual_accepts(
        input_ss,
        asymmetric,
        1.0,
        tolerance(f64::from(f32::EPSILON)),
    ));
}

/// The threshold on the half-residual is exactly
/// `tolerance * ||A||_F` at every input scale; a non-finite residual or
/// scale is rejected.
#[test]
fn the_half_residual_threshold_is_tolerance_times_the_input_norm() {
    let tolerance = tolerance(f64::EPSILON);
    for &input_ss in &[1.0_f64, 2.0, 1e-30, 1e30] {
        let threshold = 2.0 * tolerance * input_ss.sqrt();
        assert!(scaled_hermitian_residual_accepts(
            input_ss,
            threshold * 0.99,
            1.0,
            tolerance
        ));
        assert!(!scaled_hermitian_residual_accepts(
            input_ss,
            threshold * 1.01,
            1.0,
            tolerance
        ));
    }
    assert!(!scaled_hermitian_residual_accepts(
        2.0,
        f64::NAN,
        1.0,
        tolerance
    ));
    assert!(!scaled_hermitian_residual_accepts(
        2.0,
        1.0,
        f64::INFINITY,
        tolerance,
    ));
}

/// Every finite positive scale of either lane lands in `[1, 2)` except
/// where the clamp is documented to act, and the multiplier and its
/// reciprocal are always normal numbers of the lane, so narrowing and
/// flush-to-zero leave them alone.
#[test]
fn the_power_of_two_normalizer_is_exact_across_each_lane() {
    fn check(scale: f64, max_exp: i32, min_positive: f64) {
        // `1 / MIN_POSITIVE = 2^(MAX_EXP - 2)`, the largest power of two
        // whose reciprocal is still normal.
        let max_power = min_positive.recip();
        let normalizer = power_of_two_normalizer(scale, max_exp);
        for value in [normalizer, normalizer.recip()] {
            assert!(
                (min_positive..=max_power).contains(&value),
                "{scale:e}: {value:e} is not a normal lane power of two"
            );
            assert_eq!(value.to_bits() & ((1 << 52) - 1), 0, "{scale:e}");
        }
        let scaled = scale * normalizer;
        if scale < min_positive {
            assert_eq!(normalizer, max_power, "{scale:e}");
        } else if scale >= 2.0 * max_power {
            assert!((2.0..4.0).contains(&scaled), "{scale:e}: {scaled:e}");
        } else {
            assert!((1.0..2.0).contains(&scaled), "{scale:e}: {scaled:e}");
        }
    }
    let f32_lane = |scale: f64| check(scale, f32::MAX_EXP, f64::from(f32::MIN_POSITIVE));
    for scale in [
        f32::from_bits(1),
        f32::from_bits(0x0000_1234),
        f32::MIN_POSITIVE,
        f32::MIN_POSITIVE * 1.5,
        0.75,
        1.0,
        1.999_999_9,
        2.0f32.powi(124) * 5.0,
        2.0f32.powi(127),
        f32::MAX,
    ] {
        f32_lane(f64::from(scale));
    }
    let f64_lane = |scale: f64| check(scale, f64::MAX_EXP, f64::MIN_POSITIVE);
    for scale in [
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        3.0e-300,
        1.0,
        1.0 - f64::EPSILON / 2.0,
        2f64.powi(1020) * 5.0,
        2f64.powi(1023),
        f64::MAX,
    ] {
        f64_lane(scale);
    }
    // Subnormal lane scales are clamped yet still end in the lane's normal
    // range after the multiply.
    assert!(
        f64::from(f32::from_bits(1))
            * power_of_two_normalizer(f64::from(f32::from_bits(1)), f32::MAX_EXP)
            >= 2f64.powi(-23)
    );
    assert!(
        f64::from_bits(1) * power_of_two_normalizer(f64::from_bits(1), f64::MAX_EXP)
            >= 2f64.powi(-52)
    );
}

/// The stage boundaries, including NaN before the zero fast path.
#[test]
fn the_stages_decide_nonfinite_and_zero_before_normalizing() {
    let max_exp = f64::MAX_EXP;
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(input_stage(bad, max_exp), StageOutcome::Decided(false));
        assert_eq!(
            residual_stage(1.0, bad, max_exp),
            StageOutcome::Decided(false)
        );
    }
    assert_eq!(input_stage(0.0, max_exp), StageOutcome::Decided(true));
    assert_eq!(
        residual_stage(4.0, 0.0, max_exp),
        StageOutcome::Decided(true)
    );
    assert_eq!(
        residual_stage(f64::NAN, 0.0, max_exp),
        StageOutcome::Decided(false)
    );
    assert_eq!(input_stage(3.0, max_exp), StageOutcome::Normalize(0.5));
    assert_eq!(
        residual_stage(1.0, 0.75, max_exp),
        StageOutcome::Normalize(2.0)
    );
}

/// Independent oracle: `||(A - A^T)/2||_F <= tol ||A||_F` with both norms
/// kept as the LAPACK `lassq` pair `(scale, sum of squares)` (no
/// power-of-two normalization), compared as a ratio of scales so a norm
/// past the lane's range still decides; any non-finite entry rejects.
fn half_residual_oracle(a: &[f64], n: usize, tolerance: f64) -> bool {
    fn lassq(values: impl Iterator<Item = f64>) -> (f64, f64) {
        let (mut scale, mut ssq) = (0.0_f64, 1.0_f64);
        for value in values.map(f64::abs).filter(|&value| value != 0.0) {
            if scale < value {
                ssq = 1.0 + ssq * (scale / value).powi(2);
                scale = value;
            } else {
                ssq += (value / scale).powi(2);
            }
        }
        (scale, ssq)
    }
    if a.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let (residual_scale, residual_ssq) =
        lassq((0..n * n).map(|index| a[index] - a[(index % n) * n + index / n]));
    if residual_scale == 0.0 {
        return true;
    }
    let (input_scale, input_ssq) = lassq(a.iter().copied());
    0.5 * (residual_scale / input_scale) * residual_ssq.sqrt() <= tolerance * input_ssq.sqrt()
}

/// The admission kernel as host `f64` arithmetic, with tiles of three
/// elements so small blocks span several: per tile, a NaN-propagating
/// maximum over its elements and their transposed partners, the tile's own
/// normalizers and its scaled sums of squares, then [`combine_tiles`] and
/// the rule.
fn tiled_rule(a: &[f64], n: usize, tolerance: f64) -> bool {
    let max_exp = f64::MAX_EXP;
    let max_abs = |values: &mut dyn Iterator<Item = f64>| {
        values.fold(0.0_f64, |max, value| {
            if max.is_nan() || value.is_nan() {
                f64::NAN
            } else {
                max.max(value.abs())
            }
        })
    };
    let normalizer = |max: f64| {
        if max > 0.0 && max.is_finite() {
            power_of_two_normalizer(max, max_exp)
        } else {
            1.0
        }
    };
    let transpose = |index: usize| (index % n) * n + index / n;
    let tiles: Vec<TileStats> = (0..n * n)
        .collect::<Vec<_>>()
        .chunks(3)
        .map(|elements| {
            let max = max_abs(&mut elements.iter().flat_map(|&e| [a[e], a[transpose(e)]]));
            let scale = normalizer(max);
            let input_ss = elements.iter().map(|&e| (a[e] * scale).powi(2)).sum();
            let residual: Vec<f64> = elements
                .iter()
                .map(|&e| a[e] * scale - a[transpose(e)] * scale)
                .collect();
            let residual_max = max_abs(&mut residual.iter().copied());
            let residual_scale = normalizer(residual_max);
            let residual_ss = residual
                .iter()
                .map(|value| (value * residual_scale).powi(2))
                .sum();
            TileStats {
                max,
                scale,
                input_ss,
                residual_max,
                residual_scale,
                residual_ss,
            }
        })
        .collect();
    combine_tiles(tiles.into_iter(), max_exp).accepts(max_exp, tolerance)
}

/// Tiles combined by their normalizers decide the half-residual rule at
/// every scale and tolerance, against the independent oracle; the graded
/// block puts tiles `2^40` apart, its asymmetry in the smallest one.
#[test]
fn tiled_rule_matches_oracle() {
    let symmetric = |n: usize, scale: f64| -> Vec<f64> {
        (0..n * n)
            .map(|index| {
                let (row, col) = (index % n, index / n);
                scale * (1.0 + 0.5 * (row.min(col) % 7) as f64 + 0.25 * (row.max(col) % 5) as f64)
            })
            .collect()
    };
    let asymmetric = |n: usize, scale: f64| {
        let mut block = symmetric(n, scale);
        block[1] += scale;
        block
    };
    let default = f64::EPSILON.powf(0.75);
    let skewed = |of: f64| vec![1.0, 0.0, of * 2.0 * default, 1.0];
    let poisoned = |bad: f64| {
        let mut block = vec![0.0; 9];
        block[4] = bad;
        block
    };
    let graded = |skew: f64| {
        let n = 8;
        let mut block: Vec<f64> = (0..n * n)
            .map(|index| 2f64.powi(-40 * ((index % n).max(index / n) as i32 / 3)))
            .collect();
        block[7 * n + 6] *= 1.0 + skew;
        block
    };
    // A tiny lone entry: the other tiles are all zero and report the
    // normalizer 1, far from the region's.
    let mut lone = vec![0.0; 9];
    lone[0] = 2f64.powi(-600);
    let mut blocks = vec![
        lone,
        graded(0.0),
        graded(1e-3),
        graded(0.5),
        vec![0.0; 4],
        skewed(0.5),
        skewed(2.0),
        poisoned(f64::NAN),
        poisoned(f64::INFINITY),
        poisoned(f64::NEG_INFINITY),
    ];
    for scale in [
        1.0,
        f64::MIN_POSITIVE,
        2f64.powi(-500),
        2f64.powi(500),
        2f64.powi(1020),
    ] {
        for n in [1, 3, 8] {
            blocks.push(symmetric(n, scale));
            if n > 1 {
                blocks.push(asymmetric(n, scale));
            }
        }
    }
    let mut decisions = [0usize; 2];
    for tolerance in [0.0, default, 1e-3, 0.5] {
        for block in &blocks {
            let n = (block.len() as f64).sqrt() as usize;
            let expected = half_residual_oracle(block, n, tolerance);
            assert_eq!(
                tiled_rule(block, n, tolerance),
                expected,
                "n {n}, tolerance {tolerance:e}, block {block:?}"
            );
            decisions[usize::from(expected)] += 1;
        }
    }
    assert!(decisions[0] > 0 && decisions[1] > 0, "{decisions:?}");
}

/// The table encodes one job per (member, region) with `n > 0`,
/// member-major, member `b` shifted by `b · stride`, and the exclusive tile
/// prefix (the 40×40 region spans two tiles).
#[test]
fn table_layout() {
    let table = HermitianTable::build(&[(0, 2), (4, 0), (4, 40)], 2, 1700).unwrap();
    #[rustfmt::skip]
    let words = vec![
        4, 6, 4, 12,
        0, 2, 4, 40, 1700, 2, 1704, 40,
        0, 1, 3, 4, 6,
    ];
    assert_eq!(
        table,
        HermitianTable {
            words,
            jobs: vec![(0, 1), (2, 2), (3, 1), (5, 2)],
            tiles: 6,
        }
    );
}

fn tile(words: [f64; 6]) -> TileStats {
    TileStats::from(&words)
}

/// Tiles normalized by different powers of two combine to the region's own
/// normalizers: `S = 1/2` (the larger tile's), `r = 2`. The second tile's
/// terms scale by `S/s = 1/8` (input) and `(S/s)(r/r_t) = 1/32` (residual).
/// Reporting the same tile at another normalizer changes nothing.
#[test]
fn combine_rescales_tiles() {
    let large = tile([3.0, 0.5, 10.0, 0.75, 2.0, 5.0]);
    let expected = RegionStats {
        max: 3.0,
        input_ss: 10.0 + 7.0 / 64.0,
        residual_max: 0.75,
        residual_ss: 5.0 + 3.0 / 1024.0,
    };
    let small = tile([0.375, 4.0, 7.0, 0.125, 8.0, 3.0]);
    assert_eq!(
        combine_tiles([large, small].into_iter(), f64::MAX_EXP),
        expected
    );
    let small_doubled = tile([0.375, 8.0, 28.0, 0.25, 4.0, 3.0]);
    assert_eq!(
        combine_tiles([large, small_doubled].into_iter(), f64::MAX_EXP),
        expected
    );
}

/// A non-finite tile maximum makes the region's maximum non-finite, which
/// rejects.
#[test]
fn combine_propagates_nonfinite() {
    let finite = tile([1.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
    for bad in [f64::NAN, f64::INFINITY] {
        let poisoned = tile([bad, 1.0, 0.0, 0.0, 1.0, 0.0]);
        let stats = combine_tiles([finite, poisoned].into_iter(), f64::MAX_EXP);
        assert!(!stats.max.is_finite(), "{bad}");
        assert!(!stats.accepts(f64::MAX_EXP, 0.5), "{bad}");
    }
}

/// An all-zero region is admitted.
#[test]
fn combine_zero_region() {
    let zero = tile([0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    let stats = combine_tiles([zero, zero].into_iter(), f64::MAX_EXP);
    assert_eq!(stats.max, 0.0);
    assert!(stats.accepts(f64::MAX_EXP, 0.0));
}

/// A tile without residual adds nothing, even when the region's residual
/// normalizer is far above its own (`2^1000` against 1), where the ratio
/// alone would overflow.
#[test]
fn zero_residual_tile_adds_nothing() {
    let tiny = 2f64.powi(-1000);
    let residual = tile([1.0, 1.0, 1.0, tiny, tiny.recip(), 1.0]);
    let hermitian = tile([1.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
    let stats = combine_tiles([residual, hermitian].into_iter(), f64::MAX_EXP);
    assert_eq!(stats.residual_ss, 1.0);
}
