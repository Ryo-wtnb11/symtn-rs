//! The device Hermitian admission rule, as pure host arithmetic.
//!
//! Compiled (and tested) without the `cuda` feature, like `cuda_region`, so
//! CI — which merely `cargo check`s that feature — still executes the rule
//! that decides whether a device block is offered to `eigh`.

/// Decides `0.5 * ||A - A†||_F <= tolerance * ||A||_F` from the *scaled*
/// device reductions.
///
/// Both norms arrive factored as `scale * sqrt(sum_of_squares)` of a
/// copy normalized by an exact power of two near its maximum
/// ([`power_of_two_normalizer`]), which is what keeps the relative decision
/// stable when either norm would overflow or underflow if formed directly —
/// the residual is formed from the normalized input, so the input normalizer
/// cancels out of both sides and only the residual's `residual_scale`
/// (the reciprocal of its own normalizer) remains. A non-finite or negative part
/// rejects: it can only come from a non-finite block.
///
/// `relative_tolerance` is the caller's resolved eigh admission tolerance for
/// the payload under test (symtn's `HermitianTol`, whose default is
/// `eps(real(D))^(3/4)`); it is a parameter so this rule is one authority for
/// all four payload dtypes and every tolerance.
pub(crate) fn scaled_hermitian_residual_accepts(
    input_ss: f64,
    residual_scale: f64,
    residual_ss: f64,
    relative_tolerance: f64,
) -> bool {
    input_ss.is_finite()
        && input_ss >= 0.0
        && residual_scale.is_finite()
        && residual_scale >= 0.0
        && residual_ss.is_finite()
        && residual_ss >= 0.0
        && 0.5 * residual_scale * residual_ss.sqrt() <= relative_tolerance * input_ss.sqrt()
}

/// What one (member, region) learned from a downloaded stage scalar: its
/// decision, or the exact power of two that normalizes its next reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum StageOutcome {
    Decided(bool),
    Normalize(f64),
}

/// Stage 1 of the device rule, from the input's maximum magnitude.
///
/// A non-finite maximum rejects *before* the zero fast path: pinned
/// Tenferro's CUDA `reduce_max` propagates NaN, so an otherwise-zero matrix
/// containing NaN must not be admitted as zero. A zero matrix is Hermitian.
pub(crate) fn input_stage(input_scale: f64, max_exp: i32) -> StageOutcome {
    if !input_scale.is_finite() {
        StageOutcome::Decided(false)
    } else if input_scale == 0.0 {
        StageOutcome::Decided(true)
    } else {
        StageOutcome::Normalize(power_of_two_normalizer(input_scale, max_exp))
    }
}

/// Stage 2 of the device rule, from the normalized input's sum of squares
/// and the normalized residual's maximum magnitude. A zero residual admits
/// any finite input; a non-finite one rejects.
pub(crate) fn residual_stage(input_ss: f64, residual_scale: f64, max_exp: i32) -> StageOutcome {
    if !residual_scale.is_finite() {
        StageOutcome::Decided(false)
    } else if residual_scale == 0.0 {
        StageOutcome::Decided(input_ss.is_finite() && input_ss >= 0.0)
    } else {
        StageOutcome::Normalize(power_of_two_normalizer(residual_scale, max_exp))
    }
}

/// The exact power of two `2^-k`, `k = floor(log2(scale))`, that brings a
/// finite positive `scale` of a real lane with `max_exp` (its `MAX_EXP`)
/// into `[1, 2)`.
///
/// Why not divide by `scale` itself: a division rounds each component, while
/// a product with `(2^-k, 0)` scales each component exactly wherever the
/// product stays normal, and a multiply is cheaper than a complex division.
///
/// `k` is read from the exponent bits, never from a float `log2`. It is
/// clamped to `[-(MAX_EXP - 2), MAX_EXP - 2]` so both `2^-k` (the operand
/// the payload is multiplied by) and its reciprocal `2^k` are *normal*
/// numbers of the lane, which flush-to-zero cannot touch. The lower bound
/// acts only on a subnormal `scale`, whose clamped product still has a normal
/// maximum (`>= 2^-23` in `f32`, `>= 2^-52` in `f64`); the upper bound acts
/// on the top octave, whose clamped product is merely in `[2, 4)`.
pub(crate) fn power_of_two_normalizer(scale: f64, max_exp: i32) -> f64 {
    const MANTISSA_BITS: u32 = 52;
    const BIAS: i32 = 1023;
    let bits = scale.to_bits();
    let biased = ((bits >> MANTISSA_BITS) & 0x7ff) as i32;
    let floor_log2 = if biased == 0 {
        // An `f64` subnormal is `mantissa * 2^-1074`.
        let mantissa = bits & ((1 << MANTISSA_BITS) - 1);
        63 - mantissa.leading_zeros() as i32 - 1074
    } else {
        biased - BIAS
    };
    let k = floor_log2.clamp(-(max_exp - 2), max_exp - 2);
    f64::from_bits(((BIAS - k) as u64) << MANTISSA_BITS)
}

#[cfg(test)]
mod tests;
