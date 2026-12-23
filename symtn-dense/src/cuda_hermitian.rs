//! The device Hermitian admission rule, as pure host arithmetic: the rule
//! itself, the job table of the admission kernel
//! (`cuda_adapter/hermitian.cu`) and the combine of its per-tile statistics.
//!
//! Compiled (and tested) without the `cuda` feature, like `cuda_region`, so
//! CI — which merely `cargo check`s that feature — still executes the rule
//! that decides whether a device block is offered to `eigh`.
//!
//! Table layout, in `i64` words:
//!
//! ```text
//! header  [4]    n_jobs, n_tiles, jobs_off, tprefix_off
//! jobs    [2·J]  offset, n         one per (member, region) with n > 0, member-major
//! tprefix [J+1]  exclusive prefix of ceil(n² / TILE)
//! ```

use crate::DenseError;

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

/// Elements of one region one CTA of the admission kernel reduces (`TILE`
/// in `hermitian.cu`): 256 threads, four elements each.
pub(crate) const TILE: usize = 1024;
/// `f64` words one tile writes (`RESULT_WORDS` in `hermitian.cu`), in
/// [`TileStats`] order.
pub(crate) const TILE_WORDS: usize = 6;
const HEADER_WORDS: usize = 4;

/// The admission kernel's job table, and which decision each job owns.
#[derive(Debug, PartialEq)]
pub(crate) struct HermitianTable {
    pub(crate) words: Vec<i64>,
    /// The decision slot (`member · regions + region`) and the tile count of
    /// each job, in job order; the host's copy of the table's prefix, so the
    /// words can be moved into the upload.
    pub(crate) jobs: Vec<(usize, usize)>,
    /// The launch's grid size: one CTA per tile.
    pub(crate) tiles: u32,
}

impl HermitianTable {
    /// One job per (member, region) with `n > 0`, member-major; member `b` of
    /// region `(offset, n)` is the job `(offset + b·member_stride, n)`.
    /// The caller has validated every region of every member against the
    /// payload, so the positions fit; this only refuses what the `i64` words
    /// or the launch grid (at most `2³¹ − 1` CTAs) cannot hold.
    pub(crate) fn build(
        regions: &[(usize, usize)],
        members: usize,
        member_stride: usize,
    ) -> Result<Self, DenseError> {
        let word = |value: usize| i64::try_from(value).map_err(|_| DenseError::OutOfBounds);
        let mut job_words = Vec::new();
        let mut tprefix = vec![0i64];
        let mut jobs = Vec::new();
        let mut tiles = 0usize;
        for member in 0..members {
            for (region, &(offset, n)) in regions.iter().enumerate() {
                if n == 0 {
                    continue;
                }
                let offset = member
                    .checked_mul(member_stride)
                    .and_then(|shift| shift.checked_add(offset))
                    .ok_or(DenseError::OutOfBounds)?;
                let job_tiles = n
                    .checked_mul(n)
                    .map(|elements| elements.div_ceil(TILE))
                    .ok_or(DenseError::OutOfBounds)?;
                tiles = tiles
                    .checked_add(job_tiles)
                    .ok_or(DenseError::OutOfBounds)?;
                job_words.extend_from_slice(&[word(offset)?, word(n)?]);
                tprefix.push(word(tiles)?);
                jobs.push((member * regions.len() + region, job_tiles));
            }
        }
        let tiles = i32::try_from(tiles)
            .ok()
            .and_then(|tiles| u32::try_from(tiles).ok())
            .ok_or(DenseError::OutOfBounds)?;
        let jobs_off = HEADER_WORDS;
        let tprefix_off = jobs_off + job_words.len();
        let mut words = Vec::with_capacity(tprefix_off + tprefix.len());
        words.extend_from_slice(&[
            word(jobs.len())?,
            i64::from(tiles),
            word(jobs_off)?,
            word(tprefix_off)?,
        ]);
        words.extend(job_words);
        words.extend(tprefix);
        Ok(Self { words, jobs, tiles })
    }

    /// Decides every slot from the downloaded tile results (`TILE_WORDS`
    /// per tile, in tile order): a slot without a job (`n = 0`) is accepted.
    pub(crate) fn decide(
        &self,
        results: &[f64],
        slot_count: usize,
        max_exp: i32,
        relative_tolerance: f64,
    ) -> Vec<bool> {
        let mut accepted = vec![true; slot_count];
        let mut tiles = results.as_chunks::<TILE_WORDS>().0;
        for &(slot, count) in &self.jobs {
            let (job, rest) = tiles.split_at(count);
            tiles = rest;
            let job = job.iter().map(TileStats::from);
            accepted[slot] = combine_tiles(job, max_exp).accepts(max_exp, relative_tolerance);
        }
        accepted
    }
}

/// What one tile of a region reports: over its own elements `a` and their
/// transposed partners `b`, the maximum magnitude `max` of both, its exact
/// power-of-two normalizer `scale` (1 when `max` is zero or non-finite),
/// `input_ss = Σ |a·scale|²`, the residual `d = a·scale − conj(b·scale)`'s
/// maximum magnitude `residual_max`, its normalizer `residual_scale`, and
/// `residual_ss = Σ |d·residual_scale|²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TileStats {
    pub(crate) max: f64,
    pub(crate) scale: f64,
    pub(crate) input_ss: f64,
    pub(crate) residual_max: f64,
    pub(crate) residual_scale: f64,
    pub(crate) residual_ss: f64,
}

impl From<&[f64; TILE_WORDS]> for TileStats {
    fn from(words: &[f64; TILE_WORDS]) -> Self {
        Self {
            max: words[0],
            scale: words[1],
            input_ss: words[2],
            residual_max: words[3],
            residual_scale: words[4],
            residual_ss: words[5],
        }
    }
}

/// One region's statistics, as one pass over the whole region normalized by
/// the region's own normalizers would give them: `max` (non-finite when any
/// tile's is), `input_ss` at the input normalizer, `residual_max` at the
/// input normalizer, and `residual_ss` at the residual normalizer
/// `power_of_two_normalizer(residual_max)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RegionStats {
    pub(crate) max: f64,
    pub(crate) input_ss: f64,
    pub(crate) residual_max: f64,
    pub(crate) residual_ss: f64,
}

impl RegionStats {
    /// The rule's stages on these statistics: [`input_stage`],
    /// [`residual_stage`], [`scaled_hermitian_residual_accepts`].
    pub(crate) fn accepts(&self, max_exp: i32, relative_tolerance: f64) -> bool {
        if let StageOutcome::Decided(decision) = input_stage(self.max, max_exp) {
            return decision;
        }
        match residual_stage(self.input_ss, self.residual_max, max_exp) {
            StageOutcome::Decided(decision) => decision,
            StageOutcome::Normalize(normalizer) => scaled_hermitian_residual_accepts(
                self.input_ss,
                // Exact: the reciprocal of a normal power of two.
                normalizer.recip(),
                self.residual_ss,
                relative_tolerance,
            ),
        }
    }
}

/// Rescales a region's tile statistics, in tile order, to the region's own
/// normalizers. The region's input normalizer `S` is the smallest tile
/// `scale` over tiles with a positive `max` (the largest tile's); each tile
/// term is multiplied by exact powers of two, `S / scale` and `r /
/// residual_scale` with `r = power_of_two_normalizer(residual_max)`.
///
/// Why from the reported normalizers rather than recomputed ones: any exact
/// power of two that brings a tile into range gives the same combined values,
/// so the kernel's choice is not a second authority for the rule. The
/// rescale goes through integer exponents, because the two ratios of one
/// tile can lie on opposite ends of the `f64` range in an `f64` lane, while
/// their product is at most 2; a term below the `f64` range is dropped, which
/// is below the rounding of the sum it joins. A zero term stays zero: an
/// all-zero tile reports the normalizer 1, which may sit far from the
/// region's, and its zero must not meet an infinite ratio.
pub(crate) fn combine_tiles(
    tiles: impl Iterator<Item = TileStats> + Clone,
    max_exp: i32,
) -> RegionStats {
    let max = tiles.clone().fold(0.0, |max, tile| nan_max(max, tile.max));
    let input_exp = tiles
        .clone()
        .filter(|tile| tile.max > 0.0)
        .map(|tile| exponent(tile.scale))
        .min()
        .unwrap_or(0);
    let mut input_ss = 0.0;
    let mut residual_max = 0.0;
    for tile in tiles.clone() {
        let shift = input_exp - exponent(tile.scale);
        input_ss += scaled(tile.input_ss, 2 * shift);
        residual_max = nan_max(residual_max, scaled(tile.residual_max, shift));
    }
    let residual_exp = exponent(power_of_two_normalizer(residual_max, max_exp));
    let residual_ss = tiles
        .map(|tile| {
            let shift =
                input_exp - exponent(tile.scale) + residual_exp - exponent(tile.residual_scale);
            scaled(tile.residual_ss, 2 * shift)
        })
        .sum();
    RegionStats {
        max,
        input_ss,
        residual_max,
        residual_ss,
    }
}

/// The NaN-propagating maximum of two magnitudes.
pub(crate) fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `value · 2^k`, zero for a zero `value` whatever `k` (NaN stays NaN).
fn scaled(value: f64, k: i32) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value * pow2(k)
    }
}

/// `k` for a normal `2^k`.
fn exponent(power: f64) -> i32 {
    ((power.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// `2^k` for any `k`: subnormal below the normal range, zero below that,
/// infinite above it.
fn pow2(k: i32) -> f64 {
    match k {
        1024.. => f64::INFINITY,
        -1022..=1023 => f64::from_bits(((k + 1023) as u64) << 52),
        -1074..=-1023 => f64::from_bits(1 << (k + 1074)),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests;
