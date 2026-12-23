//! The job table of the block-dot kernel (`cuda_adapter/block_dot.cu`) and
//! the host combine of its per-tile sums, as pure host arithmetic.
//!
//! Compiled (and tested) without the `cuda` feature, like `cuda_hermitian`.
//!
//! Table layout, in `i64` words:
//!
//! ```text
//! header  [4]    n_jobs, n_tiles, jobs_off, tprefix_off
//! jobs    [4·J]  lhs offset, rhs piece, rhs offset, len   blocks with len > 0, in block order
//! tprefix [J+1]  exclusive prefix of ceil(len / TILE)
//! ```

use crate::cuda_hermitian::nan_max;
use crate::DenseError;

/// Elements of one block reduced by one 256-thread CTA, 16 per thread; the
/// kernel's `TILE`.
pub(crate) const TILE: usize = 4096;
/// `f64` words one tile writes: the real and imaginary parts of its sum, or a
/// norm tile's sum and maximum.
pub(crate) const TILE_WORDS: usize = 2;
const HEADER_WORDS: usize = 4;
/// The most rhs buffers one launch reads: a device part's own blocks and
/// the blocks staged to it. The kernel's `RHS_PIECES`.
pub(crate) const RHS_PIECES: usize = 2;

/// The table of one call, its host copy of the tile counts, and the extents
/// the operands must cover.
pub(crate) struct DotTable {
    pub(crate) words: Vec<i64>,
    /// The table's length in words, kept once `words` moves to the device.
    pub(crate) words_len: usize,
    /// The block index and tile count of each job, in job order.
    pub(crate) jobs: Vec<(usize, usize)>,
    /// The launch's grid size: one CTA per tile.
    pub(crate) tiles: u32,
    /// `max(lhs offset + len)` over the jobs; 0 without a job.
    pub(crate) lhs_end: usize,
    /// `max(rhs offset + len)` over the jobs of each rhs piece; 0 without a
    /// job.
    pub(crate) rhs_end: [usize; RHS_PIECES],
}

/// The [`DotTable::combine`] step of the dot entries' `[re, im]`: both parts
/// added, each sum passed through `round` (the lane's rounding).
pub(crate) fn dot_step(
    round: impl Fn(f64) -> f64,
) -> impl Fn([f64; TILE_WORDS], [f64; TILE_WORDS]) -> [f64; TILE_WORDS] {
    move |[re, im], [tile_re, tile_im]| [round(re + tile_re), round(im + tile_im)]
}

/// The [`DotTable::combine`] step of the norm entries' `[sum, max]`: the sums
/// added and rounded as [`dot_step`]'s, the maxima combined with a
/// NaN-propagating maximum.
pub(crate) fn norm_step(
    round: impl Fn(f64) -> f64,
) -> impl Fn([f64; TILE_WORDS], [f64; TILE_WORDS]) -> [f64; TILE_WORDS] {
    move |[sum, peak], [tile_sum, tile_max]| [round(sum + tile_sum), nan_max(peak, tile_max)]
}

impl DotTable {
    /// One job per `(lhs offset, rhs piece, rhs offset, len)` block with
    /// `len > 0`, in block order. Refuses a piece index at or past
    /// [`RHS_PIECES`], an `offset + len` that overflows, a word that does not
    /// fit `i64`, and more than `2³¹ − 1` tiles (the launch grid), all as
    /// [`DenseError::OutOfBounds`]. The table is a function of the block list
    /// alone (no buffer, length or dtype), so it can be kept across calls;
    /// whether given buffers cover it is checked per call from `lhs_end` and
    /// `rhs_end`.
    pub(crate) fn build(blocks: &[(usize, usize, usize, usize)]) -> Result<Self, DenseError> {
        let word =
            |value: usize| crate::cuda_table_words::word(value).ok_or(DenseError::OutOfBounds);
        let end =
            |offset: usize, len: usize| offset.checked_add(len).ok_or(DenseError::OutOfBounds);
        let mut job_words = Vec::new();
        let mut tprefix = vec![0i64];
        let mut jobs = Vec::new();
        let (mut tiles, mut lhs_end, mut rhs_end) = (0usize, 0usize, [0usize; RHS_PIECES]);
        for (block, &(lhs, piece, rhs, len)) in blocks.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if piece >= RHS_PIECES {
                return Err(DenseError::OutOfBounds);
            }
            lhs_end = lhs_end.max(end(lhs, len)?);
            rhs_end[piece] = rhs_end[piece].max(end(rhs, len)?);
            let job_tiles = len.div_ceil(TILE);
            tiles = tiles
                .checked_add(job_tiles)
                .ok_or(DenseError::OutOfBounds)?;
            job_words.extend_from_slice(&[word(lhs)?, word(piece)?, word(rhs)?, word(len)?]);
            tprefix.push(word(tiles)?);
            jobs.push((block, job_tiles));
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
        Ok(Self {
            words_len: words.len(),
            words,
            jobs,
            tiles,
            lhs_end,
            rhs_end,
        })
    }

    /// Two words per block from the downloaded tile words ([`TILE_WORDS`] per
    /// tile, in tile order): a block's tile words folded by `step(block,
    /// tile)` in ascending tile order from `[0, 0]`; `[0, 0]` for a block
    /// without a job.
    pub(crate) fn combine(
        &self,
        results: &[f64],
        blocks: usize,
        step: impl Fn([f64; TILE_WORDS], [f64; TILE_WORDS]) -> [f64; TILE_WORDS],
    ) -> Vec<[f64; TILE_WORDS]> {
        let mut values = vec![[0.0; TILE_WORDS]; blocks];
        let mut tiles = results.as_chunks::<TILE_WORDS>().0;
        for &(block, count) in &self.jobs {
            let (job, rest) = tiles.split_at(count);
            tiles = rest;
            values[block] = job.iter().copied().fold([0.0; TILE_WORDS], &step);
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words of a call with an empty block (dropped) and a block of
    /// `2·TILE + 1` elements (three tiles) in the second rhs piece, by hand.
    #[test]
    fn table_layout() {
        let table =
            DotTable::build(&[(0, 0, 8, 5), (5, 1, 0, 0), (5, 1, 13, 2 * TILE + 1)]).unwrap();
        let len = (2 * TILE + 1) as i64;
        #[rustfmt::skip]
        let words = vec![
            2, 4, 4, 12,
            0, 0, 8, 5,
            5, 1, 13, len,
            0, 1, 4,
        ];
        assert_eq!(table.words, words);
        assert_eq!(table.jobs, vec![(0, 1), (2, 3)]);
        assert_eq!(table.tiles, 4);
        assert_eq!(table.lhs_end, 5 + 2 * TILE + 1);
        assert_eq!(table.rhs_end, [13, 13 + 2 * TILE + 1]);
    }

    /// Dot tiles are added per block in tile order, both parts rounded to the
    /// lane at each step (`f32` here: `1 + 2⁻²⁴` rounds back to `1`); an empty
    /// block is zero.
    #[test]
    fn combine_dots_per_block() {
        let table = DotTable::build(&[(0, 0, 0, 1), (1, 0, 1, 0), (1, 0, 1, 3 * TILE)]).unwrap();
        let tiny = 2.0_f64.powi(-24);
        let words = [1.5, -2.0, 1.0, 0.25, tiny, 0.5, tiny, 4.0];
        let values = table.combine(&words, 3, dot_step(|value| f64::from(value as f32)));
        assert_eq!(values, vec![[1.5, -2.0], [0.0, 0.0], [1.0, 4.75]]);
    }

    /// Norm tiles combine per block: sums in tile order, each partial
    /// rounded by the lane (`f32` here: `1 + 2⁻²⁴` rounds back to `1`),
    /// maxima NaN-propagating; an empty block is `(0, 0)`.
    #[test]
    fn combine_norms_per_block() {
        let table = DotTable::build(&[(0, 0, 0, 1), (1, 0, 1, 0), (1, 0, 1, 3 * TILE)]).unwrap();
        let round = |value: f64| f64::from(value as f32);
        let tiny = 2.0_f64.powi(-24);
        let words = [4.0, 2.0, 1.0, 0.5, tiny, 3.0, tiny, f64::NAN];
        let values = table.combine(&words, 3, norm_step(round));
        assert_eq!(values[0], [4.0, 2.0]);
        assert_eq!(values[1], [0.0, 0.0]);
        assert_eq!(values[2][0], 1.0);
        assert!(values[2][1].is_nan());
    }

    /// An `offset + len` past `usize` and a piece past the launch's rhs
    /// slots are refused.
    #[test]
    fn bounds_rejected() {
        for blocks in [
            [(usize::MAX, 0, 0, 1)],
            [(0, 0, usize::MAX - 1, 2)],
            [(0, RHS_PIECES, 0, 1)],
        ] {
            assert!(matches!(
                DotTable::build(&blocks),
                Err(DenseError::OutOfBounds)
            ));
        }
    }

    /// More tiles than the launch grid holds are refused.
    #[test]
    fn grid_overflow_rejected() {
        let len = (i32::MAX as usize) * TILE + 1;
        assert!(matches!(
            DotTable::build(&[(0, 0, 0, len)]),
            Err(DenseError::OutOfBounds)
        ));
    }
}
