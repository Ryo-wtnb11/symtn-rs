//! Host encoding of the job table the CUDA grouped GEMM
//! (`cuda_adapter/grouped_gemm.cu`) replays: every job of one core
//! contraction step that is small enough for the shared launch, each cut into
//! 32×32 output tiles, one thread block per tile.
//!
//! Pure metadata, compiled and tested without the `cuda` feature, as
//! `cuda_move_table` is.
//!
//! Layout, in `i64` words:
//!
//! ```text
//! header  [4]     n_jobs, n_tiles, ops (a_trans | a_conj << 1 | b_trans << 2 | b_conj << 3), 0
//! jobs    [12·J]  a_off, b_off, c_off, m, n, k, lda, ldb, ldc   (t4a-desc `GemmJob` order),
//!                 coefficient bits in the payload's real lane, flags, row tiles ⌈m/32⌉
//! tprefix [J+1]   exclusive prefix of the jobs' tile counts
//! ```
//!
//! A block finds its job by a binary search of `tprefix` and its tile within
//! the job arithmetically, so the table is `O(jobs)` words whatever the
//! matrix sizes. Every position is an element offset from an operand base the
//! launch passes, so the table holds no device address and is valid for any
//! operands that satisfy its [`CudaGemmBounds`].
//!
//! The fields mirror `t4a-desc`'s `GemmJob` and `GemmOps` (one op pair per
//! batch, compact leading dimensions), so the table maps one to one onto that
//! descriptor.

use crate::executor::{DenseGemmBatchJob, MatrixOp};

pub(crate) const HEADER_WORDS: usize = 4;
pub(crate) const JOB_WORDS: usize = 12;
/// Output tile side: the kernel's thread block computes one 32×32 tile.
pub(crate) const TILE_SIDE: usize = 32;
pub(crate) const FLAG_COEF_UNIT: i64 = 1;
pub(crate) const FLAG_K_ZERO: i64 = 2;
const OP_A_TRANS: i64 = 1;
const OP_A_CONJ: i64 = 2;
const OP_B_TRANS: i64 = 4;
const OP_B_CONJ: i64 = 8;

/// One job of a grouped launch: a plan GEMM job and its coefficient, the bit
/// pattern of the coefficient in the payload's real lane (`f32` bits in the
/// low 32 bits for a single-precision payload), `None` for a unit one. The
/// launch scales the job's product by `α·coefficient`, componentwise in the
/// real lane, as the Host's `scale_by_coefficient`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaGemmJob {
    pub job: DenseGemmBatchJob,
    pub coefficient_bits: Option<u64>,
}

/// The real-lane bits a grouped job carries for a coefficient whose payload
/// value has `bit_pattern` `[re, im]` in lanes of `lane_bits` bits (32 or 64),
/// or `None` when its imaginary part is nonzero. The kernel scales by a real
/// lane componentwise, so a coefficient with an imaginary part must take the
/// per-job vendor GEMM, which multiplies by the full complex value. The sign
/// of a zero imaginary part does not matter, because a real-lane scale is
/// exact for any `±0`.
pub fn grouped_coefficient(bit_pattern: [u64; 2], lane_bits: u32) -> Option<u64> {
    let magnitude = if lane_bits == 32 {
        0x7fff_ffff
    } else {
        u64::MAX >> 1
    };
    (bit_pattern[1] & magnitude == 0).then_some(bit_pattern[0])
}

/// The element extents a launch's operands must cover, per member: one past
/// the largest position any job reads or writes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CudaGemmBounds {
    pub lhs: usize,
    pub rhs: usize,
    pub dst: usize,
}

/// Why a job list has no table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaGemmTableError {
    /// A position, footprint or tile count overflows.
    Overflow,
    /// The tile count exceeds one launch's grid.
    TooLarge,
}

/// The encoded table of one grouped launch, and what the launch checks its
/// operands against.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaGemmTableHost {
    words: Vec<i64>,
    tiles: u32,
    bounds: CudaGemmBounds,
}

/// `(trans, conj)` of an operand op: Adjoint conjugates only a complex
/// payload, as BLAS's `C` means `T` for a real one.
fn op_bits(op: MatrixOp, complex: bool) -> (bool, bool) {
    match op {
        MatrixOp::Identity => (false, false),
        MatrixOp::Transpose => (true, false),
        MatrixOp::Adjoint => (true, complex),
    }
}

fn word(value: usize) -> Result<i64, CudaGemmTableError> {
    crate::cuda_table_words::word(value).ok_or(CudaGemmTableError::Overflow)
}

/// One past the last element of a column-major `rows × cols` matrix with
/// leading dimension `ld` at `offset`; `0` (nothing read) when it is empty.
fn footprint_end(
    offset: usize,
    rows: usize,
    cols: usize,
    ld: usize,
) -> Result<usize, CudaGemmTableError> {
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    (cols - 1)
        .checked_mul(ld)
        .and_then(|span| span.checked_add(rows))
        .and_then(|span| span.checked_add(offset))
        .ok_or(CudaGemmTableError::Overflow)
}

impl CudaGemmTableHost {
    /// Encodes `jobs` for operand ops `ops` (`[lhs, rhs]`) of a payload that
    /// is complex when `complex`.
    ///
    /// Every job is compact as the plan stores it: `op(A)` is `m×k`, stored
    /// `m×k` (`lda = m`) for Identity and `k×m` (`lda = k`) otherwise, and
    /// likewise `B`; `C` is `m×n` with `ldc = m` (each at least 1, as
    /// `t4a-desc`'s `GemmJob::compact`). Jobs with `m = 0` or `n = 0` write
    /// nothing and are dropped; a `k = 0` job is flagged and writes
    /// `β·C` without reading its operands. Every footprint is computed with
    /// checked arithmetic and recorded in the table's bounds.
    ///
    /// The caller owes one fact this does not re-derive: distinct jobs write
    /// disjoint destination ranges. A `FusionBlockContractPlan` proves it when
    /// it is compiled (its compact destination ranges are sorted and checked
    /// for overlap), and a launch whose jobs overlapped would be a data race,
    /// undefined behaviour under the CUDA memory model, so a caller must never
    /// pass such a list.
    pub fn build(
        ops: [MatrixOp; 2],
        complex: bool,
        jobs: &[CudaGemmJob],
    ) -> Result<Self, CudaGemmTableError> {
        let (a_trans, a_conj) = op_bits(ops[0], complex);
        let (b_trans, b_conj) = op_bits(ops[1], complex);
        let op_word = (i64::from(a_trans) * OP_A_TRANS)
            | (i64::from(a_conj) * OP_A_CONJ)
            | (i64::from(b_trans) * OP_B_TRANS)
            | (i64::from(b_conj) * OP_B_CONJ);
        let mut bounds = CudaGemmBounds::default();
        let mut job_words = Vec::with_capacity(jobs.len() * JOB_WORDS);
        let mut tprefix = vec![0i64];
        let mut tiles = 0usize;
        for &CudaGemmJob {
            job,
            coefficient_bits,
        } in jobs
        {
            let (m, k, n) = (job.rows, job.contracted, job.cols);
            if m == 0 || n == 0 {
                continue;
            }
            let lda = if a_trans { k } else { m }.max(1);
            let ldb = if b_trans { n } else { k }.max(1);
            let ldc = m;
            let (a_rows, a_cols) = if a_trans { (k, m) } else { (m, k) };
            let (b_rows, b_cols) = if b_trans { (n, k) } else { (k, n) };
            bounds.lhs = bounds
                .lhs
                .max(footprint_end(job.lhs_offset, a_rows, a_cols, lda)?);
            bounds.rhs = bounds
                .rhs
                .max(footprint_end(job.rhs_offset, b_rows, b_cols, ldb)?);
            bounds.dst = bounds.dst.max(footprint_end(job.dst_offset, m, n, ldc)?);
            let row_tiles = m.div_ceil(TILE_SIDE);
            tiles = row_tiles
                .checked_mul(n.div_ceil(TILE_SIDE))
                .and_then(|job_tiles| tiles.checked_add(job_tiles))
                .ok_or(CudaGemmTableError::Overflow)?;
            let flags = if coefficient_bits.is_none() {
                FLAG_COEF_UNIT
            } else {
                0
            } | if k == 0 { FLAG_K_ZERO } else { 0 };
            job_words.extend_from_slice(&[
                word(job.lhs_offset)?,
                word(job.rhs_offset)?,
                word(job.dst_offset)?,
                word(m)?,
                word(n)?,
                word(k)?,
                word(lda)?,
                word(ldb)?,
                word(ldc)?,
                coefficient_bits.map_or(0, |bits| bits as i64),
                flags,
                word(row_tiles)?,
            ]);
            tprefix.push(word(tiles)?);
        }
        // One launch, whose grid x-dimension is at most 2^31 - 1.
        let tiles = i32::try_from(tiles)
            .ok()
            .and_then(|tiles| u32::try_from(tiles).ok())
            .ok_or(CudaGemmTableError::TooLarge)?;
        let n_jobs = tprefix.len() - 1;
        let mut words = Vec::with_capacity(HEADER_WORDS + job_words.len() + tprefix.len());
        words.extend_from_slice(&[word(n_jobs)?, i64::from(tiles), op_word, 0]);
        words.extend(job_words);
        words.extend(tprefix);
        Ok(Self {
            words,
            tiles,
            bounds,
        })
    }

    /// The encoded words.
    pub fn words(&self) -> &[i64] {
        &self.words
    }

    /// The launch's grid size: one block per output tile.
    pub fn tiles(&self) -> u32 {
        self.tiles
    }

    pub fn bounds(&self) -> CudaGemmBounds {
        self.bounds
    }

    /// Whether the launch has no tile to compute.
    pub fn is_empty(&self) -> bool {
        self.tiles == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(offsets: [usize; 3], m: usize, k: usize, n: usize) -> CudaGemmJob {
        CudaGemmJob {
            job: DenseGemmBatchJob {
                lhs_offset: offsets[0],
                rhs_offset: offsets[1],
                dst_offset: offsets[2],
                rows: m,
                contracted: k,
                cols: n,
            },
            coefficient_bits: None,
        }
    }

    fn job_word(table: &CudaGemmTableHost, index: usize, field: usize) -> i64 {
        table.words()[HEADER_WORDS + index * JOB_WORDS + field]
    }

    fn tprefix(table: &CudaGemmTableHost) -> &[i64] {
        let n = table.words()[0] as usize;
        &table.words()[HEADER_WORDS + n * JOB_WORDS..]
    }

    #[test]
    fn tiles_cover_every_output_once_in_32_by_32_blocks() {
        // What: each job is ⌈m/32⌉·⌈n/32⌉ tiles, the prefix is exclusive and
        // ends at the grid size, and the row-tile word lets a block find its
        // (row, column) tile arithmetically.
        let shapes = [(1, 1), (33, 1), (1, 33), (32, 32), (33, 65)];
        let jobs: Vec<_> = shapes
            .iter()
            .enumerate()
            .map(|(i, &(m, n))| job([0, 0, 10_000 * i], m, 3, n))
            .collect();
        let table = CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &jobs).unwrap();
        assert_eq!(tprefix(&table), [0, 1, 3, 5, 6, 12]);
        assert_eq!(table.tiles(), 12);
        assert_eq!(table.words()[1], 12);
        let row_tiles: Vec<i64> = (0..5).map(|i| job_word(&table, i, 11)).collect();
        assert_eq!(row_tiles, [1, 2, 1, 1, 2]);
    }

    #[test]
    fn leading_dimensions_and_bounds_follow_the_op_of_each_operand() {
        // What: Identity stores op(A) = m×k with lda = m, Adjoint the k×m
        // parent with lda = k (and conjugates only a complex payload); the
        // bounds are one past each operand's last element.
        let jobs = [job([5, 7, 11], 2, 4, 3)];
        let plain = CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &jobs).unwrap();
        // A 2×4 at lda 2: 5 + 3·2 + 2 = 13; B 4×3 at ldb 4: 7 + 2·4 + 4 = 19;
        // C 2×3 at ldc 2: 11 + 2·2 + 2 = 17.
        assert_eq!([6, 7, 8].map(|field| job_word(&plain, 0, field)), [2, 4, 2]);
        assert_eq!(
            plain.bounds(),
            CudaGemmBounds {
                lhs: 13,
                rhs: 19,
                dst: 17
            }
        );
        assert_eq!(plain.words()[2], 0);
        let adjoint = CudaGemmTableHost::build([MatrixOp::Adjoint; 2], true, &jobs).unwrap();
        // A stored 4×2 at lda 4: 5 + 1·4 + 4 = 13; B stored 3×4 at ldb 3:
        // 7 + 3·3 + 3 = 19.
        assert_eq!(
            [6, 7, 8].map(|field| job_word(&adjoint, 0, field)),
            [4, 3, 2]
        );
        assert_eq!(adjoint.bounds().lhs, 13);
        assert_eq!(adjoint.bounds().rhs, 19);
        assert_eq!(adjoint.words()[2], 1 | 2 | 4 | 8);
        let real = CudaGemmTableHost::build([MatrixOp::Adjoint; 2], false, &jobs).unwrap();
        assert_eq!(real.words()[2], 1 | 4, "a real adjoint is a transpose");
    }

    #[test]
    fn empty_outputs_are_dropped_and_an_empty_sum_is_flagged() {
        // What: m = 0 or n = 0 writes nothing (no tile, no job), k = 0
        // writes β·C and reads no operand, so its operands add no bound.
        let jobs = [
            job([0, 0, 0], 0, 3, 4),
            job([0, 0, 0], 4, 3, 0),
            CudaGemmJob {
                coefficient_bits: Some((-1.0f64).to_bits()),
                ..job([100, 200, 8], 2, 0, 2)
            },
        ];
        let table = CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &jobs).unwrap();
        assert_eq!(table.words()[0], 1);
        assert_eq!(table.tiles(), 1);
        assert_eq!(job_word(&table, 0, 10), FLAG_K_ZERO);
        assert_eq!(job_word(&table, 0, 9), (-1.0f64).to_bits() as i64);
        assert_eq!(
            table.bounds(),
            CudaGemmBounds {
                lhs: 0,
                rhs: 0,
                dst: 12
            }
        );
        let none = CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &jobs[..2]).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn only_a_real_coefficient_rides_the_grouped_launch() {
        // What: a coefficient whose imaginary lane is ±0 keeps its real lane;
        // one with an imaginary part goes to the per-job GEMM (`None`).
        let f64_lane = |re: f64, im: f64| [re.to_bits(), im.to_bits()];
        let f32_lane = |re: f32, im: f32| [u64::from(re.to_bits()), u64::from(im.to_bits())];
        assert_eq!(
            grouped_coefficient(f64_lane(-1.0, 0.0), 64),
            Some((-1.0f64).to_bits())
        );
        assert_eq!(
            grouped_coefficient(f64_lane(0.5, -0.0), 64),
            Some(0.5f64.to_bits())
        );
        assert_eq!(grouped_coefficient(f64_lane(0.6, 0.8), 64), None);
        assert_eq!(
            grouped_coefficient(f64_lane(0.0, f64::MIN_POSITIVE), 64),
            None
        );
        assert_eq!(
            grouped_coefficient(f32_lane(-1.0, -0.0), 32),
            Some(u64::from((-1.0f32).to_bits()))
        );
        assert_eq!(grouped_coefficient(f32_lane(0.0, -1.0), 32), None);
    }

    #[test]
    fn overflowing_footprints_and_grids_are_refused() {
        let huge = [job([usize::MAX - 1, 0, 0], 2, 2, 2)];
        assert_eq!(
            CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &huge),
            Err(CudaGemmTableError::Overflow)
        );
        // 2^16 × 2^16 tiles of one job exceed the grid.
        let side = (1usize << 16) * TILE_SIDE;
        let wide = [job([0, 0, 0], side, 0, side)];
        assert_eq!(
            CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &wide),
            Err(CudaGemmTableError::TooLarge)
        );
    }
}
