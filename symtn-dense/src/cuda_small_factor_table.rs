//! Host encoding of the job table symtn's small-factor kernels
//! (`cuda_adapter/small_qr.cu`, `cuda_adapter/small_eigh.cu`,
//! `cuda_adapter/small_svd.cu`) replay: every block of one factorization
//! call whose working set fits one thread block's shared memory, one thread
//! block (CTA) per block, each with its own shape.
//!
//! Pure metadata, compiled and tested without the `cuda` feature, as
//! `cuda_gemm_table` is.
//!
//! Layout, in `i64` words:
//!
//! ```text
//! header [4]     n_jobs, max_sweeps, smem_bytes, form
//! jobs   [8·J]   src_off, m, n, a_off, b_off, d_off, d_stride, slots
//! order  [J]     launch order: the job index of each CTA, footprint descending
//! status [J]     one word per job, written by the kernels that report one:
//!                bits 0–7 the status (0 converged, 1 the sweep cap reached,
//!                2 a nonfinite eigenvalue, EIGH only), bits 8–15 the sweeps
//!                used
//! ```
//!
//! Every position is an element offset from an operand base the launch
//! passes (the source, the left factor `a`, the right factor `b` and the
//! spectrum diagonal `d`), so the table holds no device address. Sources are
//! compact (`lda = m`); `a` is `m×k` (`ld = m`) and `b` is `k×n`
//! (`ld = k`), `k = min(m, n)`. A QR launch has one [`CudaQrForm`],
//! `form = transposed + 2·columns` (0 compact, 1 full, 2 null): with `q`
//! columns of `Q`, `a` is `m×q` and `b` is `q×n`, or empty for a null basis;
//! transposed, the source and both factors are stored as the compact
//! transposes (`n×m`, `q×m`, `n×q`). `slots` is the number of columns past
//! the first `k` a QR job forms at a time ([`CudaSmallFactorOp::footprint`]),
//! 0 for the other ops. An EIGH launch has one [`CudaEighForm`],
//! `form` 0 full, 1 values: with `m = n` it writes `V` (`n×n`) into
//! `a`, nothing into `b`, and the eigenvalues onto the diagonal of `d`
//! (`n` elements from `d_off`, stride `d_stride = n + 1`). An SVD launch has
//! one [`CudaSvdForm`], `form` 0 compact, 1 full, 2 values: it writes `U` into
//! `a`, `Vh` into `b` and the `k` descending singular values onto the diagonal
//! of `d` (stride `k + 1`); full, `a` is `m×m`, `b` is `n×n` and `d_stride` is
//! `m + 1`. A values form writes `d` alone: the values with `d_stride = 1` and,
//! after them, the status of the job as a real number, so one download of `d`
//! brings both. The fields follow `t4a-desc`'s `GemmJob`
//! naming (offsets, extents, compact leading dimensions); `t4a-desc` has no
//! factorization descriptor, so the table is symtn's own.

pub(crate) const HEADER_WORDS: usize = 4;
pub(crate) const JOB_WORDS: usize = 8;
/// Bytes at the start of every CTA's dynamic shared memory that the kernels
/// keep for reduction partials and broadcast scalars; the `SCRATCH` of the
/// kernel sources.
pub(crate) const SMALL_FACTOR_SCRATCH_BYTES: usize = 256;
/// The warps of a CTA, the kernels' `WARPS`.
const WARPS: usize = 8;
/// The Jacobi sweep cap of the kernels that iterate (LAPACK `gesvj`'s
/// `NSWEEP`); QR reads none.
const MAX_SWEEPS: i64 = 30;
/// `STATUS_*`: the low byte of a status word.
pub const STATUS_CONVERGED: i64 = 0;
pub const STATUS_SWEEP_CAP: i64 = 1;
pub const STATUS_NONFINITE: i64 = 2;

/// Which columns of the `m×m` unitary `Q` of an `m×n` block a QR returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaQrColumns {
    /// The first `k = min(m, n)`, with `R` (`k×n`).
    Compact,
    /// All `m`, with `R` (`m×n`).
    Full,
    /// The last `m - k`, an orthonormal basis of the complement of the
    /// block's columns, without `R`.
    Null,
}

/// The QR of a device call: the columns it returns and how its blocks are
/// stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQrForm {
    pub columns: CudaQrColumns,
    /// The source holds the transpose of each block, and each factor is
    /// written as its transpose, without conjugation: `A = Q R` is read from
    /// `Aᵀ` and stored as `Aᵀ = Rᵀ Qᵀ`, an LQ in the positive-diagonal gauge.
    pub transposed: bool,
}

impl CudaQrForm {
    pub const COMPACT: Self = Self {
        columns: CudaQrColumns::Compact,
        transposed: false,
    };

    /// The columns of the `m×m` `Q` that the left factor of an `m×n` block
    /// holds. The right factor, if any, has as many rows.
    pub fn q_columns(self, m: usize, n: usize) -> std::ops::Range<usize> {
        let k = m.min(n);
        match self.columns {
            CudaQrColumns::Compact => 0..k,
            CudaQrColumns::Full => 0..m,
            CudaQrColumns::Null => k..m,
        }
    }

    /// Whether these are the compact factors of an `m×n` block, so that no
    /// column of `Q` past the first `k` is formed.
    pub fn is_compact(self, m: usize, n: usize) -> bool {
        self.q_columns(m, n) == (0..m.min(n))
    }

    /// The columns of `Q` past the first `k` that a job forms at a time, each in
    /// a slot of `m` elements next to the block: one per warp, or as many as
    /// `shared_limit` leaves room for; and the job's bytes with them. `None`
    /// if fewer than half of the warps would find a slot: the launch's price
    /// counts on all of them.
    fn slots(
        self,
        m: usize,
        n: usize,
        payload_bytes: usize,
        shared_limit: usize,
    ) -> Option<(usize, usize)> {
        let k = m.min(n);
        let extra = self.q_columns(m, n).end - k;
        (extra.min(WARPS / 2)..=extra.min(WARPS))
            .rev()
            .find_map(|slots| {
                let bytes = m
                    .checked_mul(n.checked_add(slots)?)?
                    .checked_add(k.checked_mul(2)?)?
                    .checked_mul(payload_bytes)?
                    .checked_add(SMALL_FACTOR_SCRATCH_BYTES)?;
                (bytes <= shared_limit).then_some((slots, bytes))
            })
    }

    fn header_word(self) -> i64 {
        let columns = match self.columns {
            CudaQrColumns::Compact => 0,
            CudaQrColumns::Full => 1,
            CudaQrColumns::Null => 2,
        };
        i64::from(self.transposed) + 2 * columns
    }
}

/// Whether a Hermitian EIGH returns its eigenvectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaEighForm {
    /// `V` (`n×n`) and an `n×n` diagonal.
    Full,
    /// The eigenvalues alone.
    Values,
}

/// The singular vectors an SVD returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaSvdForm {
    /// `U` (`m×k`), a `k×k` diagonal and `Vh` (`k×n`), `k = min(m, n)`.
    Compact,
    /// Square `U` (`m×m`) and `Vh` (`n×n`) with an `m×n` diagonal.
    Full,
    /// The singular values alone.
    Values,
}

impl CudaSvdForm {
    /// The columns of `U` and the rows of `Vh` of an `m×n` block: the extents
    /// of the diagonal between them. Without vectors, those of a compact form,
    /// whose rotations are the same.
    pub fn bonds(self, m: usize, n: usize) -> [usize; 2] {
        match self {
            CudaSvdForm::Compact | CudaSvdForm::Values => [m.min(n); 2],
            CudaSvdForm::Full => [m, n],
        }
    }
}

/// The factorization a small-factor launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaSmallFactorOp {
    /// QR: the form's columns of `Q` into `a`, `R` (upper trapezoidal), if
    /// the form has it, into `b`.
    Qr(CudaQrForm),
    /// Hermitian EIGH of an `n×n` block (the lower triangle): `V` into `a`,
    /// the ascending eigenvalues onto the diagonal of `d`; or these alone,
    /// contiguous, with the status after them.
    Eigh(CudaEighForm),
    /// SVD of an `m×n` block: the form's `U` into `a` and `Vh` into `b`, the
    /// descending singular values onto the diagonal of `d`; or these alone,
    /// contiguous, with the status after them.
    Svd(CudaSvdForm),
}

impl CudaSmallFactorOp {
    /// Whether the values, and the status after them, are all the op writes.
    pub fn is_values_only(self) -> bool {
        matches!(
            self,
            Self::Eigh(CudaEighForm::Values) | Self::Svd(CudaSvdForm::Values)
        )
    }

    /// The op with the vectors that a values form leaves out.
    pub(crate) fn with_vectors(self) -> Self {
        match self {
            Self::Eigh(CudaEighForm::Values) => Self::Eigh(CudaEighForm::Full),
            Self::Svd(CudaSvdForm::Values) => Self::Svd(CudaSvdForm::Compact),
            _ => self,
        }
    }

    /// The dynamic shared bytes one `m×n` job takes with a payload of
    /// `payload_bytes` per element whose real lane is `real_bytes` (the
    /// scratch included), or `None` when they are more than `shared_limit`.
    /// Exactly the kernel's layout:
    ///
    /// - QR: `A` and, in its place, the first `k` columns of `Q` (`m·n`); the
    ///   slots its other columns pass through (`m` each: 8, or as many as the
    ///   form has columns past `k`; at the limit fewer, down to half); `τ` and
    ///   the diagonal of `R` (`k` each), payload.
    /// - EIGH (`m = n`, `h = ⌈n/2⌉` pairs): payload `A` (`n` columns of
    ///   leading dimension `n` rounded up to odd), `V` (`n²`) and the pairs'
    ///   `s·e` (`h`); real `λ` (`n`), `c`, `a_pp'`, `a_qq'` (`h`
    ///   each); `i32` rank (`n`) and rotate flags (`h`). Arrays in
    ///   descending alignment, so none needs padding. The values form has no
    ///   `V`.
    /// - SVD (`L = max(m, n)`, `c` the longer of the form's bonds): payload
    ///   `W` (`c` columns of leading dimension `L` rounded up to odd), `V`
    ///   (`k²`) and the coefficients `P` (`c`); real `σ` (`k`); `i32` rank
    ///   (`k`) and null flags (`c`). The values form has `W`, `σ` and the
    ///   rank.
    pub fn footprint(
        self,
        m: usize,
        n: usize,
        payload_bytes: usize,
        real_bytes: usize,
        shared_limit: usize,
    ) -> Option<usize> {
        let k = m.min(n);
        let bytes = match self {
            Self::Qr(form) => {
                let (_, bytes) = form.slots(m, n, payload_bytes, shared_limit)?;
                return Some(bytes);
            }
            Self::Eigh(form) => {
                let h = n.div_ceil(2);
                // A's leading dimension is n rounded up to odd.
                let vectors = match form {
                    CudaEighForm::Full => n,
                    CudaEighForm::Values => 0,
                };
                let payload = (n | 1)
                    .checked_mul(n)?
                    .checked_add(vectors.checked_mul(n)?)?
                    .checked_add(h)?;
                let real = n.checked_add(h.checked_mul(3)?)?;
                payload
                    .checked_mul(payload_bytes)?
                    .checked_add(real.checked_mul(real_bytes)?)?
                    .checked_add(n.checked_add(h)?.checked_mul(4)?)?
            }
            Self::Svd(form) => {
                let long = m.max(n);
                let [u, vh] = form.bonds(m, n);
                let columns = u.max(vh);
                // V's columns, and the entries of P and of the null flags.
                let (vectors, flags) = match form {
                    CudaSvdForm::Compact | CudaSvdForm::Full => (k, columns),
                    CudaSvdForm::Values => (0, 0),
                };
                let payload = (long | 1)
                    .checked_mul(columns)?
                    .checked_add(vectors.checked_mul(k)?)?
                    .checked_add(flags)?;
                payload
                    .checked_mul(payload_bytes)?
                    .checked_add(k.checked_mul(real_bytes)?)?
                    .checked_add(k.checked_add(flags)?.checked_mul(4)?)?
            }
        };
        bytes
            .checked_add(SMALL_FACTOR_SCRATCH_BYTES)
            .filter(|&bytes| bytes <= shared_limit)
    }

    /// The `[start, end)` element ranges one job writes in `a`, `b` and `d`
    /// (an empty range where the op writes nothing).
    fn destinations(
        self,
        job: &CudaSmallFactorJob,
    ) -> Result<[(usize, usize); 3], CudaSmallFactorTableError> {
        let overflow = CudaSmallFactorTableError::Overflow;
        let (m, n) = (job.rows, job.cols);
        let k = m.min(n);
        let empty = (0, 0);
        // The `k` diagonal elements of a block of leading dimension `ld`.
        let diagonal = |ld: usize| match k {
            0 => Ok(empty),
            _ => range(
                job.diagonal_offset,
                (k - 1)
                    .checked_mul(ld + 1)
                    .and_then(|span| span.checked_add(1))
                    .ok_or(overflow)?,
            ),
        };
        if matches!(self, Self::Eigh(_)) && m != n {
            return Err(CudaSmallFactorTableError::NotSquare);
        }
        Ok(match self {
            _ if self.is_values_only() => {
                let len = if k == 0 { 0 } else { k + 1 };
                [empty, empty, range(job.diagonal_offset, len)?]
            }
            Self::Qr(form) => {
                let columns = form.q_columns(m, n).len();
                [
                    range(job.left_offset, m.checked_mul(columns).ok_or(overflow)?)?,
                    match form.columns {
                        CudaQrColumns::Null => empty,
                        _ => range(job.right_offset, columns.checked_mul(n).ok_or(overflow)?)?,
                    },
                    empty,
                ]
            }
            Self::Eigh(_) => [
                range(job.left_offset, n.checked_mul(n).ok_or(overflow)?)?,
                empty,
                diagonal(n)?,
            ],
            Self::Svd(form) => {
                let [u, vh] = form.bonds(m, n);
                [
                    range(job.left_offset, m.checked_mul(u).ok_or(overflow)?)?,
                    range(job.right_offset, vh.checked_mul(n).ok_or(overflow)?)?,
                    diagonal(u)?,
                ]
            }
        })
    }
}

/// One block of a launch: its source region and where its factors go. `rows`
/// and `cols` are the extents of the block that is solved, whether the source
/// stores it or its transpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaSmallFactorJob {
    pub src_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub left_offset: usize,
    pub right_offset: usize,
    /// EIGH and SVD: the first diagonal element of the job's `d` block; QR:
    /// unused.
    pub diagonal_offset: usize,
}

/// The element extents a launch's operands must cover: one past the largest
/// position any job reads or writes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CudaSmallFactorBounds {
    pub src: usize,
    pub left: usize,
    pub right: usize,
    pub middle: usize,
}

/// Why a job list has no table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaSmallFactorTableError {
    /// A position or extent overflows.
    Overflow,
    /// Job `job`'s working set exceeds the shared memory one CTA may take.
    OverShared { job: usize },
    /// Two jobs write overlapping ranges of one factor.
    OverlappingDestinations,
    /// An EIGH job whose block is not square.
    NotSquare,
}

/// The encoded table of one launch, and what the launch checks its operands
/// against.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaSmallFactorTableHost {
    op: CudaSmallFactorOp,
    words: Vec<i64>,
    shared_bytes: u32,
    bounds: CudaSmallFactorBounds,
}

fn word(value: usize) -> Result<i64, CudaSmallFactorTableError> {
    crate::cuda_table_words::word(value).ok_or(CudaSmallFactorTableError::Overflow)
}

/// `[start, end)` of a compact `len`-element range at `offset`.
fn range(offset: usize, len: usize) -> Result<(usize, usize), CudaSmallFactorTableError> {
    let end = offset
        .checked_add(len)
        .ok_or(CudaSmallFactorTableError::Overflow)?;
    Ok((offset, end))
}

/// Refuses two overlapping non-empty ranges, in `O(J log J)`.
fn disjoint(mut ranges: Vec<(usize, usize)>) -> Result<(), CudaSmallFactorTableError> {
    ranges.retain(|(start, end)| start < end);
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(CudaSmallFactorTableError::OverlappingDestinations);
    }
    Ok(())
}

/// One past the last element that `jobs` read of the source and write of each
/// factor, once the jobs' extents are `op`'s and the ranges that distinct jobs
/// write are disjoint in each factor.
pub(crate) fn checked_bounds(
    op: CudaSmallFactorOp,
    jobs: &[CudaSmallFactorJob],
) -> Result<CudaSmallFactorBounds, CudaSmallFactorTableError> {
    let mut bounds = CudaSmallFactorBounds::default();
    let mut written: [Vec<(usize, usize)>; 3] = Default::default();
    for job in jobs {
        let len = job.rows.checked_mul(job.cols);
        let src = range(
            job.src_offset,
            len.ok_or(CudaSmallFactorTableError::Overflow)?,
        )?;
        let destinations = op.destinations(job)?;
        bounds.src = bounds.src.max(src.1);
        bounds.left = bounds.left.max(destinations[0].1);
        bounds.right = bounds.right.max(destinations[1].1);
        bounds.middle = bounds.middle.max(destinations[2].1);
        for (ranges, own) in written.iter_mut().zip(destinations) {
            ranges.push(own);
        }
    }
    for ranges in written {
        disjoint(ranges)?;
    }
    Ok(bounds)
}

impl CudaSmallFactorTableHost {
    /// Encodes `jobs` of `op` for a payload of `payload_bytes` per element
    /// (real lane `real_bytes`) on a device whose CTAs may take
    /// `shared_limit` bytes of dynamic shared memory.
    ///
    /// Proves what the launch's safety rests on: every job's working set
    /// fits `shared_limit`; the destination ranges of distinct jobs are
    /// pairwise disjoint in each factor (checked here, not owed by the
    /// caller); the order section is a permutation of the jobs. Every extent
    /// is computed with checked arithmetic and recorded in the bounds.
    pub fn build(
        op: CudaSmallFactorOp,
        jobs: &[CudaSmallFactorJob],
        payload_bytes: usize,
        real_bytes: usize,
        shared_limit: usize,
    ) -> Result<Self, CudaSmallFactorTableError> {
        let overflow = CudaSmallFactorTableError::Overflow;
        let mut footprints = Vec::with_capacity(jobs.len());
        let mut words = Vec::with_capacity(HEADER_WORDS + jobs.len() * (JOB_WORDS + 2));
        let form = match op {
            CudaSmallFactorOp::Qr(form) => form.header_word(),
            CudaSmallFactorOp::Eigh(form) => i64::from(form == CudaEighForm::Values),
            CudaSmallFactorOp::Svd(form) => match form {
                CudaSvdForm::Compact => 0,
                CudaSvdForm::Full => 1,
                CudaSvdForm::Values => 2,
            },
        };
        words.extend_from_slice(&[word(jobs.len())?, MAX_SWEEPS, 0, form]);
        for (index, job) in jobs.iter().enumerate() {
            let (m, n) = (job.rows, job.cols);
            let footprint = op
                .footprint(m, n, payload_bytes, real_bytes, shared_limit)
                .ok_or(CudaSmallFactorTableError::OverShared { job: index })?;
            footprints.push(footprint);
            let (diagonal, stride) = match op {
                CudaSmallFactorOp::Qr(_) => (0, 0),
                _ if op.is_values_only() => (word(job.diagonal_offset)?, 1),
                CudaSmallFactorOp::Eigh(_) => (word(job.diagonal_offset)?, word(n + 1)?),
                CudaSmallFactorOp::Svd(form) => {
                    (word(job.diagonal_offset)?, word(form.bonds(m, n)[0] + 1)?)
                }
            };
            let slots = match op {
                CudaSmallFactorOp::Qr(form) => form.slots(m, n, payload_bytes, shared_limit),
                _ => None,
            };
            words.extend_from_slice(&[
                word(job.src_offset)?,
                word(m)?,
                word(n)?,
                word(job.left_offset)?,
                word(job.right_offset)?,
                diagonal,
                stride,
                word(slots.map_or(0, |(slots, _)| slots))?,
            ]);
        }
        let bounds = checked_bounds(op, jobs)?;
        // The largest working sets start first, so the last wave is short.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&job| std::cmp::Reverse(footprints[job]));
        for job in order {
            words.push(word(job)?);
        }
        words.resize(words.len() + jobs.len(), 0);
        let shared_bytes = footprints.iter().copied().max().unwrap_or(0);
        let shared_bytes = u32::try_from(shared_bytes).map_err(|_| overflow)?;
        words[2] = i64::from(shared_bytes);
        Ok(Self {
            op,
            words,
            shared_bytes,
            bounds,
        })
    }

    /// Sets the sweep cap the iterating kernels read (the header's
    /// `max_sweeps`), so a test can reach the cap.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn set_max_sweeps(&mut self, max_sweeps: u8) {
        self.words[1] = i64::from(max_sweeps);
    }

    /// The status section of a table's words downloaded after a launch.
    pub fn statuses<'w>(&self, words: &'w [i64]) -> &'w [i64] {
        let jobs = self.jobs();
        let start = HEADER_WORDS + jobs * (JOB_WORDS + 1);
        &words[start.min(words.len())..(start + jobs).min(words.len())]
    }

    pub fn op(&self) -> CudaSmallFactorOp {
        self.op
    }

    /// The encoded words.
    pub fn words(&self) -> &[i64] {
        &self.words
    }

    /// The number of jobs: one CTA each.
    pub fn jobs(&self) -> usize {
        // The first header word, written from a `usize`.
        self.words[0] as usize
    }

    /// The dynamic shared memory of the launch: the largest job's footprint.
    pub fn shared_bytes(&self) -> u32 {
        self.shared_bytes
    }

    pub fn bounds(&self) -> CudaSmallFactorBounds {
        self.bounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QR: CudaSmallFactorOp = CudaSmallFactorOp::Qr(CudaQrForm::COMPACT);

    fn job(src: usize, m: usize, n: usize, left: usize, right: usize) -> CudaSmallFactorJob {
        CudaSmallFactorJob {
            src_offset: src,
            rows: m,
            cols: n,
            left_offset: left,
            right_offset: right,
            diagonal_offset: 0,
        }
    }

    fn eigh(src: usize, n: usize, v: usize, d: usize) -> CudaSmallFactorJob {
        CudaSmallFactorJob {
            diagonal_offset: d,
            ..job(src, n, n, v, 0)
        }
    }

    #[test]
    fn the_table_encodes_each_job_and_orders_the_largest_first() {
        // A tall 4×2, a wide 2×3 and a square 3×3 block, packed back to back.
        let jobs = [
            job(0, 4, 2, 0, 0),
            job(8, 2, 3, 8, 4),
            job(14, 3, 3, 12, 10),
        ];
        let table = CudaSmallFactorTableHost::build(QR, &jobs, 8, 8, 1 << 20).unwrap();
        let footprint = |m: usize, n: usize| 256 + 8 * (m * n + 2 * m.min(n));
        let words = table.words();
        assert_eq!(words[..4], [3, 30, footprint(3, 3) as i64, 0]);
        assert_eq!(words[4..12], [0, 4, 2, 0, 0, 0, 0, 0]);
        assert_eq!(words[12..20], [8, 2, 3, 8, 4, 0, 0, 0]);
        assert_eq!(words[20..28], [14, 3, 3, 12, 10, 0, 0, 0]);
        // Footprints 9+6, 8+4 and 6+4 elements: the square first.
        assert_eq!(words[28..31], [2, 0, 1]);
        assert_eq!(words[31..], [0, 0, 0]);
        assert_eq!(table.jobs(), 3);
        assert_eq!(table.shared_bytes() as usize, footprint(3, 3));
        assert_eq!(
            table.bounds(),
            CudaSmallFactorBounds {
                src: 23,
                left: 21,
                right: 19,
                middle: 0,
            }
        );
    }

    #[test]
    fn a_job_fits_exactly_up_to_the_shared_limit() {
        let limit = QR.footprint(12, 10, 16, 8, usize::MAX).unwrap();
        let at = [job(0, 12, 10, 0, 0)];
        assert!(CudaSmallFactorTableHost::build(QR, &at, 16, 8, limit).is_ok());
        assert_eq!(
            CudaSmallFactorTableHost::build(QR, &at, 16, 8, limit - 1),
            Err(CudaSmallFactorTableError::OverShared { job: 0 })
        );
        // One more element than the limit holds.
        let over = [job(0, 2, 2, 0, 0), job(0, 13, 10, 0, 100)];
        assert_eq!(
            CudaSmallFactorTableHost::build(QR, &over, 16, 8, limit),
            Err(CudaSmallFactorTableError::OverShared { job: 1 })
        );
    }

    /// The full form writes `m×m` and `m×n`, the null form `m×(m-k)` and
    /// nothing into `b`; the 3 columns past `k` have a slot each.
    #[test]
    fn a_qr_form_sets_the_header_the_destinations_and_the_footprint() {
        let (tall, wide) = (job(0, 5, 2, 0, 0), job(10, 2, 3, 100, 100));
        for (columns, transposed, header, left, right) in [
            (CudaQrColumns::Full, false, 2, 25, 10),
            (CudaQrColumns::Full, true, 3, 25, 10),
            (CudaQrColumns::Null, false, 4, 15, 0),
            (CudaQrColumns::Null, true, 5, 15, 0),
        ] {
            let op = CudaSmallFactorOp::Qr(CudaQrForm {
                columns,
                transposed,
            });
            let table = CudaSmallFactorTableHost::build(op, &[tall], 8, 8, 1 << 20).unwrap();
            assert_eq!(table.words()[3], header, "{op:?}");
            assert_eq!(table.words()[11], 3, "{op:?}");
            assert_eq!(
                table.bounds(),
                CudaSmallFactorBounds {
                    src: 10,
                    left,
                    right,
                    middle: 0,
                },
                "{op:?}"
            );
            assert_eq!(
                op.footprint(5, 2, 8, 8, usize::MAX),
                Some(256 + 8 * (5 * (2 + 3) + 2 * 2))
            );
            assert_eq!(
                op.footprint(2, 3, 8, 8, usize::MAX),
                QR.footprint(2, 3, 8, 8, usize::MAX)
            );
        }
        let full = CudaSmallFactorOp::Qr(CudaQrForm {
            columns: CudaQrColumns::Full,
            transposed: false,
        });
        let next = |left| CudaSmallFactorJob {
            left_offset: left,
            ..wide
        };
        let build = |left| {
            CudaSmallFactorTableHost::build(full, &[tall, next(left)], 8, 8, 1 << 20).map(drop)
        };
        assert_eq!(build(25), Ok(()));
        assert_eq!(
            build(24),
            Err(CudaSmallFactorTableError::OverlappingDestinations)
        );
    }

    /// A 40×20 block has 20 columns past `k`: 8 slots, fewer when the device
    /// has no room for them, and no job when it has none for 4.
    #[test]
    fn a_full_qr_takes_the_slots_that_fit() {
        let op = CudaSmallFactorOp::Qr(CudaQrForm {
            columns: CudaQrColumns::Full,
            transposed: false,
        });
        let bytes = |slots: usize| 256 + 16 * (40 * (20 + slots) + 2 * 20);
        let built = |limit| {
            CudaSmallFactorTableHost::build(op, &[job(0, 40, 20, 0, 0)], 16, 8, limit)
                .map(|table| (table.words()[11], table.shared_bytes() as usize))
        };
        for (limit, slots) in [
            (usize::MAX, 8),
            (bytes(8), 8),
            (bytes(8) - 1, 7),
            (bytes(4), 4),
        ] {
            assert_eq!(built(limit), Ok((slots as i64, bytes(slots))));
        }
        assert_eq!(
            built(bytes(4) - 1),
            Err(CudaSmallFactorTableError::OverShared { job: 0 })
        );
    }

    #[test]
    fn overlapping_destinations_are_refused() {
        let build =
            |jobs: &[CudaSmallFactorJob]| CudaSmallFactorTableHost::build(QR, jobs, 8, 8, 1 << 20);
        // Q of the first 3×2 block covers [0, 6); a Q starting at 5 overlaps.
        assert_eq!(
            build(&[job(0, 3, 2, 0, 0), job(6, 3, 2, 5, 4)]),
            Err(CudaSmallFactorTableError::OverlappingDestinations)
        );
        // R of the first covers [0, 4).
        assert_eq!(
            build(&[job(0, 3, 2, 0, 0), job(6, 3, 2, 6, 3)]),
            Err(CudaSmallFactorTableError::OverlappingDestinations)
        );
        // Touching ranges and shared sources are fine.
        assert!(build(&[job(0, 3, 2, 0, 0), job(0, 3, 2, 6, 4)]).is_ok());
    }

    #[test]
    fn an_offset_past_the_index_range_is_refused() {
        assert_eq!(
            CudaSmallFactorTableHost::build(QR, &[job(usize::MAX, 2, 2, 0, 0)], 8, 8, 1 << 20),
            Err(CudaSmallFactorTableError::Overflow)
        );
    }

    #[test]
    fn eigh_jobs_write_v_and_a_diagonal_and_nothing_into_b() {
        // Two 3×3 blocks: V at 0 and 9, each d block 3×3 with its diagonal
        // at 0 and 9 (elements 0, 4, 8 and 9, 13, 17).
        let table = CudaSmallFactorTableHost::build(
            CudaSmallFactorOp::Eigh(CudaEighForm::Full),
            &[eigh(0, 3, 0, 0), eigh(9, 3, 9, 9)],
            16,
            8,
            1 << 20,
        )
        .unwrap();
        let words = table.words();
        assert_eq!(words[4..12], [0, 3, 3, 0, 0, 0, 4, 0]);
        assert_eq!(words[12..20], [9, 3, 3, 9, 0, 9, 4, 0]);
        assert_eq!(
            table.bounds(),
            CudaSmallFactorBounds {
                src: 18,
                left: 18,
                right: 0,
                middle: 18,
            }
        );
        // The status section is the last J words.
        let downloaded: Vec<i64> = (0..words.len() as i64).collect();
        assert_eq!(table.statuses(&downloaded), [22, 23]);
    }

    /// The values of a 3×3 (or 4×3) and a 2×2 block, each with the status after
    /// them: elements 0..4 and 4..7 of `d`, and nothing else.
    #[test]
    fn a_values_form_writes_the_values_and_the_status_contiguously() {
        // n = 3: A (9), s·e (2); λ, c, a_pp', a_qq' (9); rank and flags (5).
        // 4×3: W (15); σ (3); rank (3).
        for (op, rows, form, footprint) in [
            (
                CudaSmallFactorOp::Eigh(CudaEighForm::Values),
                3,
                1,
                256 + 16 * 11 + 8 * 9 + 4 * 5,
            ),
            (
                CudaSmallFactorOp::Svd(CudaSvdForm::Values),
                4,
                2,
                256 + 16 * 15 + 8 * 3 + 4 * 3,
            ),
        ] {
            assert_eq!(
                op.footprint(rows, 3, 16, 8, usize::MAX),
                Some(footprint),
                "{op:?}"
            );
            let build = |second| {
                let jobs = [svd(0, rows, 3, 0, 0, 0), svd(12, 2, 2, 0, 0, second)];
                CudaSmallFactorTableHost::build(op, &jobs, 16, 8, 1 << 20)
            };
            let table = build(4).unwrap();
            let words = table.words();
            assert_eq!(words[3], form, "{op:?}");
            assert_eq!(words[12..20], [12, 2, 2, 0, 0, 4, 1, 0], "{op:?}");
            let bounds = CudaSmallFactorBounds {
                src: 16,
                left: 0,
                right: 0,
                middle: 7,
            };
            assert_eq!(table.bounds(), bounds, "{op:?}");
            // The status of the first block is element 3.
            let overlap = Err(CudaSmallFactorTableError::OverlappingDestinations);
            assert_eq!(build(3), overlap, "{op:?}");
        }
    }

    #[test]
    fn eigh_diagonals_may_not_overlap_and_blocks_must_be_square() {
        let build = |jobs: &[CudaSmallFactorJob]| {
            CudaSmallFactorTableHost::build(
                CudaSmallFactorOp::Eigh(CudaEighForm::Full),
                jobs,
                8,
                8,
                1 << 20,
            )
        };
        // The first 2×2 diagonal covers [0, 4); a second starting at 3
        // overlaps, at 4 it does not.
        assert_eq!(
            build(&[eigh(0, 2, 0, 0), eigh(4, 2, 4, 3)]),
            Err(CudaSmallFactorTableError::OverlappingDestinations)
        );
        assert!(build(&[eigh(0, 2, 0, 0), eigh(4, 2, 4, 4)]).is_ok());
        assert_eq!(
            build(&[job(0, 2, 3, 0, 0)]),
            Err(CudaSmallFactorTableError::NotSquare)
        );
    }

    #[test]
    fn the_eigh_footprint_is_the_kernels_layout() {
        // n = 3: h = 2 pairs; payload A, V (9 each) and s·e (2), real λ (3)
        // and c, a_pp', a_qq' (2 each), i32 rank (3) and flags (2).
        assert_eq!(
            CudaSmallFactorOp::Eigh(CudaEighForm::Full).footprint(3, 3, 16, 8, usize::MAX),
            Some(256 + 16 * 20 + 8 * 9 + 4 * 5)
        );
        // n = 4: A's leading dimension rounds up to 5, so A takes 20.
        assert_eq!(
            CudaSmallFactorOp::Eigh(CudaEighForm::Full).footprint(4, 4, 8, 8, usize::MAX),
            Some(256 + 8 * (20 + 16 + 2) + 8 * (4 + 6) + 4 * (4 + 2))
        );
        // The largest square blocks an A100 (166 912 B) admits.
        let cap = |b, r| {
            (1..)
                .take_while(|&n| {
                    CudaSmallFactorOp::Eigh(CudaEighForm::Full)
                        .footprint(n, n, b, r, 166_912)
                        .is_some()
                })
                .last()
        };
        assert_eq!(
            [cap(4, 4), cap(8, 8), cap(8, 4), cap(16, 8)],
            [Some(143), Some(101), Some(101), Some(71)]
        );
    }

    fn svd(src: usize, m: usize, n: usize, u: usize, vh: usize, d: usize) -> CudaSmallFactorJob {
        CudaSmallFactorJob {
            diagonal_offset: d,
            ..job(src, m, n, u, vh)
        }
    }

    #[test]
    fn svd_jobs_write_u_vh_and_a_diagonal_of_the_shorter_side() {
        // A tall 4×2 (U 8, Vh 4, s 2×2) and a wide 2×3 (U 4, Vh 6, s 2×2).
        let table = CudaSmallFactorTableHost::build(
            CudaSmallFactorOp::Svd(CudaSvdForm::Compact),
            &[svd(0, 4, 2, 0, 0, 0), svd(8, 2, 3, 8, 4, 4)],
            8,
            8,
            1 << 20,
        )
        .unwrap();
        let words = table.words();
        assert_eq!(words[4..12], [0, 4, 2, 0, 0, 0, 3, 0]);
        assert_eq!(words[12..20], [8, 2, 3, 8, 4, 4, 3, 0]);
        assert_eq!(
            table.bounds(),
            CudaSmallFactorBounds {
                src: 14,
                left: 12,
                right: 10,
                middle: 8,
            }
        );
        // Square U and Vh: the diagonal's leading dimension is U's order.
        let full = CudaSmallFactorTableHost::build(
            CudaSmallFactorOp::Svd(CudaSvdForm::Full),
            &[svd(0, 4, 2, 0, 0, 0), svd(8, 2, 3, 16, 4, 8)],
            8,
            8,
            1 << 20,
        )
        .unwrap();
        assert_eq!((words[3], full.words()[3]), (0, 1));
        assert_eq!((full.words()[10], full.words()[18]), (5, 3));
        assert_eq!(
            full.bounds(),
            CudaSmallFactorBounds {
                src: 14,
                left: 20,
                right: 13,
                middle: 12,
            }
        );
        // The second diagonal (elements 4 and 7) may not start inside the
        // first (elements 0 and 3).
        assert_eq!(
            CudaSmallFactorTableHost::build(
                CudaSmallFactorOp::Svd(CudaSvdForm::Compact),
                &[svd(0, 4, 2, 0, 0, 0), svd(8, 2, 3, 8, 4, 3)],
                8,
                8,
                1 << 20,
            ),
            Err(CudaSmallFactorTableError::OverlappingDestinations)
        );
    }

    #[test]
    fn the_svd_footprint_is_the_kernels_layout() {
        // A tall 4×3: W 3 columns of leading dimension 5, V 9, P 3 payload;
        // σ 3 real; rank and null flags 3 i32 each. A wide 3×4 is its
        // transpose's footprint.
        let tall = 256 + 16 * (15 + 9 + 3) + 8 * 3 + 8 * 3;
        assert_eq!(
            CudaSmallFactorOp::Svd(CudaSvdForm::Compact).footprint(4, 3, 16, 8, usize::MAX),
            Some(tall)
        );
        assert_eq!(
            CudaSmallFactorOp::Svd(CudaSvdForm::Compact).footprint(3, 4, 16, 8, usize::MAX),
            Some(tall)
        );
        // With a square U, W is 4 columns and so are P and the null flags.
        let full = 256 + 16 * (20 + 9 + 4) + 8 * 3 + 4 * (3 + 4);
        assert_eq!(
            CudaSmallFactorOp::Svd(CudaSvdForm::Full).footprint(4, 3, 16, 8, usize::MAX),
            Some(full)
        );
        // The A100's (166 912 B) square caps, and the longest side beside
        // k = 64.
        let fits = |m: usize, n: usize, b: usize, r: usize| {
            CudaSmallFactorOp::Svd(CudaSvdForm::Compact)
                .footprint(m, n, b, r, 166_912)
                .is_some()
        };
        let square = |b, r| (1..).take_while(|&n| fits(n, n, b, r)).last();
        assert_eq!(
            [square(4, 4), square(8, 8), square(8, 4), square(16, 8)],
            [Some(143), Some(101), Some(101), Some(71)]
        );
        let long = |b, r| (64..).take_while(|&l| fits(l, 64, b, r)).last();
        assert_eq!(
            [long(4, 4), long(8, 8), long(8, 4), long(16, 8)],
            [Some(583), Some(257), Some(259), Some(95)]
        );
    }
}
