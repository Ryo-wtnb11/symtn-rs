//! The general eigendecomposition of the blocks of a stack on the device, by
//! cuSOLVER's `Xgeev`: the solves ([`cuda_eig_solve`]), then, from the order
//! the caller gives the eigenvalues, the eigenvectors in the Host's form
//! ([`cuda_eig_vectors`]). The submissions are [`super::cusolver`]'s.

use super::cusolver::{require_geev, Column, Columns, Geev, GeevJob, GeevWorkspace};
use super::nvrtc_module::capability;
use super::raw_session::in_session;
use super::span::{self, Span};
use super::*;
use crate::cuda_small_factor_table::{
    checked_bounds, CudaEighForm, CudaSmallFactorJob, CudaSmallFactorOp, CudaSmallFactorTableError,
};

const OP: &str = "cuda_eig";

/// `n * n` stays below `2^31`: cuSOLVER takes more only from CUDA 12.9 Update 1
/// on.
// ponytail: refused on every version; ask the library for its version once a
// block of this size is wanted.
const LARGEST_ORDER: usize = 46340;

/// The accepted `|A v - v d|` of a unit eigenvector `v` over `|A|_F`:
/// `32 n eps`, `eps` of the payload.
///
/// The error of a backward stable solver is a small multiple of `eps |A|`
/// that grows with the order `n`, at worst about linearly. On random, defective,
/// graded, rank-one and shifted rank-one blocks of orders 1 to 65 it was at
/// most `3.7 n eps |A|_F`, for LAPACK and for `Xgeev`, so 32 leaves a factor
/// of 8, and a vector that belongs to another value or to none is far above.
fn residual_bound<D: CudaScalar>(order: usize) -> f64 {
    32.0 * order as f64 * <D::Real as CudaRealScalar>::EPSILON
}

/// Why a general eigendecomposition fails.
#[derive(Debug, PartialEq)]
pub struct CudaEigFault {
    /// The block whose solve failed, by its place in the call's list.
    pub block: Option<usize>,
    pub error: DenseError,
}

impl From<DenseError> for CudaEigFault {
    fn from(error: DenseError) -> Self {
        Self { block: None, error }
    }
}

fn failure(block: usize, message: impl Into<String>) -> CudaEigFault {
    CudaEigFault {
        block: Some(block),
        error: DenseError::NumericalFailure {
            backend: DenseBackend::Cuda,
            op: OP,
            message: message.into(),
        },
    }
}

/// The solved blocks of a stack, block by block and in each member by member.
pub struct CudaEigSolution<D: CudaScalar> {
    /// The eigenvalues of each, in the solver's order.
    pub values: Vec<Complex64>,
    /// The solver's eigenvectors, an `order x order` matrix each.
    vectors: Option<TypedTensor<D>>,
}

/// Where a job's block, values and vectors start: in the source, in all the
/// values and in all the vectors.
struct EigJob {
    block: usize,
    member: usize,
    order: usize,
    source: usize,
    values: usize,
    vectors: usize,
}

/// The jobs of `blocks`, square and inside a member of `source_len` elements,
/// for `members` members, and the number of values and of vector entries of all.
fn eig_jobs(
    blocks: &[CudaSmallFactorJob],
    members: usize,
    source_len: usize,
) -> Result<(Vec<EigJob>, [usize; 2]), DenseError> {
    if let Some(block) = blocks.iter().find(|block| block.cols > LARGEST_ORDER) {
        return Err(DenseError::Unsupported {
            op: OP,
            message: format!(
                "a block of order {} is above {LARGEST_ORDER}, the largest the CUDA general \
                 eigensolver takes",
                block.cols
            ),
        });
    }
    let overflow = || DenseError::ElementCountOverflow;
    for block in blocks {
        let end = block.src_offset.checked_add(block.cols * block.cols);
        if block.rows != block.cols || end.ok_or_else(overflow)? > source_len {
            return Err(DenseError::OutOfBounds);
        }
    }
    let mut jobs = Vec::with_capacity(blocks.len().checked_mul(members).ok_or_else(overflow)?);
    let (mut values, mut vectors) = (0usize, 0usize);
    for (index, block) in blocks.iter().enumerate() {
        let n = block.cols;
        for member in 0..members {
            let start = member.checked_mul(source_len);
            jobs.push(EigJob {
                block: index,
                member,
                order: n,
                source: start
                    .and_then(|start| start.checked_add(block.src_offset))
                    .ok_or_else(overflow)?,
                values,
                vectors,
            });
            values = values.checked_add(n).ok_or_else(overflow)?;
            vectors = vectors.checked_add(n * n).ok_or_else(overflow)?;
        }
    }
    Ok((jobs, [values, vectors]))
}

/// Refuses factors of `blocks` that overlap or leave a member of these lengths.
fn admit_factors(
    blocks: &[CudaSmallFactorJob],
    vector_len: usize,
    diagonal_len: usize,
) -> Result<(), DenseError> {
    let op = CudaSmallFactorOp::Eigh(CudaEighForm::Full);
    let bounds = checked_bounds(op, blocks).map_err(|error| match error {
        CudaSmallFactorTableError::Overflow => DenseError::ElementCountOverflow,
        _ => DenseError::OutOfBounds,
    })?;
    match bounds.left <= vector_len && bounds.middle <= diagonal_len {
        true => Ok(()),
        false => Err(DenseError::OutOfBounds),
    }
}

/// Checks that `storage` is this engine's, of `D`, and has `members` members
/// of `len` elements.
fn admit_operand<D: CudaScalar>(
    ctx: &CudaDenseContext,
    name: &str,
    storage: &CudaDenseStorage,
    len: usize,
    members: usize,
) -> Result<(), DenseError> {
    ensure_cuda_device(ctx.device, OP, &[(name, storage.device)])?;
    ensure_payload_dtype::<D>(OP, storage)?;
    match len.checked_mul(members) {
        Some(need) if need <= storage.len => Ok(()),
        _ => Err(DenseError::OutOfBounds),
    }
}

/// Solves the square blocks `blocks` (their source offsets and extents) of
/// each of `members` members, `source_len` elements each, with the right
/// eigenvectors if `vectors`. The entries must be finite; `source` is not
/// changed.
///
/// # Cost
///
/// One copy, one `Xgeev` and one wait for it per block **and member**: cuSOLVER
/// has no batched form. Of the rest there is one per call, whatever the
/// members: the workspace, which fits the largest block, and the downloads of
/// the statuses and of the values.
///
/// # Errors
///
/// [`DenseError::Unsupported`] without a cuSOLVER that has the solver, or for
/// a block above order 46340; [`DenseError::NumericalFailure`] with the block
/// when the solver does not converge. A failed call leaves nothing on the
/// stream that uses its buffers.
pub fn cuda_eig_solve<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    blocks: &[CudaSmallFactorJob],
    members: usize,
    (source, source_len): (&CudaDenseStorage, usize),
    vectors: bool,
) -> Result<CudaEigSolution<D>, CudaEigFault> {
    admit_operand::<D>(ctx, "source", source, source_len, members)?;
    let (jobs, [value_count, entries]) = eig_jobs(blocks, members, source_len)?;
    if value_count == 0 {
        return Ok(CudaEigSolution {
            values: Vec::new(),
            vectors: None,
        });
    }
    require_geev()?;
    let mut orders: Vec<usize> = blocks.iter().map(|block| block.cols).collect();
    orders.sort_unstable();
    orders.dedup();
    let largest = orders.last().copied().unwrap_or(0);
    let mut workspace = GeevWorkspace::new::<D>(ctx, orders, vectors)?;
    let (values, info, solved) = in_session(ctx, OP, |session| {
        let values = session.alloc_output::<D::Real>(&[2 * value_count])?;
        let info = session.alloc_output::<i32>(&[jobs.len()])?;
        let solved = match vectors {
            true => Some(session.alloc_output::<D>(&[entries])?),
            false => None,
        };
        {
            let from = Span::<D>::read(session, source, source_len * members)?;
            let to_values = Span::tensor(session, &values, 2 * value_count)?;
            let to_info = Span::tensor(session, &info, jobs.len())?;
            let to_vectors = match &solved {
                Some(solved) => Some(Span::tensor(session, solved, entries)?),
                None => None,
            };
            let matrix = Span::<D>::scratch(session, largest * largest)?;
            let mut geev = Geev::new(session, &mut workspace)?;
            for (index, job) in jobs.iter().enumerate() {
                let (n, entries) = (job.order, job.order * job.order);
                let matrix = matrix.at(0, entries)?;
                span::copy(session, matrix, from.at(job.source, entries)?)?;
                let vectors = to_vectors.map(|all| all.at(job.vectors, entries));
                let call = GeevJob {
                    order: n,
                    matrix,
                    values: to_values.at(2 * job.values, 2 * n)?,
                    vectors: vectors.transpose()?,
                    info: to_info.at(index, 1)?,
                };
                geev.solve(session, &call)?;
            }
        }
        let info = session.download_tensor::<i32>(&info, OP)?;
        let values = session.download_tensor::<D::Real>(&values, OP)?;
        Ok((
            values.host_data()?.to_vec(),
            info.host_data()?.to_vec(),
            solved,
        ))
    })?;
    record(|stats| {
        stats.device_allocs += 2 + u64::from(vectors);
        stats.copy_calls += jobs.len() as u64;
        stats.solver_calls += jobs.len() as u64;
    });
    record_d2h(size_of_val(&info[..]));
    record_d2h(size_of_val(&values[..]));
    require_solved(&jobs, &info)?;
    let complex = |[re, im]: &[D::Real; 2]| Complex64::new(re.widen(), im.widen());
    Ok(CudaEigSolution {
        values: values.as_chunks().0.iter().map(complex).collect(),
        vectors: solved,
    })
}

/// Reads the statuses of `jobs`.
fn require_solved(jobs: &[EigJob], info: &[i32]) -> Result<(), CudaEigFault> {
    for (job, &info) in jobs.iter().zip(info) {
        match info {
            0 => {}
            1.. => {
                return Err(failure(
                    job.block,
                    format!("cusolverDnXgeev did not converge: info = {info}"),
                ))
            }
            _ => {
                let refused = format!("cusolverDnXgeev refused argument {}", info.unsigned_abs());
                return Err(cuda_error(OP, refused).into());
            }
        }
    }
    Ok(())
}

/// The columns of the solver's matrix that make one eigenvector: the real part,
/// and the imaginary part with its sign.
type Parts = (usize, Option<(usize, f64)>);

/// Per eigenvalue of a real block, in the solver's order, the columns of the
/// solver's real vectors that make its own: the real part, and for a complex
/// one the imaginary part with its sign. The two values of a pair lie side by
/// side and are exact conjugates; they share both columns. None if the values
/// do not pair up.
fn real_pairs(values: &[Complex64]) -> Option<Vec<Parts>> {
    let mut parts = Vec::with_capacity(values.len());
    while let Some(value) = values.get(parts.len()) {
        let at = parts.len();
        if value.im == 0.0 {
            parts.push((at, None));
        } else if values.get(at + 1) == Some(&value.conj()) {
            parts.extend([(at, Some((at + 1, 1.0))), (at, Some((at + 1, -1.0)))]);
        } else {
            return None;
        }
    }
    Some(parts)
}

/// Writes the eigenvectors of `solution`, the solved `blocks` of `members`
/// members of `source`, to each block's `left_offset` in the members of
/// `vectors`, and the eigenvalues to the diagonal of the square block at its
/// `diagonal_offset` in the members of `diagonals`. The two are zeroed
/// storages, given with the length of one member.
///
/// `order` lists, for each solved block, the solver's columns in the order
/// they are written, `order.len()` as many as the values. Each vector gets unit
/// 2-norm and a real and non-negative first entry of largest modulus.
///
/// Every written pair is then checked: `|A v - v d|` at most `32 n eps |A|_F`.
/// Neither the status of the solver nor its values show a wrong vector:
/// `Xgeev` can return one, or one that is not finite, for a block with a
/// repeated eigenvalue. The check bounds the residual of each column alone; it
/// does not say that the columns are independent.
///
/// # Cost
///
/// One upload of ten words per column, one launch that reads each block once
/// per column and writes both outputs, and one download of a word per column.
///
/// # Errors
///
/// [`DenseError::NumericalFailure`] with the block for a pair that the check
/// refuses, and for values of a real block that are no conjugate pairs; the
/// outputs then hold no result.
#[allow(clippy::too_many_arguments)]
pub fn cuda_eig_vectors<D: CudaScalar, E: CudaScalar<Real = D::Real>>(
    ctx: &mut CudaDenseContext,
    blocks: &[CudaSmallFactorJob],
    members: usize,
    (source, source_len): (&CudaDenseStorage, usize),
    solution: &CudaEigSolution<D>,
    order: &[usize],
    (diagonals, diagonal_len): (&mut CudaDenseStorage, usize),
    (vectors, vector_len): (&mut CudaDenseStorage, usize),
) -> Result<(), CudaEigFault> {
    admit_factors(blocks, vector_len, diagonal_len)?;
    admit_operand::<D>(ctx, "source", source, source_len, members)?;
    admit_operand::<E>(ctx, "diagonals", diagonals, diagonal_len, members)?;
    admit_operand::<E>(ctx, "vectors", vectors, vector_len, members)?;
    let (jobs, [count, entries]) = eig_jobs(blocks, members, source_len)?;
    if [solution.values.len(), order.len()] != [count; 2] {
        return Err(DenseError::OutOfBounds.into());
    }
    if count == 0 {
        return Ok(());
    }
    let solved = solution.vectors.as_ref();
    let solved = solved.ok_or_else(|| cuda_error(OP, "the solution has no eigenvectors"))?;
    // Per solver column, the ones that make its vector.
    let mut parts = Vec::with_capacity(count);
    for job in &jobs {
        let values = &solution.values[job.values..][..job.order];
        match D::IS_COMPLEX {
            true => parts.extend((0..job.order).map(|column| (column, None))),
            false => parts.extend(real_pairs(values).ok_or_else(|| {
                failure(
                    job.block,
                    "cusolverDnXgeev returned eigenvalues of a real block that are not conjugate \
                     pairs",
                )
            })?),
        }
    }
    let capability = capability(ctx);
    let (flags, table_bytes) = in_session(ctx, OP, |session| {
        let from = Span::<D>::read(session, source, source_len * members)?;
        let solved = Span::tensor(session, solved, entries)?;
        let to = Span::<E>::write(session, vectors, vector_len * members)?;
        let on = Span::<E>::write(session, diagonals, diagonal_len * members)?;
        let mut columns = Columns::new()?;
        for job in &jobs {
            let (n, block) = (job.order, &blocks[job.block]);
            let matrix = from.at(job.source, n * n)?;
            let own = solved.at(job.vectors, n * n)?;
            let vector = to.at(job.member * vector_len + block.left_offset, n * n)?;
            let diagonal = job.member * diagonal_len + block.diagonal_offset;
            let part = |column: usize| own.at(column * n, n);
            for (target, &column) in order[job.values..][..n].iter().enumerate() {
                let place = parts[job.values..][..n].get(column).copied();
                let (re, im) = place.ok_or_else(|| {
                    super::raw_session::runtime_error(OP, "the order names no column".into())
                })?;
                columns.push(&Column {
                    order: n,
                    matrix,
                    re: part(re)?,
                    im: match im {
                        Some((im, sign)) => Some((part(im)?, sign)),
                        None => None,
                    },
                    value: solution.values[job.values + column],
                    bound: residual_bound::<D>(n),
                    vector: vector.at(target * n, n)?,
                    diagonal: on.at(diagonal + target * (n + 1), 1)?,
                })?;
            }
        }
        let flags = session.alloc_output::<i32>(&[count])?;
        columns.launch(session, capability, Span::tensor(session, &flags, count)?)?;
        let flags = session.download_tensor::<i32>(&flags, OP)?;
        Ok((flags.host_data()?.to_vec(), columns.bytes()))
    })?;
    record(|stats| {
        stats.device_allocs += 1;
        stats.gauge_ops += 1;
    });
    record_h2d(table_bytes);
    record_d2h(size_of_val(&flags[..]));
    for job in &jobs {
        // The flags of `eig_vectors.cu`.
        let refused = match flags[job.values..][..job.order]
            .iter()
            .find(|&&flag| flag != 0)
        {
            None => continue,
            Some(1) => "a computed eigenvector is zero or not finite",
            Some(_) => "a computed eigenpair does not solve the block: its residual is too large",
        };
        return Err(failure(job.block, refused));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
