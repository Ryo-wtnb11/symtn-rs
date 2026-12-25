//! The QR of the blocks of a stack on the device: cuBLAS's batched
//! Householder QR (`geqrfBatched`), one call per distinct shape over every
//! block and member, and symtn's own formation of the columns of `Q` from its
//! reflectors. The submissions are [`super::batched_blas`]'s.
//!
//! Why not the QR tenferro wraps: that is one cuSOLVER `geqrf` per matrix, and
//! one more call for the columns of `Q`, so its submissions grow with the
//! members. cuBLAS has no batched routine that forms or applies `Q`.

use super::batched_blas::{Addresses, QrBlocks, QrPass, Routine, Span};
use super::gemm::{narrow, BlasOp};
use super::nvrtc_module::capability;
use super::raw_session::in_session;
use super::*;
use crate::cuda_small_factor_table::{
    checked_bounds, CudaQrColumns, CudaQrForm, CudaSmallFactorJob, CudaSmallFactorOp,
    CudaSmallFactorTableError,
};

const OP: &str = "cuda_batched_qr";

/// The blocks of one stack in groups of one shape, checked: every extent and
/// count fits the entry points, and the blocks of all members are inside their
/// buffers, those of a factor disjoint.
#[derive(Debug)]
struct QrPlan {
    /// The blocks that have a column of `Q` in the form, those of one shape
    /// side by side.
    blocks: Vec<CudaSmallFactorJob>,
    form: CudaQrForm,
    members: usize,
}

impl QrPlan {
    /// `strides`: the elements between two members of the source, `Q` and `R`.
    fn new(
        form: CudaQrForm,
        blocks: &[CudaSmallFactorJob],
        members: usize,
        strides: [usize; 3],
    ) -> Result<Self, DenseError> {
        let bounds =
            checked_bounds(CudaSmallFactorOp::Qr(form), blocks).map_err(|error| match error {
                CudaSmallFactorTableError::Overflow => DenseError::ElementCountOverflow,
                _ => DenseError::OutOfBounds,
            })?;
        let ends = [bounds.src, bounds.left, bounds.right];
        if ends.iter().zip(strides).any(|(&end, stride)| end > stride) {
            return Err(DenseError::OutOfBounds);
        }
        let mut blocks = blocks.to_vec();
        blocks.retain(|block| members != 0 && !form.q_columns(block.rows, block.cols).is_empty());
        blocks.sort_by_key(|block| (block.rows, block.cols));
        let plan = Self {
            blocks,
            form,
            members,
        };
        for alike in plan.shapes() {
            let (m, n) = (alike[0].rows, alike[0].cols);
            // One thread block per column of a pass and job.
            let columns = (alike.len().checked_mul(members))
                .and_then(|jobs| jobs.checked_mul(m.max(n)))
                .ok_or(DenseError::ElementCountOverflow)?;
            narrow(OP, "columns of one shape", columns)?;
        }
        Ok(plan)
    }

    /// The blocks of each distinct shape.
    fn shapes(&self) -> impl Iterator<Item = &[CudaSmallFactorJob]> {
        self.blocks
            .chunk_by(|a, b| (a.rows, a.cols) == (b.rows, b.cols))
    }

    /// The places, in one job's scratch, of the reflectors, their scalars, the
    /// column exponents, the inverse triangle and the solution, and its length.
    fn scratch(&self, m: usize, n: usize) -> Result<[usize; 6], DenseError> {
        let (k, q) = (m.min(n), self.form.q_columns(m, n).len());
        let mut places = [0usize; 6];
        for (at, [rows, cols]) in [[m, n], [k, 1], [n, 1], [k, k], [k, q]]
            .into_iter()
            .enumerate()
        {
            places[at + 1] = rows
                .checked_mul(cols)
                .and_then(|len| len.checked_add(places[at]))
                .ok_or(DenseError::ElementCountOverflow)?;
        }
        Ok(places)
    }

    /// The elements of scratch of the shape that needs most.
    fn scratch_len(&self) -> Result<usize, DenseError> {
        self.shapes().try_fold(0, |most: usize, alike| {
            let [.., own] = self.scratch(alike[0].rows, alike[0].cols)?;
            (alike.len() * self.members)
                .checked_mul(own)
                .map(|len| len.max(most))
                .ok_or(DenseError::ElementCountOverflow)
        })
    }
}

/// The QR of every block of `members` members of `source`: the columns of `Q`
/// that `form` names at `left_offset` of the member of `q` and, except for a
/// null basis, `R` at `right_offset` of the member of `r`, in the Host gauge
/// (diagonal of `R` real and non-negative). Each operand comes with the
/// elements between two members. `rows` and `cols` are the block's; with
/// `form.transposed` the source and both factors are stored as transposes,
/// without conjugation. Below the diagonal of `R` nothing is written: the
/// caller passes zeroed outputs. `source` must be finite, the factorizations'
/// input contract checked before, and is not changed.
///
/// # Algorithm
///
/// `geqrfBatched` gives `A = H_0 ⋯ H_{k-1} R` with `H_j = I - τ_j v_j v_jᴴ`.
/// The product of the reflectors is `I - V T Vᴴ` with `T` upper triangular, and
/// `T⁻¹ + T⁻ᴴ = Vᴴ V` with `1/τ_j` on the diagonal of `T⁻¹`. So the columns `E`
/// of `Q` are `E - V X` with `T⁻¹ X = Vᴴ E`: a product for `T⁻¹`, one
/// triangular solve and one product into `q`. The product is unitary for any
/// reflectors, whatever the condition of `A`, up to the rounding of `Vᴴ V` and
/// of the solve with `T⁻¹`, neither of which involves `A`.
///
/// Every column of a block is first scaled by a power of two to order one,
/// which changes no digit of the factors, and `R` is scaled back.
///
/// # Cost
///
/// For each distinct shape one `geqrfBatched`, one `trsmBatched`, two
/// `gemmBatched` and three kernel launches; one upload of the addresses of all
/// blocks and one scratch allocation of `mn + k + n + k² + kq` elements per job
/// of the shape that needs most, `q` the columns of `Q` formed. No number of
/// these grows with the members. No download: the routines report no failure
/// of a finite block.
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`]; [`DenseError::OutOfBounds`] for a block
/// outside its member or a factor over another one, a buffer shorter than its
/// members, or a missing `r`; [`DenseError::Unsupported`] for more than
/// `i32::MAX` columns of one shape; [`DenseError::ElementCountOverflow`]. These
/// come before any submission. [`DenseError::Backend`] for a foreign buffer, or
/// a failed allocation, compile, launch or call.
pub fn cuda_batched_qr<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    form: CudaQrForm,
    blocks: &[CudaSmallFactorJob],
    members: usize,
    (source, source_stride): (&CudaDenseStorage, usize),
    (q, q_stride): (&mut CudaDenseStorage, usize),
    r: Option<(&mut CudaDenseStorage, usize)>,
) -> Result<(), DenseError> {
    let has_r = form.columns != CudaQrColumns::Null;
    let (r, r_stride) = r.filter(|_| has_r).unzip();
    let strides = [source_stride, q_stride, r_stride.unwrap_or(0)];
    let plan = QrPlan::new(form, blocks, members, strides)?;
    let mut lens = [0; 3];
    for (len, stride) in lens.iter_mut().zip(strides) {
        *len = stride
            .checked_mul(members)
            .ok_or(DenseError::ElementCountOverflow)?;
    }
    for (name, operand, len) in [
        ("source", Some(source), lens[0]),
        ("q", Some(&*q), lens[1]),
        ("r", r.as_deref(), lens[2]),
    ] {
        let Some(operand) = operand else { continue };
        ensure_cuda_device(ctx.device, OP, &[(name, operand.device)])?;
        ensure_payload_dtype::<D>(OP, operand)?;
        if operand.len < len {
            return Err(DenseError::OutOfBounds);
        }
    }
    if plan.blocks.is_empty() {
        return Ok(());
    }
    if has_r && r.is_none() {
        return Err(DenseError::OutOfBounds);
    }
    let scratch_len = plan.scratch_len()?;
    let capability = capability(ctx);
    let bytes = in_session(ctx, OP, |session| {
        let source = Span::<D>::read(session, source, lens[0])?;
        let q = Span::write(session, q, lens[1])?;
        let r = r.map(|r| Span::write(session, r, lens[2])).transpose()?;
        // Blocks without columns need none, and an allocation is not empty.
        let scratch = Span::<D>::scratch(session, scratch_len.max(1))?;
        let mut addresses = Addresses::new();
        let mut shapes = Vec::new();
        for alike in plan.shapes() {
            let (m, n) = (alike[0].rows, alike[0].cols);
            let (k, columns) = (m.min(n), form.q_columns(m, n));
            let stored = |rows, cols| match form.transposed {
                true => [cols, rows],
                false => [rows, cols],
            };
            let of_members = |stride: usize, offset: fn(&CudaSmallFactorJob) -> usize| {
                alike
                    .iter()
                    .flat_map(move |block| (0..members).map(move |b| offset(block) + b * stride))
            };
            let places = plan
                .scratch(m, n)
                .map_err(|error| tenferro_tensor::Error::runtime_state(OP, error.to_string()))?;
            let of_jobs =
                |at: usize| (0..alike.len() * members).map(move |job| job * places[5] + places[at]);
            shapes.push(QrBlocks {
                source: addresses.push(
                    source,
                    stored(m, n),
                    of_members(strides[0], |block| block.src_offset),
                )?,
                q: addresses.push(
                    q,
                    stored(m, columns.len()),
                    of_members(strides[1], |block| block.left_offset),
                )?,
                r: r.map(|r| {
                    addresses.push(
                        r,
                        stored(columns.len(), n),
                        of_members(strides[2], |block| block.right_offset),
                    )
                })
                .transpose()?,
                a: addresses.push(scratch, [m, n], of_jobs(0))?,
                reflectors: addresses.push(scratch, [m, k], of_jobs(0))?,
                tau: addresses.push(scratch, [k, 1], of_jobs(1))?,
                exponents: addresses.push(scratch, [n, 1], of_jobs(2))?,
                inverse: addresses.push(scratch, [k, k], of_jobs(3))?,
                solution: addresses.push(scratch, [k, columns.len()], of_jobs(4))?,
                transposed: form.transposed,
                columns,
            });
        }
        let bytes = addresses.bytes();
        let table = addresses.upload(session)?;
        for (qr, alike) in shapes.iter().zip(plan.shapes()) {
            if alike[0].cols == 0 {
                // No reflector: `Q` is the identity.
                table.launch_qr(session, capability, qr, QrPass::Factors)?;
                continue;
            }
            let (a, tau) = (qr.a, qr.tau);
            table.launch_qr(session, capability, qr, QrPass::Load)?;
            table.submit(session, Routine::Geqrf { a, tau })?;
            table.launch_qr(session, capability, qr, QrPass::Factors)?;
            table.launch_qr(session, capability, qr, QrPass::Reflectors)?;
            let v = qr.reflectors;
            table.submit(
                session,
                Routine::Gemm {
                    alpha: D::ONE,
                    a: (BlasOp::C, v),
                    b: (BlasOp::N, v),
                    c: qr.inverse,
                },
            )?;
            table.submit(
                session,
                Routine::Trsm {
                    a: qr.inverse,
                    b: qr.solution,
                },
            )?;
            // `Q -= V X`, or its transpose.
            let (a, b) = match form.transposed {
                true => ((BlasOp::T, qr.solution), (BlasOp::T, v)),
                false => ((BlasOp::N, v), (BlasOp::N, qr.solution)),
            };
            table.submit(
                session,
                Routine::Gemm {
                    alpha: D::from(<D::Real as CudaRealScalar>::narrow(-1.0)),
                    a,
                    b,
                    c: qr.q,
                },
            )?;
        }
        Ok(bytes)
    })?;
    record(|stats| {
        stats.device_allocs += 1;
        for alike in plan.shapes() {
            if alike[0].cols == 0 {
                stats.gauge_ops += 1;
                continue;
            }
            stats.solver_calls += 2;
            stats.gemm_calls += 2;
            stats.gauge_ops += 3;
        }
    });
    record_h2d(bytes);
    Ok(())
}

#[cfg(test)]
mod tests;
