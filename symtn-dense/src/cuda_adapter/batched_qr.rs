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

    /// The passes over `alike`, blocks of one shape, whose scratch is at most
    /// `budget` elements, or one job's where that is more.
    fn passes(&self, alike: &[CudaSmallFactorJob], budget: usize) -> Result<Passes, DenseError> {
        let places = self.scratch(alike[0].rows, alike[0].cols)?;
        let jobs = alike.len() * self.members;
        // Blocks without columns need no scratch.
        let each = budget.checked_div(places[5]).unwrap_or(jobs);
        Ok(Passes {
            jobs,
            each: each.clamp(1, jobs),
            places,
        })
    }

    /// The offsets of the jobs of `alike` in an operand with `stride` elements
    /// between two members, `offset` in the first: the members of a block side
    /// by side, in the order of [`Passes`].
    fn offsets<'a>(
        &self,
        alike: &'a [CudaSmallFactorJob],
        stride: usize,
        offset: fn(&CudaSmallFactorJob) -> usize,
    ) -> impl Iterator<Item = usize> + 'a {
        let members = self.members;
        alike
            .iter()
            .flat_map(move |block| (0..members).map(move |b| offset(block) + b * stride))
    }
}

/// The jobs of one shape in passes that take turns in one scratch.
#[derive(Debug)]
struct Passes {
    jobs: usize,
    /// The jobs of every pass but the last, which has the rest.
    each: usize,
    /// [`QrPlan::scratch`].
    places: [usize; 6],
}

impl Passes {
    /// The first job and the number of jobs of each pass.
    fn ranges(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        (0..self.jobs)
            .step_by(self.each)
            .map(|start| (start, self.each.min(self.jobs - start)))
    }

    /// The elements of scratch of one pass. It fits: the caller's budget or
    /// one job's scratch bounds it.
    fn scratch_len(&self) -> usize {
        self.each * self.places[5]
    }

    /// Where each job has the part `at` of its scratch.
    fn scratch_offsets(&self, at: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.jobs).map(move |job| job % self.each * self.places[5] + self.places[at])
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
/// The cuBLAS page states the reflectors for real blocks only. Observed on an
/// A100, not documented: complex ones follow LAPACK, whose factorization
/// applies `H_jᴴ`, and a column that needs no reflector has `τ_j = 0`.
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
/// these grows with the members while that scratch fits in
/// [`CudaDenseContext::available_bytes`], read before anything is submitted.
/// Where it does not, the jobs of a shape run in the fewest passes that fit, at
/// least one job each, and the calls and launches count once per pass. No
/// download: the routines report no failure of a finite block.
///
/// Why the available bytes and not a multiple of the payload: a multiple would
/// split stacks that fit, or admit ones that do not. The number does not see
/// other processes on the device or fragmentation, so the allocation can still
/// be refused.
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
    let budget = ctx.available_bytes()? / size_of::<D>();
    batched_qr_within::<D>(
        ctx,
        form,
        blocks,
        members,
        (source, source_stride),
        (q, q_stride),
        r,
        budget,
    )
}

/// [`cuda_batched_qr`] with passes of at most `budget` elements of scratch.
#[allow(clippy::too_many_arguments)]
fn batched_qr_within<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    form: CudaQrForm,
    blocks: &[CudaSmallFactorJob],
    members: usize,
    (source, source_stride): (&CudaDenseStorage, usize),
    (q, q_stride): (&mut CudaDenseStorage, usize),
    r: Option<(&mut CudaDenseStorage, usize)>,
    budget: usize,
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
    let shapes = plan
        .shapes()
        .map(|alike| Ok((alike, plan.passes(alike, budget)?)))
        .collect::<Result<Vec<_>, DenseError>>()?;
    // Blocks without columns need none, and an allocation is not empty.
    let scratch_len = shapes.iter().map(|(_, passes)| passes.scratch_len());
    let scratch_len = scratch_len.fold(1, usize::max);
    let capability = capability(ctx);
    let bytes = in_session(ctx, OP, |session| {
        let source = Span::<D>::read(session, source, lens[0])?;
        let q = Span::write(session, q, lens[1])?;
        let r = r.map(|r| Span::write(session, r, lens[2])).transpose()?;
        let scratch = Span::<D>::scratch(session, scratch_len)?;
        let mut addresses = Addresses::new();
        let mut operands = Vec::new();
        for (alike, passes) in &shapes {
            let (m, n) = (alike[0].rows, alike[0].cols);
            let (k, columns) = (m.min(n), form.q_columns(m, n));
            let stored = |rows, cols| match form.transposed {
                true => [cols, rows],
                false => [rows, cols],
            };
            operands.push(QrBlocks {
                source: addresses.push(
                    source,
                    stored(m, n),
                    plan.offsets(alike, strides[0], |block| block.src_offset),
                )?,
                q: addresses.push(
                    q,
                    stored(m, columns.len()),
                    plan.offsets(alike, strides[1], |block| block.left_offset),
                )?,
                r: r.map(|r| {
                    addresses.push(
                        r,
                        stored(columns.len(), n),
                        plan.offsets(alike, strides[2], |block| block.right_offset),
                    )
                })
                .transpose()?,
                a: addresses.push(scratch, [m, n], passes.scratch_offsets(0))?,
                reflectors: addresses.push(scratch, [m, k], passes.scratch_offsets(0))?,
                tau: addresses.push(scratch, [k, 1], passes.scratch_offsets(1))?,
                exponents: addresses.push(scratch, [n, 1], passes.scratch_offsets(2))?,
                inverse: addresses.push(scratch, [k, k], passes.scratch_offsets(3))?,
                solution: addresses.push(scratch, [k, columns.len()], passes.scratch_offsets(4))?,
                transposed: form.transposed,
                columns,
            });
        }
        let bytes = addresses.bytes();
        let table = addresses.upload(session)?;
        for (all, (alike, passes)) in operands.iter().zip(&shapes) {
            for (start, count) in passes.ranges() {
                let qr = &all.part(start, count);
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
        }
        Ok(bytes)
    })?;
    record(|stats| {
        stats.device_allocs += 1;
        for (alike, passes) in &shapes {
            let passes = passes.ranges().len() as u64;
            if alike[0].cols == 0 {
                stats.gauge_ops += passes;
                continue;
            }
            stats.solver_calls += 2 * passes;
            stats.gemm_calls += 2 * passes;
            stats.gauge_ops += 3 * passes;
        }
    });
    record_h2d(bytes);
    Ok(())
}

#[cfg(test)]
mod tests;
