//! The inverses and left solves of square blocks on the device, on tenferro's
//! stream through the public raw session. All jobs of one order take one of two
//! routes, whichever is faster by [`CudaLuCosts`]: cuBLAS's batched LU
//! (`getrfBatched`, then `getriBatched` or `getrsBatched`), one call per
//! distinct shape, or cuSOLVER's `getrf` and `getrs` for each job
//! ([`BlockLu`]). cuSOLVER gets only finite matrices, and a job it does not
//! factor goes to the batched routine, which alone decides what is singular and
//! what a non-finite entry gives.
//!
//! Why not tenferro's solve for the second: it does not read the status of its
//! `getrf`, and it copies the matrix and allocates in every call.
//!
//! The `unsafe` code here is the three cuBLAS calls in `submit`, documented
//! with the invariant that makes it sound.

use tenferro_gpu::cuda::cudarc::cublas::sys as cublas;
use tenferro_gpu::cuda::raw::Session;

use super::cusolver::{require_lu, BlockLu, LuJob};
use super::gemm::{cublas_check, narrow, CublasHandle};
use super::raw_session::{in_session, runtime_error, TfResult};
use super::span::{self, Span};
use super::*;
use crate::cost::CudaLuCosts;
use crate::{CudaMoveItem, CudaMoveKind, CudaMoveTableHost};

const OP: &str = "cuda_batched_lu";

/// One block of every member: the compact `order x order` matrix `a` at
/// `divisor_offset` of a member of the divisors, and the compact
/// `order x nrhs` result at `target_offset` of a member of the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaLuBlock {
    pub order: usize,
    /// Columns of the right-hand side; `order` for an inverse.
    pub nrhs: usize,
    pub divisor_offset: usize,
    pub target_offset: usize,
}

/// The jobs `job .. job + count`, whose pivots start at `pivot`: one batched
/// call, or one call per job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LuCall {
    order: i32,
    nrhs: i32,
    count: i32,
    job: usize,
    pivot: usize,
    batched: bool,
}

/// The vendor calls of one batch of inverses or left solves, checked: every
/// extent and count fits the entry points, and the blocks of all members are
/// disjoint and inside their buffers.
#[derive(Clone, Debug)]
pub struct CudaLuPlan {
    /// The non-empty blocks with their places in the caller's list, those of
    /// one `(order, nrhs)` side by side. Job `i * members + m` is block `i` of
    /// member `m`.
    blocks: Vec<(usize, CudaLuBlock)>,
    members: usize,
    inverse: bool,
    /// The elements of all members of the divisors and of the target.
    divisor_len: usize,
    target_len: usize,
    /// The elements between two members of the divisors and of the target.
    strides: [usize; 2],
    pivots: usize,
    /// One factorization per distinct order.
    factors: Vec<LuCall>,
    /// One inversion or solve per distinct `(order, nrhs)`.
    solves: Vec<LuCall>,
}

impl CudaLuPlan {
    /// The calls that solve `blocks` of `members` members, which are
    /// `divisor_len` and `target_len` elements each, or with `inverse` invert
    /// them. The route is chosen per order, because all batched solves of an
    /// order share one factorization, by the prices for payload `D`. A block
    /// without entries, or without right-hand sides, is not solved.
    ///
    /// # Errors
    ///
    /// [`DenseError::ShapeMismatch`] for an inverse that is not square,
    /// [`DenseError::Unsupported`] for an extent or a number of jobs of one
    /// call above `i32::MAX`, [`DenseError::OutOfBounds`] for a block outside
    /// its member or over another one, and
    /// [`DenseError::ElementCountOverflow`].
    pub fn new<D: CudaScalar>(
        blocks: &[CudaLuBlock],
        members: usize,
        divisor_len: usize,
        target_len: usize,
        inverse: bool,
    ) -> Result<Self, DenseError> {
        let overflow = DenseError::ElementCountOverflow;
        let oblong = |block: &&CudaLuBlock| inverse && block.nrhs != block.order;
        if let Some(block) = blocks.iter().find(oblong) {
            return Err(DenseError::ShapeMismatch {
                op: OP,
                expected: vec![block.order; 2],
                actual: vec![block.order, block.nrhs],
            });
        }
        let mut blocks: Vec<_> = blocks
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, block)| members != 0 && block.order != 0 && block.nrhs != 0)
            .collect();
        for (len, extent) in [
            (
                divisor_len,
                (|block| (block.divisor_offset, block.order, block.order))
                    as fn(&CudaLuBlock) -> (usize, usize, usize),
            ),
            (target_len, |block| {
                (block.target_offset, block.order, block.nrhs)
            }),
        ] {
            blocks.sort_unstable_by_key(|(_, block)| extent(block).0);
            let mut end = 0;
            for (_, block) in &blocks {
                let (offset, rows, cols) = extent(block);
                if offset < end {
                    return Err(DenseError::OutOfBounds);
                }
                end = rows
                    .checked_mul(cols)
                    .and_then(|len| len.checked_add(offset))
                    .ok_or(overflow.clone())?;
            }
            if end > len {
                return Err(DenseError::OutOfBounds);
            }
        }
        blocks.sort_unstable_by_key(|&(index, block)| (block.order, block.nrhs, index));

        let (mut job, mut pivots) = (0, 0usize);
        let (mut factors, mut solves) = (Vec::new(), Vec::new());
        let costs = CudaLuCosts::sm80_for(D::OPERAND_SLOT, inverse);
        for of_order in blocks.chunk_by(|(_, a), (_, b)| a.order == b.order) {
            let order = of_order[0].1.order;
            let mut factor = call(order, order, of_order.len(), members, job, pivots)?;
            let columns: usize = of_order.iter().map(|(_, block)| block.nrhs).sum();
            // All members' columns may overflow only where their entries do,
            // which is refused below.
            let (jobs, columns) = (of_order.len() * members, columns.saturating_mul(members));
            factor.batched = costs.batches(order, jobs, columns);
            factors.push(factor);
            for alike in of_order.chunk_by(|(_, a), (_, b)| a.nrhs == b.nrhs) {
                let mut call = call(order, alike[0].1.nrhs, alike.len(), members, job, pivots)?;
                call.batched = factor.batched;
                let jobs = alike.len() * members;
                job += jobs;
                pivots = jobs
                    .checked_mul(order)
                    .and_then(|own| own.checked_add(pivots))
                    .ok_or(overflow.clone())?;
                solves.push(call);
            }
        }
        let all = |len: usize| len.checked_mul(members).ok_or(overflow.clone());
        Ok(Self {
            blocks,
            members,
            inverse,
            divisor_len: all(divisor_len)?,
            target_len: all(target_len)?,
            strides: [divisor_len, target_len],
            pivots,
            factors,
            solves,
        })
    }

    /// Every `(member, block)` that a status names singular, once and in that
    /// order. `statuses` holds one per job, for each step that writes them.
    fn singular(&self, statuses: &[i32]) -> Result<Vec<(usize, usize)>, DenseError> {
        let mut singular = Vec::new();
        for (at, &status) in statuses.iter().enumerate() {
            let job = at % self.jobs();
            match status {
                0 => {}
                1.. => singular.push((job % self.members, self.blocks[job / self.members].0)),
                _ => {
                    return Err(cuda_error(
                        OP,
                        format!("the vendor refused argument {} of an LU", -status),
                    ))
                }
            }
        }
        singular.sort_unstable();
        singular.dedup();
        Ok(singular)
    }

    /// The bytes of the addresses of every job's matrix and result.
    fn table_bytes(&self) -> usize {
        2 * self.jobs() * size_of::<u64>()
    }

    fn jobs(&self) -> usize {
        self.blocks.len() * self.members
    }

    /// Whether some jobs take calls of their own.
    fn any_single(&self) -> bool {
        self.factors.iter().any(|call| !call.batched)
    }

    /// The same jobs, all batched.
    fn batched(&self) -> Self {
        let mut plan = self.clone();
        for call in plan.factors.iter_mut().chain(&mut plan.solves) {
            call.batched = true;
        }
        plan
    }

    /// The block and the member of `job`.
    fn owner(&self, job: usize) -> (CudaLuBlock, usize) {
        (self.blocks[job / self.members].1, job % self.members)
    }

    /// The matrix and the result of `job` in the buffers of all jobs.
    fn operands<'a, D>(
        &self,
        job: usize,
        [factors, results]: [Span<'a, D>; 2],
    ) -> TfResult<[Span<'a, D>; 2]> {
        let (block, member) = self.owner(job);
        let [divisors, targets] = self.strides.map(|stride| member * stride);
        let n = block.order;
        Ok([
            factors.at(divisors + block.divisor_offset, n * n)?,
            results.at(targets + block.target_offset, n * block.nrhs)?,
        ])
    }

    /// The elements of `D` a call needs as scratch: a copy of the divisors,
    /// then the pivots.
    pub fn scratch_len<D: CudaScalar>(&self) -> Result<usize, DenseError> {
        if self.blocks.is_empty() {
            return Ok(0);
        }
        self.pivots
            .checked_mul(size_of::<i32>())
            .map(|bytes| bytes.div_ceil(size_of::<D>()))
            .and_then(|pivots| pivots.checked_add(self.divisor_len))
            .ok_or(DenseError::ElementCountOverflow)
    }
}

fn call(
    order: usize,
    nrhs: usize,
    blocks: usize,
    members: usize,
    job: usize,
    pivot: usize,
) -> Result<LuCall, DenseError> {
    let count = blocks
        .checked_mul(members)
        .ok_or(DenseError::ElementCountOverflow)?;
    Ok(LuCall {
        order: narrow(OP, "order", order)?,
        nrhs: narrow(OP, "nrhs", nrhs)?,
        count: narrow(OP, "batch count", count)?,
        job,
        pivot,
        batched: true,
    })
}

/// Solves `a x = b` for every block and member of `plan` by LU with partial
/// pivoting, into `target`, and returns every `(member, block)` whose `a` has
/// an exactly zero pivot, in that order: then `target` holds no result. With
/// `rhs` the right-hand sides lie as the solutions do, and `target` is all of
/// its copy. A plan of inverses takes none; then the blocks of `target` are not
/// read, and nothing outside them is written. `divisor` is not changed.
///
/// A non-finite entry goes through, by the batched routine: a divisor that is
/// not finite is batched whole. Why not cuSOLVER: NVIDIA's release note of
/// cuSOLVER 13.4 says that `cusolverDnXgetrf` "silently discarded a NaN value in
/// the input matrix" (5849138), and we assume that the typed `getrf` may do so
/// too. An overflow in the elimination can still make a NaN pivot, which cuSOLVER
/// can report like a zero one, so its positive status is not taken for a singular
/// matrix: the batched routine factors the block again. The scan does not
/// exclude that cuSOLVER drops such a NaN, from a finite block, and reports the
/// status 0; no such case is known.
///
/// `scratch` holds [`CudaLuPlan::scratch_len`] elements or more, whose
/// contents are not read.
///
/// # Cost
///
/// One copy of the divisors, and one of the right-hand sides; for the orders
/// that are batched one factorization per order, one inversion per order or one
/// solve per distinct `(order, nrhs)`, and one upload of two addresses per job;
/// one download of the statuses. The others add one factorization and one solve
/// per block and member, one workspace, one [`cuda_all_finite`] of the divisor
/// and, for inverses, two uploads and two launches that write the identity. A
/// block that cuSOLVER does not factor costs its copy and two calls more, and
/// all of them one upload and one download more. A singular block costs the
/// whole batch.
///
/// # Errors
///
/// [`DenseError::Unsupported`] for right-hand sides with a plan of inverses or
/// none with one of solves, and for a cuSOLVER without `getrf` if the plan
/// needs it, [`DenseError::DTypeMismatch`], and [`DenseError::OutOfBounds`] for
/// a buffer shorter than the plan needs, all before any submission, and
/// [`DenseError::Backend`] for a foreign buffer or a failed call.
pub fn cuda_batched_lu<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    plan: &CudaLuPlan,
    divisor: &CudaDenseStorage,
    rhs: Option<&CudaDenseStorage>,
    scratch: &mut CudaDenseStorage,
    target: &mut CudaDenseStorage,
) -> Result<Vec<(usize, usize)>, DenseError> {
    if plan.inverse == rhs.is_some() {
        return Err(DenseError::Unsupported {
            op: OP,
            message: "a solve needs right-hand sides, and an inverse takes none".into(),
        });
    }
    let operands = [
        ("divisor", Some(divisor), plan.divisor_len),
        ("rhs", rhs, plan.target_len),
        ("scratch", Some(&*scratch), plan.scratch_len::<D>()?),
        ("target", Some(&*target), plan.target_len),
    ];
    for (name, operand, len) in operands {
        let Some(operand) = operand else { continue };
        ensure_cuda_device(ctx.device, OP, &[(name, operand.device)])?;
        ensure_payload_dtype::<D>(OP, operand)?;
        if operand.len < len {
            return Err(DenseError::OutOfBounds);
        }
    }
    if plan.blocks.is_empty() {
        return Ok(Vec::new());
    }
    if !plan.any_single() {
        return run::<D>(ctx, plan, divisor, rhs, scratch, target);
    }
    require_lu()?;
    if !cuda_all_finite::<D>(ctx, divisor)? {
        return run::<D>(ctx, &plan.batched(), divisor, rhs, scratch, target);
    }
    if plan.inverse {
        write_identities::<D>(ctx, plan, target)?;
    }
    run::<D>(ctx, plan, divisor, rhs, scratch, target)
}

/// Writes the identity into every block of `target` that is not batched.
fn write_identities<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    plan: &CudaLuPlan,
    target: &mut CudaDenseStorage,
) -> Result<(), DenseError> {
    let item = |kind, offset, dims: &[usize], strides: &[usize]| CudaMoveItem {
        kind,
        dims: [dims, &[plan.members]].concat(),
        dst_strides: [strides, &[plan.strides[1]]].concat(),
        src_strides: vec![0; dims.len() + 1],
        dst_offset: offset,
        src_offset: 0,
        coefficient: None,
        theta_bits: None,
        conjugate: false,
        sources: None,
    };
    let (mut zeros, mut ones) = (Vec::new(), Vec::new());
    for call in plan.factors.iter().filter(|call| !call.batched) {
        for job in (call.job..call.job + call.count as usize).step_by(plan.members) {
            let (block, _) = plan.owner(job);
            let (n, offset) = (block.order, block.target_offset);
            zeros.push(item(CudaMoveKind::Zero, offset, &[n, n], &[1, n]));
            ones.push(item(CudaMoveKind::Move, offset, &[n], &[n + 1]));
        }
    }
    let table = CudaMoveTableHost::build([&zeros, &ones], &[])
        .map_err(|error| cuda_error(OP, format!("the identity: {error:?}")))?;
    let one = CudaDenseStorage::upload_owned(ctx, vec![D::ONE])?;
    let Some(table) = CudaMoveTable::upload(ctx, &table)? else {
        return Ok(());
    };
    for wave in [0, 1] {
        let operands = CudaMoveOperands {
            source: &one,
            destination: &mut *target,
            workspace: None,
            coefficients: None,
            second: None,
            members: None,
        };
        cuda_move_launch(
            ctx,
            &table,
            wave,
            operands,
            D::ONE,
            CudaRegionBeta::Overwrite,
        )?;
    }
    Ok(())
}

/// Submits `plan` and returns its singular blocks. The statuses are one per job
/// of the factorizations, then for inverses one per job of the inversions, then
/// a word for the statuses of cuSOLVER's `getrs`, which only report arguments
/// that are wrong here.
fn run<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    plan: &CudaLuPlan,
    divisor: &CudaDenseStorage,
    rhs: Option<&CudaDenseStorage>,
    scratch: &mut CudaDenseStorage,
    target: &mut CudaDenseStorage,
) -> Result<Vec<(usize, usize)>, DenseError> {
    let jobs = plan.jobs();
    let status_len = jobs * (1 + usize::from(plan.inverse));
    let scratch_len = plan.scratch_len::<D>()?;
    let batched = |calls: &[LuCall]| -> Vec<LuCall> {
        calls.iter().copied().filter(|call| call.batched).collect()
    };
    let (factors, solves) = (batched(&plan.factors), batched(&plan.solves));
    // The jobs with calls of their own, one by one.
    let singles: Vec<LuCall> = plan
        .solves
        .iter()
        .filter(|call| !call.batched)
        .flat_map(|call| {
            (0..call.count as usize).map(|at| LuCall {
                count: 1,
                job: call.job + at,
                pivot: call.pivot + at * call.order as usize,
                ..*call
            })
        })
        .collect();
    let mut failed = Vec::new();
    let (statuses, downloads) = in_session(ctx, OP, |session| {
        let work = Span::write(session, scratch, scratch_len)?;
        let matrices = work.at(0, plan.divisor_len)?;
        let pivots = work.at(plan.divisor_len, scratch_len - plan.divisor_len)?;
        let pivots = pivots.words();
        let results = Span::write(session, target, plan.target_len)?;
        let source = Span::<D>::read(session, divisor, plan.divisor_len)?;
        span::copy(session, matrices, source)?;
        if let Some(rhs) = rhs {
            span::copy(session, results, Span::read(session, rhs, plan.target_len)?)?;
        }
        // Zeroed, for the steps that write no status.
        let statuses = session.alloc_output::<i32>(&[status_len + 1])?;
        let status = Span::tensor(session, &statuses, status_len + 1)?;
        let download = || -> TfResult<Vec<i32>> {
            let words = session.download_tensor::<i32>(&statuses, OP)?;
            let words = words.host_data()?.get(..status_len);
            let words = words.ok_or_else(|| runtime_error(OP, "too few statuses".into()))?;
            Ok(words.to_vec())
        };
        let buffers = BatchBuffers {
            operands: [matrices, results],
            pivots,
            status,
        };

        let step = match plan.inverse {
            false => Step::Solve,
            true => Step::Invert {
                status: status.at(jobs, jobs)?.elements(jobs)? as u64,
            },
        };
        submit_batch(session, plan, &buffers, &factors, &solves, step)?;
        if singles.is_empty() {
            return Ok((download()?, 1));
        }

        let orders = plan.factors.iter().filter(|call| !call.batched);
        let lu = BlockLu::new(session, orders.map(|call| call.order), matrices)?;
        let own = |call: &LuCall| -> TfResult<LuJob<'_, D>> {
            let [matrix, rhs] = plan.operands(call.job, [matrices, results])?;
            Ok(LuJob {
                order: call.order,
                nrhs: call.nrhs,
                matrix,
                rhs,
                pivots: pivots.at(call.pivot, call.order as usize)?,
            })
        };
        for call in &singles {
            lu.factor(session, &own(call)?, status.at(call.job, 1)?)?;
        }
        let statuses = download()?;
        for call in &singles {
            match statuses[call.job] {
                0 => lu.solve(session, &own(call)?, status.at(status_len, 1)?)?,
                1.. => failed.push(*call),
                // `CudaLuPlan::singular` refuses it.
                _ => return Ok((statuses, 1)),
            }
        }
        if failed.is_empty() {
            return Ok((statuses, 1));
        }

        for call in &failed {
            let [matrix, _] = plan.operands(call.job, [matrices, results])?;
            let [again, _] = plan.operands(call.job, [source, results])?;
            span::copy(session, matrix, again)?;
        }
        submit_batch(session, plan, &buffers, &failed, &failed, Step::Solve)?;
        Ok((download()?, 2))
    })?;
    let calls = factors.len() + solves.len() + 2 * singles.len() + failed.len();
    record(|stats| {
        stats.device_allocs += 1 + u64::from(!singles.is_empty());
        stats.copy_calls += (1 + usize::from(rhs.is_some()) + failed.len()) as u64;
        stats.solver_calls += calls as u64;
    });
    for batch in [&factors, &failed] {
        if !batch.is_empty() {
            record_h2d(plan.table_bytes());
        }
    }
    for _ in 0..downloads {
        record_d2h((status_len + 1) * size_of::<i32>());
    }
    plan.singular(&statuses)
}

/// The buffers of the batched calls, each for all jobs of the plan.
struct BatchBuffers<'a, D> {
    /// The matrices, factored in place, and the results.
    operands: [Span<'a, D>; 2],
    pivots: Span<'a, i32>,
    status: Span<'a, i32>,
}

/// Uploads the addresses of the jobs of `plan` and submits the factorizations
/// `factors` and then `step` for `solves`; nothing for no `factors`.
fn submit_batch<D: CudaScalar>(
    session: &Session<'_>,
    plan: &CudaLuPlan,
    buffers: &BatchBuffers<'_, D>,
    factors: &[LuCall],
    solves: &[LuCall],
    step: Step,
) -> TfResult<()> {
    if factors.is_empty() {
        return Ok(());
    }
    let jobs = plan.jobs();
    let (mut a, mut x) = (Vec::with_capacity(jobs), Vec::with_capacity(jobs));
    for job in 0..jobs {
        let [matrix, result] = plan.operands(job, buffers.operands)?;
        a.push(matrix.elements(0)? as u64);
        x.push(result.elements(0)? as u64);
    }
    let table: Vec<u8> = a.iter().chain(&x).flat_map(|at| at.to_ne_bytes()).collect();
    let table = session.upload_bytes(&table, OP)?;
    let table = table.with_ptr(|pointer| pointer as u64);
    let addresses = LuBuffers {
        factors: table,
        results: table + (jobs * size_of::<u64>()) as u64,
        pivots: buffers.pivots.elements(plan.pivots)? as u64,
    };
    let factor = Step::Factor {
        status: buffers.status.elements(jobs)? as u64,
    };
    let stream = session.stream().raw_handle();
    let mut handle = session.resource(|| CublasHandle::create(stream))?;
    handle.bind(stream)?;
    for call in factors {
        submit::<D>(handle.handle, factor, call, &addresses)?;
    }
    for call in solves {
        submit::<D>(handle.handle, step, call, &addresses)?;
    }
    Ok(())
}

/// Device addresses of a call's arrays, each for all jobs of the plan.
struct LuBuffers {
    /// The addresses of the matrices factored in place.
    factors: u64,
    /// The addresses of the results.
    results: u64,
    pivots: u64,
}

/// A vendor routine, with the device address of all jobs' statuses if it
/// writes one per job.
#[derive(Clone, Copy)]
enum Step {
    Factor { status: u64 },
    Invert { status: u64 },
    Solve,
}

#[allow(unsafe_code)]
fn submit<D: CudaScalar>(
    handle: cublas::cublasHandle_t,
    step: Step,
    call: &LuCall,
    buffers: &LuBuffers,
) -> TfResult<()> {
    let &LuCall {
        order: n,
        nrhs,
        count,
        job,
        pivot,
        batched: _,
    } = call;
    let of_job = |base: u64| (base + (job * size_of::<u64>()) as u64) as usize;
    let int = |base: u64, at: usize| (base + (at * size_of::<i32>()) as u64) as usize as *mut i32;
    let (a, x) = (of_job(buffers.factors), of_job(buffers.results));
    let pivots = int(buffers.pivots, pivot);
    let mut refused = 0i32;
    macro_rules! dispatch {
        ($getrf:ident, $getri:ident, $getrs:ident, $t:ty) => {
            match step {
                Step::Factor { status } => cublas::$getrf(
                    handle,
                    n,
                    a as *const *mut $t,
                    n,
                    pivots,
                    int(status, job),
                    count,
                ),
                Step::Invert { status } => cublas::$getri(
                    handle,
                    n,
                    a as *const *const $t,
                    n,
                    pivots,
                    x as *const *mut $t,
                    n,
                    int(status, job),
                    count,
                ),
                Step::Solve => cublas::$getrs(
                    handle,
                    cublas::cublasOperation_t::CUBLAS_OP_N,
                    n,
                    nrhs,
                    a as *const *const $t,
                    n,
                    pivots,
                    x as *const *mut $t,
                    n,
                    &mut refused,
                    count,
                ),
            }
        };
    }
    // SAFETY: `handle` is this engine's live handle, bound to the session's
    // stream, with its context current (raw scope). `D` is the payload of
    // every buffer (`ensure_payload_dtype`) and is layout-identical to the
    // entry's element type selected by `D::DTYPE`. `a` and `x` address the
    // `count` entries from `job` on of the two uploaded address arrays, and
    // `pivots` and `status` the `n * count` and `count` integers of the same
    // jobs, all inside registered allocations of this runtime sized from the
    // plan; `run` keeps the pivots after the matrices in the scratch. Each
    // address array names compact `n x n` or `n x nrhs` blocks (`lda = n`)
    // that `CudaLuPlan::new` proved inside their member and disjoint, and
    // `submit_batch` took each from a span of its allocation; the caller holds the
    // scratch and the target exclusively, and they are distinct, as `getri`
    // needs. cuBLAS writes only those blocks, pivots and statuses. An exactly
    // singular matrix is factored completely ("getrf still works", U with a
    // zero on its diagonal, valid row interchanges), so the step after it
    // reads the same buffers and leaves non-finite values. `refused` is a live
    // host integer, written before `getrs` returns. The work is enqueued on
    // the session's stream, and tenferro frees in that stream's order, so
    // every buffer outlives it.
    let status = unsafe {
        match D::DTYPE {
            DenseDType::F32 => dispatch!(
                cublasSgetrfBatched,
                cublasSgetriBatched,
                cublasSgetrsBatched,
                f32
            ),
            DenseDType::F64 => dispatch!(
                cublasDgetrfBatched,
                cublasDgetriBatched,
                cublasDgetrsBatched,
                f64
            ),
            DenseDType::C32 => dispatch!(
                cublasCgetrfBatched,
                cublasCgetriBatched,
                cublasCgetrsBatched,
                cublas::cuComplex
            ),
            DenseDType::C64 => dispatch!(
                cublasZgetrfBatched,
                cublasZgetriBatched,
                cublasZgetrsBatched,
                cublas::cuDoubleComplex
            ),
            _ => cublas::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED,
        }
    };
    let name = match step {
        Step::Factor { .. } => "cublas<t>getrfBatched",
        Step::Invert { .. } => "cublas<t>getriBatched",
        Step::Solve => "cublas<t>getrsBatched",
    };
    cublas_check(name, status)?;
    if refused != 0 {
        return Err(runtime_error(OP, format!("{name}: info = {refused}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(
        order: usize,
        nrhs: usize,
        divisor_offset: usize,
        target_offset: usize,
    ) -> CudaLuBlock {
        CudaLuBlock {
            order,
            nrhs,
            divisor_offset,
            target_offset,
        }
    }

    /// One factorization per order and one solve per shape, whatever the
    /// members; a block without right-hand sides is not solved.
    #[test]
    fn blocks_of_one_shape_share_a_call() {
        let blocks = [
            block(2, 3, 0, 0),
            block(1, 4, 4, 6),
            block(2, 1, 5, 10),
            block(2, 3, 9, 12),
            block(3, 0, 13, 18),
        ];
        let call = |order, nrhs, count, job, pivot| LuCall {
            order,
            nrhs,
            count,
            job,
            pivot,
            batched: true,
        };
        for members in [1, 5] {
            let m = members as i32;
            let plan = CudaLuPlan::new::<f64>(&blocks, members, 22, 18, false).unwrap();
            let order: Vec<_> = plan.blocks.iter().map(|&(index, _)| index).collect();
            assert_eq!(order, [1, 2, 0, 3]);
            let factors = [call(1, 1, m, 0, 0), call(2, 2, 3 * m, members, members)];
            assert_eq!(plan.factors, factors);
            let solves = [
                call(1, 4, m, 0, 0),
                call(2, 1, m, members, members),
                call(2, 3, 2 * m, 2 * members, 3 * members),
            ];
            assert_eq!(plan.solves, solves);
            // 22 divisor elements and 7 pivots a member, two pivots an f64.
            let scratch = 22 * members + (7 * members).div_ceil(2);
            assert_eq!(plan.scratch_len::<f64>(), Ok(scratch));
        }
        let none = CudaLuPlan::new::<f64>(&blocks, 0, 22, 18, false).unwrap();
        assert_eq!((none.factors.len(), none.scratch_len::<f64>()), (0, Ok(0)));
    }

    /// The solves of one order take the route of its factorization, whatever
    /// their right-hand sides: order 128 is faster alone for one member and in
    /// a batch for 16, and order 2 in a batch.
    #[test]
    fn an_order_has_one_route() {
        let blocks = [
            block(128, 1, 0, 0),
            block(2, 2, 16384, 128),
            block(128, 128, 16388, 132),
        ];
        for (members, large) in [(1, false), (16, true)] {
            let plan = CudaLuPlan::new::<f64>(&blocks, members, 32772, 16516, false).unwrap();
            let routes = |calls: &[LuCall]| -> Vec<_> {
                calls
                    .iter()
                    .map(|call| (call.order, call.batched))
                    .collect()
            };
            assert_eq!(routes(&plan.factors), [(2, true), (128, large)]);
            assert_eq!(
                routes(&plan.solves),
                [(2, true), (128, large), (128, large)]
            );
        }
    }

    #[test]
    fn statuses_name_the_members_and_blocks() {
        // The jobs are members 0, 1, 2 of block 1, then those of block 0.
        let blocks = [block(2, 2, 0, 0), block(1, 1, 4, 4)];
        let plan = CudaLuPlan::new::<f64>(&blocks, 3, 5, 5, false).unwrap();
        let mut statuses = [0; 12];
        assert_eq!(plan.singular(&statuses), Ok(vec![]));
        // Member 2 of block 1 and member 1 of block 0 in the factorization;
        // the inversion names the second again.
        (statuses[2], statuses[4], statuses[10]) = (1, 2, 2);
        assert_eq!(plan.singular(&statuses), Ok(vec![(1, 0), (2, 1)]));
        statuses[7] = -3;
        let error = plan.singular(&statuses).unwrap_err();
        assert!(matches!(error, DenseError::Backend { .. }), "{error:?}");
    }

    #[test]
    fn a_plan_refuses_what_the_calls_cannot_take() {
        let refused = |blocks: &[CudaLuBlock], members, divisor_len, target_len| {
            CudaLuPlan::new::<f64>(blocks, members, divisor_len, target_len, false).unwrap_err()
        };
        let one = block(2, 2, 0, 0);
        assert_eq!(refused(&[one], 1, 3, 4), DenseError::OutOfBounds);
        assert_eq!(refused(&[one], 1, 4, 3), DenseError::OutOfBounds);
        let over_divisor = [one, block(2, 2, 3, 4)];
        assert_eq!(refused(&over_divisor, 1, 8, 8), DenseError::OutOfBounds);
        let over_target = [one, block(2, 2, 4, 3)];
        assert_eq!(refused(&over_target, 1, 8, 8), DenseError::OutOfBounds);

        let oblong = CudaLuPlan::new::<f64>(&[block(2, 1, 0, 0)], 1, 4, 2, true);
        let shape = matches!(oblong, Err(DenseError::ShapeMismatch { op: OP, .. }));
        assert!(shape, "{oblong:?}");

        let wide = 1usize << 31;
        for (blocks, members) in [
            ([block(1, 1, 0, 0)], wide),
            ([block(1, wide, 0, 0)], 1),
            ([block(wide, 1, 0, 0)], 1),
        ] {
            let error = refused(&blocks, members, 1 << 62, 1 << 62);
            assert!(
                matches!(error, DenseError::Unsupported { op: OP, .. }),
                "{error:?}"
            );
        }
    }
}
