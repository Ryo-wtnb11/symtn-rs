//! The inverses and left solves of square blocks on the device: cuBLAS's
//! batched LU (`getrfBatched`, then `getriBatched` or `getrsBatched`), one
//! call per distinct shape over every block and member. The submissions are
//! [`super::batched_blas`]'s.
//!
//! Why not the LU tenferro wraps: that is one cuSOLVER `getrf` per matrix and
//! one more call per solve, so its submissions grow with the members.

use super::batched_blas::{self, Addresses, Routine, Span};
use super::gemm::narrow;
use super::raw_session::{in_session, runtime_error};
use super::*;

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

/// One vendor call: the jobs `job .. job + count`, whose pivots start at
/// `pivot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LuCall {
    order: usize,
    nrhs: usize,
    count: usize,
    job: usize,
    pivot: usize,
}

/// The vendor calls of one batch of inverses or left solves, checked: every
/// extent and count fits the entry points, and the blocks of all members are
/// disjoint and inside their buffers.
#[derive(Debug)]
pub struct CudaLuPlan {
    /// The non-empty blocks with their places in the caller's list, those of
    /// one `(order, nrhs)` side by side. Job `i * members + m` is block `i` of
    /// member `m`.
    blocks: Vec<(usize, CudaLuBlock)>,
    members: usize,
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
    /// The calls for `blocks` of `members` members, which are `divisor_len`
    /// and `target_len` elements each. A block without entries, or without
    /// right-hand sides, is not solved.
    ///
    /// # Errors
    ///
    /// [`DenseError::Unsupported`] for an extent or a number of jobs of one
    /// call above `i32::MAX`, [`DenseError::OutOfBounds`] for a block outside
    /// its member or over another one, and
    /// [`DenseError::ElementCountOverflow`].
    pub fn new(
        blocks: &[CudaLuBlock],
        members: usize,
        divisor_len: usize,
        target_len: usize,
    ) -> Result<Self, DenseError> {
        let overflow = DenseError::ElementCountOverflow;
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
        for of_order in blocks.chunk_by(|(_, a), (_, b)| a.order == b.order) {
            let order = of_order[0].1.order;
            factors.push(call(order, order, of_order.len(), members, job, pivots)?);
            for alike in of_order.chunk_by(|(_, a), (_, b)| a.nrhs == b.nrhs) {
                let call = call(order, alike[0].1.nrhs, alike.len(), members, job, pivots)?;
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
                        format!("cuBLAS refused argument {} of a batched LU", -status),
                    ))
                }
            }
        }
        singular.sort_unstable();
        singular.dedup();
        Ok(singular)
    }

    fn jobs(&self) -> usize {
        self.blocks.len() * self.members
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
    for (field, value) in [("order", order), ("nrhs", nrhs), ("batch count", count)] {
        narrow(OP, field, value)?;
    }
    Ok(LuCall {
        order,
        nrhs,
        count,
        job,
        pivot,
    })
}

/// Solves `a x = b` for every block and member of `plan` by LU with partial
/// pivoting, into `target`, and returns every `(member, block)` whose `a` has
/// an exactly zero pivot, in that order: then `target` holds no result. With
/// `rhs` the right-hand sides lie as the solutions do, and `target` is all of
/// its copy; without, `b` is the identity and nothing outside the blocks is
/// written. `divisor` is not changed.
///
/// A non-finite entry goes through: cuBLAS reports no zero pivot for a NaN one.
/// That is observed on an A100; NVIDIA does not document it.
///
/// `scratch` holds [`CudaLuPlan::scratch_len`] elements or more, whose
/// contents are not read.
///
/// # Cost
///
/// One copy of the divisors, and one of the right-hand sides; one
/// factorization per distinct order; one inversion per distinct order or one
/// solve per distinct `(order, nrhs)`; one upload of two addresses per job;
/// one download of the statuses. None grows in number with the members. All of
/// it is submitted before the statuses are read, so a singular block costs the
/// whole batch. A block of any order takes these routines, which cuBLAS
/// intends for small ones.
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`], [`DenseError::OutOfBounds`] for a buffer
/// shorter than the plan needs, before any submission, and
/// [`DenseError::Backend`] for a foreign buffer or a failed call.
pub fn cuda_batched_lu<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    plan: &CudaLuPlan,
    divisor: &CudaDenseStorage,
    rhs: Option<&CudaDenseStorage>,
    scratch: &mut CudaDenseStorage,
    target: &mut CudaDenseStorage,
) -> Result<Vec<(usize, usize)>, DenseError> {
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
    let statuses = run::<D>(ctx, plan, divisor, rhs, scratch, target)?;
    plan.singular(&statuses)
}

/// Submits `plan` and downloads the statuses: one per job of the
/// factorizations, then for inverses one per job of the inversions.
fn run<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    plan: &CudaLuPlan,
    divisor: &CudaDenseStorage,
    rhs: Option<&CudaDenseStorage>,
    scratch: &mut CudaDenseStorage,
    target: &mut CudaDenseStorage,
) -> Result<Vec<i32>, DenseError> {
    let jobs = plan.jobs();
    let steps = if rhs.is_none() { 2 } else { 1 };
    let scratch_len = plan.scratch_len::<D>()?;
    let (statuses, table_bytes) = in_session(ctx, OP, |session| {
        let from = Span::<D>::read(session, divisor, plan.divisor_len)?;
        let scratch = Span::<D>::write(session, scratch, scratch_len)?;
        let target = Span::<D>::write(session, target, plan.target_len)?;
        let factors = scratch.at(0, plan.divisor_len)?;
        let pivots = scratch
            .at(plan.divisor_len, scratch_len - plan.divisor_len)?
            .integers();
        batched_blas::copy(session, factors, from)?;
        if let Some(rhs) = rhs {
            let rhs = Span::read(session, rhs, plan.target_len)?;
            batched_blas::copy(session, target, rhs)?;
        }
        // The jobs of `call` in one operand, member by member.
        let of_call = |call: &LuCall, stride: usize, offset: fn(&CudaLuBlock) -> usize| {
            let first = call.job / plan.members;
            plan.blocks[first..first + call.count / plan.members]
                .iter()
                .flat_map(move |(_, block)| {
                    (0..plan.members).map(move |member| member * stride + offset(block))
                })
        };
        let mut addresses = Addresses::new();
        let mut divisors = Vec::with_capacity(plan.factors.len());
        for call in &plan.factors {
            let offsets = of_call(call, plan.strides[0], |block| block.divisor_offset);
            let blocks = addresses.push(factors, [call.order; 2], offsets)?;
            divisors.push((call, blocks));
        }
        let mut results = Vec::with_capacity(plan.solves.len());
        for call in &plan.solves {
            let offsets = of_call(call, plan.strides[1], |block| block.target_offset);
            results.push(addresses.push(target, [call.order, call.nrhs], offsets)?);
        }
        let table_bytes = addresses.bytes();
        let table = addresses.upload(session)?;
        let statuses = session.alloc_output::<i32>(&[jobs * steps])?;
        let status = Span::tensor(session, &statuses, jobs * steps)?;
        let pivots_of = |call: &LuCall| pivots.at(call.pivot, call.order * call.count);
        for &(call, a) in &divisors {
            let routine = Routine::Getrf {
                a,
                pivots: pivots_of(call)?,
                status: status.at(call.job, call.count)?,
            };
            table.submit(session, routine)?;
        }
        let mut divisors = divisors.into_iter().peekable();
        for (call, &result) in plan.solves.iter().zip(&results) {
            // The factorization whose jobs hold this call's.
            while divisors
                .next_if(|(of, _)| of.job + of.count <= call.job)
                .is_some()
            {}
            let &(of, a) = divisors
                .peek()
                .ok_or_else(|| runtime_error(OP, "a solve without a factorization".into()))?;
            let a = a.part(call.job - of.job, call.count);
            let pivots = pivots_of(call)?;
            let routine = match rhs {
                Some(_) => Routine::Getrs {
                    a,
                    pivots,
                    b: result,
                },
                None => Routine::Getri {
                    a,
                    pivots,
                    x: result,
                    status: status.at(jobs + call.job, call.count)?,
                },
            };
            table.submit(session, routine)?;
        }
        let statuses = session.download_tensor::<i32>(&statuses, OP)?;
        Ok((statuses.host_data()?.to_vec(), table_bytes))
    })?;
    record(|stats| {
        stats.device_allocs += 1;
        stats.copy_calls += 1 + rhs.is_some() as u64;
        stats.solver_calls += (plan.factors.len() + plan.solves.len()) as u64;
    });
    record_h2d(table_bytes);
    record_d2h(size_of_val(&statuses[..]));
    if statuses.len() != jobs * steps {
        return Err(cuda_error(OP, "the batched LU returned too few statuses"));
    }
    Ok(statuses)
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
        };
        for m in [1, 5] {
            let plan = CudaLuPlan::new(&blocks, m, 22, 18).unwrap();
            let order: Vec<_> = plan.blocks.iter().map(|&(index, _)| index).collect();
            assert_eq!(order, [1, 2, 0, 3]);
            let factors = [call(1, 1, m, 0, 0), call(2, 2, 3 * m, m, m)];
            assert_eq!(plan.factors, factors);
            let solves = [
                call(1, 4, m, 0, 0),
                call(2, 1, m, m, m),
                call(2, 3, 2 * m, 2 * m, 3 * m),
            ];
            assert_eq!(plan.solves, solves);
            // 22 divisor elements and 7 pivots a member, two pivots an f64.
            let scratch = 22 * m + (7 * m).div_ceil(2);
            assert_eq!(plan.scratch_len::<f64>(), Ok(scratch));
        }
        let none = CudaLuPlan::new(&blocks, 0, 22, 18).unwrap();
        assert_eq!((none.factors.len(), none.scratch_len::<f64>()), (0, Ok(0)));
    }

    #[test]
    fn statuses_name_the_members_and_blocks() {
        // The jobs are members 0, 1, 2 of block 1, then those of block 0.
        let blocks = [block(2, 2, 0, 0), block(1, 1, 4, 4)];
        let plan = CudaLuPlan::new(&blocks, 3, 5, 5).unwrap();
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
            CudaLuPlan::new(blocks, members, divisor_len, target_len).unwrap_err()
        };
        let one = block(2, 2, 0, 0);
        assert_eq!(refused(&[one], 1, 3, 4), DenseError::OutOfBounds);
        assert_eq!(refused(&[one], 1, 4, 3), DenseError::OutOfBounds);
        let over_divisor = [one, block(2, 2, 3, 4)];
        assert_eq!(refused(&over_divisor, 1, 8, 8), DenseError::OutOfBounds);
        let over_target = [one, block(2, 2, 4, 3)];
        assert_eq!(refused(&over_target, 1, 8, 8), DenseError::OutOfBounds);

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
