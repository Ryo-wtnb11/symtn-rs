//! The GEMMs of one device contraction core step: every job of a
//! [`FusionBlockContractPlan`] that the grouped kernel runs fast in one
//! grouped launch, and each other job as its own cuBLAS GEMM
//! ([`CudaGroupedGemmCosts`] decides).
//!
//! Reference: TensorKit#611 (`ext/TensorKitCUDAExt/mul.jl` @f5ef424,
//! `GroupedGemmPlan`) caches a plan per structure, sends jobs with
//! `m·n·k ≥ threshold` to individual `cublasGemmEx` and the rest to one
//! grouped call. This is that split with a symtn grouped kernel in place of
//! cuBLAS's real-only grouped GEMM, so complex payloads, per-job coefficients
//! and the member axis share the launch. The split's variable is the
//! kernel's serial panel count instead of `m·n·k`, which the A100 fit showed
//! does not predict what a job adds to the launch. QSpace has no device path.
//!
//! The prepared state (the uploaded job table and the individual job list)
//! is derived from the plan's jobs, the payload dtype and the device. Eager
//! calls and member replays keep it in the engine's [`CudaCoreGemmTables`],
//! keyed by exactly that content.

use core::any::TypeId;
use std::sync::Arc;

use symtn_dense::cost::CudaGroupedGemmCosts;
use symtn_dense::{
    cuda_gemm_region_batched_into, cuda_gemm_region_with_ops_into, cuda_grouped_gemm_launch,
    grouped_coefficient, CudaDenseContext, CudaDenseStorage, CudaGemmJob, CudaGemmMembers,
    CudaGemmOperands, CudaGemmTable, CudaGemmTableError, CudaGemmTableHost, CudaRegionBeta,
    CudaScalar, DenseError, MatrixOp,
};

use crate::fusion_replay::{FusionBlockContractPlan, Rank2GemmBatchJob};
use crate::{OperationError, RecouplingCoefficientAction};

/// The device state of one plan's core GEMMs on one engine and dtype: the
/// grouped launch's job table (`None` when every job is individual or the
/// plan has no job), the plan indices of the individual jobs, and the extent
/// every job together needs from each operand per member.
struct PreparedCoreGemm {
    table: Option<CudaGemmTable>,
    individual: Vec<usize>,
    /// `[lhs, rhs, dst]`: one past the largest position any job touches.
    extents: [usize; 3],
}

fn table_error(error: CudaGemmTableError) -> OperationError {
    OperationError::Dense(DenseError::Unsupported {
        op: "cuda_core_gemm",
        message: format!("the plan's GEMM jobs have no device table: {error:?}"),
    })
}

fn unsupported(message: &str) -> OperationError {
    OperationError::Dense(DenseError::Unsupported {
        op: "cuda_core_gemm",
        message: message.to_string(),
    })
}

/// One past the last element of the compact `rows × cols` block at `offset`;
/// 0 for an empty block, which is never read or written.
fn block_end(offset: usize, rows: usize, cols: usize) -> Result<usize, OperationError> {
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    rows.checked_mul(cols)
        .and_then(|len| len.checked_add(offset))
        .ok_or(OperationError::ElementCountOverflow)
}

/// The cost model of payload `D` on the context's device: the sm_80 entry,
/// which other device classes use too until measured. Read when a plan is
/// prepared and fixed with it: it depends only on the dtype and the device,
/// both already in the key.
pub(crate) fn grouped_gemm_costs<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
) -> CudaGroupedGemmCosts {
    #[cfg(any(test, feature = "testing"))]
    if let Some(costs) = grouped_gemm_costs_override(ctx.engine_mut()) {
        return costs;
    }
    #[cfg(not(any(test, feature = "testing")))]
    let _ = ctx;
    CudaGroupedGemmCosts::SM80[D::OPERAND_SLOT]
}

/// Constants an engine uses in place of [`CudaGroupedGemmCosts::SM80`].
#[cfg(any(test, feature = "testing"))]
struct GroupedGemmCostsOverride(CudaGroupedGemmCosts);

#[cfg(any(test, feature = "testing"))]
fn grouped_gemm_costs_override(
    engine: &mut dyn symtn_dense::Engine,
) -> Option<CudaGroupedGemmCosts> {
    let kept = symtn_dense::engine_slot::checkout::<GroupedGemmCostsOverride>(engine)?;
    let costs = kept.0;
    symtn_dense::engine_slot::checkin(engine, kept, |_| 0);
    Some(costs)
}

/// Makes plans that `engine` prepares from now on split their core GEMMs
/// with `costs`, and tree transforms price their buffered recoupling GEMMs
/// with its vendor terms (`None`: the device's own constants), so a test or a
/// measurement can force every job the kernel can take grouped
/// ([`CudaGroupedGemmCosts::ALL_GROUPED`]; a coefficient with an imaginary
/// part is always individual), every job individual
/// ([`CudaGroupedGemmCosts::ALL_INDIVIDUAL`]), or a chosen split. What the engine already
/// prepared keeps its split; use a fresh engine. The override lives in the
/// engine's extension store, so clearing that store (`scratch::trim`)
/// removes it.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn set_cuda_grouped_gemm_costs(
    engine: &mut dyn symtn_dense::Engine,
    costs: Option<CudaGroupedGemmCosts>,
) {
    let _ = symtn_dense::engine_slot::checkout::<GroupedGemmCostsOverride>(engine);
    if let Some(costs) = costs {
        symtn_dense::engine_slot::checkin(engine, GroupedGemmCostsOverride(costs), |_| 0);
    }
}

impl PreparedCoreGemm {
    /// Splits `plan`'s jobs by the device's cost model for `D` (one decision
    /// for the whole step, `CudaGroupedGemmCosts::individual_jobs`), encodes the
    /// grouped ones and uploads their table (one transfer, none when every
    /// job is individual).
    ///
    /// The plan's compile proved its jobs' destination ranges disjoint (the
    /// grouped path sorts and checks them, the canonical path tiles the
    /// destination with them), which is the obligation the grouped launch
    /// relies on.
    fn prepare<D, C>(
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
    ) -> Result<Self, OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C>,
        C: Copy + PartialEq + num_traits::One,
    {
        let ops = plan.matrix_ops();
        if ops.contains(&MatrixOp::Transpose) {
            return Err(unsupported(
                "the CUDA core GEMMs support only identity and adjoint operands",
            ));
        }
        let jobs = plan.direct_batch();
        let coefficients = plan.direct_batch_alphas();
        if jobs.len() != coefficients.len() {
            return Err(OperationError::Internal {
                message: "storage-direct plan has misaligned GEMM coefficients",
            });
        }
        let costs = grouped_gemm_costs::<D>(ctx);
        let lane_bits = if std::mem::size_of::<D>() == if D::IS_COMPLEX { 8 } else { 4 } {
            32
        } else {
            64
        };
        let mut extents = [0usize; 3];
        // Jobs the kernel can take, with their coefficient bits; every other
        // non-empty job is individual regardless of the split.
        let mut candidates = Vec::new();
        let mut individual = Vec::new();
        for (index, (job, &coefficient)) in jobs.iter().zip(coefficients).enumerate() {
            let Rank2GemmBatchJob {
                rows,
                contracted,
                cols,
                ..
            } = *job;
            for (extent, end) in extents.iter_mut().zip([
                block_end(job.lhs_offset, rows, contracted)?,
                block_end(job.rhs_offset, contracted, cols)?,
                block_end(job.dst_offset, rows, cols)?,
            ]) {
                *extent = (*extent).max(end);
            }
            if rows == 0 || cols == 0 {
                continue;
            }
            // A coefficient with an imaginary part (a complex payload with a
            // complex structural coefficient) needs the full complex multiply
            // of the per-job GEMM; the grouped kernel scales by a real lane.
            let coefficient_bits = if coefficient == C::one() {
                Some(None)
            } else {
                grouped_coefficient(D::coefficient_as_data(coefficient).bit_pattern(), lane_bits)
                    .map(Some)
            };
            match coefficient_bits {
                Some(coefficient_bits) => candidates.push((index, coefficient_bits)),
                None => individual.push(index),
            }
        }
        // The step's split, decided once for the whole launch.
        let shapes: Vec<[usize; 3]> = candidates
            .iter()
            .map(|&(index, _)| [jobs[index].rows, jobs[index].contracted, jobs[index].cols])
            .collect();
        let mut grouped = Vec::new();
        for (&(index, coefficient_bits), alone) in
            candidates.iter().zip(costs.individual_jobs(&shapes))
        {
            if alone {
                individual.push(index);
            } else {
                grouped.push(CudaGemmJob {
                    job: jobs[index],
                    coefficient_bits,
                });
            }
        }
        // Plan order for the individual GEMMs: the submission sequence is a
        // pure function of the plan.
        individual.sort_unstable();
        // The table in the order the split priced the launch: longest panel
        // chain first, so its blocks, dispatched in index order, start the
        // long chains in the first wave. Stable, so a pure function of the
        // plan. Values are unchanged: every output element is one thread's
        // fixed-order sum, whichever block runs first.
        grouped.sort_by_key(|job| std::cmp::Reverse(job.job.contracted.max(1).div_ceil(16)));
        let host = CudaGemmTableHost::build(ops, D::IS_COMPLEX, &grouped).map_err(table_error)?;
        let table = CudaGemmTable::upload(ctx, &host).map_err(OperationError::Dense)?;
        Ok(Self {
            table,
            individual,
            extents,
        })
    }

    /// Device bytes the prepared state holds (its job table).
    fn device_bytes(&self) -> usize {
        self.table.as_ref().map_or(0, CudaGemmTable::device_bytes)
    }

    /// Host bytes the prepared state holds beside its device table.
    fn host_bytes(&self) -> usize {
        self.individual
            .capacity()
            .saturating_mul(std::mem::size_of::<usize>())
    }

    /// `dst = α·coef·op(lhs)·op(rhs) + β·dst` over every block a job of
    /// `plan` writes, for each of `members` members (`None`: one), on the
    /// context's stream: one grouped launch for the grouped jobs, then one
    /// cuBLAS GEMM per individual job in plan order. Writes are disjoint, so
    /// the order only fixes the submission sequence. `β = 0` never reads the
    /// destination; `α = 0` writes `β·dst` without reading the operands.
    /// Blocks no job writes are the caller's.
    ///
    /// `plan` must be the plan this state was prepared from. Every check
    /// runs before the first submission: the operand lengths against every
    /// job's extent at every member, and, for members, identity operand ops
    /// (the member route of an individual job is a strided-batched GEMM over
    /// untransposed operands).
    #[allow(clippy::too_many_arguments)]
    fn execute<D, C>(
        &self,
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
        dst: &mut CudaDenseStorage,
        lhs: &CudaDenseStorage,
        rhs: &CudaDenseStorage,
        members: Option<CudaGemmMembers>,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C>,
        C: Copy + PartialEq + num_traits::One,
    {
        let ops = plan.matrix_ops();
        let CudaGemmMembers { count, strides } = members.unwrap_or(CudaGemmMembers {
            count: 1,
            strides: [0; 3],
        });
        if members.is_some() && ops != [MatrixOp::Identity; 2] {
            return Err(unsupported(
                "stacked CUDA GEMM requires identity operand orientations",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        for (storage, extent, stride) in [
            (lhs, self.extents[0], strides[0]),
            (rhs, self.extents[1], strides[1]),
            (&*dst, self.extents[2], strides[2]),
        ] {
            if extent == 0 {
                continue;
            }
            let expected = (count - 1)
                .checked_mul(stride)
                .and_then(|span| span.checked_add(extent))
                .ok_or(OperationError::ElementCountOverflow)?;
            if storage.len() < expected {
                return Err(OperationError::ElementCountMismatch {
                    expected,
                    actual: storage.len(),
                });
            }
        }
        if let Some(table) = &self.table {
            let region_beta = if beta == D::ZERO {
                CudaRegionBeta::Overwrite
            } else if beta == D::ONE {
                CudaRegionBeta::Accumulate
            } else {
                CudaRegionBeta::Scale(beta)
            };
            cuda_grouped_gemm_launch::<D>(
                ctx,
                table,
                CudaGemmOperands {
                    lhs,
                    rhs,
                    dst: &mut *dst,
                    members,
                },
                alpha,
                region_beta,
            )
            .map_err(OperationError::Dense)?;
        }
        let jobs = plan.direct_batch();
        let coefficients = plan.direct_batch_alphas();
        for &index in &self.individual {
            let (job, coefficient) = match (jobs.get(index), coefficients.get(index)) {
                (Some(job), Some(&coefficient)) => (job, coefficient),
                _ => {
                    return Err(OperationError::Internal {
                        message: "prepared core GEMMs do not belong to this plan",
                    })
                }
            };
            let job_alpha = if coefficient == C::one() {
                alpha
            } else {
                alpha.scale_by_coefficient(coefficient)
            };
            match members {
                None => cuda_gemm_region_with_ops_into::<D>(
                    ctx,
                    dst,
                    job.dst_offset,
                    lhs,
                    job.lhs_offset,
                    rhs,
                    job.rhs_offset,
                    job.rows,
                    job.contracted,
                    job.cols,
                    ops[0],
                    ops[1],
                    job_alpha,
                    beta,
                ),
                Some(_) => cuda_gemm_region_batched_into::<D>(
                    ctx,
                    dst,
                    job.dst_offset,
                    strides[2],
                    lhs,
                    job.lhs_offset,
                    strides[0],
                    rhs,
                    job.rhs_offset,
                    strides[1],
                    job.rows,
                    job.contracted,
                    job.cols,
                    count,
                    job_alpha,
                    beta,
                ),
            }
            .map_err(OperationError::Dense)?;
        }
        Ok(())
    }
}

/// Default budget of what an engine's core GEMM cache retains: 4 MiB of
/// device tables and host keys together, about 20,000 jobs. A state larger
/// than the budget is still prepared; the budget bounds what is retained for
/// other steps.
pub const DEFAULT_CORE_GEMM_BUDGET_BYTES: usize = 4 * 1024 * 1024;

/// Entries a [`CudaCoreGemmTables`] keeps, whatever the byte budget allows.
const CORE_GEMM_ENTRIES: usize = 256;

/// Words per job of a content key: the six job fields and the coefficient's
/// payload bits.
type JobKey = [u64; 8];

/// One job of `plan` as key words: its offsets and shape, and its
/// coefficient as payload `D` (the bits the table and the per-job GEMM are
/// built from).
fn job_keys<'p, D, C>(plan: &'p FusionBlockContractPlan<C>) -> impl Iterator<Item = JobKey> + 'p
where
    D: CudaScalar + RecouplingCoefficientAction<C>,
    C: Copy + PartialEq + num_traits::One,
{
    plan.direct_batch()
        .iter()
        .zip(plan.direct_batch_alphas())
        .map(|(job, &coefficient)| {
            let [re, im] = D::coefficient_as_data(coefficient).bit_pattern();
            [
                job.dst_offset as u64,
                job.lhs_offset as u64,
                job.rhs_offset as u64,
                job.rows as u64,
                job.contracted as u64,
                job.cols as u64,
                re,
                im,
            ]
        })
}

/// A shared handle to one step's prepared core GEMMs: the job table and the
/// individual job list, for the plan, payload dtype and engine it was
/// prepared from. A prepared member workspace keeps one, so its warm replays
/// never consult, re-split or re-upload through the engine's bounded cache,
/// whatever evicts there.
///
/// Its bytes are charged once. [`CudaCoreGemmTables`] charges them while it
/// holds the same state; [`Self::retained_bytes`] reports them only when this
/// handle is the last holder (the cache evicted it).
#[doc(hidden)]
#[derive(Clone)]
pub struct CudaCoreGemmHandle(Arc<PreparedCoreGemm>);

impl CudaCoreGemmHandle {
    /// `dst = α·coef·op(lhs)·op(rhs) + β·dst` over every block a job of
    /// `plan` writes, for each of `members` members (`None`: one), on the
    /// context's stream: one grouped launch for the grouped jobs, then one
    /// cuBLAS GEMM per individual job in plan order. `β = 0` never reads the
    /// destination; `α = 0` writes `β·dst` without reading the operands.
    /// Blocks no job writes are the caller's. Every check (operand lengths
    /// against every job's extent at every member, identity ops for members)
    /// runs before the first submission. `plan` must be the plan this state
    /// was prepared from.
    #[allow(clippy::too_many_arguments)]
    pub fn execute<D, C>(
        &self,
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
        dst: &mut CudaDenseStorage,
        lhs: &CudaDenseStorage,
        rhs: &CudaDenseStorage,
        members: Option<CudaGemmMembers>,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C>,
        C: Copy + PartialEq + num_traits::One,
    {
        self.0
            .execute(ctx, plan, dst, lhs, rhs, members, alpha, beta)
    }

    /// Device and host bytes this handle alone keeps alive: the state's bytes
    /// when no cache entry holds it any longer, else 0 (the cache charges
    /// them).
    pub fn retained_bytes(&self) -> usize {
        if Arc::strong_count(&self.0) == 1 {
            self.0.device_bytes().saturating_add(self.0.host_bytes())
        } else {
            0
        }
    }
}

/// One held state and the complete content it is a function of.
struct CoreGemmEntry {
    hash: u64,
    scalar: TypeId,
    context: u64,
    ops: [MatrixOp; 2],
    jobs: Vec<JobKey>,
    prepared: Arc<PreparedCoreGemm>,
}

impl CoreGemmEntry {
    fn host_bytes(&self) -> usize {
        self.jobs
            .capacity()
            .saturating_mul(std::mem::size_of::<JobKey>())
            .saturating_add(self.prepared.host_bytes())
    }

    fn device_bytes(&self) -> usize {
        self.prepared.device_bytes()
    }
}

/// The prepared core GEMMs an engine keeps between calls, shared by eager
/// calls and member replays, keyed by **content**: the payload dtype, the
/// engine, the operand ops, and every job's offsets, shape and coefficient
/// bits, which is everything a table and its route split are computed from
/// (the cost constants are the device's, fixed per engine).
///
/// Why content and not plan identity: an eager contraction compiles its
/// canonical core plan afresh on every call (it is `O(jobs)` and keeps no
/// lock), so no two calls share a plan object. The key costs the same
/// `O(jobs)` per call, hashed without allocating; only a miss copies it.
/// Bounded by [`DEFAULT_CORE_GEMM_BUDGET_BYTES`] of device tables and host
/// keys together, and 256 entries, least recently used first out.
#[derive(Default)]
pub struct CudaCoreGemmTables {
    entries: Vec<CoreGemmEntry>,
    device_bytes: usize,
    entry_host_bytes: usize,
}

impl CudaCoreGemmTables {
    /// Device bytes the held job tables occupy.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// Host bytes the held entries keep beside their tables: their keys and
    /// individual job lists, and the entry list itself.
    pub fn host_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_mul(std::mem::size_of::<CoreGemmEntry>())
            .saturating_add(self.entry_host_bytes)
    }

    /// Prepared core GEMM states currently held.
    pub fn prepared_plans(&self) -> usize {
        self.entries.len()
    }

    /// The state this cache holds for `plan`'s content, `D` and the context's
    /// engine, prepared (and its table uploaded) on the first request and
    /// shared with every later one.
    pub fn prepare<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
    ) -> Result<CudaCoreGemmHandle, OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + 'static,
        C: Copy + PartialEq + num_traits::One,
    {
        use std::hash::{Hash, Hasher};
        let scalar = TypeId::of::<D>();
        let context = ctx.identity();
        let ops = plan.matrix_ops();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (scalar, context, ops).hash(&mut hasher);
        for job in job_keys::<D, C>(plan) {
            job.hash(&mut hasher);
        }
        let hash = hasher.finish();
        let found = self.entries.iter().position(|entry| {
            entry.hash == hash
                && entry.scalar == scalar
                && entry.context == context
                && entry.ops == ops
                && entry.jobs.iter().copied().eq(job_keys::<D, C>(plan))
        });
        if let Some(index) = found {
            let entry = self.entries.remove(index);
            let handle = CudaCoreGemmHandle(Arc::clone(&entry.prepared));
            self.entries.push(entry);
            return Ok(handle);
        }
        let entry = CoreGemmEntry {
            hash,
            scalar,
            context,
            ops,
            jobs: job_keys::<D, C>(plan).collect(),
            prepared: Arc::new(PreparedCoreGemm::prepare::<D, C>(ctx, plan)?),
        };
        let handle = CudaCoreGemmHandle(Arc::clone(&entry.prepared));
        self.device_bytes = self.device_bytes.saturating_add(entry.device_bytes());
        self.entry_host_bytes = self.entry_host_bytes.saturating_add(entry.host_bytes());
        self.entries.push(entry);
        // The new entry is never evicted: the budget bounds reuse, and
        // dropping the state under replay would only re-upload it.
        while self.entries.len() > 1
            && (self.entries.len() > CORE_GEMM_ENTRIES
                || self.device_bytes.saturating_add(self.host_bytes())
                    > DEFAULT_CORE_GEMM_BUDGET_BYTES)
        {
            let evicted = self.entries.remove(0);
            self.device_bytes = self.device_bytes.saturating_sub(evicted.device_bytes());
            self.entry_host_bytes = self.entry_host_bytes.saturating_sub(evicted.host_bytes());
        }
        Ok(handle)
    }

    /// [`CudaCoreGemmHandle::execute`] with the state [`Self::prepare`]
    /// returns for `plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
        dst: &mut CudaDenseStorage,
        lhs: &CudaDenseStorage,
        rhs: &CudaDenseStorage,
        members: Option<CudaGemmMembers>,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + 'static,
        C: Copy + PartialEq + num_traits::One,
    {
        self.prepare::<D, C>(ctx, plan)?
            .execute(ctx, plan, dst, lhs, rhs, members, alpha, beta)
    }
}
