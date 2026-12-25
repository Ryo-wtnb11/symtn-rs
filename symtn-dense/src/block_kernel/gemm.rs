//! The native block GEMM kernel: a batch of disjoint column-major GEMMs, one
//! tcontract `Plan` per distinct geometry, run on the shared lane driver.
//!
//! TensorKit (`mul!` per matched sector) and QSpace (`contractDATA_group`)
//! set up each block GEMM per call. A tcontract plan is immutable data of its
//! geometry alone, so the kernel keeps each in the process-global
//! [`StructureCacheKind::GemmPlans`] cache: a repeated geometry, in this call
//! or a later one, reuses the prepared plan.

use std::any::Any;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use symtn_core::{
    ErasedStructureCacheControl, StructureCache, StructureCacheInfo, StructureCacheKind,
};
use tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem, Scalar};
use tcontract::{FaerLimit, OutputContract, Plan, PlanConfig, SliceAccumulationSource};
use tcontract_exec::{BatchQuery, Exec};
use tenferro_cpu::CpuEngine;

use super::driver::{self, BlockOp, Entry, LaneMembers, OpKind};
use super::lane_gemm::LaneGemm;
use crate::cost::{self, Grant};
use crate::executor::strided_batch_run_len;
use crate::fresh::{split_fresh_segments, split_single_fresh_segment, FreshParts};
use crate::lanes::{self, recycle, Cut, GrantKey, LaneTables, Split, SplitTables, Work};
use crate::tenferro_adapter::{
    grouped_error, grouped_lens, grouped_operand_lens, grouped_validate_jobs, tenferro_error,
};
use crate::{DenseError, DenseGemmBatchJob, DenseView, DenseViewMut, MatrixOp};

/// Everything a plan depends on besides the scalar type, which a call fixes:
/// logical extents, the effective strides of A, B and D, and conjugation.
/// Transposition lives only in the strides, because tcontract operands carry
/// only Identity or Conjugate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Geometry {
    pub(crate) mkn: [usize; 3],
    pub(crate) strides: [[isize; 2]; 3],
    pub(crate) conj: [bool; 2],
    serial: bool,
}

impl Geometry {
    /// The existing op lowering: A is `[1, m]` (Identity) or `[k, 1]`, B is
    /// `[1, k]` or `[n, 1]`, D is `[1, m]`; only Adjoint conjugates. A zero
    /// extent strides as one, as the dependency's compact layouts do.
    pub(crate) fn new(job: &DenseGemmBatchJob, ops: [MatrixOp; 2]) -> Result<Self, DenseError> {
        let stride = |extent: usize| {
            isize::try_from(extent.max(1)).map_err(|_| DenseError::ElementCountOverflow)
        };
        let (m, k, n) = (
            stride(job.rows)?,
            stride(job.contracted)?,
            stride(job.cols)?,
        );
        let a = match ops[0] {
            MatrixOp::Identity => [1, m],
            MatrixOp::Transpose | MatrixOp::Adjoint => [k, 1],
        };
        let b = match ops[1] {
            MatrixOp::Identity => [1, k],
            MatrixOp::Transpose | MatrixOp::Adjoint => [n, 1],
        };
        Ok(Self {
            mkn: [job.rows, job.contracted, job.cols],
            strides: [a, b, [1, m]],
            conj: ops.map(|op| op == MatrixOp::Adjoint),
            serial: false,
        })
    }

    /// This product on a serial engine if `serial`: `c64` then stays with faer
    /// at every volume, where tcontract's default gives products above `2^17`
    /// multiply-adds to its packed driver, which is meant for threads to
    /// share. tenferro's own contractions lift that bound by the thread budget
    /// of their token; here the engine's thread count decides, so a one-thread
    /// lane of a wider engine keeps the default.
    pub(crate) fn on_serial_engine(self, serial: bool) -> Self {
        Self { serial, ..self }
    }

    pub(crate) fn plan<T: Scalar>(&self, axis: MemberAxis) -> tcontract::Result<Plan<T>> {
        let mut config = PlanConfig::default();
        if self.serial {
            config.faer_limit = FaerLimit::NONE;
        }
        Plan::from_problem(self.problem::<T>(axis)?, &config)
    }

    /// The job's column-major GEMM problem, repeated over the members of
    /// `axis`: the one every provider's plan for this geometry is built from.
    fn problem<T: Scalar>(&self, axis: MemberAxis) -> tcontract::Result<Problem> {
        let [m, k, n] = self.mkn;
        // One member has no batch axis, so its plan is the plain product's.
        let rank = if axis.count == 1 { 2 } else { 3 };
        let spec = |rows: usize, cols: usize, role: usize, conj: bool| {
            let op = if conj { Op::Conjugate } else { Op::Identity };
            let [row, col] = self.strides[role];
            let (dims, strides) = ([rows, cols, axis.count], [row, col, axis.steps[role]]);
            LayoutSpec::new(&dims[..rank], &strides[..rank], 0)
                .map(|layout| OperandSpec::new(layout).with_op(op))
        };
        Problem::from_labels(
            T::STORAGE,
            spec(m, k, 0, self.conj[0])?,
            spec(k, n, 1, self.conj[1])?,
            CSpec::Output(Op::Identity),
            spec(m, n, 2, false)?,
            &Labels::new(&[0, 1, 3][..rank], &[1, 2, 3][..rank], &[0, 2, 3][..rank]),
        )
    }
}

/// The members one plan covers: `count` of them, `steps` elements apart in
/// A, B and D. One member steps nowhere, so its steps are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MemberAxis {
    count: usize,
    steps: [isize; 3],
}

impl MemberAxis {
    pub(crate) const ONE: Self = Self {
        count: 1,
        steps: [0; 3],
    };

    /// `count` members at the `[dst, lhs, rhs]` strides `strides`.
    pub(crate) fn new(count: usize, strides: [usize; 3]) -> Result<Self, DenseError> {
        if count == 1 {
            return Ok(Self::ONE);
        }
        let step = |stride| isize::try_from(stride).map_err(|_| DenseError::ElementCountOverflow);
        let [dst, lhs, rhs] = strides;
        Ok(Self {
            count,
            steps: [step(lhs)?, step(rhs)?, step(dst)?],
        })
    }
}

/// The complete key of a cached plan: a plan is a pure function of its
/// problem and config, and the labels, the in-place accumulation mode and
/// the config of a geometry are fixed by [`Geometry::plan`], so the scalar
/// type, the geometry and the member axis determine it. The provider is a build choice and
/// the hardware model is fixed for the process, so neither varies within one
/// cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GemmPlanKey {
    dtype: DType,
    geometry: Geometry,
    axis: MemberAxis,
}

pub(crate) type ErasedPlan = dyn Any + Send + Sync;

pub(crate) type GemmPlanCache = StructureCache<GemmPlanKey, ErasedPlan>;

/// quick_cache node and the entry's `Arc` control, per entry (as the
/// completed-transformer cache charges).
pub(crate) const ENTRY_OVERHEAD_BYTES: usize = 10 * core::mem::size_of::<usize>();

/// The bytes charged for one cached plan: what the plan keeps alive (its
/// inline size and every heap allocation it owns, as tcontract counts them
/// once at build), the key and the entry overhead. Saturates.
pub(crate) fn charge<T: Scalar>(plan: &Plan<T>) -> u64 {
    [core::mem::size_of::<GemmPlanKey>(), ENTRY_OVERHEAD_BYTES]
        .into_iter()
        .fold(plan.retained_bytes() as u64, |total, bytes| {
            total.saturating_add(bytes as u64)
        })
}

struct GemmPlansControl;

impl ErasedStructureCacheControl for GemmPlansControl {
    fn info(&self) -> StructureCacheInfo {
        gemm_plans().info()
    }

    fn clear(&self) {
        ErasedStructureCacheControl::clear(gemm_plans())
    }

    fn set_byte_budget(&self, bytes: u64) {
        ErasedStructureCacheControl::set_byte_budget(gemm_plans(), bytes)
    }
}

/// The process-global geometry-plan cache, registered with `symtn-core`'s
/// structure-cache registry on first use.
fn gemm_plans() -> &'static GemmPlanCache {
    static CACHE: OnceLock<GemmPlanCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        // Refused only if another crate claimed the slot first. Then
        // `symtn::cache::clear` cannot reach this cache, so it admits
        // nothing: every geometry builds per call, with identical results.
        let budget =
            symtn_core::register_structure_cache(StructureCacheKind::GemmPlans, &GemmPlansControl)
                .unwrap_or(0);
        StructureCache::new(StructureCacheKind::GemmPlans, budget)
    })
}

/// The plan of `geometry` over `axis` at scalar type `T` from `cache`, built and offered
/// for admission on a miss. A rejected or unadmitted build is returned
/// uncached, so a budget of zero builds per lookup with the same plan.
///
/// Why single-flight here, unlike the transformer caches: a plan build is
/// index analysis on the calling thread and runs no engine region, so a
/// thread waiting on another's build cannot be holding work that build
/// needs.
pub(crate) fn cached_plan<T: Scalar>(
    cache: &GemmPlanCache,
    geometry: Geometry,
    axis: MemberAxis,
) -> tcontract::Result<Arc<Plan<T>>> {
    let key = GemmPlanKey {
        dtype: T::STORAGE,
        geometry,
        axis,
    };
    let epoch = symtn_core::core_reset_epoch();
    let plan = cache.get_or_try_build(&key, epoch, || {
        let plan = geometry.plan::<T>(axis)?;
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::GemmPlanBuild, 1);
        let bytes = charge(&plan);
        let plan: Arc<ErasedPlan> = Arc::new(plan);
        Ok::<_, tcontract::Error>((plan, bytes))
    })?;
    Ok(plan
        .downcast::<Plan<T>>()
        .unwrap_or_else(|_| unreachable!("the key's dtype fixes the plan type")))
}

/// The plan of `geometry` at scalar type `T` from the process-global
/// geometry-plan cache, type-erased for a caller whose jobs are not generic
/// over the scalar.
pub(crate) fn erased_plan<T: Scalar>(geometry: Geometry) -> Result<Arc<ErasedPlan>, DenseError> {
    let plan = cached_plan::<T>(gemm_plans(), geometry, MemberAxis::ONE)
        .map_err(|err| grouped_error(format!("plan: {err}")))?;
    #[cfg(test)]
    if plan.report().algorithm == tcontract::Algorithm::Packed {
        crate::probe::add(crate::probe::Event::FactorPlanPacked, 1);
    }
    Ok(plan)
}

/// `d = alpha a b` (each operand as `plan`'s geometry lays it out,
/// conjugated as it records) on `exec`; `plan` came from [`erased_plan`] at
/// `T`. No prior value of `d` is read.
pub(crate) fn execute_erased<T: Scalar + Default>(
    plan: &ErasedPlan,
    exec: &mut Exec<'_>,
    alpha: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) -> Result<(), DenseError> {
    let plan = plan
        .downcast_ref::<Plan<T>>()
        .unwrap_or_else(|| unreachable!("the caller resolved the plan at this scalar"));
    plan.execute_slices_accum(
        exec,
        alpha,
        (a, 0),
        (b, 0),
        T::default(),
        SliceAccumulationSource::Absent,
        (d, 0),
    )
    .map_err(|err| grouped_error(err.to_string()))
}

/// A job's weighted work: `m k n` multiply-adds, four times that for a
/// complex scalar.
pub(crate) fn work<T: Scalar>(job: &DenseGemmBatchJob) -> f64 {
    let complex = if T::IS_COMPLEX { 4.0 } else { 1.0 };
    job.rows as f64 * job.contracted as f64 * job.cols as f64 * complex
}

/// The width `plan` takes on a lane of `budget` slots of `exec` for a call
/// of `alpha` into an `output` destination: tcontract's own answer
/// ([`Plan::execution_width`]), from the plan's own estimate and batch
/// decision. Where the route decides no width from the plan (an inner
/// product, an output-only pass) the lane is reserved, as tcontract asks of
/// a scheduler; so is a forced strategy the plan cannot honour, which the
/// placement never prices (it searches only under Auto) and the call itself
/// reports.
pub(crate) fn grant<T: Scalar + Default>(
    plan: &Plan<T>,
    exec: &Exec<'_>,
    budget: usize,
    alpha: T,
    output: OutputContract,
) -> usize {
    match plan.execution_width(exec, budget, alpha, output) {
        Ok(Some(width)) => width.get(),
        Ok(None) | Err(_) => budget,
    }
}

/// What [`grant`] depends on besides the context: the plan (its scalar and
/// geometry, the geometry a function of the extents and the call's ops),
/// whether `alpha` is zero and the output contract.
fn grant_key<T: Scalar + Default>(
    job: &DenseGemmBatchJob,
    ops: [MatrixOp; 2],
    alpha: T,
    output: OutputContract,
) -> GrantKey {
    let op = |op: MatrixOp| match op {
        MatrixOp::Identity => 0,
        MatrixOp::Transpose => 1,
        MatrixOp::Adjoint => 2,
    };
    let dtype = match T::STORAGE {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::C32 => 2,
        _ => 3,
    };
    let tag = dtype
        | op(ops[0]) << 2
        | op(ops[1]) << 4
        | u64::from(alpha == T::default()) << 6
        | u64::from(output == OutputContract::Fresh) << 7;
    [tag, job.rows as u64, job.contracted as u64, job.cols as u64]
}

/// [`grant`] of a plan from [`erased_plan`] at `T` for `d = alpha a b`
/// into an initialized destination, as [`execute_erased`] runs it.
pub(crate) fn erased_grant<T: Scalar + Default>(
    plan: &ErasedPlan,
    exec: &Exec<'_>,
    budget: usize,
    alpha: T,
) -> usize {
    let plan = plan
        .downcast_ref::<Plan<T>>()
        .unwrap_or_else(|| unreachable!("the caller resolved the plan at this scalar"));
    grant(plan, exec, budget, alpha, OutputContract::Initialized)
}

fn downcast<T: Scalar>(plan: &ErasedPlan) -> &Plan<T> {
    plan.downcast_ref::<Plan<T>>()
        .unwrap_or_else(|| unreachable!("the key's dtype fixes the plan type"))
}

fn plan_of<T: Scalar>(plans: &[Arc<ErasedPlan>], index: usize) -> &Plan<T> {
    downcast(&*plans[index])
}

/// One call's blocks: every job of every member, block `i` being job
/// `i % jobs.len()` of member `i / jobs.len()`.
struct GemmBlocks<'a, T> {
    jobs: &'a [DenseGemmBatchJob],
    /// Each job's index into `plans`.
    slots: &'a [usize],
    plans: &'a [Arc<ErasedPlan>],
    lhs: &'a [T],
    rhs: &'a [T],
    /// `[dst, lhs, rhs]` member strides.
    strides: [usize; 3],
    ops: [MatrixOp; 2],
    alpha: T,
    beta: T,
}

impl<T: Scalar + Default> GemmBlocks<'_, T> {
    fn job(&self, block: usize) -> usize {
        block % self.jobs.len()
    }

    /// Runs job `j` of the `count` members from `first` on as one provider
    /// call through `plan`, into `destination`, which starts at the job's
    /// block of member `first`.
    fn product(
        &self,
        exec: &mut Exec<'_>,
        plan: &ErasedPlan,
        j: usize,
        (first, count): (usize, usize),
        destination: &mut [T],
    ) -> Result<(), DenseError> {
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::GemmCall, 1);
        let job = &self.jobs[j];
        let [_, lhs_step, rhs_step] = self.strides;
        let source = if self.beta == T::default() {
            SliceAccumulationSource::Absent
        } else {
            SliceAccumulationSource::Output
        };
        let operand = |data, offset, step, len: usize| {
            let span = if len == 0 {
                0
            } else {
                (count - 1) * step + len
            };
            (operand(data, offset + first * step, span), 0)
        };
        downcast::<T>(plan)
            .execute_slices_accum(
                exec,
                self.alpha,
                operand(
                    self.lhs,
                    job.lhs_offset,
                    lhs_step,
                    job.rows * job.contracted,
                ),
                operand(
                    self.rhs,
                    job.rhs_offset,
                    rhs_step,
                    job.contracted * job.cols,
                ),
                self.beta,
                source,
                (destination, 0),
            )
            .map_err(|err| grouped_error(format!("job {j} of member {first}: {err}")))
    }
}

impl<'a, T: Scalar + Default> BlockOp for GemmBlocks<'a, T> {
    /// The block's destination slice.
    type Job = &'a mut [T];
    const ENTRY: Entry = Entry::Contraction;
    const KIND: OpKind = OpKind::Gemm;
    const LABEL: &'static str = "grouped_gemm";
    type Lane = ();

    fn lane(&self, _: &mut LaneMembers<'_, Self::Job>, _: &Exec<'_>) {}

    fn work(&self, block: usize, _: &Self::Job) -> f64 {
        work::<T>(&self.jobs[self.job(block)])
    }

    fn grant(
        &self,
        block: usize,
        _: &Self::Job,
        exec: &Exec<'_>,
        budget: usize,
        _: Duration,
    ) -> Grant {
        let plan = plan_of::<T>(self.plans, self.slots[self.job(block)]);
        cost::single(grant(
            plan,
            exec,
            budget,
            self.alpha,
            OutputContract::Initialized,
        ))
    }

    fn grant_key(&self, block: usize, _: &Self::Job) -> GrantKey {
        grant_key(
            &self.jobs[self.job(block)],
            self.ops,
            self.alpha,
            OutputContract::Initialized,
        )
    }

    fn run(
        &self,
        block: usize,
        destination: &mut Self::Job,
        (): &mut (),
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let j = self.job(block);
        let plan = &*self.plans[self.slots[j]];
        let member = (block / self.jobs.len(), 1);
        self.product(&mut exec, plan, j, member, destination)
    }
}

/// `members` cut into `count` chunks whose sizes differ by at most one: the
/// first `longer` hold `size + 1` members, the others `size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chunks {
    count: usize,
    size: usize,
    longer: usize,
}

impl Chunks {
    /// Chunks of at most as many members as keep one chunk's three operands
    /// (`member_bytes` a member) inside `window` bytes, at least one member,
    /// and a multiple of `lanes` chunks where the members allow, so equal
    /// lanes hold equal members.
    fn new(members: usize, lanes: usize, member_bytes: usize, window: usize) -> Self {
        let most = (window / member_bytes.max(1)).max(1);
        let count = members.div_ceil(most).next_multiple_of(lanes).min(members);
        Self {
            count,
            size: members / count,
            longer: members % count,
        }
    }

    /// The first member of chunk `index` (the member count at `count`).
    fn start(&self, index: usize) -> usize {
        index * self.size + index.min(self.longer)
    }

    /// The distinct chunk sizes.
    fn sizes(&self) -> impl Iterator<Item = usize> {
        let longer = (self.longer > 0).then_some(self.size + 1);
        std::iter::once(self.size).chain(longer)
    }
}

/// The blocks run chunk by chunk: each job is one provider call over a
/// chunk's members.
struct MemberChunks<'a, 'd, T> {
    /// Its `plans` hold one list per size of [`Chunks::sizes`], in order.
    blocks: GemmBlocks<'a, T>,
    chunks: Chunks,
    destination: PhantomData<&'d mut [T]>,
}

impl<'d, T: Scalar + Default> Work for MemberChunks<'_, 'd, T> {
    type Job = ();
    /// The lane's first member and the destination from that member on.
    type Lane = (usize, &'d mut [T]);
    type Error = DenseError;

    fn count(&self) -> usize {
        self.chunks.count
    }

    fn prefix_weight(&self, end: usize) -> u64 {
        self.chunks.start(end) as u64
    }

    fn run(
        &self,
        chunk: usize,
        (): &mut (),
        (lane_first, destination): &mut Self::Lane,
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let blocks = &self.blocks;
        let first = self.chunks.start(chunk);
        let count = self.chunks.start(chunk + 1) - first;
        let base = (first - *lane_first) * blocks.strides[0];
        let plans = if count > self.chunks.size {
            &blocks.plans[blocks.plans.len() / 2..]
        } else {
            blocks.plans
        };
        for (j, (job, &slot)) in blocks.jobs.iter().zip(blocks.slots).enumerate() {
            let destination = if job.rows * job.cols == 0 {
                &mut []
            } else {
                &mut destination[base + job.dst_offset..]
            };
            blocks.product(&mut exec, &*plans[slot], j, (first, count), destination)?;
        }
        Ok(())
    }
}

/// One fresh call's blocks: each job writes its uninitialized destination
/// piece and keeps the initialized slice in its slot until the lanes join.
struct FreshGemmBlocks<'r, 'a, T> {
    jobs: &'r [DenseGemmBatchJob],
    plans: &'r [Arc<ErasedPlan>],
    lhs: &'r [T],
    rhs: &'r [T],
    ops: [MatrixOp; 2],
    alpha: T,
    destination: PhantomData<&'a mut [T]>,
}

impl<'a, T: Scalar + Default> BlockOp for FreshGemmBlocks<'_, 'a, T> {
    /// The job's plan index, its uninitialized piece, and that piece once
    /// written.
    type Job = (usize, &'a mut [MaybeUninit<T>], &'a mut [T]);
    const ENTRY: Entry = Entry::Contraction;
    const KIND: OpKind = OpKind::Gemm;
    const LABEL: &'static str = "grouped_gemm";
    type Lane = ();

    fn lane(&self, _: &mut LaneMembers<'_, Self::Job>, _: &Exec<'_>) {}

    fn work(&self, index: usize, _: &Self::Job) -> f64 {
        work::<T>(&self.jobs[index])
    }

    fn grant(
        &self,
        _: usize,
        (plan, _, _): &Self::Job,
        exec: &Exec<'_>,
        budget: usize,
        _: Duration,
    ) -> Grant {
        let plan = plan_of::<T>(self.plans, *plan);
        cost::single(grant(plan, exec, budget, self.alpha, OutputContract::Fresh))
    }

    fn grant_key(&self, index: usize, _: &Self::Job) -> GrantKey {
        grant_key(
            &self.jobs[index],
            self.ops,
            self.alpha,
            OutputContract::Fresh,
        )
    }

    fn run(
        &self,
        index: usize,
        (plan, piece, written): &mut Self::Job,
        (): &mut (),
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let job = &self.jobs[index];
        let plan = plan_of::<T>(self.plans, *plan);
        *written = plan
            .execute_uninit_slices(
                &mut exec,
                self.alpha,
                (
                    operand(self.lhs, job.lhs_offset, job.rows * job.contracted),
                    0,
                ),
                (
                    operand(self.rhs, job.rhs_offset, job.contracted * job.cols),
                    0,
                ),
                T::default(),
                SliceAccumulationSource::Absent,
                (std::mem::take(piece), 0),
            )
            .map_err(|err| grouped_error(format!("job {index}: {err}")))?;
        Ok(())
    }
}

/// The kernel's per-call staging: the destination order, the equal parts of
/// one member, the geometry index, the per-job plan slots, the destination
/// blocks, the plan handles and the lanes' staging. Blocks are staged one by
/// one only where whole members do not balance the lanes, for at most the
/// square of the lane count in members; nothing else grows with the members.
/// An executor keeps one between its calls, so a warm submission reuses every
/// capacity: on a serial engine it allocates nothing, and on a pooled engine
/// the lane runner adds no allocation of its own. Holds no plan between
/// calls: the handles are released when a call ends, and the geometry-plan
/// cache alone retains plans.
#[derive(Debug, Default)]
pub(crate) struct GemmScratch {
    pub(crate) order: Vec<usize>,
    parts: Vec<DenseGemmBatchJob>,
    geometries: HashMap<Geometry, usize>,
    distinct: Vec<Geometry>,
    slots: Vec<usize>,
    blocks: Vec<&'static mut [u8]>,
    fresh_slots: FreshSlots<'static, u8>,
    plans: Vec<Arc<ErasedPlan>>,
    lanes: LaneTables,
    split: SplitTables,
}

impl GemmScratch {
    /// A conservative charge of the capacities this scratch keeps: each
    /// vector's capacity, and the geometry index's table at its largest
    /// bucket count for its capacity (entries plus one control byte each,
    /// plus one group of trailing control bytes). Saturates.
    pub(crate) fn retained_bytes(&self) -> usize {
        use std::mem::size_of;
        let index_buckets = self
            .geometries
            .capacity()
            .saturating_mul(8)
            .div_ceil(7)
            .max(1)
            .next_power_of_two();
        [
            (self.order.capacity() + self.slots.capacity()).saturating_mul(size_of::<usize>()),
            self.parts
                .capacity()
                .saturating_mul(size_of::<DenseGemmBatchJob>()),
            self.distinct
                .capacity()
                .saturating_mul(size_of::<Geometry>()),
            index_buckets
                .saturating_mul(size_of::<(Geometry, usize)>() + 1)
                .saturating_add(16),
            self.blocks
                .capacity()
                .saturating_mul(size_of::<&mut [u8]>()),
            self.fresh_slots.capacity().saturating_mul(size_of::<(
                usize,
                &mut [MaybeUninit<u8>],
                &mut [u8],
            )>()),
            self.plans
                .capacity()
                .saturating_mul(size_of::<Arc<ErasedPlan>>()),
            self.lanes.retained_bytes(),
            self.split.retained_bytes(),
        ]
        .into_iter()
        .fold(0, usize::saturating_add)
    }
}

impl GemmScratch {
    /// The kept fresh-slot capacity, emptied.
    pub(crate) fn take_fresh_slots<'a, T>(&mut self) -> FreshSlots<'a, T> {
        recycle(std::mem::take(&mut self.fresh_slots))
    }

    /// Returns [`Self::take_fresh_slots`]'s capacity.
    pub(crate) fn keep_fresh_slots<T>(&mut self, slots: FreshSlots<'_, T>) {
        self.fresh_slots = recycle(slots);
    }
}

/// A job's operand range; an empty one may start anywhere, as validation
/// does not bound it.
pub(crate) fn operand<T>(data: &[T], offset: usize, len: usize) -> &[T] {
    if len == 0 {
        &[]
    } else {
        &data[offset..offset + len]
    }
}

/// The job batch of a member that is `r > 1` equal parts, as a batch of
/// `r` times as many members: writes one part's jobs into `parts` and returns
/// `(r, one part's strides)`. `jobs` is then runs of `r` equal jobs, each a
/// member stride over `r` apart, as the blocks of equal sectors are.
///
/// Why: the provider then sees one long batch axis over adjacent blocks
/// instead of one axis per sector with a member between two items, and the
/// lanes divide parts instead of members.
fn equal_parts(
    jobs: &[DenseGemmBatchJob],
    strides: [usize; 3],
    parts: &mut Vec<DenseGemmBatchJob>,
) -> Option<(usize, [usize; 3])> {
    let r = strided_batch_run_len(jobs, 0);
    if r < 2 || !jobs.len().is_multiple_of(r) || strides.iter().any(|s| !s.is_multiple_of(r)) {
        return None;
    }
    let [dst, lhs, rhs] = strides.map(|stride| stride / r);
    let equal = jobs.chunks_exact(r).all(|run| {
        let first = run[0];
        // The part's destination blocks stay inside it, so parts are as
        // disjoint as members.
        first.dst_offset + first.rows * first.cols <= dst
            && run.iter().enumerate().all(|(part, job)| {
                let unread = job.contracted == 0;
                (job.rows, job.contracted, job.cols) == (first.rows, first.contracted, first.cols)
                    && job.dst_offset == first.dst_offset + part * dst
                    && (unread || job.lhs_offset == first.lhs_offset + part * lhs)
                    && (unread || job.rhs_offset == first.rhs_offset + part * rhs)
            })
    });
    if !equal {
        return None;
    }
    parts.clear();
    parts.extend(jobs.iter().step_by(r));
    Some((r, [dst, lhs, rhs]))
}

/// `D_j = alpha * op(A_j) op(B_j) + beta * D_j` for every job `j` of every
/// member, on the caller's engine, staged in `scratch`. `jobs` address member
/// 0, and member `i` of the destination, `lhs` and `rhs` lies `i * strides`
/// elements later (`strides` is not read for one member).
///
/// Every operand range and destination overlap is checked before the first
/// write, on one member's jobs: a job stays inside its member, so members are
/// disjoint. A job with no contracted extent leaves `beta * D_j`, and
/// `beta == 0` reads no destination value and writes `+0.0` there.
///
/// The kernel chooses the order, the cache blocking and the lanes. Where
/// whole members balance the lanes ([`members_balance`]), one lane included,
/// they are cut into chunks of one cache window ([`LaneGemm::tile_bytes`]),
/// the lanes take contiguous chunks, and a chunk runs each job as one provider
/// call over its members ([`MemberChunks`]). Where they do not, a tensor on
/// several lanes being the case of one member, every job of every member is a
/// block of its own, placed by the scheduler. A block writes its own
/// disjoint destination, so the order cannot change a result. After a failure
/// the other lanes finish and the lowest failing member's or block's error is
/// returned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_batch_into<T: Scalar + Default>(
    cpu: &mut CpuEngine,
    scratch: &mut GemmScratch,
    output: &mut DenseViewMut<'_, T>,
    lhs: DenseView<'_, T>,
    rhs: DenseView<'_, T>,
    jobs: &[DenseGemmBatchJob],
    members: usize,
    strides: [usize; 3],
    ops: [MatrixOp; 2],
    alpha: T,
    beta: T,
) -> Result<(), DenseError> {
    let lens = grouped_lens(output, lhs, rhs)?;
    let strides = if members == 1 { lens } else { strides };
    for (stride, len) in strides.into_iter().zip(lens) {
        let end = stride
            .checked_mul(members)
            .ok_or(DenseError::ElementCountOverflow)?;
        if end > len {
            return Err(grouped_error(format!(
                "{members} members of {stride} elements exceed buffer length {len}"
            )));
        }
    }
    grouped_validate_jobs(strides, jobs)?;
    if members == 0 || jobs.is_empty() {
        return Ok(());
    }
    let GemmScratch {
        order,
        parts,
        geometries,
        distinct,
        slots,
        blocks: kept_blocks,
        plans,
        lanes: lane_tables,
        split,
        ..
    } = scratch;
    order.clear();
    order.extend((0..jobs.len()).filter(|&j| jobs[j].rows * jobs[j].cols != 0));
    order.sort_unstable_by_key(|&j| (jobs[j].dst_offset, j));
    for pair in order.windows(2) {
        let (first, second) = (&jobs[pair[0]], &jobs[pair[1]]);
        if first.dst_offset + first.rows * first.cols > second.dst_offset {
            return Err(grouped_error(format!(
                "grouped output jobs {} and {} overlap",
                pair[0].min(pair[1]),
                pair[0].max(pair[1])
            )));
        }
    }
    let (jobs, members, strides) = match equal_parts(jobs, strides, parts) {
        Some((r, strides)) if members > 1 => {
            // One part's destination order is the first of every `r`.
            order.retain(|j| j.is_multiple_of(r));
            order.iter_mut().for_each(|j| *j /= r);
            (&parts[..], members * r, strides)
        }
        _ => (jobs, members, strides),
    };
    index_geometries(geometries, distinct, slots, jobs, ops)?;

    let [out_len, lhs_len, rhs_len] = lens;
    let mut blocks = GemmBlocks {
        jobs,
        slots,
        plans: &[],
        lhs: &lhs.data()[lhs.offset()..lhs.offset() + lhs_len],
        rhs: &rhs.data()[rhs.offset()..rhs.offset() + rhs_len],
        strides,
        ops,
        alpha,
        beta,
    };
    let offset = output.offset();
    let destination = &mut output.data_mut()[offset..offset + out_len];
    let member_work: f64 = jobs.iter().map(work::<T>).sum();
    let member_bytes = strides
        .into_iter()
        .fold(0, usize::saturating_add)
        .saturating_mul(std::mem::size_of::<T>());
    plans.clear();
    let run = |exec: &mut Exec<'_>| {
        let total = member_work * members as f64;
        let total = driver::cost(OpKind::Gemm, total, &exec.batch_policy().model);
        let (width, lanes) = lanes::capacity(exec, &[total], || {
            BatchQuery::new(members * jobs.len(), member_work / jobs.len() as f64)
        });
        if !members_balance(members, jobs.len(), lanes) {
            lookup_plans::<T>(plans, distinct, MemberAxis::ONE).and_then(|()| {
                blocks.plans = plans;
                let mut staged = recycle(std::mem::take(kept_blocks));
                stage_blocks(&mut staged, jobs, order, members, strides[0], destination);
                let ran = driver::on_lanes(exec, &blocks, &mut staged, lane_tables, false);
                *kept_blocks = recycle(staged);
                outcome(ran)
            })
        } else {
            let chunks = Chunks::new(members, lanes, member_bytes, LaneGemm::tile_bytes());
            // Room for both sizes, so the kept staging is one size at every
            // member count.
            plans.reserve(2 * distinct.len());
            chunks
                .sizes()
                .try_for_each(|size| {
                    lookup_plans::<T>(plans, distinct, MemberAxis::new(size, strides)?)
                })
                .and_then(|()| {
                    blocks.plans = plans;
                    let width = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
                    let exec = exec.reborrow().limit(width);
                    run_chunks(exec, blocks, chunks, lanes, destination, split)
                })
        }
    };
    // Without a product there is nothing to divide, so the engine's threads
    // are not registered for it.
    let entered = if member_work > 0.0 {
        cpu.with_contraction_exec(|exec, _, _| Ok(run(exec)))
    } else {
        Ok(run(&mut Exec::serial()))
    };
    plans.clear();
    entered.map_err(|err| tenferro_error("grouped_gemm", err))?
}

/// Whether lanes of whole members are balanced enough: the longest holds at
/// most one part in `lanes` more than the mean, the bound within which the
/// block driver keeps blocks whole. Fewer members than lanes never are.
/// At least as many members of one job as lanes always are: its members are
/// the blocks, so placing blocks shortens no lane.
///
/// With more than `lanes^2` members the bound holds, so the blocks placed one
/// by one are at most that many members'.
fn members_balance(members: usize, jobs: usize, lanes: usize) -> bool {
    let longest = members.div_ceil(lanes) * lanes;
    (jobs == 1 && members >= lanes) || longest * lanes <= members * (lanes + 1)
}

/// A lane run's outcome with the kernel's errors.
fn outcome(ran: tenferro_tensor::Result<lanes::Outcome<DenseError>>) -> Result<(), DenseError> {
    ran.map_err(|err| tenferro_error("grouped_gemm", err))?
        .map_err(|(_, error)| error)
}

/// Splits `destination` into every job's block of every member, block `j` of
/// member `i` at `i * jobs.len() + j`; `order` lists the nonempty jobs by
/// destination.
fn stage_blocks<'d, T>(
    blocks: &mut Vec<&'d mut [T]>,
    jobs: &[DenseGemmBatchJob],
    order: &[usize],
    members: usize,
    stride: usize,
    mut destination: &'d mut [T],
) {
    blocks.resize_with(members * jobs.len(), Default::default);
    let mut cursor = 0;
    for member in 0..members {
        for &j in order {
            let start = member * stride + jobs[j].dst_offset;
            let (_, rest) = std::mem::take(&mut destination).split_at_mut(start - cursor);
            let (block, tail) = rest.split_at_mut(jobs[j].rows * jobs[j].cols);
            cursor = start + block.len();
            blocks[member * jobs.len() + j] = block;
            destination = tail;
        }
    }
}

/// Runs `blocks` chunk by chunk, the chunks split over `lanes` lanes that
/// each own the destination of their members.
fn run_chunks<'d, T: Scalar + Default>(
    exec: Exec<'_>,
    blocks: GemmBlocks<'_, T>,
    chunks: Chunks,
    lanes: usize,
    destination: &'d mut [T],
    tables: &mut SplitTables,
) -> Result<(), DenseError> {
    #[cfg(test)]
    crate::probe::add(crate::probe::Event::BlockLanes, lanes);
    let stride = blocks.strides[0];
    let work = MemberChunks {
        blocks,
        chunks,
        destination: PhantomData,
    };
    let split = |(lane_first, lane): &mut (usize, &'d mut [T]), cut: Cut| {
        let first = chunks.start(cut.job);
        let (left, right) = std::mem::take(lane).split_at_mut((first - *lane_first) * stride);
        *lane = left;
        Ok((first, right))
    };
    let split = Split {
        threads: lanes,
        split,
        tables,
    };
    // The chunks carry no state of their own: a list of units, which
    // allocates nothing.
    let mut states = vec![(); chunks.count];
    let ran = lanes::run_native(exec, &work, split, &mut states, &mut [(0, destination)]);
    outcome(
        ran.map_err(|refused| tenferro_tensor::Error::backend_source("Exec::fork_sized", refused)),
    )
}

/// The per-job slots of a fresh call.
pub(crate) type FreshSlots<'a, T> = Vec<(usize, &'a mut [MaybeUninit<T>], &'a mut [T])>;

/// Lists the distinct geometries of `jobs` in `distinct`, in order of first
/// use, and each job's index into them in `slots`.
fn index_geometries(
    geometries: &mut HashMap<Geometry, usize>,
    distinct: &mut Vec<Geometry>,
    slots: &mut Vec<usize>,
    jobs: &[DenseGemmBatchJob],
    ops: [MatrixOp; 2],
) -> Result<(), DenseError> {
    geometries.clear();
    distinct.clear();
    slots.clear();
    slots.reserve(jobs.len());
    for job in jobs {
        let geometry = Geometry::new(job, ops)?;
        let next = distinct.len();
        let slot = *geometries.entry(geometry).or_insert(next);
        if slot == next {
            distinct.push(geometry);
        }
        slots.push(slot);
    }
    Ok(())
}

/// Appends the plan of each of `distinct` over `axis` to `plans`, each looked
/// up once in the geometry-plan cache.
fn lookup_plans<T: Scalar>(
    plans: &mut Vec<Arc<ErasedPlan>>,
    distinct: &[Geometry],
    axis: MemberAxis,
) -> Result<(), DenseError> {
    for &geometry in distinct {
        plans.push(
            cached_plan::<T>(gemm_plans(), geometry, axis)
                .map_err(|err| grouped_error(format!("plan of {geometry:?}: {err}")))?,
        );
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::GemmPlanLookup, 1);
    }
    Ok(())
}

/// `D_j = alpha * op(A_j) op(B_j)` for every job, written into the job's
/// uninitialized piece of `parts.segments` on the caller's engine, staged in
/// `scratch`; the fresh counterpart of [`gemm_batch_into`].
///
/// The operand ranges and the job-to-segment placement are checked before
/// the first write. Each job runs tcontract's fresh entry, which reads no
/// destination value; jobs run on the scheduler's lanes like
/// [`gemm_batch_into`]'s. Only when every job succeeded are they reported,
/// in job order, after the lanes joined; otherwise the lowest-indexed job's
/// error is returned and nothing is reported.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_batch_fresh<'a, T: Scalar + Default>(
    cpu: &mut CpuEngine,
    scratch: &mut GemmScratch,
    parts: FreshParts<'_, 'a, T>,
    lhs: DenseView<'_, T>,
    rhs: DenseView<'_, T>,
    jobs: &[DenseGemmBatchJob],
    ops: [MatrixOp; 2],
    alpha: T,
) -> Result<(), DenseError> {
    let [lhs_len, rhs_len] = grouped_operand_lens(lhs, rhs, jobs)?;
    let mut kept_slots: FreshSlots<'a, T> = scratch.take_fresh_slots();
    let mut single_slot = [(0, &mut [][..], &mut [][..])];
    let single_plan;
    // A one-job eager executor needs no heap staging beyond the cached plan.
    let (plans, slots): (&[_], &mut [_]) = if let [job] = jobs {
        let Some(piece) = split_single_fresh_segment(parts.segments, job)? else {
            scratch.keep_fresh_slots(kept_slots);
            (parts.written)(0, &mut []);
            return Ok(());
        };
        single_plan = [erased_plan::<T>(Geometry::new(job, ops)?)?];
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::GemmPlanLookup, 1);
        single_slot[0].1 = piece;
        (&single_plan, &mut single_slot)
    } else {
        kept_slots.reserve(jobs.len());
        index_geometries(
            &mut scratch.geometries,
            &mut scratch.distinct,
            &mut scratch.slots,
            jobs,
            ops,
        )?;
        scratch.plans.clear();
        lookup_plans::<T>(&mut scratch.plans, &scratch.distinct, MemberAxis::ONE)?;
        kept_slots.extend(
            scratch
                .slots
                .iter()
                .map(|&plan| (plan, &mut [][..], &mut [][..])),
        );
        split_fresh_segments(parts.segments, jobs, &mut scratch.order, |j, piece| {
            kept_slots[j].1 = piece
        })?;
        (&scratch.plans, &mut kept_slots)
    };

    let blocks = FreshGemmBlocks {
        jobs,
        plans,
        lhs: &lhs.data()[lhs.offset()..lhs.offset() + lhs_len],
        rhs: &rhs.data()[rhs.offset()..rhs.offset() + rhs_len],
        ops,
        alpha,
        destination: PhantomData,
    };
    let result = driver::drive(cpu, &blocks, slots, &mut scratch.lanes);
    if result.is_ok() {
        for (j, (_, _, written)) in slots.iter_mut().enumerate() {
            (parts.written)(j, std::mem::take(written));
        }
    }
    scratch.plans.clear();
    scratch.keep_fresh_slots(kept_slots);
    result
}
