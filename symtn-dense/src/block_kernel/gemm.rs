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
use std::ops::Range;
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
use crate::lanes::{self, recycle, GrantKey, LaneTables, Split, SplitTables, Work};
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

    /// This product on a serial engine if `serial`: `c64` then stays with colmat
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

/// A transparent huge page of x86-64, and of AArch64 with 4 KiB pages.
const HUGE_PAGE_BYTES: usize = 2 << 20;

/// The cache tiles `job`'s destination fills, rounded up.
fn tiles<T>(job: &DenseGemmBatchJob) -> usize {
    job.rows
        .saturating_mul(job.cols)
        .saturating_mul(std::mem::size_of::<T>())
        .div_ceil(LaneGemm::tile_bytes().max(1))
}

/// Whether `job`'s destination is larger than one cache tile, so that the
/// kernel may cut it along its columns.
pub(crate) fn outgrows_tile<T>(job: &DenseGemmBatchJob) -> bool {
    tiles::<T>(job) > 1
}

/// Columns `start..start + cols` of block `block`, run through plan `plan`.
/// Its destination is contiguous, as a run of members' is.
#[derive(Clone, Copy)]
struct ColumnPiece {
    block: usize,
    start: usize,
    cols: usize,
    plan: usize,
}

/// One call's blocks: every job of every member, block `i` being job
/// `i % jobs.len()` of member `i / jobs.len()`, or `pieces` of them.
struct GemmBlocks<'a, T> {
    jobs: &'a [DenseGemmBatchJob],
    /// Each job's index into `plans`.
    slots: &'a [usize],
    /// The column pieces that are the blocks, where the jobs' blocks are cut.
    pieces: Option<&'a [ColumnPiece]>,
    plans: &'a [Arc<ErasedPlan>],
    lhs: &'a [T],
    rhs: &'a [T],
    /// `[dst, lhs, rhs]` member strides.
    strides: [usize; 3],
    ops: [MatrixOp; 2],
    alpha: T,
    beta: T,
    /// Whether these blocks are the first write to the destination's memory.
    new_memory: bool,
}

impl<T: Scalar + Default> GemmBlocks<'_, T> {
    /// Block `index`, whole blocks being all their columns.
    fn piece(&self, index: usize) -> ColumnPiece {
        match self.pieces {
            Some(pieces) => pieces[index],
            None => self.whole(index % self.jobs.len(), index / self.jobs.len()),
        }
    }

    fn whole(&self, j: usize, member: usize) -> ColumnPiece {
        ColumnPiece {
            block: member * self.jobs.len() + j,
            start: 0,
            cols: self.jobs[j].cols,
            plan: self.slots[j],
        }
    }

    /// The job of `piece`.
    fn job(&self, piece: ColumnPiece) -> &DenseGemmBatchJob {
        &self.jobs[piece.block % self.jobs.len()]
    }

    /// The width the provider takes for `piece` on `budget` slots of `exec`.
    fn width(&self, piece: ColumnPiece, exec: &Exec<'_>, budget: usize) -> usize {
        let plan = plan_of::<T>(self.plans, piece.plan);
        grant(plan, exec, budget, self.alpha, OutputContract::Initialized)
    }

    /// Runs `piece` in `count` members, its own and the following ones, as
    /// one provider call through `plan`, into `destination`, which starts at
    /// the piece.
    fn product(
        &self,
        exec: &mut Exec<'_>,
        plan: &ErasedPlan,
        piece: ColumnPiece,
        count: usize,
        destination: &mut [T],
    ) -> Result<(), DenseError> {
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::GemmCall, 1);
        let job = self.job(piece);
        let (j, first) = (piece.block % self.jobs.len(), piece.block / self.jobs.len());
        let [_, lhs_step, rhs_step] = self.strides;
        let source = if self.beta == T::default() {
            SliceAccumulationSource::Absent
        } else {
            SliceAccumulationSource::Output
        };
        // One column of `op(B)`, and the step to the next: `B` keeps the whole
        // job's leading extent.
        let (column, next) = match self.ops[1] {
            MatrixOp::Identity => (job.contracted, job.contracted),
            MatrixOp::Transpose | MatrixOp::Adjoint => {
                ((job.contracted.max(1) - 1) * job.cols + 1, 1)
            }
        };
        let rhs_len = if job.contracted * piece.cols == 0 {
            0
        } else {
            (piece.cols - 1) * next + column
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
                    job.rhs_offset + piece.start * next,
                    rhs_step,
                    rhs_len,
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

    fn work(&self, index: usize, _: &Self::Job) -> f64 {
        let piece = self.piece(index);
        work::<T>(&DenseGemmBatchJob {
            cols: piece.cols,
            ..*self.job(piece)
        })
    }

    const DIVISIBLE: bool = true;

    /// The columns are independent, and a part fills one cache tile. A block
    /// the provider would split over its lane's `share` is one part: that
    /// split shares the packed operands.
    ///
    /// Why the tile size is asked before the provider, although its first read
    /// in a process asks the system: the provider prices every width of the
    /// block, which each later call would pay for its small blocks too.
    fn parts(&self, index: usize, _: &Self::Job, exec: &Exec<'_>, share: usize) -> usize {
        let piece = self.piece(index);
        if piece.cols < 2 {
            return 1;
        }
        let parts = tiles::<T>(self.job(piece)).min(piece.cols).max(1);
        if parts > 1 && self.width(piece, exec, share) > 1 {
            return 1;
        }
        parts
    }

    /// In a destination that is new memory, a piece's block and the huge page
    /// of its first element.
    ///
    /// Why the page: threads that write first into one huge page each clear all
    /// of it, and all but one clear is discarded. Fewer lanes also start fewer
    /// threads on their first product at once, and each of them grows its heap
    /// for a packing buffer, which waits for the page faults in progress.
    ///
    /// Why the block too: many small blocks may share a page and hold most of
    /// the work, and one lane for them would leave the others idle.
    ///
    /// Why not larger pieces there: a piece is a product of its own, whose
    /// rounding follows its extents, so a later call into the same memory
    /// would differ in the last bits.
    ///
    /// The piece keeps its slots, hence its provider's width, unless the pool's
    /// dispatch costs have a multi-node term, by which two lanes of equally many
    /// slots may price a width differently. symtn installs none.
    fn stretch(&self, index: usize, job: &Self::Job) -> Option<[usize; 2]> {
        let page = job.as_ptr() as usize / HUGE_PAGE_BYTES;
        (self.new_memory && self.pieces.is_some()).then(|| [self.piece(index).block, page])
    }

    fn whole(
        &self,
        index: usize,
        _: &Self::Job,
        exec: &Exec<'_>,
        share: usize,
        serial: Duration,
    ) -> Duration {
        let width = self.width(self.piece(index), exec, share);
        cost::item_time(cost::Place::Exec(exec), serial, width)
    }

    /// Block `j` in `pieces[j]` near-equal column ranges, the longer first.
    fn run_cut(
        &self,
        exec: &mut Exec<'_>,
        jobs: &mut [Self::Job],
        pieces: &[usize],
        tables: &mut LaneTables,
    ) -> tenferro_tensor::Result<lanes::Outcome<DenseError>> {
        let count = pieces.iter().sum();
        let mut columns = Vec::with_capacity(count);
        let mut destinations = Vec::with_capacity(count);
        let mut plans = Vec::new();
        for (index, (job, &count)) in jobs.iter_mut().zip(pieces).enumerate() {
            let whole = self.piece(index);
            let rows = self.job(whole).rows;
            let (short, longer) = (whole.cols / count, whole.cols % count);
            let mut rest = std::mem::take(job);
            let mut start = whole.start;
            for piece in 0..count {
                let cols = short + usize::from(piece < longer);
                // The first piece of each length brings its plan.
                if piece == 0 || piece == longer {
                    let mut geometry = match Geometry::new(self.job(whole), self.ops) {
                        Ok(geometry) => geometry,
                        Err(error) => return Ok(Err((index, error))),
                    };
                    geometry.mkn[2] = cols;
                    if let Err(error) = lookup_plans::<T>(&mut plans, &[geometry], MemberAxis::ONE)
                    {
                        return Ok(Err((index, error)));
                    }
                }
                let (own, after) = rest.split_at_mut(rows * cols);
                rest = after;
                destinations.push(own);
                columns.push(ColumnPiece {
                    block: whole.block,
                    start,
                    cols,
                    plan: plans.len() - 1,
                });
                start += cols;
            }
        }
        let cut = GemmBlocks {
            pieces: Some(&columns),
            plans: &plans,
            ..*self
        };
        let ran = driver::on_lanes(exec, &cut, &mut destinations, tables, false)?;
        Ok(ran.map_err(|(piece, error)| (columns[piece].block, error)))
    }

    fn grant(
        &self,
        index: usize,
        _: &Self::Job,
        exec: &Exec<'_>,
        budget: usize,
        _: Duration,
    ) -> Grant {
        cost::single(self.width(self.piece(index), exec, budget))
    }

    fn grant_key(&self, index: usize, _: &Self::Job) -> GrantKey {
        let piece = self.piece(index);
        let job = self.job(piece);
        let mut key = grant_key(
            &DenseGemmBatchJob {
                cols: piece.cols,
                ..*job
            },
            self.ops,
            self.alpha,
            OutputContract::Initialized,
        );
        // A piece of a transposed `B` strides by the whole job's columns.
        if piece.cols != job.cols {
            key[0] |= (job.cols as u64) << 8;
        }
        key
    }

    fn run(
        &self,
        index: usize,
        destination: &mut Self::Job,
        (): &mut (),
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let piece = self.piece(index);
        self.product(&mut exec, &*self.plans[piece.plan], piece, 1, destination)
    }
}

/// The nonempty blocks of every member, member by member and in destination
/// order within one: unit `u` is block `order[u % r]` of member `u / r`, for
/// the `r` jobs of `order`. Consecutive units are a contiguous piece of the
/// destination, so a lane can own any range of them.
#[derive(Clone, Copy)]
struct Units<'a> {
    jobs: &'a [DenseGemmBatchJob],
    order: &'a [usize],
    /// The weight of the first `i` jobs of `order`, for `i` in `0..=r`.
    weights: &'a [u64],
    members: usize,
    /// The destination's member stride.
    stride: usize,
    /// The bytes of one member's three operands.
    member_bytes: usize,
}

impl Units<'_> {
    fn count(&self) -> usize {
        self.members * self.order.len()
    }

    /// The weight of units `0..end`.
    fn weight(&self, end: usize) -> u64 {
        let r = self.order.len();
        let member = self.weights[r].saturating_mul((end / r) as u64);
        member.saturating_add(self.weights[end % r])
    }

    /// The heaviest of `lanes` lanes weighs at least this, per equal share of
    /// the slots, however whole units are placed: the mean, and as many of the
    /// lightest unit as some lane must hold. No placement need reach it.
    ///
    /// Why not the heaviest unit too: it bounds only lanes of equal slots, and
    /// a placed unit's lane gets slots by its weight. If the provider then
    /// keeps the unit on one thread, placing gains nothing on it and has cost
    /// its dispatches, which [`divide`](Self::divide) sets against the excess.
    fn least_lane(&self, lanes: usize) -> u64 {
        let most = self.count().div_ceil(lanes) as u64;
        let mean = self.weight(self.count()).div_ceil(lanes as u64);
        let units = self.weights.windows(2).map(|pair| pair[1] - pair[0]);
        let lightest = units.min().unwrap_or(0);
        mean.max(lightest.saturating_mul(most))
    }

    /// Where unit `unit` starts in the destination.
    fn start(&self, unit: usize) -> usize {
        let r = self.order.len();
        unit / r * self.stride + self.jobs[self.order[unit % r]].dst_offset
    }

    /// Divides the units, `total` of serial time, over `lanes` contiguous
    /// lanes in `cuts`, or returns false where placing every block on its own
    /// pays more. The choice sets the cost, never which products are computed.
    ///
    /// The one price is a dispatch of the lanes, at the token's own cost, set
    /// against the longest lane's time above [`least_lane`](Self::least_lane).
    /// Up to one dispatch, the lanes hold whole members, which run batched;
    /// beyond, they are cut at any block. The caller hands placed blocks out
    /// one by one, `lanes` of them at the price of a dispatch, so they must
    /// save that much.
    fn divide(
        &self,
        exec: &Exec<'_>,
        total: Duration,
        lanes: usize,
        cuts: &mut Vec<usize>,
    ) -> bool {
        let round = exec
            .token_ref()
            .dispatch_cost(NonZeroUsize::new(lanes).unwrap_or(NonZeroUsize::MIN));
        let (all, least) = (self.weight(self.count()).max(1), self.least_lane(lanes));
        let excess = |heaviest: u64| {
            total.as_secs_f64() * (heaviest.saturating_sub(least) as f64 / all as f64)
        };
        let round = round.as_secs_f64();
        excess(self.cut_members(lanes, cuts)) <= round
            || excess(self.cut_blocks(lanes, cuts)) <= round * (self.count() as f64 / lanes as f64)
    }

    /// Cuts the units into at most `lanes` ranges of whole members, range `l`
    /// being `cuts[l]..cuts[l + 1]`, as even as they go and the longer first,
    /// and returns the heaviest range's weight.
    fn cut_members(&self, lanes: usize, cuts: &mut Vec<usize>) -> u64 {
        let mut at = 0;
        cuts.clear();
        cuts.push(0);
        for left in (1..=lanes.min(self.members)).rev() {
            at += (self.members - at).div_ceil(left);
            cuts.push(at * self.order.len());
        }
        self.weight(cuts[1])
    }

    /// [`cut_members`](Self::cut_members) at any block. Each range ends at the
    /// first block that gives it an equal share of what the ranges before it
    /// left, so it exceeds the mean by less than one block.
    ///
    /// Why not the cut nearest an equal share: a range would then fall short
    /// as often as not, and the last lane to start would take what is missing.
    /// Here it holds at most the mean, unless an earlier range ended short to
    /// leave every later one a block.
    fn cut_blocks(&self, lanes: usize, cuts: &mut Vec<usize>) -> u64 {
        let count = self.count();
        let all = self.weight(count);
        let (mut at, mut start, mut heaviest) = (0, 0, 0);
        cuts.clear();
        cuts.push(0);
        for left in (1..=lanes.min(count)).rev() {
            let share = (all - start).div_ceil(left as u64);
            // The last range takes the rest, even if the weights saturated.
            let mut end = if left == 1 { count } else { at + 1 };
            let mut most = count - (left - 1);
            while end < most {
                let middle = end + (most - end) / 2;
                if self.weight(middle) - start < share {
                    end = middle + 1;
                } else {
                    most = middle;
                }
            }
            let weight = self.weight(end);
            heaviest = heaviest.max(weight - start);
            (at, start) = (end, weight);
            cuts.push(at);
        }
        heaviest
    }

    /// The most members whose three operands fit one cache window.
    ///
    /// Why not a field: the first query in a process reads the cache hierarchy
    /// from the system. This keeps that read out of a call that batches no
    /// members; tcontract still reads the same cached hierarchy for some plans.
    fn window(&self) -> usize {
        (LaneGemm::tile_bytes() / self.member_bytes.max(1)).max(1)
    }

    /// Cuts `units` into provider calls: `call(members, blocks)` runs each
    /// block of `order[blocks]` over `members` (the first one and their
    /// count). Whole members go together, in near-equal windows; the blocks of
    /// a member that `units` holds in part go one by one.
    fn calls<E>(
        &self,
        units: Range<usize>,
        mut call: impl FnMut((usize, usize), Range<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        let r = self.order.len();
        let mut at = units.start;
        while at < units.end {
            let (member, block) = (at / r, at % r);
            let whole = (units.end - at) / r;
            if block > 0 || whole == 0 {
                let end = r.min(block + units.end - at);
                call((member, 1), block..end)?;
                at += end - block;
            } else {
                let count = match whole {
                    1 => 1,
                    _ => whole.div_ceil(whole.div_ceil(self.window())),
                };
                call((member, count), 0..r)?;
                at += count * r;
            }
        }
        Ok(())
    }
}

/// The blocks run lane by lane, lane `l` running the units
/// `cuts[l]..cuts[l + 1]` as [`Units::calls`] cuts them.
struct MemberRuns<'a, 'd, T> {
    /// Its `plans` hold one list per count of `counts`, in order.
    blocks: GemmBlocks<'a, T>,
    units: Units<'a>,
    counts: &'a [usize],
    cuts: &'a [usize],
    destination: PhantomData<&'d mut [T]>,
}

impl<T> MemberRuns<'_, '_, T> {
    /// Where lane `lane`'s destination starts: the first lane's holds what
    /// lies before the first unit.
    fn start(&self, lane: usize) -> usize {
        if lane == 0 {
            0
        } else {
            self.units.start(self.cuts[lane])
        }
    }
}

impl<'d, T: Scalar + Default> Work for MemberRuns<'_, 'd, T> {
    /// The lane's destination, from its first unit on.
    type Job = &'d mut [T];
    type Lane = ();
    type Error = DenseError;

    fn count(&self) -> usize {
        self.cuts.len() - 1
    }

    fn run(
        &self,
        lane: usize,
        destination: &mut Self::Job,
        (): &mut (),
        mut exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        let (blocks, units) = (&self.blocks, &self.units);
        let base = self.start(lane);
        let distinct = blocks.plans.len() / self.counts.len();
        units.calls(self.cuts[lane]..self.cuts[lane + 1], |members, range| {
            let axis = self.counts.iter().position(|&count| count == members.1);
            let axis = axis.unwrap_or_else(|| unreachable!("the caller planned every count"));
            let plans = &blocks.plans[axis * distinct..][..distinct];
            for &j in &units.order[range] {
                let start = members.0 * units.stride + blocks.jobs[j].dst_offset;
                let destination = &mut destination[start - base..];
                let piece = blocks.whole(j, members.0);
                blocks.product(
                    &mut exec,
                    &*plans[piece.plan],
                    piece,
                    members.1,
                    destination,
                )?;
            }
            Ok(())
        })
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
/// blocks, the plan handles, the lane cuts and the lanes' staging. Only blocks
/// placed one by one are staged each, so nothing else grows with the members.
/// An executor keeps one between its calls, so a warm submission reuses every
/// capacity: on a serial engine it allocates nothing, and on a pooled engine
/// the lane runner adds no allocation of its own. Only a call that cuts blocks
/// by columns allocates: the piece counts, and the pieces' records,
/// destinations and plan handles. Holds no plan between calls: the handles are
/// released when a call ends, and the geometry-plan cache alone retains plans.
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
    weights: Vec<u64>,
    cuts: Vec<usize>,
    counts: Vec<usize>,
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
            [
                self.order.capacity(),
                self.slots.capacity(),
                self.weights.capacity(),
                self.cuts.capacity(),
                self.counts.capacity(),
            ]
            .into_iter()
            .sum::<usize>()
            .saturating_mul(size_of::<usize>()),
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
/// The kernel chooses the order, the cache blocking and the lanes. A lane
/// takes a contiguous range of the members' blocks in destination order
/// ([`Units`]), cut at whole members or at any block ([`Units::divide`]). It
/// runs its whole members in windows of one cache tile
/// ([`LaneGemm::tile_bytes`]), each job as one provider call over a window's
/// members, and the blocks of the at most two members it holds in part one by
/// one. Every block is placed on its own by the scheduler for one member (a
/// tensor) on several threads, and where few coarse blocks, or one much
/// heavier than the rest, leave the contiguous lanes so uneven that placing
/// them pays; one whose destination outgrows a cache tile may be cut along its
/// columns there ([`BlockOp::parts`]). A block writes its own disjoint
/// destination, so the order cannot change a result. After a failure the other
/// lanes finish and the lowest failing member's or block's error is returned.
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
        weights,
        cuts,
        counts,
        lanes: lane_tables,
        split,
        ..
    } = scratch;
    order.clear();
    order.reserve(jobs.len());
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
    if order.is_empty() {
        return Ok(());
    }

    let [out_len, lhs_len, rhs_len] = lens;
    let mut blocks = GemmBlocks {
        jobs,
        slots,
        pieces: None,
        plans: &[],
        lhs: &lhs.data()[lhs.offset()..lhs.offset() + lhs_len],
        rhs: &rhs.data()[rhs.offset()..rhs.offset() + rhs_len],
        strides,
        ops,
        alpha,
        beta,
        new_memory: output.is_in_new_memory(),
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
        // One member's weight up to each block, a multiply-add count.
        weights.clear();
        weights.reserve(order.len() + 1);
        weights.push(0);
        for &j in &*order {
            let DenseGemmBatchJob {
                rows,
                contracted,
                cols,
                ..
            } = jobs[j];
            let weight = rows.saturating_mul(cols).saturating_mul(contracted.max(1));
            weights.push(weights[weights.len() - 1].saturating_add(weight as u64));
        }
        let units = Units {
            jobs,
            order,
            weights,
            members,
            stride: strides[0],
            member_bytes,
        };
        let place = members == 1 && width > 1 || !units.divide(exec, total, lanes, cuts);
        if place {
            lookup_plans::<T>(plans, distinct, MemberAxis::ONE).and_then(|()| {
                blocks.plans = plans;
                let mut staged = recycle(std::mem::take(kept_blocks));
                stage_blocks(&mut staged, jobs, order, members, strides[0], destination);
                let ran = driver::on_lanes(exec, &blocks, &mut staged, lane_tables, true);
                *kept_blocks = recycle(staged);
                outcome(ran)
            })
        } else {
            counts.clear();
            for lane in cuts.windows(2) {
                units.calls(lane[0]..lane[1], |(_, count), _| {
                    if !counts.contains(&count) {
                        counts.push(count);
                    }
                    Ok::<_, DenseError>(())
                })?;
            }
            // Room for two counts, so the kept staging does not follow the
            // member count; a call whose lanes need more grows it.
            plans.reserve(2 * distinct.len());
            counts
                .iter()
                .try_for_each(|&count| {
                    lookup_plans::<T>(plans, distinct, MemberAxis::new(count, strides)?)
                })
                .and_then(|()| {
                    blocks.plans = plans;
                    let width = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
                    let exec = exec.reborrow().limit(width);
                    let work = MemberRuns {
                        blocks,
                        units,
                        counts,
                        cuts,
                        destination: PhantomData,
                    };
                    run_members(exec, work, destination, kept_blocks, split)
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

/// Runs `work` on one lane per entry, each owning the destination of its
/// units.
fn run_members<'d, T: Scalar + Default>(
    exec: Exec<'_>,
    work: MemberRuns<'_, 'd, T>,
    mut destination: &'d mut [T],
    kept: &mut Vec<&'static mut [u8]>,
    tables: &mut SplitTables,
) -> Result<(), DenseError> {
    let lanes = work.count();
    #[cfg(test)]
    crate::probe::add(crate::probe::Event::BlockLanes, lanes);
    let mut states = recycle(std::mem::take(kept));
    for lane in 1..lanes {
        let len = work.start(lane) - work.start(lane - 1);
        let (left, right) = std::mem::take(&mut destination).split_at_mut(len);
        states.push(left);
        destination = right;
    }
    states.push(destination);
    let split = Split {
        threads: lanes,
        tables,
    };
    let ran = lanes::run_native(exec, &work, split, &mut states, &mut []);
    *kept = recycle(states);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{batch_job, packed_jobs};

    fn units<'a>(weights: &'a [u64], order: &'a [usize], members: usize) -> Units<'a> {
        Units {
            jobs: &[],
            order,
            weights,
            members,
            stride: 0,
            member_bytes: LaneGemm::tile_bytes() / 5,
        }
    }

    /// What: the lanes of a stack are contiguous nonempty ranges that cover
    /// every block once in order, each less than one cut step above the mean,
    /// the longer first where the steps are equal; the whole members of a
    /// lane are single calls. They are cut at whole members while that costs
    /// at most one dispatch, else at any block, at every member count; blocks
    /// are placed only where few coarse ones gain more than their dispatches.
    #[test]
    fn lanes_are_contiguous_ranges_within_one_step_of_the_mean() {
        let members_of = |weights: &[u64]| -> Vec<u64> {
            let sums = weights.iter().scan(0, |sum, w| {
                *sum += w;
                Some(*sum)
            });
            std::iter::once(0).chain(sums).collect()
        };
        for blocks in [&[1][..], &[7, 5], &[512, 729, 512], &[1, 60, 3, 3, 1]] {
            let order: Vec<usize> = (0..blocks.len()).collect();
            let weights = members_of(blocks);
            let member = weights[blocks.len()];
            for (members, lanes) in (1..60).flat_map(|b| [1, 2, 7, 12, 96].map(|l| (b, l))) {
                let units = units(&weights, &order, members);
                let steps = [
                    (1, blocks.iter().copied().max().unwrap()),
                    (blocks.len(), member),
                ];
                for (step, heaviest_step) in steps {
                    let label = format!("{blocks:?} x {members} on {lanes} by {step}");
                    let mut cuts = Vec::new();
                    let heaviest = if step == 1 {
                        units.cut_blocks(lanes, &mut cuts)
                    } else {
                        units.cut_members(lanes, &mut cuts)
                    };
                    assert_eq!(cuts.len() - 1, lanes.min(units.count() / step), "{label}");
                    assert_eq!((cuts[0], cuts[cuts.len() - 1]), (0, units.count()));
                    let loads: Vec<u64> = cuts
                        .windows(2)
                        .map(|cut| {
                            assert!(cut[0] < cut[1] && cut[1] % step == 0, "{label}: {cuts:?}");
                            units.weight(cut[1]) - units.weight(cut[0])
                        })
                        .collect();
                    assert_eq!(loads.iter().max(), Some(&heaviest), "{label}");
                    let above = heaviest * lanes as u64 - member * members as u64;
                    assert!(above < heaviest_step * lanes as u64, "{label}: {loads:?}");
                    assert!(heaviest >= units.least_lane(lanes), "{label}");
                    if step == blocks.len() {
                        assert!(loads.is_sorted_by(|a, b| a >= b), "{label}: {loads:?}");
                    }
                    let mut next = 0;
                    for cut in cuts.windows(2) {
                        let mut parts = 0;
                        units
                            .calls(cut[0]..cut[1], |(first, count), range| {
                                assert_eq!(first * blocks.len() + range.start, next, "{label}");
                                assert!(count <= 5, "{label}");
                                parts += usize::from(range.len() < blocks.len());
                                next += (count - 1) * blocks.len() + range.len();
                                Ok::<_, ()>(())
                            })
                            .unwrap();
                        assert!(parts <= 2, "{label}: {parts} members in part");
                    }
                    assert_eq!(next, units.count(), "{label}");
                }
            }
        }

        let pool = crate::Pool::builder().threads(4).build().unwrap();
        CpuEngine::new(pool)
            .with_contraction_exec(|exec, _, _| {
                let round = exec
                    .token_ref()
                    .dispatch_cost(NonZeroUsize::new(4).unwrap());
                let (weights, order) = (members_of(&[7, 5]), [0, 1]);
                let mut cuts = Vec::new();
                for members in 2..40 {
                    let units = units(&weights, &order, members);
                    // At most one dispatch in all: whole members.
                    assert!(units.divide(exec, round, 4, &mut cuts), "{members}");
                    assert!(cuts.iter().all(|cut| cut % 2 == 0), "{members}: {cuts:?}");
                }
                let many = units(&weights, &order, 1001);
                assert!(many.divide(exec, round * 2000, 4, &mut cuts));
                assert!(cuts.iter().any(|cut| cut % 2 == 1), "{cuts:?}");
                let few = units(&weights, &order, 3);
                assert!(!few.divide(exec, round * 1000, 4, &mut cuts));
                Ok(())
            })
            .unwrap();
    }

    /// The destination slice of each block of [`packed_jobs`].
    fn destinations<'a, T>(jobs: &[DenseGemmBatchJob], mut out: &'a mut [T]) -> Vec<&'a mut [T]> {
        jobs.iter()
            .map(|job| out.split_off_mut(..job.rows * job.cols).unwrap_or_default())
            .collect()
    }

    /// What: blocks cut into uneven column pieces, fewer columns than pieces
    /// asked for elsewhere, an empty block and a whole one among them, give
    /// the scalar product for every pair of ops, without and with the
    /// destination's own value.
    #[test]
    fn column_pieces_match_the_scalar_product() {
        use num_complex::Complex64;
        let value = |i: usize| Complex64::new((0.37 * i as f64).sin(), (0.11 * i as f64).cos());
        let (jobs, ends) = packed_jobs(&[(5, 3, 7), (4, 2, 2), (0, 3, 4), (6, 1, 5)]);
        let [lhs, rhs] = [ends[1], ends[2]].map(|len| (0..len).map(value).collect::<Vec<_>>());
        let prior: Vec<_> = (100..100 + ends[0]).map(value).collect();
        let alpha = Complex64::new(0.75, -0.5);
        let entry =
            |data: &[Complex64], op, rows: usize, cols: usize, (i, j): (usize, usize)| match op {
                MatrixOp::Identity => data[i + j * rows],
                MatrixOp::Transpose => data[j + i * cols],
                MatrixOp::Adjoint => data[j + i * cols].conj(),
            };
        let mut engine = CpuEngine::new(crate::Pool::builder().threads(4).build().unwrap());
        let ops = [MatrixOp::Identity, MatrixOp::Transpose, MatrixOp::Adjoint];
        for (ops, beta) in ops
            .into_iter()
            .flat_map(|a| ops.map(|b| [a, b]))
            .flat_map(|ops| [Complex64::default(), Complex64::new(-0.25, 0.5)].map(|b| (ops, b)))
        {
            let blocks = GemmBlocks {
                jobs: &jobs,
                slots: &[0; 4],
                pieces: None,
                plans: &[],
                lhs: &lhs,
                rhs: &rhs,
                strides: [0; 3],
                ops,
                alpha,
                beta,
                new_memory: false,
            };
            let mut out = prior.clone();
            let mut destinations = destinations(&jobs, &mut out);
            engine
                .with_contraction_exec(|exec, _, _| {
                    blocks.run_cut(
                        exec,
                        &mut destinations,
                        &[3, 2, 1, 1],
                        &mut LaneTables::default(),
                    )
                })
                .unwrap()
                .unwrap();
            for job in &jobs {
                let (m, k, n) = (job.rows, job.contracted, job.cols);
                for (i, j) in (0..n).flat_map(|j| (0..m).map(move |i| (i, j))) {
                    let at = job.dst_offset + i + j * m;
                    let sum: Complex64 = (0..k)
                        .map(|l| {
                            entry(&lhs[job.lhs_offset..], ops[0], m, k, (i, l))
                                * entry(&rhs[job.rhs_offset..], ops[1], k, n, (l, j))
                        })
                        .sum();
                    let want = alpha * sum + beta * prior[at];
                    assert!(
                        (out[at] - want).norm() < 1e-14,
                        "{ops:?} {beta} {job:?} ({i}, {j}): {} for {want}",
                        out[at]
                    );
                }
            }
        }
    }

    /// The plan of an inner product, whose route decides no width, so that a
    /// block holding it is given its whole lane on every host.
    ///
    /// Why not the plan of the block itself: tcontract may decide its width
    /// from times fitted to the host's CPU, so the width is no fixed input.
    fn whole_lane_plan() -> Arc<ErasedPlan> {
        let job = batch_job((1, 2, 1), (0, 0, 0));
        erased_plan::<f64>(Geometry::new(&job, [MatrixOp::Identity; 2]).unwrap()).unwrap()
    }

    /// What: a block is cut into at most one piece per cache tile of its
    /// destination and one per column; one within a tile, or one the provider
    /// splits itself over its lane, stays whole.
    #[test]
    fn a_block_is_cut_by_its_destination_unless_the_provider_widens_it() {
        let tile = LaneGemm::tile_bytes() / size_of::<f64>();
        let parts = |exec: &Exec<'_>, (rows, cols): (usize, usize), share| {
            let blocks = GemmBlocks::<f64> {
                jobs: &[batch_job((rows, 1, cols), (0, 0, 0))],
                slots: &[0],
                pieces: None,
                plans: &[whole_lane_plan()],
                lhs: &[],
                rhs: &[],
                strides: [0; 3],
                ops: [MatrixOp::Identity; 2],
                alpha: 1.0,
                beta: 0.0,
                new_memory: false,
            };
            blocks.parts(0, &&mut [][..], exec, share)
        };
        let serial = Exec::serial();
        assert_eq!(parts(&serial, (tile / 8, 8), 1), 1);
        assert_eq!(parts(&serial, (tile / 8, 20), 1), 3);
        assert_eq!(parts(&serial, (4 * tile, 3), 1), 3);
        assert_eq!(parts(&serial, (4 * tile, 2), 1), 2);
        CpuEngine::new(crate::Pool::builder().threads(8).build().unwrap())
            .with_contraction_exec(|exec, _, _| {
                assert_eq!(parts(exec, (4 * tile, 3), 8), 1);
                assert_eq!(parts(exec, (4 * tile, 3), 1), 3);
                Ok(())
            })
            .unwrap();
    }

    /// What: a block larger than a cache tile stays whole beside two heavy
    /// ones that take their whole lanes, since the lanes are then even at
    /// those widths: two lanes run, and no piece is planned.
    #[test]
    fn blocks_even_at_their_providers_widths_stay_whole() {
        use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
        let light = (LaneGemm::tile_bytes() / (8 * size_of::<f64>()) + 1, 1, 8);
        // 120 times the light block's work.
        let heavy = (light.0, 30, 32);
        let (jobs, ends) = packed_jobs(&[heavy, heavy, light]);
        let [mut out, lhs, rhs] = ends.map(|len| vec![0.0_f64; len]);
        let ops = [MatrixOp::Identity; 2];
        // A lane's plan writes one element of its block, which nothing reads.
        let blocks = GemmBlocks {
            jobs: &jobs,
            slots: &[0, 0, 1],
            pieces: None,
            plans: &[
                whole_lane_plan(),
                erased_plan::<f64>(Geometry::new(&jobs[2], ops).unwrap()).unwrap(),
            ],
            lhs: &lhs,
            rhs: &rhs,
            strides: [0; 3],
            ops,
            alpha: 1.0,
            beta: 0.0,
            new_memory: false,
        };
        // One dispatch costs what the light block does.
        let flops = 2.0 * work::<f64>(&jobs[2]);
        let row = WidthCosts::flat(Duration::from_secs_f64(
            flops * tcontract::ns_per_flop() * 1e-9,
        ));
        let pool = crate::Pool::builder()
            .threads(8)
            .dispatch_costs(DispatchCosts::new(row, row, row))
            .build()
            .unwrap();
        let mut destinations = destinations(&jobs, &mut out);
        let recording = crate::probe::record();
        CpuEngine::new(pool)
            .with_contraction_exec(|exec, _, _| {
                driver::on_lanes(
                    exec,
                    &blocks,
                    &mut destinations,
                    &mut LaneTables::default(),
                    true,
                )
            })
            .unwrap()
            .unwrap();
        assert_eq!(recording.get(crate::probe::Event::GemmPlanLookup), 0);
        assert_eq!(recording.get(crate::probe::Event::BlockLanes), 2);
    }
}
