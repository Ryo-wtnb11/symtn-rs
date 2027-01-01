//! The block kernels' one lane driver: a kernel describes one block's work,
//! model and execution ([`BlockOp`]); the driver enters the kernel's guarded
//! engine entry, turns the work into times with the one cost function (a
//! composite block summing its stages', see [`BlockOp::serial`]), allocates
//! the lanes with [`lanes::allocate`] under the kernel's model and runs every
//! block on [`lanes::run_native`], returning the lowest-indexed failure. A
//! block of independent parts is first cut to the lane count ([`cuts`]).
//!
//! The model reaches the placement along one path: [`BlockOp::serial`] gives
//! the per-block times, and [`BlockOp::grant`] (or [`BlockOp::grant_row`],
//! its row at every width) with [`BlockOp::item`] the stage widths and the
//! modeled time at every lane width, seen by the placement as one
//! [`CostModel`] view per block (`BlockCost`), which every candidate scores
//! with and the reservations widen by. The weighted work
//! ([`BlockOp::work`]) feeds only the batch decision's query.

use std::num::NonZeroUsize;
use std::time::Duration;

use tcontract_exec::{BatchQuery, Exec, WorkModel};
use tenferro_cpu::CpuEngine;

use crate::cost::{self, estimate, work_model_ns, CostModel, Grant, Place};
use crate::lanes::{self, GrantKey, LaneAllocationCache, LaneTables};
use crate::tenferro_adapter::tenferro_error;
use crate::DenseError;

/// The guarded engine entry a kernel runs under: a panic inside either marks
/// the engine broken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    /// `CpuEngine::with_contraction_exec`, which also bounds the buffer
    /// pool's retention for the call.
    Contraction,
    /// `CpuEngine::with_linalg_pool`, the per-matrix factorizations' entry.
    Linalg,
}

/// The dependency whose own model turns a block's work into time, and the
/// family of its grant. A composite factorization block is of the
/// factorization kind; its products are priced at the GEMM rate within it
/// (see [`BlockOp::serial`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OpKind {
    /// tcontract's GEMM rate: the plan that runs the block is tcontract's.
    Gemm,
    /// The engine's `WorkModel`, from which tlinalg makes its own width
    /// decision for a factorization (see `factor::grant`).
    Factorization,
}

/// The estimated serial time of `work` weighted multiply-adds (four per
/// complex multiply-add) of kind `kind`.
///
/// Each kind uses the model of the dependency that executes the block, so the
/// scheduler and that dependency agree on the job's cost: tcontract's
/// `ns_per_flop` over `2 work` flops for GEMM, the engine work model (as
/// `tcontract-exec` `item_ns`) for a factorization. Neither is calibrated
/// here; both move to the providers' own estimates when they publish them.
pub(crate) fn cost(kind: OpKind, work: f64, model: &WorkModel) -> Duration {
    estimate(match kind {
        OpKind::Gemm => 2.0 * work * tcontract::ns_per_flop(),
        OpKind::Factorization => work_model_ns(model, work),
    })
}

/// A lane's blocks, handed out one by one to the visitor it is called with.
pub(crate) type LaneMembers<'v, J> = dyn FnMut(&mut dyn FnMut(&mut J)) + 'v;

/// One kernel's blocks: what the driver needs to cost and run each one.
/// Validation that must precede the entry, and the outputs a block produces,
/// stay with the kernel.
pub(crate) trait BlockOp: Sync {
    /// One block's exclusive state: its validated operands and its output.
    type Job: Send;
    /// One lane's state, made on the caller before the fork; its blocks run
    /// with it in order on the lane's thread.
    type Lane: Send;
    const ENTRY: Entry;
    const KIND: OpKind;
    /// The `DenseError` label of a refused entry.
    const LABEL: &'static str;

    /// The block's weighted multiply-adds, as its provider estimates them:
    /// the batch decision's mean work, not a time.
    fn work(&self, index: usize, job: &Self::Job) -> f64;

    /// Block `index`'s serial time, from its weighted work `work`: the
    /// kind's [`cost`], or for a composite block of sequential stages the
    /// saturating sum of its stages' own costs.
    fn serial(&self, _: usize, _: &Self::Job, model: &WorkModel, work: f64) -> Duration {
        cost(Self::KIND, work, model)
    }

    /// Whether a block may hold independent parts, which
    /// [`parts`](Self::parts) counts and [`run_cut`](Self::run_cut) cuts.
    const DIVISIBLE: bool = false;

    /// The independent parts of block `index`, at least one: the most pieces
    /// it can be cut into, where its lane would hold `share` slots of `exec`
    /// were it whole.
    fn parts(&self, _index: usize, _job: &Self::Job, _exec: &Exec<'_>, _share: usize) -> usize {
        1
    }

    /// Block `index`'s time on a lane of `share` slots when it stays whole,
    /// as [`cuts`] compares it with its pieces: by default its serial time.
    fn whole(
        &self,
        _index: usize,
        _job: &Self::Job,
        _exec: &Exec<'_>,
        _share: usize,
        serial: Duration,
    ) -> Duration {
        serial
    }

    /// Runs `jobs` with block `j` cut into `pieces[j]` near-equal pieces,
    /// each a block of its own on [`on_lanes`], and gives every block one
    /// outcome. Called only for a [`DIVISIBLE`](Self::DIVISIBLE) kernel.
    fn run_cut(
        &self,
        _exec: &mut Exec<'_>,
        _jobs: &mut [Self::Job],
        _pieces: &[usize],
        _tables: &mut LaneTables,
    ) -> tenferro_tensor::Result<lanes::Outcome<DenseError>> {
        unreachable!("the kernel's blocks are not divisible")
    }

    /// What block `index` shares with the blocks that are to run on one lane
    /// ([`LaneTables::gather`]). `None` for every block, or for none.
    fn stretch(&self, _index: usize, _job: &Self::Job) -> Option<[usize; 2]> {
        None
    }

    /// Whether [`grant`](Self::grant) models block `index`'s provider
    /// width. A batch holding a block it does not model keeps the baseline
    /// placement, without the search.
    fn modeled(&self, _: usize, _: &Self::Job) -> bool {
        true
    }

    /// The widths block `index`'s stages take on a lane of `budget`
    /// reserved slots of `exec`, for a block of serial time `serial`: the
    /// placement's model of each stage provider's own width decision,
    /// composed from that provider's public decisions ([`cost::single`]
    /// for a single-stage block). Consulted only for a batch whose every
    /// block is [`modeled`](Self::modeled).
    fn grant(
        &self,
        index: usize,
        job: &Self::Job,
        exec: &Exec<'_>,
        budget: usize,
        serial: Duration,
    ) -> Grant;

    /// [`grant`](Self::grant) at every lane width: `row[w - 1]` is block
    /// `index`'s stage widths on a lane of `w` slots, for each `w` in
    /// `1..=row.len()`; `scratch` is the caller's reusable buffer. One query
    /// per width unless the kind fills the row from width profiles (see
    /// `factor::grant_row`).
    fn grant_row(
        &self,
        index: usize,
        job: &Self::Job,
        exec: &Exec<'_>,
        serial: Duration,
        row: &mut [Grant],
        _scratch: &mut Vec<NonZeroUsize>,
    ) {
        for (width, cell) in (1..).zip(row) {
            *cell = self.grant(index, job, exec, width, serial);
        }
    }

    /// Block `index`'s modeled time on a lane of `exec` where its stages
    /// take `grant` (see [`cost::item_time`]): a composite block sums its
    /// stages' times at their own widths, each parallel stage paying its own
    /// dispatch.
    fn item(
        &self,
        _: usize,
        _: &Self::Job,
        exec: &Exec<'_>,
        serial: Duration,
        grant: Grant,
    ) -> Duration {
        cost::item_time(cost::Place::Exec(exec), serial, grant[0])
    }

    /// What block `index`'s [`grant`](Self::grant) depends on besides its
    /// serial time, the context and the op's [`OpKind`] (see [`GrantKey`]).
    fn grant_key(&self, index: usize, job: &Self::Job) -> GrantKey;

    /// Builds one lane's [`Lane`](Self::Lane) from that lane's blocks
    /// (`visit` hands out each one) on a context of the lane's share.
    fn lane(&self, jobs: &mut LaneMembers<'_, Self::Job>, exec: &Exec<'_>) -> Self::Lane;

    /// Runs block `index` on its lane's execution context with its lane's
    /// scratch.
    fn run(
        &self,
        index: usize,
        job: &mut Self::Job,
        lane: &mut Self::Lane,
        exec: Exec<'_>,
    ) -> Result<(), DenseError>;
}

/// The runner's view of a kernel's blocks.
struct Running<'a, B> {
    op: &'a B,
    count: usize,
}

impl<B: BlockOp> lanes::Work for Running<'_, B> {
    type Job = B::Job;
    type Lane = B::Lane;
    type Error = DenseError;
    fn count(&self) -> usize {
        self.count
    }
    fn run(
        &self,
        job: usize,
        state: &mut B::Job,
        lane: &mut B::Lane,
        exec: Exec<'_>,
    ) -> Result<(), DenseError> {
        self.op.run(job, state, lane, exec)
    }
}

/// Runs every block of `jobs` on `cpu`'s lanes inside `B::ENTRY`, placed in
/// `tables`, and returns the lowest-indexed block's error. Every block runs
/// even after another fails; a panicking block unwinds after the lanes join
/// and leaves the engine broken.
pub(crate) fn drive<B: BlockOp>(
    cpu: &mut CpuEngine,
    op: &B,
    jobs: &mut [B::Job],
    tables: &mut LaneTables,
) -> Result<(), DenseError> {
    let entered = match B::ENTRY {
        Entry::Contraction => {
            cpu.with_contraction_exec(|exec, _, _| on_lanes(exec, op, jobs, tables, true))
        }
        Entry::Linalg => cpu.with_linalg_pool(|exec, _| on_lanes(exec, op, jobs, tables, true)),
    };
    entered
        .map_err(|err| tenferro_error(B::LABEL, err))?
        .map_err(|(_, error)| error)
}

/// Places `jobs` of `op` on `exec` into `tables`: each block's work turned
/// into its serial time by [`BlockOp::serial`], and [`lanes::allocate`]
/// offered the blocks' model only where it can search and every block is
/// modeled, through `cache` (the process-global lane-allocation cache in
/// production).
///
/// On a context of one slot every block is priced by the kind's [`cost`]
/// alone: whatever the policy, its batch decision is one lane, so the
/// placement is one sequential lane and no time is read but the total, whose
/// width is one; a composite block's stages are not priced there.
///
/// Returns the blocks' serial times, whose buffer is `tables`', and their
/// total weighted work.
pub(crate) fn place<B: BlockOp>(
    exec: &Exec<'_>,
    op: &B,
    jobs: &[B::Job],
    cache: &LaneAllocationCache,
    tables: &mut LaneTables,
) -> (Vec<Duration>, f64) {
    let work_model = exec.batch_policy().model;
    let staged = exec.budget() >= 2;
    let mut total_work = 0.0;
    let mut times = tables.take_times();
    // One `extend` reserves from the job iterator's size hint up front.
    times.extend(jobs.iter().enumerate().map(|(index, job)| {
        let work = op.work(index, job);
        total_work += work;
        if staged {
            op.serial(index, job, &work_model, work)
        } else {
            cost(B::KIND, work, &work_model)
        }
    }));
    let mean_work = total_work / jobs.len().max(1) as f64;
    // Admission is read only where the allocation can search, so a serial or
    // forced allocation computes no grant input for its blocks.
    let modeled = staged
        && lanes::searchable(exec, &times, mean_work)
        && jobs
            .iter()
            .enumerate()
            .all(|(index, job)| op.modeled(index, job));
    let model = modeled.then_some(|index, serial| BlockCost {
        op,
        index,
        job: &jobs[index],
        serial,
    });
    lanes::allocate(
        exec,
        &times,
        (B::KIND, |j| op.grant_key(j, &jobs[j])),
        mean_work,
        model,
        cache,
        tables,
    );
    (times, total_work)
}

/// How many pieces each block of `jobs` is cut into, or `None` where every
/// block stays whole: the batch runs on one lane, no block holds more than
/// one part, or the whole blocks already balance. `longest` gives the time
/// ([`BlockOp::whole`]) of the fullest lane of the whole blocks' placement,
/// and `share` the slots of a block's lane in it.
///
/// Why the parts are counted at those shares although a cut places its pieces
/// on other lanes: a block is worth keeping whole only if its provider splits
/// it where it would run whole. The placement of the whole blocks is computed
/// before any cut, so the shares are given and nothing is solved for.
///
/// The lane count L is the one the placement would take were every part a
/// block of its own ([`lanes::capacity`]), so it is known before the lanes
/// are filled and one-lane batches ask nothing of their blocks. A cut block
/// becomes L pieces, or its parts if fewer, which gives each lane a piece of
/// every block. The lanes then differ by at most one part per block, so none
/// exceeds the mean load by more than `(L - 1) / L` of one part of every
/// block. Whole blocks within that bound are kept: a cut might not shorten
/// the longest lane, and every piece costs a registration.
///
/// Why whole blocks more than `1 / L` above the mean are cut all the same:
/// the bound is loose where blocks have few parts, and counts a block of one
/// part in full. If such a block fills a lane alone, a cut gains nothing by
/// the estimates, but those are not comparable between orders (see below):
/// a needless cut costs a few percent, a missed one multiples.
///
/// Why not cut only the blocks above the mean load: the providers' estimates
/// are far too small for small orders, so the blocks they call negligible
/// are what unbalances the lanes.
///
/// A batch of one block follows the same rule, since one block is one lane.
/// Its pieces are the split its provider would make over the same lanes, but
/// they also spread the kernel's own passes over the block (LQ's transposes,
/// a polar's products, the gauge) and exist under a forced policy, whose
/// decision for one block is one lane.
fn cuts<B: BlockOp>(
    exec: &Exec<'_>,
    op: &B,
    jobs: &[B::Job],
    times: &[Duration],
    total_work: f64,
    share: impl Fn(usize) -> usize,
    longest: impl FnOnce() -> Duration,
) -> Option<Vec<usize>> {
    if !B::DIVISIBLE || exec.budget() < 2 {
        return None;
    }
    let query = |items: usize| BatchQuery::new(items, total_work / items as f64);
    let parts_of = |index: usize| op.parts(index, &jobs[index], exec, share(index));
    let mut parts = jobs.len();
    let (_, lanes) = lanes::capacity(exec, times, || {
        parts = (0..jobs.len()).map(parts_of).sum();
        query(parts)
    });
    if lanes < 2 || parts == jobs.len() {
        return None;
    }
    let total: u128 = times.iter().map(Duration::as_nanos).sum();
    // One part of every block, rounded up to the estimates' nanoseconds.
    let part: u128 = (times.iter().enumerate())
        .map(|(index, time)| time.as_nanos().div_ceil(parts_of(index) as u128))
        .sum();
    let wide = lanes as u128;
    if longest().as_nanos() * wide <= total + (total / wide).min((wide - 1) * part) {
        return None;
    }
    let pieces: Vec<usize> = (0..jobs.len())
        .map(|index| parts_of(index).min(lanes))
        .collect();
    let count = pieces.iter().sum::<usize>();
    // A work model that admits lanes only for more items than there are
    // pieces would run the pieces on one lane; the whole blocks keep their
    // providers' own split there.
    (lanes::capacity(exec, times, || query(count)).1 > 1).then_some(pieces)
}

/// Block `index` of a kernel, of serial time `serial`, as the placement's
/// [`CostModel`]: a view of borrows built per query, so pricing a block
/// copies nothing and dispatches statically.
///
/// Why the kernels keep `&Exec` rather than take a [`Place`]: every block
/// model is a provider query on a lane context (a GEMM plan's width, the
/// factorization's width rule over the engine work model), so this view is
/// the one place a [`Place`] becomes that context. The lanes price blocks
/// only on [`Place::Exec`]; any other place reserves the lane, as a GEMM
/// plan that decides no width asks.
struct BlockCost<'a, B: BlockOp> {
    op: &'a B,
    index: usize,
    job: &'a B::Job,
    serial: Duration,
}

impl<B: BlockOp> CostModel for BlockCost<'_, B> {
    type Time = Duration;

    fn grant(&self, place: Place<'_>, budget: usize) -> Grant {
        match lane(place) {
            Some(exec) => self
                .op
                .grant(self.index, self.job, exec, budget, self.serial),
            None => cost::single(budget),
        }
    }

    fn grant_row(&self, place: Place<'_>, row: &mut [Grant], scratch: &mut Vec<NonZeroUsize>) {
        match lane(place) {
            Some(exec) => self
                .op
                .grant_row(self.index, self.job, exec, self.serial, row, scratch),
            None => {
                for (budget, cell) in (1..).zip(row) {
                    *cell = cost::single(budget);
                }
            }
        }
    }

    fn time(&self, place: Place<'_>, grant: Grant) -> Duration {
        match lane(place) {
            Some(exec) => self.op.item(self.index, self.job, exec, self.serial, grant),
            None => cost::item_time(place, self.serial, grant[0]),
        }
    }
}

/// The lane context of `place`, which the lanes always price on.
fn lane<'p>(place: Place<'p>) -> Option<&'p Exec<'p>> {
    debug_assert!(place.exec().is_some(), "a block is priced on its lane");
    place.exec()
}

/// Runs every block of `jobs` on the lanes `exec` gives them: cut as [`cuts`]
/// decides where `divide`, each whole otherwise, as [`BlockOp::run_cut`]
/// runs the pieces.
pub(crate) fn on_lanes<B: BlockOp>(
    exec: &mut Exec<'_>,
    op: &B,
    jobs: &mut [B::Job],
    tables: &mut LaneTables,
    divide: bool,
) -> tenferro_tensor::Result<lanes::Outcome<DenseError>> {
    // One job needs the same share without heap placement or lane staging.
    if let [job] = jobs {
        let work = op.work(0, job);
        let model = &exec.batch_policy().model;
        let serial = if exec.budget() >= 2 {
            op.serial(0, job, model, work)
        } else {
            cost(B::KIND, work, model)
        };
        let (share, _) = lanes::capacity(exec, &[serial], || BatchQuery::new(1, work));
        let one = std::slice::from_ref(job);
        let longest = || op.whole(0, job, exec, share, serial);
        let pieces = divide.then(|| cuts(exec, op, one, &[serial], work, |_| share, longest));
        if let Some(pieces) = pieces.flatten() {
            return op.run_cut(exec, jobs, &pieces, tables);
        }
        if share > exec.budget() {
            return Err(tenferro_tensor::Error::backend_source(
                "Exec::fork_sized",
                lanes::Refusal::Context(tenferro_cpu::threadteam::Error::SharesExceedBudget {
                    budget: exec.budget(),
                    sum: share,
                }),
            ));
        }
        let lane_exec = exec
            .reborrow()
            .limit(std::num::NonZeroUsize::new(share).unwrap_or(std::num::NonZeroUsize::MIN));
        let mut lane = op.lane(&mut |each| each(job), &lane_exec);
        #[cfg(test)]
        crate::probe::add(crate::probe::Event::BlockLanes, 1);
        return Ok(op
            .run(0, job, &mut lane, lane_exec)
            .map_err(|error| (0, error)));
    }
    let (times, total_work) = place(exec, op, jobs, lanes::lane_allocations(), tables);
    let placement = tables.placement();
    let longest = || {
        (0..placement.lanes())
            .map(|lane| {
                let share = placement.share(lane);
                let whole = |&j: &usize| op.whole(j, &jobs[j], exec, share, times[j]);
                placement.jobs(lane).iter().map(whole).sum()
            })
            .max()
            .unwrap_or_default()
    };
    let share = |index| placement.share_of(index);
    let pieces = divide.then(|| cuts(exec, op, jobs, &times, total_work, share, longest));
    if let Some(pieces) = pieces.flatten() {
        tables.keep_times(times);
        return op.run_cut(exec, jobs, &pieces, tables);
    }
    let stretch = |j: usize| op.stretch(j, &jobs[j]);
    if !jobs.is_empty() && stretch(0).is_some() {
        tables.gather(&times, stretch);
    }
    tables.keep_times(times);
    let placement = tables.placement();
    #[cfg(test)]
    crate::probe::add(
        crate::probe::Event::BlockLanes,
        (0..placement.lanes())
            .filter(|&lane| !placement.jobs(lane).is_empty())
            .count(),
    );
    let mut lane_states = Vec::with_capacity(placement.lanes());
    for l in 0..placement.lanes() {
        let lane_exec = exec.reborrow().limit(
            std::num::NonZeroUsize::new(placement.share(l)).unwrap_or(std::num::NonZeroUsize::MIN),
        );
        let members = placement.jobs(l);
        let mut visit = |each: &mut dyn FnMut(&mut B::Job)| {
            for &j in members {
                each(&mut jobs[j]);
            }
        };
        lane_states.push(op.lane(&mut visit, &lane_exec));
    }
    let running = Running {
        op,
        count: jobs.len(),
    };
    lanes::run_native(
        exec.reborrow(),
        &running,
        lanes::Placed { tables },
        jobs,
        &mut lane_states,
    )
    .map_err(|refused| tenferro_tensor::Error::backend_source("Exec::fork_sized", refused))
}
