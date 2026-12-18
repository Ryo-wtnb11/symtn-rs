use super::*;

/// The job bodies of a batch. Job indices are dense and stable for one
/// placement and its run.
pub trait Work: Sync {
    /// One job's exclusive state.
    type Job: Send;
    /// One lane's state (its initialized source and destination buffers),
    /// kept for the whole call and lent to every job the lane runs.
    type Lane: Send;
    type Error: Send;

    /// The number of jobs J.
    fn count(&self) -> usize;

    /// The weight of jobs `0..end`, nondecreasing in `end` and zero at zero:
    /// [`Split`] cuts its leaves at equal shares of it. Every job weighs one
    /// unless the work says otherwise.
    fn prefix_weight(&self, end: usize) -> u64 {
        end as u64
    }

    /// Runs `job` on `exec`, whose budget is its lane's share under
    /// `Placed` and the job's own token under the other assignments: a
    /// movement body dispatches at most that many participants and checks,
    /// under `Auto`, that its estimate pays for its final fork on `exec`'s
    /// token (running inline otherwise), and a provider body hands `exec` to
    /// the provider as its whole offer.
    fn run(
        &self,
        job: usize,
        state: &mut Self::Job,
        lane: &mut Self::Lane,
        exec: Exec<'_>,
    ) -> Result<(), Self::Error>;
}

type ParkedRef = (usize, &'static mut ());

/// `vec`'s allocation, emptied, for elements of another lifetime or type of
/// the same layout. Shared with symtn-operations, whose lane tables keep
/// their allocation the same way.
///
/// Why not a transmute: this crate forbids unsafe code. std collects a mapped
/// `vec::IntoIter` in place when the layouts match; that is an optimization,
/// not a documented guarantee, so the warm allocation tests pin it (a
/// regression would reallocate, never misbehave).
pub fn recycle<A, B>(mut vec: Vec<A>) -> Vec<B> {
    vec.clear();
    vec.into_iter().map(|_| unreachable!("emptied")).collect()
}

/// A run's job outcome: every job succeeded, or the lowest-indexed failing
/// job and its error.
pub type Outcome<E> = Result<(), (usize, E)>;

/// How [`run_native`] lends a batch's jobs to the slots of its context:
/// [`Split`], [`Each`] or the block kernels' `Placed`.
pub trait Assignment<W: Work>: sealed::Assign<W> {}

impl<W: Work, A: sealed::Assign<W>> Assignment<W> for A {}

mod sealed {
    use super::*;

    pub trait Assign<W: Work> {
        fn run(
            self,
            exec: Exec<'_>,
            work: &W,
            states: &mut [W::Job],
            lanes: &mut [W::Lane],
        ) -> Result<Outcome<W::Error>, Refusal<threadteam::Error>>;
    }
}

/// The jobs split over `min(threads, jobs)` leaves, all forked at once:
/// [`split_leaves`] over the work's [`Work::prefix_weight`] gives each leaf
/// its job range and slot share, and the whole token is shared. Each leaf
/// runs its jobs in order on its share.
///
/// The call lends its one lane state (`lanes[0]`) to the first leaf and
/// divides it before the fork, left to right: for each leaf but the last,
/// `split` shrinks the remainder to that leaf's lane and returns the rest,
/// with `Cut { job, left: 1, threads }` naming the next leaf's first job and
/// the leaves left including this one. A failing `split` runs no job; it is
/// reported as the first job of the leaf it was cutting.
///
/// A leaf stops at its first failing job while the other leaves still run;
/// the lowest failing job is returned, so every job before it in its leaf
/// succeeded.
///
/// Each leaf's lane and failure are held on the stack, in one frame of the
/// sequential cut descent per leaf: for `q <= exec.budget()` leaves the
/// descent takes about `q * (size_of::<W::Lane>() + size_of::<Option<(usize,
/// W::Error)>>())` plus a small fixed frame per leaf. `tables` keeps the
/// leaf ranges, shares and slots between calls, so a warm call allocates
/// nothing, whether or not a job fails.
#[derive(Debug)]
pub struct Split<'t, F> {
    pub threads: usize,
    pub split: F,
    pub tables: &'t mut SplitTables,
}

/// Where a [`Split`] cuts its remainder lane: `job` is the next leaf's first
/// job, and `left` of the remainder's `threads` leaves stay with the lane
/// being cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub job: usize,
    pub left: usize,
    pub threads: usize,
}

/// Each job alone on one slot, contiguous: the context must hold one slot
/// per job, and job `j` borrows lane state `j`. Every job runs, and the
/// lowest failing one is returned. The call allocates its slot and share
/// vectors.
#[derive(Clone, Copy, Debug)]
pub struct Each;

/// The leaf ends, shares and slots of [`Split`]: each call clears and
/// refills them, so a warm run reuses their capacity. The slots are empty
/// between calls; the ends and shares keep the last call's values, which no
/// later call reads.
#[derive(Debug, Default)]
pub struct SplitTables {
    ends: Vec<usize>,
    shares: Vec<usize>,
    leaves: Vec<ParkedLeaf>,
}

/// A clone starts empty: the tables hold no state between calls.
impl Clone for SplitTables {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SplitTables {
    /// The capacities kept, in bytes.
    pub fn retained_bytes(&self) -> usize {
        words(self.ends.capacity() + self.shares.capacity()).saturating_add(
            self.leaves
                .capacity()
                .saturating_mul(std::mem::size_of::<ParkedLeaf>()),
        )
    }
}

/// A [`Leaf`] slot of [`SplitTables`] between calls.
type ParkedLeaf = Leaf<'static, (), (), ()>;

/// One leaf of [`Split`]: its lane, its jobs' states, its first job and its
/// first failure.
#[derive(Debug)]
struct Leaf<'a, J, L, E> {
    lane: &'a mut L,
    states: &'a mut [J],
    first: usize,
    failure: &'a mut Option<(usize, E)>,
}

/// Visits the leaves of [`Split`] over `items` jobs, `threads` logical
/// threads and `budget >= threads` slots, in job order: each leaf's job
/// range and slot share. `weight(end)` is the weight of jobs `0..end`
/// ([`Work::prefix_weight`]); without weight (all jobs zero) jobs count one.
///
/// There are `q = min(threads, items)` leaves (one empty leaf for no job),
/// each with at least one job, and leaf `l` has `budget / q` slots
/// plus one for `l < budget % q`. Cut `k` is the job boundary whose weight
/// is nearest `k * W / q` for the total weight `W` (the upper one on a
/// tie), moved only as far as each leaf needs to keep a job. A cut moved
/// off its nearest boundary leaves a one-job leaf beside it; every other cut
/// lies within half a job of its target. So every leaf weighs at most
/// `W / q + w_max` for the heaviest job `w_max`.
///
/// Why weight, not job count: a job is a unit of movement whose size the
/// structure fixes (a destination hull run, a pack column), and one run can
/// hold many times another's elements; equal counts then leave the lanes of
/// light jobs idle while one lane moves most of the data.
///
/// O(q log items) calls of `weight`; nothing is allocated.
pub fn split_leaves(
    items: usize,
    threads: usize,
    budget: usize,
    weight: &impl Fn(usize) -> u64,
    leaf: &mut impl FnMut(core::ops::Range<usize>, usize),
) {
    let q = threads.min(items).max(1);
    let total = weight(items);
    let at = |end: usize| -> u128 {
        if total == 0 {
            end as u128
        } else {
            u128::from(weight(end))
        }
    };
    let total = at(items);
    let mut start = 0;
    for l in 0..q {
        let end = if l + 1 == q {
            items
        } else {
            // Scaled by q: cut k = l + 1 targets k * total.
            let target = (l as u128 + 1) * total;
            let scaled = |end: usize| at(end) * q as u128;
            let (lo, hi) = (start + 1, items - (q - l - 1));
            // The first boundary in lo..=hi reaching the target, or hi.
            let (mut a, mut b) = (lo, hi);
            while a < b {
                let mid = a + (b - a) / 2;
                if scaled(mid) >= target {
                    b = mid;
                } else {
                    a = mid + 1;
                }
            }
            if a > lo && target - scaled(a - 1) < scaled(a).saturating_sub(target) {
                a - 1
            } else {
                a
            }
        };
        leaf(start..end, budget / q + usize::from(l < budget % q));
        start = end;
    }
}

/// The lanes of `tables`' placement, each one `fork_sized` child of exactly
/// its share; lane `l` borrows lane state `l`, and every job runs on its
/// lane's whole share. Every job runs, and the lowest failing job is
/// returned.
#[derive(Debug)]
pub(crate) struct Placed<'a> {
    pub(crate) tables: &'a mut LaneTables,
}

/// Runs every job of `assignment` on `exec` with exclusive access to its own
/// `states` entry, and returns the lowest-indexed job's failure, as each
/// [`Assignment`] describes.
///
/// A panic unwinds after the forks join. The outer error, before any job
/// ran, is a [`Refusal`]: `states` not holding one entry per job (the
/// placement's under `Placed`, `work`'s count otherwise), `lanes` holding
/// fewer entries than the placement has lanes (`Placed`), the work has jobs
/// ([`Each`]) or none for a nonempty [`Split`], or threadteam's refusal of
/// the lane shares (`Placed`) or of one slot per job ([`Each`]).
pub fn run_native<W: Work, A: Assignment<W>>(
    exec: Exec<'_>,
    work: &W,
    assignment: A,
    states: &mut [W::Job],
    lanes: &mut [W::Lane],
) -> Result<Outcome<W::Error>, Refusal<threadteam::Error>> {
    sealed::Assign::run(assignment, exec, work, states, lanes)
}

/// Why a run did not start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal<R> {
    /// The context's refusal: threadteam's, of lane shares or slots, before
    /// any job.
    Context(R),
    /// `states` holds `given` entries for `jobs` jobs.
    States { jobs: usize, given: usize },
    /// `lanes` holds `given` entries where `needed` are lent.
    Lanes { needed: usize, given: usize },
}

impl<R: std::fmt::Display> std::fmt::Display for Refusal<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Context(refused) => refused.fmt(f),
            Self::States { jobs, given } => {
                write!(f, "{given} job states were given for {jobs} jobs")
            }
            Self::Lanes { needed, given } => {
                write!(f, "{given} lane states were given where {needed} are lent")
            }
        }
    }
}

impl<R: std::error::Error + 'static> std::error::Error for Refusal<R> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Context(refused) => Some(refused),
            _ => None,
        }
    }
}

/// One state per job and at least `needed` lane states, or the refusal.
fn supply<R>(jobs: usize, states: usize, needed: usize, lanes: usize) -> Result<(), Refusal<R>> {
    if states != jobs {
        return Err(Refusal::States {
            jobs,
            given: states,
        });
    }
    if lanes < needed {
        return Err(Refusal::Lanes {
            needed,
            given: lanes,
        });
    }
    Ok(())
}

impl<W: Work> sealed::Assign<W> for Placed<'_> {
    fn run(
        self,
        exec: Exec<'_>,
        work: &W,
        states: &mut [W::Job],
        lanes: &mut [W::Lane],
    ) -> Result<Outcome<W::Error>, Refusal<threadteam::Error>> {
        let placement = &self.tables.placement;
        supply(
            placement.lane_of.len(),
            states.len(),
            placement.lanes(),
            lanes.len(),
        )?;
        run_placed(exec, work, self.tables, states, lanes).map_err(Refusal::Context)
    }
}

impl<W: Work> sealed::Assign<W> for Each {
    fn run(
        self,
        exec: Exec<'_>,
        work: &W,
        states: &mut [W::Job],
        lanes: &mut [W::Lane],
    ) -> Result<Outcome<W::Error>, Refusal<threadteam::Error>> {
        let jobs = work.count();
        supply(jobs, states.len(), jobs, lanes.len())?;
        let Some(width) = NonZeroUsize::new(jobs) else {
            return Ok(Ok(()));
        };
        // A narrower context keeps its budget under `limit`, so the fork
        // refuses the one-slot shares before any job.
        let (workspace, policy) = (exec.workspace(), *exec.batch_policy());
        let mut slots: Vec<_> = states.iter_mut().zip(lanes.iter_mut()).collect();
        let shares = vec![1; jobs];
        let failure = Mutex::new(None);
        exec.limit(width)
            .into_token()
            .fork_sized_slots(&shares, &mut slots, |job, (state, lane), token| {
                let mut exec = Exec::from_token(token, workspace, policy);
                if let Some(failed) = run_job(work, job, state, lane, &mut exec) {
                    keep_lowest(&failure, failed);
                }
            })
            .map_err(Refusal::Context)?;
        let failure = failure.into_inner().unwrap_or_else(PoisonError::into_inner);
        Ok(failure.map_or(Ok(()), Err))
    }
}

impl<W: Work, F> sealed::Assign<W> for Split<'_, F>
where
    F: Fn(&mut W::Lane, Cut) -> Result<W::Lane, W::Error> + Sync,
{
    fn run(
        self,
        mut exec: Exec<'_>,
        work: &W,
        states: &mut [W::Job],
        lanes: &mut [W::Lane],
    ) -> Result<Outcome<W::Error>, Refusal<threadteam::Error>> {
        let jobs = work.count();
        supply(jobs, states.len(), usize::from(jobs > 0), lanes.len())?;
        if states.is_empty() {
            return Ok(Ok(()));
        }
        let threads = self.threads.clamp(1, exec.budget());
        let lane = &mut lanes[0];
        if threads == 1 || jobs == 1 {
            let failure = states
                .iter_mut()
                .enumerate()
                .find_map(|(job, state)| run_job(work, job, state, lane, &mut exec));
            return Ok(failure.map_or(Ok(()), Err));
        }
        let SplitTables {
            ends,
            shares,
            leaves,
        } = self.tables;
        ends.clear();
        shares.clear();
        split_leaves(
            jobs,
            threads,
            exec.budget(),
            &|end| work.prefix_weight(end),
            &mut |range, share| {
                ends.push(range.end);
                shares.push(share);
            },
        );
        let descent = Descent {
            work,
            divide: &self.split,
            ends,
            shares,
        };
        let (kept, ran) = descent.cut(recycle(std::mem::take(leaves)), lane, states, exec);
        *leaves = kept;
        let failure = ran.map_err(Refusal::Context)?;
        Ok(failure.map_or(Ok(()), Err))
    }
}

/// The fixed inputs of [`Split`]'s cut descent.
struct Descent<'r, W, F> {
    work: &'r W,
    divide: &'r F,
    ends: &'r [usize],
    shares: &'r [usize],
}

/// A [`Split`] run's lowest failure, or the fork's refusal.
type Ran<E> = Result<Option<(usize, E)>, threadteam::Error>;

impl<W: Work, F> Descent<'_, W, F>
where
    F: Fn(&mut W::Lane, Cut) -> Result<W::Lane, W::Error> + Sync,
{
    /// Adds the next leaf, on `lane` and the first of `states`, to `leaves`;
    /// cuts the remainder off `lane` and descends into it, or, at the last
    /// leaf, forks every leaf at once. Returns `leaves`' allocation and the
    /// run's lowest failure; a failed cut is reported as its leaf's first
    /// job, and no job runs.
    ///
    /// Why a recursion rather than a loop: each leaf's lane is a value the
    /// previous cut returned, and its failure a value its leaf writes; this
    /// frame holds both while the fork runs, so no per-call storage of
    /// `W::Lane` or `W::Error` is needed and no failure is shared.
    fn cut<'a>(
        &self,
        leaves: Vec<Leaf<'a, W::Job, W::Lane, W::Error>>,
        lane: &'a mut W::Lane,
        states: &'a mut [W::Job],
        exec: Exec<'_>,
    ) -> (Vec<ParkedLeaf>, Ran<W::Error>) {
        let k = leaves.len();
        let first = k.checked_sub(1).map_or(0, |prev| self.ends[prev]);
        let q = self.ends.len();
        let mut failure = None;
        // Narrowed to this frame, which holds the new leaf's failure.
        let mut leaves: Vec<Leaf<'_, W::Job, W::Lane, W::Error>> = leaves;
        if k + 1 == q {
            leaves.push(Leaf {
                lane,
                states,
                first,
                failure: &mut failure,
            });
            let ran = self.fork(&mut leaves, exec).map(|()| {
                // Leaves ascend by job, so the first failure is the lowest.
                leaves.iter_mut().find_map(|leaf| leaf.failure.take())
            });
            return (recycle(leaves), ran);
        }
        let end = self.ends[k];
        let cut = Cut {
            job: end,
            left: 1,
            threads: q - k,
        };
        let mut rest = match (self.divide)(lane, cut) {
            Ok(rest) => rest,
            Err(error) => return (recycle(leaves), Ok(Some((first, error)))),
        };
        let (mine, others) = states.split_at_mut(end - first);
        leaves.push(Leaf {
            lane,
            states: mine,
            first,
            failure: &mut failure,
        });
        self.cut(leaves, &mut rest, others, exec)
    }

    /// Runs every leaf as one child of `exec`'s token, on its share.
    fn fork(
        &self,
        leaves: &mut [Leaf<'_, W::Job, W::Lane, W::Error>],
        exec: Exec<'_>,
    ) -> Result<(), threadteam::Error> {
        let (workspace, policy) = (exec.workspace(), *exec.batch_policy());
        exec.into_token()
            .fork_sized_slots(self.shares, leaves, |_, leaf, token| {
                let mut exec = Exec::from_token(token, workspace, policy);
                let Leaf {
                    lane,
                    states,
                    first,
                    failure,
                } = leaf;
                **failure = states
                    .iter_mut()
                    .enumerate()
                    .find_map(|(i, state)| run_job(self.work, *first + i, state, lane, &mut exec));
            })
    }
}
/// Keeps `failure` in `first` unless a lower job's failure is there.
fn keep_lowest<E>(first: &Mutex<Option<(usize, E)>>, failure: (usize, E)) {
    let mut first = first.lock().unwrap_or_else(PoisonError::into_inner);
    if first.as_ref().is_none_or(|&(j, _)| failure.0 < j) {
        *first = Some(failure);
    }
}

/// Runs `job` on `exec`; its failure, if any, with its index.
fn run_job<W: Work>(
    work: &W,
    job: usize,
    state: &mut W::Job,
    lane: &mut W::Lane,
    exec: &mut Exec<'_>,
) -> Option<(usize, W::Error)> {
    work.run(job, state, lane, exec.reborrow())
        .err()
        .map(|error| (job, error))
}

/// One lane of [`Placed`]: its range of the flat job arena, the
/// count filled so far, and its lane state.
#[derive(Debug)]
struct Lent<'r, 'a, 'b, S, L> {
    jobs: &'r mut [Option<(usize, &'b mut S)>],
    filled: usize,
    lane: &'a mut L,
}

/// The flat job arena and the per-lane parts of [`Placed`], kept empty
/// between calls so a warm run reuses their capacity.
#[derive(Debug, Default)]
pub(super) struct Arena {
    slots: Vec<Option<ParkedRef>>,
    parts: Vec<Lent<'static, 'static, 'static, (), ()>>,
}

impl Arena {
    pub(super) fn retained_bytes(&self) -> usize {
        self.slots
            .capacity()
            .saturating_mul(std::mem::size_of::<Option<ParkedRef>>())
            .saturating_add(
                self.parts
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Lent<'static, 'static, 'static, (), ()>>()),
            )
    }
}

/// [`Placed`], on a supply already checked: zero and one lane run without
/// the arena; more lanes fill one flat arena of J slots in lane order and
/// fork once, each lane part an exclusive slot of the fork. The shared
/// failure is locked only when a job fails, so only a failing call may pay
/// its `Mutex`'s first-lock allocation (Apple's pthread mutex).
fn run_placed<W: Work>(
    exec: Exec<'_>,
    work: &W,
    tables: &mut LaneTables,
    states: &mut [W::Job],
    lanes: &mut [W::Lane],
) -> Result<Outcome<W::Error>, threadteam::Error> {
    let LaneTables {
        placement, arena, ..
    } = tables;
    let count = placement.lanes();
    if count == 0 {
        return Ok(Ok(()));
    }
    if count == 1 {
        let share = placement.shares[0];
        // `limit` clamps; refuse an oversized share as `fork_sized` would.
        if share > exec.budget() {
            return Err(threadteam::Error::SharesExceedBudget {
                budget: exec.budget(),
                sum: share,
            });
        }
        let width = NonZeroUsize::new(share).ok_or(threadteam::Error::ZeroBudget)?;
        let mut exec = exec.limit(width);
        let jobs = states.iter_mut().enumerate();
        let failure = run_lane(work, &mut exec, jobs, &mut lanes[0]);
        return Ok(failure.map_or(Ok(()), Err));
    }
    let mut slots: Vec<Option<(usize, &mut W::Job)>> = recycle(std::mem::take(&mut arena.slots));
    slots.resize_with(states.len(), || None);
    let mut parts: Vec<Lent<'_, '_, '_, W::Job, W::Lane>> =
        recycle(std::mem::take(&mut arena.parts));
    parts.reserve_exact(count);
    let mut rest = &mut slots[..];
    for (l, lane) in lanes.iter_mut().take(count).enumerate() {
        let (jobs, tail) = std::mem::take(&mut rest).split_at_mut(placement.jobs(l).len());
        parts.push(Lent {
            jobs,
            filled: 0,
            lane,
        });
        rest = tail;
    }
    #[cfg(test)]
    crate::probe::add(crate::probe::Event::RunnerLanes, parts.len());
    for (j, state) in states.iter_mut().enumerate() {
        let part = &mut parts[placement.lane_of[j]];
        part.jobs[part.filled] = Some((j, state));
        part.filled += 1;
    }
    let failure = Mutex::new(None);
    let (workspace, policy) = (exec.workspace(), *exec.batch_policy());
    let shares = &placement.shares;
    let forked = exec
        .into_token()
        .fork_sized_slots(shares, &mut parts, |_, part, token| {
            let Lent { jobs, lane, .. } = part;
            let mut exec = Exec::from_token(token, workspace, policy);
            let jobs = jobs.iter_mut().filter_map(Option::take);
            if let Some(lane_failure) = run_lane(work, &mut exec, jobs, lane) {
                keep_lowest(&failure, lane_failure);
            }
        });
    arena.parts = recycle(parts);
    arena.slots = recycle(slots);
    forked?;
    let failure = failure.into_inner().unwrap_or_else(PoisonError::into_inner);
    Ok(failure.map_or(Ok(()), Err))
}

/// Runs one lane's `jobs`, ascending, each on the lane's token; a failing
/// job does not stop the lane. Returns the lane's first, so lowest, failure.
fn run_lane<'s, W: Work>(
    work: &W,
    exec: &mut Exec<'_>,
    jobs: impl Iterator<Item = (usize, &'s mut W::Job)>,
    lane: &mut W::Lane,
) -> Option<(usize, W::Error)>
where
    W::Job: 's,
{
    let mut first = None;
    for (j, state) in jobs {
        if let Some(failure) = run_job(work, j, state, lane, exec) {
            first.get_or_insert(failure);
        }
    }
    first
}
