//! The one orchestrator of operations on [`Mixed`](super::Mixed) payloads:
//! every part is admitted before any part works, the parts of a stage run
//! concurrently (one scoped thread per spawned engine, the local part on
//! the calling thread), and a stage returns every part's result or the
//! first fault in `(phase, region)` order.
//!
//! It is generic over the part label and the spawned engine type, so the
//! same code runs a Host + CUDA payload in production and two Host parts in
//! the CPU-only tests.

use smallvec::SmallVec;
use symtn_dense::{cuda_transfer_stats, merge_cuda_transfer_stats, CudaTransferStats, Engine};

use crate::error::Error;

/// One part's failure, ranked by the operation's phase order (lower first)
/// and then by the global index of the block it concerns.
#[derive(Debug)]
pub(crate) struct Fault {
    pub(crate) phase: u8,
    pub(crate) region: usize,
    pub(crate) error: Error,
}

impl Fault {
    pub(crate) fn new(phase: u8, region: usize, error: impl Into<Error>) -> Self {
        Self {
            phase,
            region,
            error: error.into(),
        }
    }

    fn rank(&self) -> (u8, usize) {
        (self.phase, self.region)
    }
}

/// Where a stage's parts run.
pub(crate) enum StageEngines<'e, L, E> {
    /// One engine runs every part in turn on the calling thread.
    Shared(&'e mut dyn Engine),
    /// `local`'s part runs on the calling thread; each other label's part
    /// runs on a scoped thread with that label's engine.
    Split {
        local: (L, &'e mut dyn Engine),
        others: Vec<(L, &'e mut E)>,
    },
}

/// Runs one stage: `body` for every part, concurrently when the engines are
/// split and more than one part works (the local part on the calling thread,
/// each other part on a scoped thread of its engine; a lone part on the
/// calling thread). Callers pass only parts with work. Returns every part's result in label order, or the
/// minimum `(phase, region)` fault across parts; never some results.
///
/// The caller admits every part (ownership, capability, output allocation,
/// device first) and stages remote blocks before calling, so no part works
/// before all are admitted. A spawned thread's CUDA counters are merged into
/// the caller's before this returns, whatever the outcome.
pub(crate) fn run_stage<L, P, T, E>(
    engines: StageEngines<'_, L, E>,
    mut parts: Vec<(L, P)>,
    body: impl Fn(L, P, &mut dyn Engine) -> Result<T, Fault> + Sync,
) -> Result<Vec<(L, T)>, Error>
where
    L: Copy + Ord + Send,
    P: Send,
    T: Send,
    E: Engine + Send,
{
    parts.sort_by_key(|&(label, _)| label);
    match engines {
        StageEngines::Shared(engine) => {
            let mut results = Vec::with_capacity(parts.len());
            let mut faults = SmallVec::<[Fault; 2]>::new();
            for (label, input) in parts {
                match body(label, input, engine) {
                    Ok(value) => results.push((label, value)),
                    Err(fault) => faults.push(fault),
                }
            }
            first(faults)?;
            Ok(results)
        }
        StageEngines::Split { local, mut others } => {
            let missing = || Error::Internal("an orchestrated part has no engine");
            let (local_label, local_engine) = local;
            let mut faults = SmallVec::<[Fault; 2]>::new();
            let mut local_part = None;
            let mut spawned = Vec::new();
            // A lone part has nothing to overlap with: it runs on the calling
            // thread, with its own engine, and counts there directly.
            if let [(label, _)] = parts.as_slice() {
                let label = *label;
                let engine: &mut dyn Engine = if label == local_label {
                    local_engine
                } else {
                    let (_, engine) = others
                        .into_iter()
                        .find(|(l, _)| *l == label)
                        .ok_or_else(missing)?;
                    engine
                };
                let (_, input) = parts.into_iter().next().ok_or_else(missing)?;
                return body(label, input, engine)
                    .map(|value| vec![(label, value)])
                    .map_err(|fault| fault.error);
            }
            for (label, input) in parts {
                if label == local_label {
                    local_part = Some((label, input));
                } else {
                    let slot = others
                        .iter()
                        .position(|(l, _)| *l == label)
                        .ok_or_else(missing)?;
                    let (_, engine) = others.swap_remove(slot);
                    spawned.push((label, input, engine));
                }
            }
            let body = &body;
            let (local_result, spawned_results) = std::thread::scope(|scope| {
                let handles: Vec<_> = spawned
                    .into_iter()
                    .map(|(label, input, engine)| {
                        scope.spawn(move || {
                            let result = body(label, input, engine);
                            (label, result, cuda_transfer_stats())
                        })
                    })
                    .collect();
                let local_result =
                    local_part.map(|(label, input)| (label, body(label, input, local_engine)));
                let spawned_results: Vec<(L, Result<T, Fault>, CudaTransferStats)> = handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect();
                (local_result, spawned_results)
            });
            let mut results = Vec::with_capacity(spawned_results.len() + 1);
            for (label, result, stats) in spawned_results {
                merge_cuda_transfer_stats(stats);
                match result {
                    Ok(value) => results.push((label, value)),
                    Err(fault) => faults.push(fault),
                }
            }
            if let Some((label, result)) = local_result {
                match result {
                    Ok(value) => results.push((label, value)),
                    Err(fault) => faults.push(fault),
                }
            }
            first(faults)?;
            results.sort_by_key(|&(label, _)| label);
            Ok(results)
        }
    }
}

/// The minimum fault's error, if any part faulted.
fn first(faults: SmallVec<[Fault; 2]>) -> Result<(), Error> {
    match faults.into_iter().min_by_key(Fault::rank) {
        Some(fault) => Err(fault.error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
