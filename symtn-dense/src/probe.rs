//! Test probes of symtn-dense: one thread-local ledger of [`Event`]
//! counts, read through [`record`], and a log of width and time
//! decisions, read through [`decisions`].
//!
//! The always-compiled `cuda_transfer_stats` and the Tenferro session
//! counters are public observability, not probes, and stay with their
//! owners. `CudaFullDownloadBytes` is the part of `d2h_bytes` that went
//! through `CudaDenseStorage::download`, `CudaMetadataDownloadBytes` the
//! part that went through `cuda_download`; the two are not one event.

// Without the `cuda` feature only the GEMM plan events are recorded.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::cell::RefCell;

/// One observed occurrence in the dense boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// Bytes `CudaDenseStorage::download` moved device to host.
    CudaFullDownloadBytes,
    /// Bytes `cuda_download` moved device to host (reductions, spectra).
    CudaMetadataDownloadBytes,
    /// The native block GEMM kernel looked up one distinct geometry's plan.
    GemmPlanLookup,
    /// The native block GEMM kernel prepared one geometry's `tcontract::Plan`
    /// (a geometry-plan cache miss).
    GemmPlanBuild,
    /// The lanes the block lane driver placed one batch on.
    BlockLanes,
    /// The lane parts the native runner lent one multi-lane placed batch.
    RunnerLanes,
    /// The block placement made one comparison sort of its working tables.
    PlacementSort,
    /// The lane-allocation cache key read the token's dispatch cost at one
    /// width.
    PlacementCostRead,
}

const EVENTS: usize = Event::PlacementCostRead as usize + 1;

std::thread_local! {
    static PROBE: RefCell<[usize; EVENTS]> = const { RefCell::new([0; EVENTS]) };
}

/// Records `count` occurrences of `event`.
pub(crate) fn add(event: Event, count: usize) {
    PROBE.with(|probe| probe.borrow_mut()[event as usize] += count);
}

/// What this thread recorded since [`record`] returned this guard.
pub(crate) struct Recording {
    counts: [usize; EVENTS],
}

/// Starts a recording.
pub(crate) fn record() -> Recording {
    PROBE.with(|probe| Recording {
        counts: *probe.borrow(),
    })
}

impl Recording {
    /// Occurrences of `event` since the recording started.
    pub(crate) fn get(&self, event: Event) -> usize {
        PROBE.with(|probe| probe.borrow()[event as usize]) - self.counts[event as usize]
    }
}

std::thread_local! {
    static DECISIONS: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Logs one width or time decision, its inputs and its outcome as `line()`,
/// when this thread runs inside [`decisions`]; otherwise does nothing.
pub(crate) fn decision(line: impl FnOnce() -> String) {
    if DECISIONS.with(|log| log.borrow().is_some()) {
        let line = line();
        DECISIONS.with(|log| log.borrow_mut().as_mut().map(|log| log.push(line)));
    }
}

/// Runs `f` and returns its result with the decisions this thread logged
/// meanwhile, in order.
pub(crate) fn decisions<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    let outer = DECISIONS.with(|log| log.borrow_mut().replace(Vec::new()));
    let result = f();
    let lines = DECISIONS.with(|log| std::mem::replace(&mut *log.borrow_mut(), outer));
    (result, lines.unwrap_or_default())
}
