//! The one counting allocator for allocation-budget tests and probes.
//!
//! Test and bench targets include this file with
//! `#[path = ".../tests/support/counting_alloc.rs"] mod counting_alloc;` and
//! install it with one line:
//! `#[global_allocator] static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;`
//!
//! Counters are thread-local: a measurement sees only the allocations its own
//! thread makes. Why not process-global counters: a test running concurrently
//! in the same binary allocates inside the measured window and breaks the
//! budget. Budgets that also depend on process-global caches take
//! [`serial`] as well.
//!
//! A consequence: with a multi-threaded runtime (for example
//! `transform_owned_parallel`, the CUDA tests, or the default row of the
//! `eager_overhead_ledger` bench) a measurement gates only the calling
//! thread's allocations, not those made on worker threads.
//!
//! Two opt-in exceptions count other threads' allocating calls too:
//! [`measure_joined`] counts the threads that [`join`]ed it (for example the
//! members of the engine team that runs the measured sections), and
//! [`measure_process`] counts every thread, so only a test binary that runs
//! nothing else concurrently may use it.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Allocator hooks counted on the calling thread while [`measure`] or
/// [`measure_matching`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocs {
    /// `alloc`, `alloc_zeroed` and `realloc` calls.
    pub calls: u64,
    /// Requested bytes; a `realloc` is charged its full new size, so a
    /// payload-sized buffer grown in place still shows up.
    pub bytes: u64,
    /// `alloc_zeroed` calls, counted apart so a scalar zero fill and an
    /// allocator-zeroed buffer cannot masquerade as each other.
    pub zeroed_calls: u64,
    pub zeroed_bytes: u64,
    /// `dealloc` calls plus `realloc` releases, and their bytes.
    pub frees: u64,
    pub freed_bytes: u64,
    /// Largest `allocated - freed` balance reached, never below zero.
    pub peak_live_bytes: u64,
    /// `allocated - freed` when the measurement ended; negative when it
    /// released memory allocated before it started.
    pub live_bytes: i64,
    /// Allocating calls whose size lies in the range given to
    /// [`measure_matching`], and the `alloc_zeroed` subset of them.
    pub matched_calls: u64,
    pub matched_zeroed_calls: u64,
}

impl Allocs {
    pub const ZERO: Self = Self {
        calls: 0,
        bytes: 0,
        zeroed_calls: 0,
        zeroed_bytes: 0,
        frees: 0,
        freed_bytes: 0,
        peak_live_bytes: 0,
        live_bytes: 0,
        matched_calls: 0,
        matched_zeroed_calls: 0,
    };
}

struct State {
    enabled: Cell<bool>,
    matching: Cell<(usize, usize)>,
    counts: Cell<Allocs>,
    /// Charges this thread's allocating calls to [`WINDOW_CALLS`].
    joined: Cell<bool>,
}

thread_local! {
    // Const-initialized and without `Drop`: the hooks never allocate here and
    // the state stays readable during thread teardown.
    static STATE: State = const {
        State {
            enabled: Cell::new(false),
            matching: Cell::new(NO_MATCH),
            counts: Cell::new(Allocs::ZERO),
            joined: Cell::new(false),
        }
    };
}

static PROCESS_ENABLED: AtomicBool = AtomicBool::new(false);
/// Allocating calls of the open [`measure_joined`] or [`measure_process`]
/// window.
static WINDOW_CALLS: AtomicU64 = AtomicU64::new(0);

/// One hook: the `(size, zeroed)` it requested and the size it released.
fn record(allocated: Option<(usize, bool)>, freed: Option<usize>) {
    if allocated.is_some() && PROCESS_ENABLED.load(Ordering::Relaxed) {
        WINDOW_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    let _ = STATE.try_with(|state| {
        if allocated.is_some() && state.joined.get() {
            WINDOW_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        if !state.enabled.get() {
            return;
        }
        let mut counts = state.counts.get();
        if let Some((size, zeroed)) = allocated {
            counts.calls += 1;
            counts.bytes += size as u64;
            let (lo, hi) = state.matching.get();
            let matched = (lo..=hi).contains(&size);
            counts.matched_calls += u64::from(matched);
            if zeroed {
                counts.zeroed_calls += 1;
                counts.zeroed_bytes += size as u64;
                counts.matched_zeroed_calls += u64::from(matched);
            }
        }
        if let Some(size) = freed {
            counts.frees += 1;
            counts.freed_bytes += size as u64;
        }
        counts.live_bytes +=
            allocated.map_or(0, |(size, _)| size) as i64 - freed.unwrap_or(0) as i64;
        counts.peak_live_bytes = counts.peak_live_bytes.max(counts.live_bytes.max(0) as u64);
        state.counts.set(counts);
    });
}

pub struct CountingAllocator;

// SAFETY: every hook forwards its arguments unchanged to `System`, and the
// bookkeeping only touches this thread's `Cell`s, which never allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            record(Some((layout.size(), false)), None);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            record(Some((layout.size(), true)), None);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        record(None, Some(layout.size()));
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let pointer = unsafe { System.realloc(pointer, layout, new_size) };
        if !pointer.is_null() {
            record(Some((new_size, false)), Some(layout.size()));
        }
        pointer
    }
}

/// Runs `f` and returns its value with the allocations this thread made
/// meanwhile. The value is returned, not dropped, inside the window.
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, Allocs) {
    start();
    let value = f();
    (value, stop())
}

/// `operation`'s value with the allocating calls this thread made
/// meanwhile.
pub fn measure_calls<T>(operation: impl FnOnce() -> T) -> (T, usize) {
    let (value, allocs) = measure(operation);
    (value, allocs.calls as usize)
}

/// The allocating calls this thread made while `f` ran.
pub fn calls(f: impl FnOnce()) -> u64 {
    measure(f).1.calls
}

/// [`measure`] that also counts allocating calls whose size is in `sizes`
/// (`n..=n` for an exact payload size, `n..=usize::MAX` for "at least `n`").
pub fn measure_matching<T>(sizes: RangeInclusive<usize>, f: impl FnOnce() -> T) -> (T, Allocs) {
    start_matching((*sizes.start(), *sizes.end()));
    let value = f();
    (value, stop())
}

/// Runs `f` and returns its value with the allocating calls (`alloc`,
/// `alloc_zeroed`, `realloc`) every thread of the process made meanwhile.
/// For a test binary that runs nothing else concurrently: another test's
/// allocations would count too.
pub fn measure_process<T>(f: impl FnOnce() -> T) -> (T, u64) {
    WINDOW_CALLS.store(0, Ordering::SeqCst);
    PROCESS_ENABLED.store(true, Ordering::SeqCst);
    let value = f();
    PROCESS_ENABLED.store(false, Ordering::SeqCst);
    (value, WINDOW_CALLS.load(Ordering::SeqCst))
}

/// Runs `f` and returns its value with the allocating calls made meanwhile
/// on this thread and on every thread joined by [`join`]. Join the threads
/// that run `f`'s parallel sections and no others: a pool worker outside
/// them still runs its own first-use initialization (its job queues, its
/// first sleep), at times no warm-up can pin down.
pub fn measure_joined<T>(f: impl FnOnce() -> T) -> (T, u64) {
    WINDOW_CALLS.store(0, Ordering::SeqCst);
    join();
    let value = f();
    leave();
    (value, WINDOW_CALLS.load(Ordering::SeqCst))
}

/// Charges the calling thread's allocating calls to the [`measure_joined`]
/// window until [`leave`].
pub fn join() {
    STATE.with(|state| state.joined.set(true));
}

/// Undoes [`join`] on the calling thread.
pub fn leave() {
    STATE.with(|state| state.joined.set(false));
}

/// Starts counting this thread's allocations; [`stop`] returns them. For
/// windows that bind values a closure would scope away.
pub fn start() {
    start_matching(NO_MATCH);
}

/// An inclusive `(lo, hi)` size range that no allocation lies in.
const NO_MATCH: (usize, usize) = (1, 0);

fn start_matching(sizes: (usize, usize)) {
    STATE.with(|state| {
        state.matching.set(sizes);
        state.counts.set(Allocs::ZERO);
        state.enabled.set(true);
    });
}

/// Whether this thread is inside a [`measure`] window, so a nested probe
/// must not restart its counts.
pub fn active() -> bool {
    STATE.with(|state| state.enabled.get())
}

/// Stops counting and returns what was counted since [`start`].
pub fn stop() -> Allocs {
    STATE.with(|state| {
        state.enabled.set(false);
        state.counts.get()
    })
}

/// The no-growth contract of a paired fixture: `large`, the same structure
/// as `small` scaled in the dimension `what` names, costs exactly as many
/// allocation calls.
#[track_caller]
pub fn assert_same_calls(what: &str, small: u64, large: u64) {
    assert_eq!(
        small, large,
        "{what}: {small} allocation calls on the small fixture, {large} on the large one"
    );
}

static SERIAL: Mutex<()> = Mutex::new(());

/// Serializes the tests of one binary whose budgets depend on process-global
/// caches (layouts, tree transforms, intern tables). Poisoning is ignored: a
/// failing budget test must not fail every later test with `PoisonError`.
pub fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}
