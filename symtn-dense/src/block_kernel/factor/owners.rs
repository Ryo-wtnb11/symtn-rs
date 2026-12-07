use std::sync::{Mutex, PoisonError};

use crate::tests::counting_alloc;
use crate::DenseRead;

/// One solved block: its input's payload address, its lane setup's id
/// and allocation calls, the allocation calls inside its solve outside
/// its products, and those inside its products.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Record {
    pub(crate) input: usize,
    pub(crate) lane: usize,
    pub(crate) setup: Option<u64>,
    pub(crate) solve: Option<u64>,
    pub(crate) products: u64,
}

static RECORDS: Mutex<Vec<Record>> = Mutex::new(Vec::new());

thread_local! {
    /// Calls counted before each product of the window in flight, and
    /// the calls inside those products.
    static OUTSIDE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PRODUCTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `f`'s allocation calls on this thread outside the products it runs
/// ([`product`]), `None` inside another measurement window, which a
/// nested count would reset.
pub(crate) fn measured<T>(f: impl FnOnce() -> T) -> (T, Option<u64>) {
    if counting_alloc::active() {
        return (f(), None);
    }
    OUTSIDE.set(0);
    PRODUCTS.set(0);
    let (value, allocs) = counting_alloc::measure(f);
    (value, Some(allocs.calls + OUTSIDE.take()))
}

/// Runs one dependency product inside a [`measured`] window, counting
/// its allocations apart from the window's own.
pub(super) fn product<T>(f: impl FnOnce() -> T) -> T {
    if !counting_alloc::active() {
        return f();
    }
    OUTSIDE.set(OUTSIDE.get() + counting_alloc::stop().calls);
    let (value, allocs) = counting_alloc::measure(f);
    PRODUCTS.set(PRODUCTS.get() + allocs.calls);
    counting_alloc::start();
    value
}

/// The product calls counted since the last [`measured`] window began.
pub(super) fn take_products() -> u64 {
    PRODUCTS.take()
}

pub(crate) fn address(input: DenseRead<'_>) -> usize {
    match input {
        DenseRead::F32(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::F64(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::C32(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::C64(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::I32(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::I64(view) => view.data()[view.offset()..].as_ptr() as usize,
        DenseRead::Bool(view) => view.data()[view.offset()..].as_ptr() as usize,
    }
}

pub(crate) fn record(
    input: usize,
    lane: usize,
    setup: Option<u64>,
    solve: Option<u64>,
    products: u64,
) {
    RECORDS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Record {
            input,
            lane,
            setup,
            solve,
            products,
        });
}

static RELEASES: Mutex<Vec<(usize, std::thread::ThreadId)>> = Mutex::new(Vec::new());

/// Records that lane setup `lane`'s buffers are freed on this thread.
pub(super) fn released(lane: usize) {
    RELEASES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push((lane, std::thread::current().id()));
}

/// The threads that freed lane setup `lane`'s buffers.
pub(super) fn releases_of(lane: usize) -> Vec<std::thread::ThreadId> {
    RELEASES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter(|&&(id, _)| id == lane)
        .map(|&(_, thread)| thread)
        .collect()
}

/// The position the next record takes.
pub(crate) fn mark() -> usize {
    RECORDS.lock().unwrap_or_else(PoisonError::into_inner).len()
}

/// The records since `mark` of blocks whose input payload lies in
/// `range` (other tests record concurrently).
pub(crate) fn within(mark: usize, range: std::ops::Range<usize>) -> Vec<Record> {
    RECORDS.lock().unwrap_or_else(PoisonError::into_inner)[mark..]
        .iter()
        .filter(|record| range.contains(&record.input))
        .copied()
        .collect()
}
