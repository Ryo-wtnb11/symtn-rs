use std::cell::Cell;

std::thread_local! {
    static COUNTS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

pub fn pack_runner() {
    COUNTS.with(|counts| counts.set((counts.get().0 + 1, counts.get().1)));
}

pub fn moves() {
    COUNTS.with(|counts| counts.set((counts.get().0, counts.get().1 + 1)));
}

pub fn take() -> (usize, usize) {
    COUNTS.with(|counts| counts.replace((0, 0)))
}

/// The split phase whose lane a recorded cut divides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Moves,
    Pack,
}

std::thread_local! {
    static CUTS: std::cell::RefCell<Option<Vec<(Phase, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Starts recording this thread's split cuts; unrecorded threads
/// allocate nothing, so allocation tests stay exact.
pub fn record_cuts() {
    CUTS.with(|cuts| *cuts.borrow_mut() = Some(Vec::new()));
}

/// Records a split's cut before `job` of its phase when recording; the
/// cut descent runs on the calling thread, before the fork.
pub fn cut(phase: Phase, job: usize) {
    CUTS.with(|cuts| {
        if let Some(cuts) = cuts.borrow_mut().as_mut() {
            cuts.push((phase, job));
        }
    });
}

/// The cuts recorded since [`record_cuts`], ending the recording.
pub fn take_cuts() -> Vec<(Phase, usize)> {
    CUTS.with(|cuts| cuts.take().unwrap_or_default())
}
