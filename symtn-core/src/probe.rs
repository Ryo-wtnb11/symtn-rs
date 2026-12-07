//! Test probes of symtn-core: one thread-local ledger of [`Event`]
//! counts, read through [`record`], and the one reset-hook slot.
//!
//! Process-global statistics (`StructureCache` hits and misses, the reset
//! epoch) are not probes and stay with their owners. The composer step
//! counts are the one measurement a sibling crate reads, so they stay
//! available under the `testing` feature.

#[cfg(any(test, feature = "testing"))]
pub(crate) use steps::*;

#[cfg(any(test, feature = "testing"))]
mod steps {
    use crate::GenericBlockStepCounts;

    std::thread_local! {
        static STEPS: std::cell::Cell<GenericBlockStepCounts> =
            const { std::cell::Cell::new(GenericBlockStepCounts {
                steps: 0,
                moves: 0,
                per_source_moves: 0,
                spread_multiplies: 0,
            }) };
    }

    /// Adds one composed step to this thread's counts.
    pub(crate) fn add_step(moves: u64, per_source_moves: u64, spread_multiplies: u64) {
        STEPS.with(|cell| {
            let mut next = cell.get();
            next.steps += 1;
            next.moves += moves;
            next.per_source_moves += per_source_moves;
            next.spread_multiplies += spread_multiplies;
            cell.set(next);
        });
    }

    /// This thread's counts since the last call.
    pub(crate) fn take_steps() -> GenericBlockStepCounts {
        STEPS.with(|cell| cell.replace(GenericBlockStepCounts::default()))
    }
}

#[cfg(test)]
pub(crate) use ledger::*;

#[cfg(test)]
mod ledger;
