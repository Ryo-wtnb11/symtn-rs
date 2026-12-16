//! Test probes of symtn-core: one thread-local ledger of [`Event`]
//! counts, read through [`record`], and the one reset-hook slot.
//!
//! Process-global statistics (`StructureCache` hits and misses, the reset
//! epoch) are not probes and stay with their owners.

pub(crate) use ledger::*;

mod ledger;
