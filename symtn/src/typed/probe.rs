//! Test probes of the facade: one thread-local ledger of `Event`
//! counts and `Gauge` peaks, read through `record`, plus the armed
//! `Fault`. Nothing here exists outside tests.

#[cfg(test)]
pub(crate) use ledger::*;

#[cfg(test)]
mod ledger;
