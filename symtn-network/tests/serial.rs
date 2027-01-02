//! Global-state and allocation tests each take the shared serial guard first
//! (`plan_cache_serial`).

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::{Complex32, Complex64};
use symtn_core as sector_types;

#[path = "../../symtn/tests/braiding_probe/mod.rs"]
mod braiding_probe;
#[path = "../../tests/support/counting_alloc.rs"]
mod counting_alloc;
#[macro_use]
#[path = "../../tests/support/destinations.rs"]
mod destinations;
#[path = "../../tests/support/errors.rs"]
mod errors;
#[path = "../../tests/support/fixtures.rs"]
mod fixtures;
#[cfg(feature = "cgc-gen")]
#[path = "support/injected_generic.rs"]
mod injected_generic;
#[cfg(feature = "cgc-gen")]
#[path = "../../tests/support/isolation.rs"]
mod isolation;
#[path = "../../tests/support/legs.rs"]
mod legs;
#[cfg(feature = "cgc-gen")]
#[path = "../../tests/support/lie_groups.rs"]
mod lie_groups;
#[path = "../../tests/support/network_fixtures.rs"]
mod network_fixtures;
#[path = "../../tests/support/network.rs"]
mod network_support;
#[path = "../../tests/support/numerics.rs"]
mod numerics;

#[global_allocator]
static ALLOCATOR: counting_alloc::CountingAllocator = counting_alloc::CountingAllocator;

/// The serial guard every test of this binary takes first, with the
/// process's plan cache reset to its default configuration and no plans:
/// a test that reconfigures or counts the cache leaves nothing to the next.
fn plan_cache_serial() -> std::sync::MutexGuard<'static, ()> {
    let guard = counting_alloc::serial();
    symtn_network::plan_cache::configure(Default::default());
    symtn_network::plan_cache::clear();
    guard
}

mod contract_macro;
mod intermediate_orientation_cost;
mod mf_provider_conformance;
mod network_contract;
mod network_engine_scratch;
mod network_macro;
mod output_partition_passes;
mod plan_cache;
mod plan_text_input;
mod preflight_allocations;
mod typed_cuda_network;
mod typed_host_network;

mod checked_generic_network;
