//! Behavior tests neither observe nor reset process-global state and run concurrently.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::typed::{Complex32, Complex64};
use symtn_core as sector_types;

#[path = "../../symtn/tests/braiding_probe/mod.rs"]
mod braiding_probe;
#[path = "../../tests/support/errors.rs"]
mod errors;
#[path = "../../tests/support/fixtures.rs"]
mod fixtures;
#[path = "../../tests/support/legs.rs"]
mod legs;
#[cfg(feature = "cgc-gen")]
#[path = "../../tests/support/lie_groups.rs"]
mod lie_groups;
#[path = "../../tests/support/network.rs"]
mod network_support;
#[path = "../../tests/support/numerics.rs"]
mod numerics;

mod contract_macro;
mod hetero_network_cuda;
mod itebd_smoke;
mod mf_provider_conformance;
mod network_construction_errors;
mod network_contract;
mod network_macro;
#[cfg(feature = "omeco")]
mod omeco_optimizer;
mod plan_api_equivalence;
mod plan_cache;
mod plan_text_input;
mod single_precision_network;
mod symmetric_slice_lowering;
mod tk_fermionic_correspondence;
mod typed_cuda_network;
mod typed_host_network;
mod typed_network;
mod user_c64;
