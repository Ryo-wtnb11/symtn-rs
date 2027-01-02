//! Behavior tests neither observe nor reset process-global state and run concurrently.

#[path = "../../tests/support/su2.rs"]
mod su2;
use symtn::{Complex32, Complex64};
use symtn_core as sector_types;

#[path = "../../symtn/tests/braiding_probe/mod.rs"]
mod braiding_probe;
#[macro_use]
#[path = "../../tests/support/destinations.rs"]
mod destinations;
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

mod hetero_network_cuda;
mod itebd_smoke;
mod network_construction_errors;
#[cfg(feature = "omeco")]
mod omeco_optimizer;
mod plan_api_equivalence;
mod planar_macro;
mod single_precision_network;
mod symmetric_slice_lowering;
mod tk_fermionic_correspondence;
mod typed_network;
mod user_c64;
