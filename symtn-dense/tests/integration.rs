//! Behavior tests neither observe nor reset process-global state and run concurrently.

use num_complex::{Complex32, Complex64};

#[path = "../../tests/support/numerics.rs"]
mod numerics;
#[path = "support/strides.rs"]
mod strides;

mod batch_route_values;
mod cuda_block_dots;
mod cuda_copy_region_alignment;
mod cuda_grouped_gemm;
mod cuda_hermitian_admission;
mod cuda_region_axpby;
mod cuda_region_trace;
mod cuda_scalar_dtypes;
mod cuda_spectrum_download;
mod cuda_strided_region_probe;
mod eig_equation;
