// Denied, not forbidden, for two exemptions: symtn's own CUDA resources (the
// kernel modules and launches of `cuda_adapter::nvrtc_module` and its kernels,
// the driver calls of `cuda_adapter::raw_session`, and the cuBLAS handle,
// submissions and device zero fill of `cuda_adapter::gemm`) and, in tests,
// the counting allocator in `tests::counting_alloc`.
#![deny(unsafe_code)]

//! Dense block execution boundary for symtn.
//!
//! Symmetric tensor algorithms lower to this crate through symtn-owned storage
//! views and executors. The storage placement determines the execution path:
//! host views use host kernels, and device views use the CUDA kernels of
//! `cuda_adapter` without exposing concrete runtimes to TensorMap-level code.

mod dot;
mod dtype;
mod error;
// Without a backend there is no executor to run the crate-private batch and
// destination helpers these modules share with the native one.
#[cfg_attr(not(feature = "tenferro"), allow(dead_code))]
mod executor;
#[cfg_attr(not(feature = "tenferro"), allow(dead_code))]
mod factor_dest;
#[cfg_attr(not(feature = "tenferro"), allow(dead_code))]
mod factor_gauge;
mod fresh;
mod layout;
mod scalar;
mod tensor;
mod view;

#[cfg(feature = "cuda")]
mod cuda_adapter;
// Pure host arithmetic: compiled (and tested) without the `cuda` feature for
// the same reason `cuda_region` is.
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod cuda_hermitian;
// Pure host arithmetic, as `cuda_hermitian`.
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod cuda_memory;
// Pure host metadata, as `cuda_hermitian`.
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod cuda_dot_table;
// Layout metadata only: compiled (and tested) without the `cuda` feature so
// CI, which merely `cargo check`s that feature, still executes these rules.
mod cuda_move_table;
// Layout metadata only, as `cuda_move_table`.
mod cuda_gemm_table;
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
mod cuda_region;
// Layout metadata only, as `cuda_move_table`.
mod cuda_small_factor_table;
#[cfg(feature = "tenferro")]
mod block_kernel {
    pub(crate) mod gemm;
    // The one lane driver, cost function and block-op trait every native
    // kernel runs through.
    pub(crate) mod driver;
    // The native provider's block factorizations.
    pub(crate) mod factor;
    // The native provider's batch of linear solves.
    pub(crate) mod solve;
}
// The arithmetic the width and time decisions of the lanes, the block
// kernels and the tree replays share.
#[cfg(feature = "tenferro")]
#[doc(hidden)]
pub mod cost;
// The value symtn keeps in the caller's CPU engine between calls.
#[doc(hidden)]
pub mod engine_slot;
// The one placement and runner of independent block jobs, which the block
// kernels, the tree replays and the cold tree compile run on.
#[cfg(feature = "tenferro")]
#[doc(hidden)]
pub mod lanes;
// The per-machine constants file and each engine's resolution of it.
#[doc(hidden)]
pub mod machine_profile;
#[cfg(test)]
mod probe;
// The fit and gate of a device's small-factor split constants from measured
// rows, which the calibration command runs.
#[cfg(feature = "tenferro")]
#[doc(hidden)]
pub mod small_factor_fit;
#[cfg(feature = "tenferro")]
mod tenferro_adapter;
#[cfg(test)]
mod tests;

#[doc(hidden)]
pub use cuda_gemm_table::{
    grouped_coefficient, CudaGemmBounds, CudaGemmJob, CudaGemmTableError, CudaGemmTableHost,
};
#[doc(hidden)]
pub use cuda_move_table::{
    CudaMoveBounds, CudaMoveItem, CudaMoveKind, CudaMoveTableError, CudaMoveTableHost,
    CudaRecoupleSources, RECOUPLE_MAX_RANK,
};
#[doc(hidden)]
pub use cuda_small_factor_table::{
    CudaSmallFactorBounds, CudaSmallFactorJob, CudaSmallFactorOp, CudaSmallFactorTableError,
    CudaSmallFactorTableHost, STATUS_CONVERGED, STATUS_NONFINITE, STATUS_SWEEP_CAP,
};
pub use dot::DenseDotConfig;
pub use dtype::{DenseBackend, DenseDType};
pub use error::DenseError;
pub use executor::{
    arity_mismatch, check_contiguous_output, strided_batch_runs, strided_batch_runs_into,
    DenseExecutor, DenseFactorization, DenseGemmBatchJob, DenseLinalgScopeBody, MatrixOp,
};
#[doc(hidden)]
pub use factor_dest::{finite_eigenvalues, EIGH_EIGENVALUE_CHECK};
pub use factor_dest::{FactorDest, FactorFailure, FactorGauge, FactorPlacement};
#[doc(hidden)]
pub use factor_gauge::gauge_eigenvectors;
#[doc(hidden)]
pub use fresh::DenseFreshSegments;
pub use machine_profile::{
    machine_profile_status, MachineProfileStatus, MachineProfileTable, SmallFactorOp,
};
pub use scalar::DenseScalar;
pub use tensor::DenseTensor;
pub use view::{DenseRead, DenseView, DenseViewMut, DenseWrite};

#[cfg(feature = "tenferro")]
pub use tenferro_adapter::DefaultDenseExecutor;

/// The execution resource every numerical entry takes as
/// `engine: &mut dyn Engine`: tenferro's engine trait, re-exported so callers
/// and custom executors need no direct tenferro dependency. The caller owns
/// the engine; symtn stores none.
pub use tenferro_tensor::Engine;

/// The caller-owned CPU engine ([`CpuEngine::serial`], or
/// [`CpuEngine::new`] over a [`Pool`]), its thread pool and the pool's thread
/// placement ([`PinStrategy`]), re-exported from tenferro.
#[cfg(feature = "tenferro")]
pub use tenferro_cpu::{threadteam::PinStrategy, CpuEngine, Pool};

#[cfg(all(feature = "cuda", any(test, feature = "testing")))]
#[doc(hidden)]
pub use cuda_adapter::set_cuda_small_factor_costs;
#[cfg(feature = "cuda")]
pub use cuda_adapter::{
    cuda_all_finite, cuda_copy_strided_into, cuda_download_batched_spectra,
    cuda_eigh_region_batched, cuda_gather_columns_batched_into, cuda_gather_member_elements,
    cuda_gather_members, cuda_hermitian_regions_batched,
};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use cuda_adapter::{
    cuda_block_dots, cuda_grouped_gemm_launch, cuda_move_launch, cuda_small_eigh_launch,
    cuda_small_factor_costs, cuda_small_factor_device, cuda_small_factor_statuses,
    cuda_small_qr_launch, cuda_small_svd_launch, CudaBlockDotTables, CudaGemmMembers,
    CudaGemmOperands, CudaGemmTable, CudaMoveOperands, CudaMoveSecond, CudaMoveTable,
    CudaSmallFactorTable,
};
#[cfg(feature = "cuda")]
pub use cuda_adapter::{
    cuda_column_gauge, cuda_copy_spectrum_into, cuda_download_spectra, CudaSpectrum,
};
#[cfg(feature = "cuda")]
pub use cuda_adapter::{
    cuda_copy_region_into, cuda_eigh_region, cuda_gemm_region_batched_into, cuda_gemm_region_into,
    cuda_gemm_region_with_ops_into, cuda_hermitian_regions, cuda_matmul_region_into,
    cuda_qr_region, cuda_region_axpby, cuda_region_scale, cuda_region_trace_accumulate,
    cuda_region_zero, cuda_svd_region, cuda_transfer_stats, merge_cuda_transfer_stats,
    reset_cuda_transfer_stats, CudaDenseContext, CudaDenseStorage, CudaRealScalar, CudaRegionBeta,
    CudaRegionCoefficient, CudaScalar, CudaScalarOperands, CudaTransferStats,
};
#[cfg(feature = "cuda")]
pub use cuda_region::CudaRegion;

/// The caller-owned CUDA engine and the device id it opens on
/// (`CudaEngine::open(CudaDeviceId::from_ordinal(0))`), re-exported from
/// tenferro. Every device operation borrows the engine for its own duration;
/// symtn stores none.
#[cfg(feature = "cuda")]
pub use tenferro_gpu::cuda::{CudaDeviceId, CudaEngine};
