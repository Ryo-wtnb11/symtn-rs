//! Expert layer: how a [`crate::typed::TensorMap`] is stored and executed,
//! rather than what it is mathematically.
//!
//! This is the one module for representation queries, block views, storage
//! and placement, and process-wide transfer observability; structure caches
//! are controlled through [`crate::cache`].
//! Every tensor operation has its single public path on
//! [`crate::typed::TensorMap`]; nothing here is a second path to one.
//! [`crate::typed::TensorMap::diagview`] is the user-layer reader of a
//! diagonal, whatever the storage.

/// The keys a [`BlockRef`] and `OperationError` name a block by: its raw
/// engine-level identity. [`crate::TensorMap::subblock_fusion_trees`] reads the
/// same trees with the rule's own labels.
pub use symtn_core::{
    BlockKey, BlockKeyKind, FusionTreeGroupKey, FusionTreeKey, FusionTreePairKey, OpaqueBlockKey,
};
/// Block views returned by `TensorMap::subblock(s)`, and the placement and
/// storage contracts of a tensor's buffer.
pub use symtn_core::{
    BlockLayout, BlockRef, BlockView, Device, HostReadableStorage, Placement, SectorLeg,
    SectorLegConstructionError, TensorStorage,
};
/// Per-thread CUDA boundary counters.
#[cfg(feature = "cuda")]
pub use symtn_dense::{cuda_transfer_stats, reset_cuda_transfer_stats, CudaTransferStats};
/// Where each per-machine cost table an engine reads comes from: a matching
/// entry of the machine profile, the built-in table, or the online
/// measurement, and why a profile entry was ignored.
///
/// The machine profile is the text file at `$SYMTN_MACHINE_PROFILE` (the
/// value `off` disables it), else `$XDG_CONFIG_HOME/symtn/machine-profile`,
/// else `~/.config/symtn/machine-profile`, read once per process. An entry
/// applies only to the device, host and thread budget it was measured on,
/// at the current model version; any other is ignored, never an error, as
/// these tables change only speed and rounding, never which values are
/// computed.
pub use symtn_dense::{
    machine_profile_status, MachineProfileStatus, MachineProfileTable, SmallFactorOp,
};
/// The device context `CudaStorage` uploads and downloads through, and the
/// device buffer inside a `CudaStorage`.
#[cfg(feature = "cuda")]
pub use symtn_dense::{CudaDenseContext, CudaDenseStorage};
/// The dense-kernel failure carried by `OperationError::Dense`, and the
/// dtype and backend its variants name.
pub use symtn_dense::{DenseBackend, DenseDType, DenseError};
/// Whether a CPU engine's movement model is calibrated, not yet measured, or
/// failed and runs its tree transforms serially until a later retry
/// succeeds.
pub use symtn_operations::{movement_calibration_status, MovementCalibration};
/// The tree-transform descriptor carried by `OperationError` variants.
pub use symtn_tensors::{TreeTransformOperation, TreeTransformOperationKind};

use crate::sector::{
    CheckedFusionAlgebra, MultiplicityFreeRigidSymbols, SectorCodec, TypedSectorAdmission,
};
use crate::typed::Engines;
use crate::typed::ExecContext;
use crate::typed::{Error, SectorSpectrum, TensorMap, TensorScalar, TypedTensorRootDispatch};

/// Returns the compact diagonal spectrum without materializing dense data.
///
/// [`None`] means the representation has no directly stored compact spectrum
/// (it is dense or a lazy adjoint); otherwise it clones only the
/// `O(Σ_c k_c)` compact values in canonical bond-sector order.
#[expect(
    clippy::type_complexity,
    reason = "the compact readback exposes provider-labelled sector spectra"
)]
pub fn diagonal_spectrum<R, D>(
    cx: &mut (impl ExecContext + ?Sized),
    tensor: &TensorMap<R, D>,
) -> Result<Option<Vec<SectorSpectrum<R::Sector, D>>>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    let engines = &mut cx.engines();
    diagonal_spectrum_impl(engines, tensor)
}

#[allow(clippy::type_complexity)]
fn diagonal_spectrum_impl<R, D>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D>,
) -> Result<Option<Vec<SectorSpectrum<R::Sector, D>>>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R>,
    D: TensorScalar,
{
    crate::typed::admit_host_engine(engines)?;
    tensor.diagonal_spectrum()
}

/// Tests a rank-one map for blockwise diagonality without materializing
/// compact storage.
///
/// Compact storage is diagonal by construction and returns `true` without a
/// scan. This matches TensorKit `isdiag` for finite data at `tol = 0`;
/// positive tolerance uses `max_offdiag <= tol * max(norm(Inf), 1)`.
/// Negative and non-finite tolerances are rejected before every shortcut.
/// Scale `tol` to the payload dtype, as
/// [`FactorizationScalar`](crate::typed::FactorizationScalar) describes.
pub fn is_diagonal<R, D>(
    cx: &mut (impl ExecContext + ?Sized),
    tensor: &TensorMap<R, D>,
    tol: f64,
) -> Result<bool, Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    D: TensorScalar,
{
    let engines = &mut cx.engines();
    is_diagonal_impl(engines, tensor, tol)
}

fn is_diagonal_impl<R, D>(
    engines: &mut Engines<'_>,
    tensor: &TensorMap<R, D>,
    tol: f64,
) -> Result<bool, Error>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    D: TensorScalar,
{
    tensor.is_diagonal(engines, tol)
}
