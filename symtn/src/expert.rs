//! Expert layer: how a [`TensorMap`] is stored and executed, rather than what
//! it is mathematically.
//!
//! This is the one module for representation queries, block views and keys,
//! storage, and process-wide transfer observability; structure caches
//! are controlled through [`cache`](crate::cache). Every tensor operation has
//! its single public path on [`TensorMap`]; nothing here is a second path to
//! one. [`TensorMap::diagview`] is the user-layer reader of a diagonal,
//! whatever the storage.
//!
//! # Block keys
//!
//! A [`BlockRef`] and an [`OperationError`](crate::error::OperationError) name
//! a block by its [`BlockKey`], the raw engine-level identity.
//! [`TensorMap::subblock_fusion_trees`] reads the same trees with the rule's
//! own labels.
//!
//! # Machine profile
//!
//! The per-machine cost tables an engine reads come from a matching entry of
//! the machine profile, the built-in table, or an online measurement;
//! [`machine_profile_status`] says which, and why a profile entry was ignored.
//!
//! The machine profile is the text file at `$SYMTN_MACHINE_PROFILE` (the
//! value `off` disables it), else `$XDG_CONFIG_HOME/symtn/machine-profile`,
//! else `~/.config/symtn/machine-profile`, read once per process. An entry
//! applies only to the device, host and thread budget it was measured on,
//! at the current model version; any other is ignored, never an error, as
//! these tables change only speed and rounding, never which values are
//! computed.

pub use symtn_core::{
    BlockKey, BlockKeyKind, BlockLayout, BlockRef, BlockView, FusionTreeGroupKey, FusionTreeKey,
    FusionTreePairKey, HostReadableStorage, OpaqueBlockKey, SectorLeg, SectorLegConstructionError,
    TensorStorage,
};
#[cfg(feature = "cuda")]
pub use symtn_dense::{
    cuda_transfer_stats, reset_cuda_transfer_stats, CudaDenseContext, CudaDenseStorage,
    CudaTransferStats,
};
pub use symtn_dense::{
    machine_profile_status, DenseBackend, DenseDType, DenseError, MachineProfileStatus,
    MachineProfileTable, SmallFactorOp,
};
pub use symtn_operations::{movement_calibration_status, MovementCalibration};
pub use symtn_tensors::{TreeTransformOperation, TreeTransformOperationKind};

use crate::sector::{
    CheckedFusionAlgebra, MultiplicityFreeRigidSymbols, SectorCodec, TypedSectorAdmission,
};
use crate::typed::{TensorScalar, TypedTensorRootDispatch};
use crate::{Engines, Error, ExecContext, SectorSpectrum, TensorMap};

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
/// [`FactorizationScalar`](crate::bounds::FactorizationScalar) describes.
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
