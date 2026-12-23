//! Implementation of the tensor facade: [`TensorMap`], [`GradedSpace`], their
//! operations and the traits those dispatch on. Users reach the public items
//! through the crate root, [`crate::bounds`] and [`crate::error`].
//!
//! `R` stays concrete through monomorphized construction, and the engine below
//! never sees a sector label: the rule's codec is the single boundary where
//! one enters or leaves. Construction consumes only the transactional checked
//! admission path, so a provider that reports an invalid or unrepresentable
//! algebra fails with a typed error and publishes no layout, cache, or
//! admission state.
//!
//! # Operation dispatch
//!
//! Every operation has one typed body (in the family modules of this
//! directory) and is selected on two independent axes:
//!
//! - **Admission mode**, from the rule: `R::Mode` is
//!   [`MultiplicityFreeAdmissionMode`] or the checked `Generic` mode, and the
//!   bound `R::Mode: Typed*Dispatch` (`TypedTensorModeDispatch` and its
//!   subtraits `TypedTensorTransformDispatch`, `TypedTensorContractDispatch`,
//!   `TypedTensorTraceDispatch`, `TypedTruncationDispatch`, and the other
//!   `Typed*Dispatch` traits of `dispatch.rs`) supplies the mode-specific
//!   admission and layout. The mode impls live
//!   in `mode_dispatch.rs`. Code generic over the rule names
//!   [`TensorRule`], which implies all of them.
//! - **Storage**, from the third parameter of [`TensorMap`]: `S` is `Vec<D>`
//!   (Host), `CudaStorage<D>`, or `Tracked` (feature `autodiff`: a Host
//!   payload recorded for automatic differentiation), and the sealed family traits
//!   `TransformExec`, `ContractExec`, `PreparedExec`, `TraceExec`,
//!   `TwistExec`, `FlipExec`, `FactorExec`, `LqExec`, `PolarExec`, `RestrictExec`, `ReduceExec`, `ScalarExec`, `ElementwiseExec`,
//!   `MaterializeExec` and `StackExec` (all subtraits of `TypedStorage`
//!   except `StackExec`, which is payload-only) supply only the storage kernels
//!   the shared body calls. `ScaleByInverse` is implemented by the type a
//!   storage's `norm` returns, which scales its tensor for `normalize`.
//!
//! Neither axis has a public path; the exceptions are the traits
//! `symtn-network` names through `__network`. A method is still reachable
//! without a path, through a bound a caller can name (`R::Mode` of a
//! [`TensorRule`]), so each kernel and each `Typed*Dispatch` method takes an
//! `ExecToken` (`storage.rs`), a value only this crate can construct: no
//! caller skips the admission the typed body performs.
//!
//! **CUDA bounds** are stated per impl, not once: each rule-generic `CudaStorage`
//! impl of a family trait (and each inherent CUDA
//! `impl TensorMap<R, D, CudaStorage<D>>`) restates
//! `R: MultiplicityFreeRigidSymbols<Scalar = f64> + CheckedFusionAlgebra + SectorCodec`
//! and bounds `D` by the payload trait of its family
//! (`CudaPayload`, `CudaFactorizationPayload`). A rule or payload outside those
//! bounds therefore has no device method, which is how checked `Generic`
//! providers are excluded from device factorizations.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::Arc;

use smallvec::SmallVec;
use symtn_core::{
    validate_unit_layout_correspondence_checked,
    validate_unit_layout_correspondence_generic_checked, BlockRef, BlockStructure, BlockView,
    CoupledSectorRegion, CoupledTreeExtent, FusionProductSpace, FusionTreeHomSpace,
    PreparedTreePairOperation, ProductFusionRule, ProductSector, SectorId, SectorLeg,
    UnitLegInsertion,
};
use symtn_core::{HostReadableStorage, Placement, TensorStorage};
#[cfg(feature = "cuda")]
use symtn_dense::{
    cuda_column_gauge, cuda_copy_region_into, cuda_eigh_region, cuda_gemm_region_into,
    cuda_hermitian_regions as dense_cuda_hermitian_regions, cuda_qr_region as dense_cuda_qr_region,
    cuda_svd_region as dense_cuda_svd_region, CudaDenseContext, CudaDenseStorage,
};
use symtn_operations::scale_value;
#[cfg(feature = "cuda")]
use symtn_operations::CudaTreeTransformDestination;
use symtn_tensors::{
    expand_physical_host, project_physical_host, BoundDynamicFusionMapSpace, BoundDynamicTensorRef,
    DynamicFusionMapSpace, OutputAxisOrder, OwnedCatCopy, OwnedCatSide, TreeTransformOperation,
    TreeTransformOperationKind, ValidatedDynamicFusionLayout,
};

use crate::sector::{
    CanonicalUnitFusionRule, CategoricalScalar, CheckedCanonicalUnitFusionRule,
    CheckedFusionAlgebra, CheckedGenericAdmissionMode, CheckedGenericFusion, CheckedGenericPivotal,
    CheckedGenericRigidSymbols, MultiplicityFreeAdmissionMode, MultiplicityFreeFusionSymbols,
    MultiplicityFreeRigidSymbols, PhysicalFusionBasis, ProductSectorCodec, SectorCodec,
    TypedSectorAdmission,
};
/// Causes carried by [`Error`] variants.
pub use symtn_core::{CheckedGenericStructureError, CoreError, FusionAlgebraError};
/// Flat f64 CUDA storage used by explicit typed ownership transfer.
#[cfg(feature = "cuda")]
pub use symtn_tensors::cuda::CudaStorage;
pub use symtn_tensors::CheckedGenericPlanError;
pub use symtn_tensors::{BraidingOp, OperationError};

pub use crate::error::PhysicalDenseError;

/// Every fallible method here returns this error.
pub use crate::error::{Alternative, ExternalError};
pub use crate::facade_error::Error;
/// The complex payload scalars.
pub use num_complex::{Complex32, Complex64};
/// Block and fusion-tree keys and vertex labels read from a [`TensorMap`],
/// and the error of a checked fusion-space query.
pub use symtn_core::{
    BlockKey, BlockKeyKind, CheckedFusionSpaceError, FusionTreeGroupKey, FusionTreeKey,
    FusionTreePairKey, MultiplicityIndex, OpaqueBlockKey,
};
/// The caller-owned execution resources every numerical operation takes as
/// its first argument (any [`ExecContext`], which every engine is):
/// tenferro's engine trait, its CPU engine, the CPU engine's thread pool,
/// the pool's thread placement and the engine's batch policy.
///
/// How grouped dense blocks (the recoupling and contraction GEMM batches and
/// the sector-block factorizations) use a pooled `CpuEngine`'s threads is the
/// engine's batch policy, an engine-owned setting symtn never overrides. The
/// default (`CpuBatchStrategy::Auto`) starts from
/// an equal-share placement, blocks largest first on the least loaded lane,
/// with at most as many lanes as the engine's batch decision; another
/// candidate placement replaces it only when it strictly improves the
/// modeled score, and each block runs on its lane's whole thread share
/// (the cost model and the candidates: `docs/backend_policy.md`, "Parallel
/// execution"). A forced policy (`Inner`, `Outer`, `Split`, `Sequential`) is
/// instead placed by the engine's batch decision, which is
/// then authoritative. A caller can still give each GEMM the whole pool:
/// `CpuEngine::new(pool).with_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Inner))`,
/// or `set_batch_policy` on an existing engine.
pub use symtn_dense::{
    CpuBatchPolicy, CpuBatchStrategy, CpuEngine, Engine, PinStrategy, Pool, PoolError,
};
mod exec_context;
pub use exec_context::{Engines, ExecContext};
/// The caller-owned CUDA engine every device operation borrows, the device
/// id it opens on, and the error of opening it.
///
/// Opening an engine compiles tenferro-gpu's device kernels with NVRTC, seconds
/// per kernel module, so hold one long-lived engine per device (and thread)
/// rather than one per task. `TENFERRO_CUDA_ARTIFACT_CACHE=<dir>` persists the
/// compiled kernels in `<dir>` for later engines and processes.
#[cfg(feature = "cuda")]
pub use symtn_dense::{CudaDeviceId, CudaEngine, CudaEngineError};
/// The device-scalar supertrait of [`CudaPayload`] and its real counterpart.
#[cfg(feature = "cuda")]
pub use symtn_dense::{CudaRealScalar, CudaScalar};
/// The dense-scalar supertrait of the payload traits; its `Eig` is the
/// payload of [`TensorMap::eig_full`].
pub use symtn_matrixalgebra::FactorScalar;
pub use symtn_matrixalgebra::HermitianTol;
/// The spectrum-magnitude bound of [`GradedSpace::find_truncated`]. Concrete
/// `f64`/`Complex64` callers never name it, but a caller generic over the
/// payload must, so it is re-exported here rather than left unnameable
/// outside the crate.
pub use symtn_matrixalgebra::SpectrumMagnitude;
/// Named factor sets returned by the factorization methods of [`TensorMap`].
/// They are defined next to the expert factorizations in `symtn-matrixalgebra`,
/// which return the same types, and re-exported here.
pub use symtn_matrixalgebra::{Eig, Eigh, LeftPolar, Lq, Qr, RightPolar, Svd};
/// [`GradedSpace::find_truncated`] and the truncated factorizations take
/// these.
pub use symtn_matrixalgebra::{Truncation, TruncationError, TruncationSpace};
/// The coefficient action a payload scalar supports; physical-basis
/// expansion and projection name it as a bound.
pub use symtn_tensors::RecouplingCoefficientAction;

use symtn_matrixalgebra::seam::{rescaled_power_norm, Float, Zero};
use symtn_matrixalgebra::BoundDynFactor;

use crate::engine_lease::{Ctx, Ctxs};
pub use crate::tensor_product::CheckedGenericTensorProductError;
use crate::tensor_product::{
    internal_layout_error, tensorproduct_owned_checked_generic,
    tensorproduct_owned_multiplicity_free,
};

mod batched;
#[doc(hidden)]
pub use batched::StackExec;
pub use batched::{
    BatchError, ComposePlan, ContractPlan, ContractWorkspace, EighFullPlan, EighFullWorkspace,
    EighStackOutput, MemberFault, PayloadRepresentation, SignatureField, StackedTensorMap,
    StructureSignature,
};

#[cfg(test)]
mod lazy_adjoint_tests;
mod serialization;
#[cfg(test)]
mod spectrum_match_tests;
pub use serialization::{
    DecodeError, DecodeLimits, EncodeError, PersistedScalar, TypedPersistenceCodec,
};
pub use symtn_core::{PersistedRule, PersistedRuleError};

mod scalar;
use linear_ops::{
    axpby_into_checked, destination_precheck, destination_slice, destination_storage_mut,
    require_destination_space,
};
#[doc(hidden)]
pub use linear_ops::{ElementwiseExec, ScaleFactor};
pub use scalar::{AdvancedLinalgScalar, FactorizationScalar, TensorScalar};
#[cfg(feature = "cuda")]
pub use scalar::{CudaFactorizationPayload, CudaPayload};
pub(crate) use scalar::{RealOf, RealScalar, ScalarOps};
mod numeric;
pub(crate) use numeric::{
    absorb_compact_source, absorb_mapped, multiplicity_free_dim, sector_regions, validate_norm_p,
    weighted_trace,
};
use numeric::{
    conj_dot, lane_sum, max_abs, scaled_power, strided_sum, weighted_payload_sum, weighted_sum,
};
mod block_layout;
pub(crate) mod probe;
use block_layout::uncoupled_sector_of_leg;
pub(crate) use block_layout::{
    apply_fill, cat_homspace, check_flip_layout_identity, compile_cat_plan, flip_block_factor,
    flip_toggled_homspace, logical_adjoint_axes_to_parent, lower_adjoint_tree_transform_operation,
    map_checked_unit_layout_error, oplus_sector_legs, placed_zeros, scale_blocks_impl,
    twist_factor_with_inverse, twist_is_identity_over_blocks, with_planar_axes, CatOperandData,
    CatOperandLayout, Fill, PlanarRequestKind,
};
pub use block_layout::{Direction, Duality, Side};
#[cfg(feature = "cuda")]
mod cuda_factor;
#[cfg(all(feature = "cuda", test))]
pub(crate) use cuda_factor::fill_diagonal_values;
#[cfg(feature = "cuda")]
pub(crate) use cuda_factor::{
    assemble_aligned_left_factor, copy_whole_factor, cuda_download_spectra, cuda_hermitian_regions,
    cuda_qr_region, cuda_svd_region, dense_err, ensure_cuda_owns, require_finite_cuda_input,
    typed_cuda_eigh_region, upload_selector, write_diagonal_values,
};
#[cfg(feature = "cuda")]
use cuda_factor::{
    executed_routes, first_status, require_aligned_route, small_eigh_routes, small_qr_routes,
    small_svd_routes, sweep_cap_error, validate_cuda_svd_middle_regions, RegionError,
    TypedCudaQrScratch, TypedCudaSvdScratch,
};
#[cfg(feature = "cuda")]
use symtn_matrixalgebra::seam::{compact_factor_routes, CompactFactorPlan, CompactFactorRoute};
mod dispatch;
#[cfg(feature = "autodiff")]
use dispatch::PayloadOperand;
pub use dispatch::{
    BondOutput, BondTransform, TensorRule, TypedAdjointSpace, TypedSpaceModeDispatch,
    TypedTensorConstructionDispatch, TypedTensorContractDispatch, TypedTensorFlipDispatch,
    TypedTensorModeDispatch, TypedTensorProductDispatch, TypedTensorRootDispatch,
    TypedTensorTraceDispatch, TypedTensorTransformDispatch, TypedTensorTwistDispatch,
    TypedTensorUnitDispatch, TypedTruncationDispatch,
};
use dispatch::{
    MultiplicityFreeContractExecution, MultiplicityFreeTransformExecution, TwistCoefficient,
};
mod factorize;
pub use factorize::FusionMode;
#[doc(hidden)]
pub use factorize::{FactorExec, LqExec, PolarExec};
mod checked_generic_contract;
mod mode_dispatch;
use checked_generic_contract::write_identity_blocks_generic;
#[doc(hidden)]
pub use symtn_tensors::admit_braiding;
mod space;
use space::{
    embedded_space, require_embedding_set, require_restriction_set, restricted_space,
    restriction_runs, sector_of,
};
pub use space::{GradedSpace, IntoRuleArc, LegSelection, TruncatedSelection};
use symtn_core::IntoSector;
mod fusion_tree;
use fusion_tree::{
    add_spectrum_into, decode_block_fusion_trees, diagonal_factor_on_bound, exp_spectrum,
    full_svd_compact_bond, inv_spectrum, is_diagonal_bond_space, map_spectrum,
    prepare_product_operand, reject_singular_compact_divisor, scatter_spectrum, spectra_disagree,
    wrap_factor, TypedData,
};
#[cfg(test)]
use fusion_tree::{diagonal_factor_on, full_svd_spectrum_matches_bonds};
pub use fusion_tree::{
    BlockFusionTrees, CoupledBlock, CoupledBlockPayload, FusionTreeLabels, SectorSpectrum,
};
mod dest;
pub use dest::Dest;
mod tensor_repr;
#[doc(hidden)]
pub use tensor_repr::ConvertExec;
use tensor_repr::{
    materialize_unsupported, owned_repr, TypedAdjointView, TypedTensorBody, TypedTensorRepr,
};
pub use tensor_repr::{PayloadConversion, PhysicalDense, TensorMap};
mod cat;
mod compact_arms;
mod construction;
mod contract_ops;
#[doc(hidden)]
pub use checked_generic_contract::TraceExec;
pub use contract_ops::ContractSpec;
#[cfg(feature = "autodiff")]
pub use contract_ops::PlannedRoute;
#[cfg(feature = "autodiff")]
use contract_ops::{contract_or_compose_request, Contraction};
use contract_ops::{contract_request, ContractInput};
pub use contract_ops::{ContractExec, ContractReplay, PreparedExec};
/// The seam `symtn-network` drives; not part of the facade.
#[doc(hidden)]
pub mod __network;
#[cfg(feature = "cuda")]
mod cuda_contract;
#[cfg(feature = "cuda")]
mod cuda_ops;
#[cfg(feature = "cuda")]
mod cuda_scalar;
#[cfg(feature = "cuda")]
mod cuda_transfer;
mod place;
pub use place::PlaceExec;
#[cfg(feature = "cuda")]
mod cuda_transform;
mod inspection;
#[doc(hidden)]
pub use inspection::MaterializeExec;
#[cfg(feature = "autodiff")]
mod autodiff;
mod linear_ops;
/// Tracked tensors and their automatic differentiation (feature `autodiff`).
#[cfg(feature = "autodiff")]
pub use autodiff::{
    AdOperand, AdRuntime, AdScalar, AdSession, AdTangent, AdTracked, Caution, DegeneracyPolicy,
    FactorizationAdTol, Tracked,
};
mod network_seam;
#[cfg(test)]
use network_seam::NetworkDegeneracyRestriction;
mod reduction_ops;
#[doc(hidden)]
pub use reduction_ops::{ReduceExec, ScalarExec, ScaleByInverse};
mod restrict;
#[cfg(feature = "autodiff")]
use restrict::embed_payload;
use restrict::restrict_payload;
#[doc(hidden)]
pub use restrict::RestrictExec;
mod storage;
pub(crate) use storage::sealed::{ExecToken, EXEC};
#[doc(hidden)]
pub use storage::TypedStorage;
pub(crate) use storage::{admit_host_engine, host_engine, resolve_engine, with_context_lease};
#[cfg(feature = "cuda")]
mod cuda_storage;
#[cfg(feature = "cuda")]
pub(crate) use cuda_storage::cuda_engine;
#[cfg(feature = "cuda")]
mod hetero;
#[cfg(feature = "cuda")]
pub use hetero::{BlockShape, By, HeteroEngine, Mixed, Residency};
mod transform_ops;
mod twist_flip;
#[cfg(feature = "autodiff")]
use transform_ops::host_replay_owned;
use transform_ops::{
    checked_generic_exec_error, generic_insert_unit, generic_remove_unit,
    lazy_adjoint_of_transformed_parent, map_spectrum_dtype, scale_by_beta, transform_source_len,
    with_transform_into_source, CheckedGenericTreeLane, HostTreeLane, MultiplicityFreeTreeLane,
};
#[doc(hidden)]
pub use transform_ops::{TransformExec, TransformExecError, TransformIntoSource, TreeReplay};
#[doc(hidden)]
pub use twist_flip::{FlipExec, TwistExec};

/// In-module gates on the typed facade's private state.
///
/// These live inside the module on purpose: they assert what `tests/` cannot
/// see without accessors the facade does not otherwise need — which `Arc`
/// holds what ([`TypedTensorBody`]), dense-kernel and solver call
/// counts, cache warmth, and device call counts. The module itself keeps the
/// representation gates and the shared fixtures; its children group the
/// remaining gates by operation family: multiplicity-free and checked
/// factorizations, lazy-adjoint redirects, CUDA, `*_into` overwrite, compact
/// transforms/cat/absorb, contraction and network restriction. Public semantic
/// oracles live in `tests/typed_facade.rs`; dense-cache behavior lives in
/// `tests/typed_diagonal_allocations.rs`.
#[cfg(test)]
mod representation_gates;
