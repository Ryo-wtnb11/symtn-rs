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
//!   `TransformExec`, `ContractExec`, `TraceExec`,
//!   `TwistExec`, `FlipExec`, `FactorExec`, `LqExec`, `PolarExec`, `RestrictExec`, `ReduceExec`, `ScalarExec`, `ElementwiseExec`,
//!   `MaterializeExec` and `StackExec` (all subtraits of `TypedStorage`
//!   except `StackExec`, which is payload-only) supply only the storage kernels
//!   the shared body calls. `StackContractExec`, a subtrait of `ContractExec`,
//!   supplies the member replay of a stack. `ScaleByInverse` is implemented by the type a
//!   storage's `norm` returns, which scales its tensor for `normalize`.
//!
//! Neither axis has a public path; the exceptions are the traits
//! `symtn-network` names through `__network`. A method of a trait without a
//! path is still reachable through a bound a caller can name, when the trait
//! is a supertrait of it or bounds one of its associated types: `R::Mode` of a
//! [`TensorRule`] reaches every `Typed*Dispatch` trait, and a [`TensorStore`]
//! reaches `TypedStorage` and the families all storages have. No caller may
//! skip the admission the typed body performs, so such a trait closes its
//! methods in one of two ways:
//!
//! - it is `pub(crate)`, which makes them private to a caller
//!   (`ElementwiseExec`, `TwistExec`, `TraceExec`, `StackContractExec`,
//!   `ScaleByInverse`);
//! - its methods take an `ExecToken` (`storage.rs`), a value only this crate
//!   can construct. Why not `pub(crate)` everywhere: a caller cannot use a
//!   public method whose signature names an associated type of a private
//!   trait, as `norm`, `inner`, `convert` and the factorizations do, and
//!   another crate names the `__network` traits.
//!
//! The other family traits are reached by no such bound, so their kernels
//! need neither; one that becomes reachable needs one of the two.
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
// Names of other modules and crates the operations below use. Each has its
// public path at the crate root, in `error` or in `expert`.
pub(crate) use crate::error::{
    Alternative, BraidingOp, CheckedGenericPlanError, CheckedGenericStructureError, CoreError,
    FusionAlgebraError, OperationError, PhysicalDenseError,
};
pub(crate) use crate::expert::{BlockKey, FusionTreePairKey};
pub(crate) use crate::facade_error::Error;
pub(crate) use num_complex::{Complex32, Complex64};
pub(crate) use symtn_core::MultiplicityIndex;
#[cfg(feature = "cuda")]
pub(crate) use symtn_dense::CudaEngine;
pub(crate) use symtn_dense::{CpuEngine, Engine};
pub(crate) use symtn_matrixalgebra::{
    Eig, Eigh, FactorScalar, HermitianTol, LeftPolar, Lq, Qr, RightPolar, SpectrumMagnitude, Svd,
    Truncation, TruncationSpace,
};
#[cfg(feature = "cuda")]
pub(crate) use symtn_tensors::cuda::CudaStorage;
pub(crate) use symtn_tensors::RecouplingCoefficientAction;
mod exec_context;
pub use exec_context::{Engines, ExecContext};

use symtn_matrixalgebra::seam::{rescaled_power_norm, Float, Zero};
use symtn_matrixalgebra::BoundDynFactor;

use crate::engine_lease::{Ctx, Ctxs};
use crate::tensor_product::{
    internal_layout_error, tensorproduct_owned_checked_generic,
    tensorproduct_owned_multiplicity_free,
};

mod batched;
pub use batched::{
    BatchError, MemberFault, PayloadRepresentation, SignatureField, StackedTensorMap,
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

mod scalar;
pub(crate) use linear_ops::ElementwiseExec;
use linear_ops::{
    axpby_into_checked, destination_precheck, destination_slice, destination_storage_mut,
    require_destination_space,
};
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
pub use dispatch::TensorRule;
pub use dispatch::{
    BondOutput, BondTransform, TypedAdjointSpace, TypedSpaceModeDispatch,
    TypedTensorConstructionDispatch, TypedTensorContractDispatch, TypedTensorFlipDispatch,
    TypedTensorModeDispatch, TypedTensorProductDispatch, TypedTensorRootDispatch,
    TypedTensorTraceDispatch, TypedTensorTransformDispatch, TypedTensorTwistDispatch,
    TypedTensorUnitDispatch, TypedTruncationDispatch,
};
use dispatch::{
    MultiplicityFreeContractExecution, MultiplicityFreeTransformExecution, TwistCoefficient,
};
mod factorize;
pub use factorize::{FactorExec, FusionMode, LqExec, PolarExec};
mod checked_generic_contract;
mod mode_dispatch;
use checked_generic_contract::write_identity_blocks_generic;
mod space;
use space::{
    embedded_space, require_embedding_set, require_restriction_set, restricted_space,
    restriction_runs, sector_of,
};
pub use space::{GradedSpace, IntoDegeneracies, IntoRuleArc, LegSelection, TruncatedSelection};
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
pub use tensor_repr::ConvertExec;
use tensor_repr::{
    materialize_unsupported, owned_repr, TypedAdjointView, TypedTensorBody, TypedTensorRepr,
};
pub use tensor_repr::{PayloadConversion, PhysicalDense, TensorMap};
mod cat;
mod compact_arms;
mod construction;
mod contract_ops;
pub(crate) use checked_generic_contract::TraceExec;
pub use contract_ops::ContractSpec;
#[cfg(feature = "autodiff")]
use contract_ops::Contraction;
#[cfg(feature = "autodiff")]
pub use contract_ops::PlannedRoute;
use contract_ops::{contract_or_compose_request, contract_request, ContractInput};
pub use contract_ops::{ContractExec, ContractReplay};
pub mod __network;
#[cfg(feature = "cuda")]
mod cuda_contract;
#[cfg(feature = "cuda")]
mod cuda_ops;
#[cfg(feature = "cuda")]
mod cuda_scalar;
#[cfg(feature = "cuda")]
mod cuda_transfer;
#[cfg(feature = "cuda")]
mod cuda_transform;
mod inspection;
mod place;
pub use inspection::MaterializeExec;
#[cfg(feature = "autodiff")]
mod autodiff;
mod linear_ops;
#[cfg(feature = "autodiff")]
pub use autodiff::{
    AdOperand, AdRuntime, AdScalar, AdSession, AdTangent, AdTracked, Caution, DegeneracyPolicy,
    FactorizationAdTol, Tracked,
};
mod network_seam;
#[cfg(test)]
use network_seam::NetworkDegeneracyRestriction;
pub(crate) mod reduction_ops;
mod restrict;
#[cfg(feature = "autodiff")]
use restrict::embed_payload;
use restrict::restrict_payload;
pub use restrict::RestrictExec;
mod storage;
pub(crate) use storage::sealed::{ExecToken, EXEC};
pub(crate) use storage::{admit_host_engine, host_engine, resolve_engine, with_context_lease};
pub use storage::{TensorStore, TypedStorage};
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
pub use transform_ops::{TransformExec, TransformExecError, TreeReplay};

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
