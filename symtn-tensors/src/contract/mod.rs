mod backend;
mod checked_generic;
pub(crate) use checked_generic::{CheckedAuthority, CheckedContractTxn, ContractTwist};
mod context;
pub(crate) use context::{
    compile_prelowered_dynamic_tree, compile_stored_dynamic_tree, PlanTarget,
};
mod dynamic;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use dynamic::cuda::CudaContractScratch;
pub(crate) use dynamic::{
    compile_contract_twist, compile_contract_twist_with, compile_core_dst,
    compile_transformed_source, source_is_storage_adjoint, storage_layout_is_canonical,
    DynamicFusionCoreDstEntry, DynamicFusionTransformedSourceEntry, DynamicTreeExecutionArtifact,
};
#[cfg(test)]
pub(crate) use dynamic::{
    execute_dynamic_tree_execution_artifact_for_test,
    execute_prelowered_dynamic_tree_execution_artifact_for_test,
    tensorcontract_fusion_dynamic_plan_into_with,
};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use route_cuda::{
    execute_storage_contract_members_cuda, execute_storage_contract_resolution_on_cuda,
    CudaContractMembersWorkspace,
};
#[doc(hidden)]
pub use route_host::HostContractMembersWorkspace;
mod dynamic_space;
mod fusion;
#[cfg(test)]
pub(crate) use fusion::contracted_axis_order_candidates;
#[cfg(test)]
pub(crate) use fusion::FusionContractOrientation;
#[cfg(test)]
pub(crate) use fusion::{
    prepare_tensorcontract_fusion_candidate_facts_dyn_raw,
    prepare_tensorcontract_fusion_plan_dyn_raw_with_axis_order_and_orientation,
    FusionContractCandidateFacts,
};
mod fusion_block;
pub(crate) use fusion_block::{
    compile_checked_generic_core_plan_general, core_homspace_matches, validate_fusion_contract_rule,
};
mod planar;
pub use planar::PlanarContractOrders;
mod resolution;
pub(crate) use resolution::{compile_derived_core_plan, contract_axes_require_twist, ContractKind};
#[cfg(feature = "cuda")]
mod route_cuda;
mod route_host;
#[doc(hidden)]
pub use resolution::{CopyCRoute, CoreRoute, StorageContractResolution};
mod restrict;
#[doc(hidden)]
pub use restrict::{ContractStages, CoreSites, Layout, PartRoute};
#[cfg(test)]
mod candidate_core_tests;
mod scratch;
#[cfg(test)]
mod storage_contract_tests;
mod structure;

pub use backend::TensorContractBackend;
#[cfg(test)]
pub(crate) use backend::TensorContractWorkspace;
pub use checked_generic::CheckedContractStage;
#[cfg(test)]
pub use context::tensorcontract_fusion_dyn_prelowered_direct_on_storage;
pub use context::{
    plan_compose, resident_contract_route, try_compile_storage_contract_core_route, ResidentRoute,
    ResidentRouteMiss, TensorContractFusionExecutionContext,
};
pub use context::{MultiplicityFreeContractStage, StagedContract};
#[cfg(test)]
pub(crate) use dynamic_space::{
    checked_layout_primer, checked_metadata_dispatcher, dispatch_prepare, MetadataOutput,
    MetadataRequest,
};
pub(crate) use dynamic_space::{
    tree_transform_operation_axes, FusionOperandLayout, LayoutKeyBuilder,
};
pub use dynamic_space::{
    BoundDynamicFusionMapSpace, DynamicFusionMapSpace, FusionOperand, FusionSource,
    LazyAdjointSpace, PreparedCheckedGenericDynamicSpace, PreparedCheckedGenericRoot,
    ValidatedDynamicFusionLayout,
};
pub(crate) use fusion::uniform_contract_twist;
pub(crate) use fusion::FusionContractPlan;
pub(crate) use fusion::{
    prepare_tensorcontract_fusion_plan_dyn_raw_canonical,
    select_complete_tensorcontract_fusion_plan,
};

#[cfg(test)]
pub(crate) use dynamic_space::encoded_layout_primer;
