use std::sync::Arc;
use symtn_dense::Engine;

#[cfg(test)]
use symtn_core::Placement;
use symtn_core::{
    BlockStructure, CheckedFusionAlgebra, MultiplicityFreeAdmissionMode,
    MultiplicityFreeRigidSymbols,
};

use crate::mode::{
    ContractRequest, ContractSide, ContractStaging, MultiplicityFreePlanningScalar,
    PlanningAlgebra, StagedContraction, TreeStructureSource,
};
use crate::tree_context::TreeTransformExecutionContext;
use crate::tree_transform::{publishable, ContractRouteProbe, TreeTransformPlanning};
use crate::{
    DenseBlockScalar, DenseRecouplingScalar, DenseTreeTransformOperations, OperationError,
    RecouplingCoefficientAction, ReportsPlacement, TreeTransformBackend, ZeroBytes,
};
use symtn_operations::{
    ContractDestinationInit, OutputAxisOrder, TensorContractSpec, TreeTransformWorkspace,
};

use super::backend::TensorContractBackend;
#[cfg(test)]
use super::dynamic_space::encoded_layout_primer;
use super::dynamic_space::{
    BoundDynamicFusionMapSpace, DynamicFusionMapSpace, FusionOperand, FusionSource,
    LayoutKeyBuilder,
};
#[cfg(test)]
use super::fusion::FusionContractOrientation;
use super::fusion::{
    prepare_tensorcontract_fusion_plan_dyn_prelowered_canonical, FusionContractPlan,
};
use super::fusion_block::FusionBlockContractWorkspace;
use super::planar::PlanarContractOrders;
use super::resolution::try_compile_oriented_storage_contract_plan;
use super::resolution::{
    try_compile_oriented_storage_contract_candidate_plan, ContractKind, ContractRoute, CopyCRoute,
    CoreMiss, CoreRoute, StorageContractResolution, PART_IS_PLANNED_WHOLE,
};
use super::route_host::RouteDestination;
use super::scratch::DynamicFusionScratchWorkspace;

pub struct TensorContractFusionExecutionContext<
    D,
    BT = DenseTreeTransformOperations,
    BC = DenseTreeTransformOperations,
    C = f64,
> where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C>,
    BC: TensorContractBackend<D, C>,
{
    tree_context: TreeTransformExecutionContext<D, C, BT>,
    /// One transform workspace per contraction stage, indexed by `Stage`.
    stage_workspaces: [BT::Workspace; 3],
    contract_backend: BC,
    contract_workspace: BC::Workspace,
    fusion_block_workspace: FusionBlockContractWorkspace,
    fusion_scratch: DynamicFusionScratchWorkspace<D, C>,
    #[cfg(test)]
    last_top_level_resolution_was_core: bool,
    #[cfg(test)]
    last_top_level_resolution_orientation: Option<FusionContractOrientation>,
}

impl<D, C>
    TensorContractFusionExecutionContext<
        D,
        DenseTreeTransformOperations,
        DenseTreeTransformOperations,
        C,
    >
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
{
    /// Replays a whole route over uniform member-major Host stacks, in this
    /// lane's scratch: `dst = alpha · contract(lhs, rhs) + init(dst)` per
    /// member. `init` is [`ContractDestinationInit::Zeroed`] only when
    /// `dst`'s inactive blocks are already zero. The core is admitted alike
    /// at every member count: fully direct, untransformed operands, job
    /// coefficients exactly +1 or -1.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_storage_contract_members_host(
        &mut self,
        engine: &mut dyn Engine,
        resolution: &StorageContractResolution<C>,
        dst: (&Arc<BlockStructure>, &mut [D]),
        lhs: (&Arc<BlockStructure>, &[D]),
        rhs: (&Arc<BlockStructure>, &[D]),
        members: usize,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        C: std::ops::Neg<Output = C>,
    {
        if matches!(resolution.route, ContractRoute::Part(_)) {
            return Err(PART_IS_PLANNED_WHOLE);
        }
        resolution
            .core_plan()
            .require_identity_signed_direct_replay()?;
        super::route_host::execute_route_host(
            engine,
            &mut super::route_host::MemberTreeStage {
                backend: self.tree_context.backend_mut(),
                workspaces: &mut self.stage_workspaces,
            },
            &mut super::fusion_block::BackendRank2Gemm::<_, _, C>::new(
                &mut self.contract_backend,
                &mut self.contract_workspace,
            ),
            &mut self.fusion_block_workspace,
            self.fusion_scratch.route_scratch(),
            resolution,
            (dst.0, RouteDestination::Into(dst.1, init)),
            lhs,
            rhs,
            members,
            alpha,
        )
    }
}

impl<D, BT, BC, C> TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C>,
    BC: TensorContractBackend<D, C>,
{
    pub(crate) fn with_parts(
        tree_context: TreeTransformExecutionContext<D, C, BT>,
        contract_backend: BC,
        contract_workspace: BC::Workspace,
    ) -> Self
    where
        BT::Workspace: Default,
    {
        Self {
            tree_context,
            stage_workspaces: Default::default(),
            contract_backend,
            contract_workspace,
            fusion_block_workspace: FusionBlockContractWorkspace::default(),
            fusion_scratch: DynamicFusionScratchWorkspace::default(),
            #[cfg(test)]
            last_top_level_resolution_was_core: false,
            #[cfg(test)]
            last_top_level_resolution_orientation: None,
        }
    }

    #[inline]
    pub fn tree_context(&self) -> &TreeTransformExecutionContext<D, C, BT> {
        &self.tree_context
    }

    #[inline]
    pub fn tree_context_mut(&mut self) -> &mut TreeTransformExecutionContext<D, C, BT> {
        &mut self.tree_context
    }

    #[inline]
    pub fn contract_backend(&self) -> &BC {
        &self.contract_backend
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contract_backend_mut(&mut self) -> &mut BC {
        &mut self.contract_backend
    }

    #[cfg(test)]
    pub(crate) fn eager_coefficient_pack_builds(&self) -> [usize; 3]
    where
        BT: TreeTransformBackend<D, C, Workspace = TreeTransformWorkspace<D>>,
    {
        std::array::from_fn(|stage| self.stage_workspaces[stage].coefficient_pack_builds())
    }

    #[cfg(test)]
    pub(crate) fn stage_workspace_retained_bytes(&self) -> usize
    where
        BT: TreeTransformBackend<D, C, Workspace = TreeTransformWorkspace<D>>,
    {
        self.stage_workspaces
            .iter()
            .map(TreeTransformWorkspace::retained_bytes)
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn last_resolution_is_core(&self) -> bool {
        self.last_top_level_resolution_was_core
    }

    #[cfg(test)]
    pub(crate) fn last_resolution_orientation(&self) -> Option<FusionContractOrientation> {
        self.last_top_level_resolution_orientation
    }

    #[cfg(test)]
    pub(super) fn record_contract_route(&mut self, resolution: &StorageContractResolution<C>) {
        self.last_top_level_resolution_was_core =
            matches!(resolution.route, ContractRoute::Core { .. });
        self.last_top_level_resolution_orientation = match &resolution.route {
            ContractRoute::DynamicTree(artifact) => Some(artifact.orientation()),
            ContractRoute::Core { swapped: true, .. } => Some(FusionContractOrientation::RhsLhs),
            ContractRoute::Core { swapped: false, .. }
            | ContractRoute::CopyC(_)
            | ContractRoute::Part(_) => None,
        };
    }
}

impl<D, BT, BC, C> TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C, Workspace = TreeTransformWorkspace<D>>,
    BC: TensorContractBackend<D, C, Workspace = super::backend::TensorContractWorkspace<D>>,
{
    /// Allocated Host capacity this lane retains between calls: the fusion
    /// lhs/rhs/core-destination scratch, the stacked core expansion, the fusion-core
    /// replay bookkeeping, the tree-transform workspaces (the tree
    /// context's and one per contraction stage, coefficient packs included),
    /// and the planning scratch. The dense executors'
    /// staging is reported by the executors themselves.
    #[doc(hidden)]
    pub fn retained_bytes(&self) -> usize {
        std::iter::once(self.tree_context.workspace())
            .chain(&self.stage_workspaces)
            .map(TreeTransformWorkspace::retained_bytes)
            .chain([
                self.fusion_scratch.retained_bytes(),
                self.fusion_block_workspace.retained_bytes(),
                self.tree_context.planning_retained_bytes(),
            ])
            .fold(0, usize::saturating_add)
    }

    /// Offers each payload-sized buffer of this lane to `shed` and releases
    /// the ones it accepts: the fusion operand copies, the core destination,
    /// the stacked core expansion and the tree-transform packs. Structure-derived state (coefficient
    /// packs, planning scratch, replay bookkeeping) is never offered, so a
    /// lane that sheds rebuilds only payload buffers.
    #[doc(hidden)]
    pub fn shed_payload_buffers(&mut self, shed: &mut dyn FnMut(usize) -> bool) {
        let (_, tree_workspace) = self.tree_context.backend_workspace_mut();
        tree_workspace.shed_payload_buffers(shed);
        for workspace in &mut self.stage_workspaces {
            workspace.shed_payload_buffers(shed);
        }
        self.fusion_scratch.shed_payload_buffers(shed);
    }
}

impl<D, BT, BC, C> TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C> + ReportsPlacement,
    BT::Workspace: ReportsPlacement,
    BC: TensorContractBackend<D, C> + ReportsPlacement,
    BC::Workspace: ReportsPlacement,
{
    #[cfg(test)]
    #[inline]
    pub(crate) fn tree_backend_placement(&self) -> Placement {
        self.tree_context.backend_placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn tree_workspace_placement(&self) -> Placement {
        self.tree_context.workspace_placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contract_backend_placement(&self) -> Placement {
        self.contract_backend.placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contract_workspace_placement(&self) -> Placement {
        self.contract_workspace.placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn fusion_block_workspace_placement(&self) -> Placement {
        self.fusion_block_workspace.placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn fusion_scratch_workspace_placement(&self) -> Placement {
        self.fusion_scratch.placement()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_host_context(&self) -> bool {
        self.tree_context.is_host_context()
            && self.contract_backend.is_host_placement()
            && self.contract_workspace.is_host_placement()
            && self.fusion_block_workspace.is_host_placement()
            && self.fusion_scratch.is_host_placement()
    }
}

impl<D, BT, BC, C> TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C>,
    BC: TensorContractBackend<D, C>,
    BT::Workspace: Default,
    BC::Workspace: Default,
{
    pub fn new(tree_backend: BT, contract_backend: BC) -> Self {
        Self::with_parts(
            TreeTransformExecutionContext::new(tree_backend),
            contract_backend,
            BC::Workspace::default(),
        )
    }
}

impl<D, BT, BC, C> Default for TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C> + Default,
    BC: TensorContractBackend<D, C> + Default,
    BT::Workspace: Default,
    BC::Workspace: Default,
{
    fn default() -> Self {
        Self::new(BT::default(), BC::default())
    }
}

impl<D, BT, BC, C> TensorContractFusionExecutionContext<D, BT, BC, C>
where
    D: DenseBlockScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    BT: TreeTransformBackend<D, C>,
    BC: TensorContractBackend<D, C>,
{
    /// Test entry over unbound spaces: a [`FusionOperand::adjoint`] operand
    /// is its storage space's lazy adjoint, whose legs the axes then index.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tensorcontract_fusion_dyn_into_raw<R>(
        &mut self,
        engine: &mut dyn Engine,
        rule: &R,
        dst_space: &DynamicFusionMapSpace,
        dst_data: &mut [D],
        lhs: FusionOperand<'_>,
        lhs_data: &[D],
        rhs: FusionOperand<'_>,
        rhs_data: &[D],
        axes: TensorContractSpec<'_>,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let output_axes = spec_output_axes(axes, dst_space.rank());
        self.tensorcontract_planned_raw_into::<MultiplicityFreeAdmissionMode, R>(
            engine,
            &mut (),
            PlanTarget {
                rule,
                space: dst_space,
                authority: encoded_layout_primer::<R>,
            },
            dst_data,
            (lhs, lhs_data),
            (rhs, rhs_data),
            PlannedContraction::Contract((
                axes.lhs_contracting_axes(),
                axes.rhs_contracting_axes(),
                &output_axes,
            )),
            alpha,
            ContractDestinationInit::Axpby(beta),
        )
        .map(drop)
    }

    /// Test-only: the planning step of
    /// [`Self::tensorcontract_fusion_dyn_into_raw`] alone, for fixtures that
    /// replay the route through [`Self::execute_contract_resolution_host`].
    #[cfg(test)]
    pub(crate) fn plan_tensorcontract_fusion_dyn_raw<R>(
        &mut self,
        engine: &mut dyn Engine,
        rule: &R,
        dst_space: &DynamicFusionMapSpace,
        lhs: FusionOperand<'_>,
        rhs: FusionOperand<'_>,
        axes: TensorContractSpec<'_>,
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let output_axes = spec_output_axes(axes, dst_space.rank());
        self.plan_contract_raw::<R>(
            engine,
            PlanTarget {
                rule,
                space: dst_space,
                authority: encoded_layout_primer::<R>,
            },
            lhs,
            rhs,
            (
                axes.lhs_contracting_axes(),
                axes.rhs_contracting_axes(),
                &output_axes,
            ),
        )
    }

    /// Test seam over [`Self::tensorcontract_planned_into`] taking its axes
    /// as one [`TensorContractSpec`].
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tensorcontract_prelowered_into<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        dst_data: &mut [D],
        lhs: FusionOperand<'_>,
        lhs_data: &[D],
        rhs: FusionOperand<'_>,
        rhs_data: &[D],
        axes: TensorContractSpec<'_>,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let output_axes = spec_output_axes(axes, dst_space.space().rank());
        self.tensorcontract_planned_into(
            engine,
            dst_space,
            dst_data,
            (lhs, lhs_data),
            (rhs, rhs_data),
            axes.lhs_contracting_axes(),
            axes.rhs_contracting_axes(),
            &output_axes,
            alpha,
            init,
        )
    }

    /// Test entry: [`Self::plan_contract`] then
    /// [`Self::execute_contract_resolution_host`] in one call, `dst = alpha *
    /// contract(lhs, rhs) + beta * dst` (`init`); a lazy adjoint is a
    /// storage-conjugate operand.
    ///
    /// **Braiding precondition** as for [`StagedContract::multiplicity_free`].
    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    #[allow(clippy::too_many_arguments)]
    pub fn tensorcontract_planned_into<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        dst_data: &mut [D],
        (lhs, lhs_data): (FusionOperand<'_>, &[D]),
        (rhs, rhs_data): (FusionOperand<'_>, &[D]),
        lhs_axes: &[usize],
        rhs_axes: &[usize],
        output_axes: &[usize],
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        self.tensorcontract_planned_raw_into::<MultiplicityFreeAdmissionMode, R>(
            engine,
            &mut (),
            PlanTarget::bound(dst_space),
            dst_data,
            (lhs, lhs_data),
            (rhs, rhs_data),
            PlannedContraction::Contract((lhs_axes, rhs_axes, output_axes)),
            alpha,
            init,
        )
        .map(drop)
    }

    /// The Host plan + execute path of every contraction and composition
    /// entry in either admission mode `M`: [`plan_contract_in`] (under the
    /// context's planning state or the call's transaction `txn`) or
    /// [`plan_compose_in`], then the route replay `dst = alpha · op +
    /// init(dst)` into an existing destination. Returns the replayed route,
    /// which a checked call's commit publishes over.
    #[cfg(any(test, feature = "testing"))]
    #[allow(clippy::too_many_arguments)]
    fn tensorcontract_planned_raw_into<M, R>(
        &mut self,
        engine: &mut dyn Engine,
        txn: &mut M::ContractTxn,
        target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
        dst_data: &mut [D],
        (lhs, lhs_data): (FusionOperand<'_>, &[D]),
        (rhs, rhs_data): (FusionOperand<'_>, &[D]),
        planned: PlannedContraction<'_>,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<StorageContractResolution<C>, M::Error>
    where
        M: PlanningAlgebra<R, Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let resolution = match planned {
            PlannedContraction::Contract(axes) => plan_contract_in::<M, R>(
                engine,
                M::contract_cache(self.tree_context.planning(), txn),
                target,
                lhs,
                rhs,
                axes,
            )?,
            #[cfg(test)]
            PlannedContraction::Compose => plan_compose_in::<M, R>(target, lhs, rhs)?,
        };
        #[cfg(test)]
        self.record_contract_route(&resolution);
        self.execute_contract_route_host(
            engine,
            &resolution,
            target.space.structure(),
            dst_data,
            (lhs.storage_space().structure(), lhs_data),
            (rhs.storage_space().structure(), rhs_data),
            alpha,
            init,
        )?;
        Ok(resolution)
    }

    #[cfg(test)]
    /// Categorical map composition on the coupled-sector block matrices,
    /// TensorKit `mul!`, into an existing destination: `dst = alpha · (lhs ∘
    /// rhs) + init(dst)`, the composition sibling of
    /// [`Self::tensorcontract_planned_into`]. A's domain against B's
    /// codomain, no fermionic supertrace twist, every braiding style. It
    /// plans through [`plan_compose_in`], so the destination must have its
    /// space's canonical layout. Lazy adjoint operands stay storage-conjugate;
    /// neither is materialized.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tensorcompose_planned_into<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        dst_data: &mut [D],
        (lhs, lhs_data): (FusionOperand<'_>, &[D]),
        (rhs, rhs_data): (FusionOperand<'_>, &[D]),
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        self.tensorcontract_planned_raw_into::<MultiplicityFreeAdmissionMode, R>(
            engine,
            &mut (),
            PlanTarget::bound(dst_space),
            dst_data,
            (lhs, lhs_data),
            (rhs, rhs_data),
            PlannedContraction::Compose,
            alpha,
            init,
        )
        .map(drop)
    }

    /// Replays a planned route on the Host into `dst`: `dst = alpha ·
    /// contract(lhs, rhs) + init(dst)`, the Host storage's contraction
    /// kernel. `dst` is the staged destination structure the route was
    /// planned for; `lhs`/`rhs` are the operands' stored structures and
    /// payloads.
    ///
    /// This concrete cross-crate entrypoint is internal and unstable despite
    /// being public for `symtn`; downstream callers must not rely on it.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_contract_resolution_host(
        &mut self,
        engine: &mut dyn Engine,
        resolution: &StorageContractResolution<C>,
        dst: (&Arc<BlockStructure>, &mut [D]),
        lhs: (&Arc<BlockStructure>, &[D]),
        rhs: (&Arc<BlockStructure>, &[D]),
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        #[cfg(test)]
        self.record_contract_route(resolution);
        self.execute_route_host(
            engine,
            resolution,
            (dst.0, RouteDestination::Into(dst.1, init)),
            lhs,
            rhs,
            alpha,
        )
    }

    /// The rest of the planner after a multiplicity-free
    /// [`StagedContract::try_core`] missed, under this context's planning
    /// state; it publishes the route it plans.
    ///
    /// This concrete cross-crate entrypoint is internal and unstable despite
    /// being public for `symtn`; downstream callers must not rely on it.
    ///
    /// **Braiding precondition** as for [`StagedContract::multiplicity_free`].
    #[doc(hidden)]
    pub fn plan_staged_contract_beyond_core<R>(
        &mut self,
        engine: &mut dyn Engine,
        staged: &mut StagedContract<'_, R, MultiplicityFreeContractStage<R>>,
        miss: CoreMiss,
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C> + CheckedFusionAlgebra,
    {
        let epoch = symtn_core::core_reset_epoch();
        let resolution = staged_plan_beyond_core::<R, MultiplicityFreeContractStage<R>>(
            engine,
            staged,
            miss,
            self.tree_context.planning(),
        )?;
        if let Some(probe) = staged.route_probe()? {
            probe.since(epoch).publish(&resolution);
        }
        Ok(resolution)
    }

    /// The contraction planner: TensorKit 0.17.0 (cfaa073) `contract!`
    /// (`tensoroperations.jl:314-357`) under `contract_memcost`
    /// (`:358-368`). Every contraction route — of one tensor or a stack, Host or device — is
    /// chosen by its ladder.
    ///
    /// The ladder: the canonical fully-direct core
    /// ([`try_compile_storage_contract_core_route`]), then
    /// the rest of the ladder (`plan_contract_beyond_core_in`) — TensorKit's `copyC`, then the
    /// `DynamicTree` artifact. A caller that wants the canonical route
    /// without taking a context lock calls the two halves itself, in that
    /// order. The requested order's zero-copy candidates are walked once.
    /// The destination is in its space's canonical coupled-sector layout by
    /// construction: no dynamic space carries another tiling.
    ///
    /// **Braiding precondition** as for [`StagedContract::multiplicity_free`].
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn plan_contract<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        lhs: FusionOperand<'_>,
        rhs: FusionOperand<'_>,
        lhs_axes: &[usize],
        rhs_axes: &[usize],
        output_axes: &[usize],
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        self.plan_contract_raw::<R>(
            engine,
            PlanTarget::bound(dst_space),
            lhs,
            rhs,
            (lhs_axes, rhs_axes, output_axes),
        )
    }

    /// [`Self::plan_contract`] for a destination given as provider, space and
    /// layout primer, not bound: the test-only raw entries plan with their
    /// caller's rule without binding a space per call.
    pub(crate) fn plan_contract_raw<R>(
        &mut self,
        engine: &mut dyn Engine,
        target: PlanTarget<'_, R>,
        lhs: FusionOperand<'_>,
        rhs: FusionOperand<'_>,
        axes: (&[usize], &[usize], &[usize]),
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        plan_contract_in::<MultiplicityFreeAdmissionMode, R>(
            engine,
            self.tree_context.planning(),
            target,
            lhs,
            rhs,
            axes,
        )
    }

    /// Test-only: [`try_compile_storage_contract_core_route`] followed, on a
    /// miss, by [`Self::compile_storage_contract_dynamic_tree`] — the
    /// planner's ladder without `CopyC`, for gates that pin those two routes.
    /// Production planning is [`Self::plan_contract`].
    #[cfg(test)]
    pub(crate) fn compile_storage_contract_resolution<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        lhs: FusionOperand<'_>,
        rhs: FusionOperand<'_>,
        axes: TensorContractSpec<'_>,
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        match try_compile_storage_contract_core_route::<R>(dst_space, lhs, rhs, axes)? {
            CoreRoute::Hit(core) => Ok(core),
            CoreRoute::Miss(_) => {
                self.compile_storage_contract_dynamic_tree(engine, dst_space, lhs, rhs, axes)
            }
        }
    }

    /// The last rung of [`Self::plan_contract`]: the
    /// Host `DynamicTree` artifact for a contraction that
    /// [`try_compile_storage_contract_core_route`] declined, compiled by the
    /// same entry the Host contraction uses for this representation — the
    /// owned compiler for two owned operands, the prelowered compiler when
    /// either is a lazy adjoint — with this context's tree context, so its
    /// transform structures are the Arcs a device executor's prepared cache
    /// is keyed by.
    ///
    /// Host eager and the device plan the same route.
    ///
    /// A fermionic contraction twist travels in the artifact, both as the
    /// Host's in-place scale actions and as the sorted per-block scale list
    /// the device folds into the twisted operand's source transform. A
    /// canonical contraction whose twist varies within one coupled sector
    /// reaches here (the core declines it); a uniform one never does.
    ///
    /// Validates the request itself (provider against the spaces), so it is
    /// sound to call without the first half.
    ///
    /// **Braiding precondition** as for [`StagedContract::multiplicity_free`].
    #[doc(hidden)]
    pub fn compile_storage_contract_dynamic_tree<R>(
        &mut self,
        engine: &mut dyn Engine,
        dst_space: &BoundDynamicFusionMapSpace<R>,
        lhs: FusionOperand<'_>,
        rhs: FusionOperand<'_>,
        axes: TensorContractSpec<'_>,
    ) -> Result<StorageContractResolution<C>, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let target = PlanTarget::bound(dst_space);
        compile_dynamic_tree_in::<MultiplicityFreeAdmissionMode, R>(
            engine,
            self.tree_context.planning(),
            target,
            lhs,
            rhs,
            axes,
            None,
        )
    }

    /// Replays a planned route ([`Self::plan_contract`]) on Host
    /// slices through the one Host route executor at one member:
    /// `dst = alpha * contract(lhs, rhs) + beta * dst`.
    ///
    /// `CopyC` is TensorKit 0.17.0 (cfaa073) `blas_contract!`'s `copyC`
    /// (`tensoroperations.jl:436-446`): `mul!(Cnew, A, B)` into the
    /// context's core-destination scratch, then
    /// `tensoradd!(C, Cnew, pAB, false, α, β)`. TensorKit allocates `Cnew` per
    /// call (`tensoralloc_add(..., Val(true))`); here the context, and with it
    /// the temporary, is reused: an eager call's context is kept in the
    /// caller's CPU engine between calls (`symtn::scratch`). Stale values
    /// are never read: the core writes the temporary with a strong-zero
    /// `beta = 0`, inactive blocks included.
    #[cfg(any(test, feature = "testing"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_contract_route_host(
        &mut self,
        engine: &mut dyn Engine,
        resolution: &StorageContractResolution<C>,
        dst_structure: &Arc<BlockStructure>,
        dst_data: &mut [D],
        lhs: (&Arc<BlockStructure>, &[D]),
        rhs: (&Arc<BlockStructure>, &[D]),
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>
    where
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        self.execute_route_host(
            engine,
            resolution,
            (dst_structure, RouteDestination::Into(dst_data, init)),
            lhs,
            rhs,
            alpha,
        )
    }

    /// The eager arm of every route: the one route executor at one member,
    /// over this context's tree workspace and scratch.
    #[allow(clippy::too_many_arguments)]
    fn execute_route_host(
        &mut self,
        engine: &mut dyn Engine,
        resolution: &StorageContractResolution<C>,
        dst: (
            &Arc<BlockStructure>,
            RouteDestination<'_, D, BT, BT::Workspace, C>,
        ),
        lhs: (&Arc<BlockStructure>, &[D]),
        rhs: (&Arc<BlockStructure>, &[D]),
        alpha: D,
    ) -> Result<(), OperationError>
    where
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    {
        let Self {
            tree_context,
            stage_workspaces,
            contract_backend,
            contract_workspace,
            fusion_block_workspace,
            fusion_scratch,
            ..
        } = self;
        // One core destination per lane, as TensorKit `blas_contract!` has one
        // `Cnew`: a call runs one route, whose core writes either the CopyC
        // temporary or a DynamicTree core destination, never both, and no
        // route reads the buffer before its own core writes it.
        let scratch = fusion_scratch.route_scratch();
        super::route_host::execute_route_host(
            engine,
            &mut super::route_host::EagerTreeStage {
                backend: tree_context.backend_mut(),
                workspaces: stage_workspaces,
            },
            &mut super::fusion_block::BackendRank2Gemm::new(contract_backend, contract_workspace),
            fusion_block_workspace,
            scratch,
            resolution,
            dst,
            lhs,
            rhs,
            1,
            alpha,
        )
    }
}

/// The owned Host entries: their output transform writes through the dense
/// backend's owned writer, which only [`DenseTreeTransformOperations`] has.
impl<D, E, BC, C> TensorContractFusionExecutionContext<D, DenseTreeTransformOperations<E>, BC, C>
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
    E: symtn_dense::DenseExecutor,
    BC: TensorContractBackend<D, C>,
{
    /// Replays a planned route on the Host into a fresh owned payload of
    /// `dst_structure`: `contract(lhs, rhs)` (`alpha = 1`, no prior
    /// destination), the one owned contraction entry of every Host storage.
    /// A route whose core writes the destination replays it into
    /// uninitialized memory ([`FusionBlockContractPlan::execute_owned`]):
    /// the output is not zero-filled by the allocator, and inactive blocks
    /// and padding are written `+0.0`. Backend-side output fills (a one-job
    /// batch, the faer strategy's per-job prefill) remain. A route with an output transform (CopyC, a
    /// DynamicTree output) runs its core into scratch, then the transform
    /// writes every destination element once into an uninitialized payload
    /// ([`DenseTreeTransformOperations::try_tree_transform_structure_overwrite_owned_raw`])
    /// when the destination proves exact overwrite coverage: its blocks,
    /// inactive ones included, reach every payload element exactly once
    /// (interleaved canonical blocks included), and the coupled-sector regions
    /// tile the payload. Otherwise (for example a padded layout) the
    /// transform overwrites an allocator-zeroed payload.
    ///
    /// This concrete cross-crate entrypoint is internal and unstable despite
    /// being public for `symtn`; downstream callers must not rely on it.
    ///
    /// [`FusionBlockContractPlan::execute_owned`]: symtn_operations::FusionBlockContractPlan::execute_owned
    #[doc(hidden)]
    pub fn execute_contract_resolution_host_owned(
        &mut self,
        engine: &mut dyn Engine,
        resolution: &StorageContractResolution<C>,
        dst_structure: &Arc<BlockStructure>,
        lhs: (&Arc<BlockStructure>, &[D]),
        rhs: (&Arc<BlockStructure>, &[D]),
    ) -> Result<Vec<D>, OperationError>
    where
        D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ZeroBytes,
    {
        #[cfg(test)]
        self.record_contract_route(resolution);
        let mut output = Vec::new();
        self.execute_route_host(
            engine,
            resolution,
            (
                dst_structure,
                RouteDestination::Owned {
                    output: &mut output,
                    overwrite:
                        DenseTreeTransformOperations::<E>::try_tree_transform_structure_overwrite_owned_raw,
                    zeroed: crate::zeroed_payload::<D>,
                },
            ),
            lhs,
            rhs,
            D::one(),
        )?;
        Ok(output)
    }
}

/// What [`TensorContractFusionExecutionContext::tensorcontract_planned_raw_into`]
/// plans: a contraction over `(lhs, rhs, output)` axes, or a composition.
#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Copy)]
pub(crate) enum PlannedContraction<'s> {
    Contract((&'s [usize], &'s [usize], &'s [usize])),
    #[cfg(test)]
    Compose,
}

/// The output permutation of `axes` over a rank-`rank` destination.
fn spec_output_axes(axes: TensorContractSpec<'_>, rank: usize) -> smallvec::SmallVec<[usize; 16]> {
    match axes.output_permutation() {
        symtn_operations::OutputAxisOrder::Axes(axes) => axes.iter().copied().collect(),
        symtn_operations::OutputAxisOrder::Identity => (0..rank).collect(),
    }
}

/// The destination a contraction is planned for: its provider, its space and
/// the mode's authority over spaces derived from it (the multiplicity-free
/// layout primer by default). Bound spaces carry all three; the test-only
/// raw entries pass their caller's rule.
pub(crate) struct PlanTarget<'a, R, A = LayoutKeyBuilder<R>> {
    pub(crate) rule: &'a R,
    pub(crate) space: &'a DynamicFusionMapSpace,
    pub(crate) authority: A,
}

// Why manual: a derive would bound `R: Copy`.
impl<R, A: Copy> Clone for PlanTarget<'_, R, A> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<R, A: Copy> Copy for PlanTarget<'_, R, A> {}

impl<'a, R> PlanTarget<'a, R> {
    pub(crate) fn bound(space: &'a BoundDynamicFusionMapSpace<R>) -> Self
    where
        R: MultiplicityFreeRigidSymbols,
    {
        Self {
            rule: space.provider(),
            space: space.space(),
            authority: space.layout_primer(),
        }
    }
}

/// One pairwise contraction or composition staged by its admission mode and
/// not yet planned: the destination derived (multiplicity-free) or staged
/// (checked Generic, published only by `commit` after the replay).
///
/// Every storage runs the same steps on it — the mode's route (the
/// lock-free core, else the rest of the planner), its own replay of the
/// route into the staged destination structure, then `commit` — so the
/// route, the destination and the publication do not depend on the storage. `St` is the mode's stage
/// ([`MultiplicityFreeContractStage`] or [`CheckedContractStage`]).
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub struct StagedContract<'a, R, St> {
    lhs: &'a BoundDynamicFusionMapSpace<R>,
    operands: (FusionOperand<'a>, FusionOperand<'a>),
    request: ContractRequest<'a>,
    stage: St,
}

/// A multiplicity-free contraction's derived destination and layout primer.
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub struct MultiplicityFreeContractStage<R>(
    StagedContraction<BoundDynamicFusionMapSpace<R>, LayoutKeyBuilder<R>, ()>,
);

/// What a contraction stage holds for its mode `M`.
pub(crate) type StageParts<'a, R, M> = StagedContraction<
    <M as ContractStaging<R>>::ContractStage,
    <M as PlanningAlgebra<R>>::SpaceAuthority<'a>,
    <M as PlanningAlgebra<R>>::ContractTxn,
>;

/// The admission mode a [`StagedContract`] stage belongs to, and its parts.
pub(crate) trait ContractStageParts<'a, R: 'a>: Sized {
    type M: ContractStaging<R>;
    fn wrap(parts: StageParts<'a, R, Self::M>) -> Self;
    fn parts(&self) -> &StageParts<'a, R, Self::M>;
    fn parts_mut(&mut self) -> &mut StageParts<'a, R, Self::M>;
    fn into_parts(self) -> StageParts<'a, R, Self::M>;
}

/// A contraction stage's mode error.
pub(crate) type ContractStageError<'a, R, St> =
    <<St as ContractStageParts<'a, R>>::M as PlanningAlgebra<R>>::Error;

/// A contraction stage's mode coefficient.
pub(crate) type ContractStageScalar<'a, R, St> =
    <<St as ContractStageParts<'a, R>>::M as PlanningAlgebra<R>>::Scalar;

/// A contraction's contracted axes and its output axes as the planner reads
/// them.
type PlannedAxes<'a> = (&'a [usize], &'a [usize], smallvec::SmallVec<[usize; 16]>);

impl<'a, R> ContractStageParts<'a, R> for MultiplicityFreeContractStage<R>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + 'a,
    R::Scalar: MultiplicityFreePlanningScalar,
{
    type M = MultiplicityFreeAdmissionMode;
    fn wrap(parts: StageParts<'a, R, Self::M>) -> Self {
        Self(parts)
    }
    fn parts(&self) -> &StageParts<'a, R, Self::M> {
        &self.0
    }
    fn parts_mut(&mut self) -> &mut StageParts<'a, R, Self::M> {
        &mut self.0
    }
    fn into_parts(self) -> StageParts<'a, R, Self::M> {
        self.0
    }
}

pub(crate) fn stage_contract<'a, R, St>(
    lhs: ContractSide<'a, R>,
    rhs: ContractSide<'a, R>,
    request: ContractRequest<'a>,
) -> Result<StagedContract<'a, R, St>, ContractStageError<'a, R, St>>
where
    St: ContractStageParts<'a, R>,
{
    let parts = St::M::stage_contraction(lhs, rhs, request)?;
    Ok(StagedContract {
        lhs: lhs.0.logical(),
        operands: (lhs.0.operand(), rhs.0.operand()),
        request,
        stage: St::wrap(parts),
    })
}

/// The provider and destination space the plan targets.
pub(crate) fn staged_destination<'s, 'a, R, St>(
    staged: &'s StagedContract<'a, R, St>,
) -> &'s DynamicFusionMapSpace
where
    St: ContractStageParts<'a, R>,
{
    St::M::contract_destination(&staged.stage.parts().stage, staged.lhs).1
}

pub(crate) fn staged_len<'a, R, St>(staged: &StagedContract<'a, R, St>) -> usize
where
    St: ContractStageParts<'a, R>,
{
    staged.stage.parts().len
}

/// TensorKit `spacecheck_contract` against an existing destination.
pub(crate) fn staged_require_destination<'a, R, St>(
    staged: &StagedContract<'a, R, St>,
    dst: &DynamicFusionMapSpace,
) -> Result<(), OperationError>
where
    St: ContractStageParts<'a, R>,
{
    if St::M::contract_destination_matches(&staged.stage.parts().stage, dst) {
        return Ok(());
    }
    Err(OperationError::SpaceMismatch {
        message: "destination fusion space or block layout does not match the contraction result",
    })
}

/// The output axes of a contraction request, as the planner reads them.
fn staged_contract_axes<'a>(request: ContractRequest<'a>, rank: usize) -> Option<PlannedAxes<'a>> {
    match request {
        ContractRequest::Contract { axes, .. } | ContractRequest::Planar { axes, .. } => Some((
            axes.lhs_contracting_axes(),
            axes.rhs_contracting_axes(),
            spec_output_axes(axes, rank),
        )),
        ContractRequest::Compose => None,
    }
}

/// The lock-free first half of the planner ([`plan_contract_in`]'s core, or
/// the whole [`plan_compose_in`]).
pub(crate) fn staged_try_core<'a, R, St>(
    staged: &StagedContract<'a, R, St>,
) -> Result<CoreRoute<ContractStageScalar<'a, R, St>>, ContractStageError<'a, R, St>>
where
    St: ContractStageParts<'a, R>,
    ContractStageScalar<'a, R, St>: DenseBlockScalar,
{
    let parts = staged.stage.parts();
    let (rule, space) = St::M::contract_destination(&parts.stage, staged.lhs);
    let target = PlanTarget {
        rule,
        space,
        authority: parts.authority,
    };
    let (lhs, rhs) = staged.operands;
    if let ContractRequest::Planar { orders, .. } = staged.request {
        return try_planar_core_route::<St::M, R>(target, lhs, rhs, orders);
    }
    let Some((lhs_axes, rhs_axes, output_axes)) =
        staged_contract_axes(staged.request, space.rank())
    else {
        return plan_compose_in::<St::M, R>(target, lhs, rhs).map(CoreRoute::Hit);
    };
    let axes =
        TensorContractSpec::new(lhs_axes, rhs_axes, OutputAxisOrder::from_axes(&output_axes));
    try_compile_core_route::<St::M, R>(target, lhs, rhs, axes, ContractKind::Contract)
}

/// The rest of [`plan_contract_in`] after `staged_try_core` missed: `copyC`,
/// then the `DynamicTree` artifact, under the context's planning state or
/// the call's transaction.
pub(crate) fn staged_plan_beyond_core<'a, R, St>(
    engine: &mut dyn Engine,
    staged: &mut StagedContract<'a, R, St>,
    miss: CoreMiss,
    planning: &mut TreeTransformPlanning,
) -> Result<StorageContractResolution<ContractStageScalar<'a, R, St>>, ContractStageError<'a, R, St>>
where
    St: ContractStageParts<'a, R>,
    ContractStageScalar<'a, R, St>: DenseBlockScalar,
{
    let StagedContract {
        lhs: lhs_authority,
        operands: (lhs, rhs),
        request,
        stage,
    } = staged;
    let StagedContraction {
        stage,
        authority,
        txn,
        ..
    } = stage.parts_mut();
    let (rule, space) = St::M::contract_destination(stage, lhs_authority);
    if let ContractRequest::Planar { axes, orders, .. } = *request {
        let plan =
            FusionContractPlan::planar(orders, lhs.storage_conjugate(), rhs.storage_conjugate());
        return compile_dynamic_tree_in::<St::M, R>(
            engine,
            St::M::contract_cache(planning, txn),
            PlanTarget {
                rule,
                space,
                authority: *authority,
            },
            *lhs,
            *rhs,
            axes,
            Some(&plan),
        );
    }
    let Some((lhs_axes, rhs_axes, output_axes)) = staged_contract_axes(*request, space.rank())
    else {
        return Err(OperationError::Internal {
            message: "a composition plans only its core",
        }
        .into());
    };
    plan_contract_beyond_core_in::<St::M, R>(
        engine,
        St::M::contract_cache(planning, txn),
        miss,
        PlanTarget {
            rule,
            space,
            authority: *authority,
        },
        *lhs,
        *rhs,
        (lhs_axes, rhs_axes, &output_axes),
    )
}

/// Commits the staged destination after the replay of `resolution`, then
/// publishes what the call staged for it.
pub(crate) fn staged_commit<'a, R, St>(
    staged: StagedContract<'a, R, St>,
    resolution: &StorageContractResolution<ContractStageScalar<'a, R, St>>,
) -> Result<BoundDynamicFusionMapSpace<R>, ContractStageError<'a, R, St>>
where
    St: ContractStageParts<'a, R>,
{
    let lhs = staged.lhs;
    let parts = staged.stage.into_parts();
    St::M::commit_contraction(lhs, parts.stage, parts.txn, resolution)
}

impl<'a, R> StagedContract<'a, R, MultiplicityFreeContractStage<R>>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + 'a,
    R::Scalar: DenseBlockScalar,
{
    /// Derives the destination of a multiplicity-free `request`: two direct
    /// operands through the owned derivation, a lazy adjoint through the
    /// oriented one. Each operand is its source (a lazy adjoint is read
    /// storage-conjugate through its parent) and its stored length.
    ///
    /// **Braiding precondition.** No multiplicity-free lower contraction
    /// entry admits braiding for ordinary contraction; its caller does, with
    /// [`crate::admit_braiding`]. These entries perform no unadmitted braid:
    /// every strand motion is a tree-transform `permute`, which refuses a
    /// non-symmetric style, and the core and planar routes cross no strands.
    /// But a crossing-free request of an anyonic or unbraided rule computes
    /// the planar value, not the refusal the facade `contract` returns.
    #[allow(clippy::type_complexity)]
    pub fn multiplicity_free(
        lhs: (FusionSource<'a, R>, usize),
        rhs: (FusionSource<'a, R>, usize),
        request: ContractRequest<'a>,
    ) -> Result<Self, OperationError> {
        stage_contract(lhs, rhs, request)
    }

    /// [`MultiplicityFreeContractStage`]'s `spacecheck_contract`.
    pub fn require_destination(&self, dst: &DynamicFusionMapSpace) -> Result<(), OperationError> {
        staged_require_destination(self, dst)
    }

    /// The staged destination space the route writes.
    pub fn destination(&self) -> &DynamicFusionMapSpace {
        staged_destination(self)
    }

    /// The staged destination's payload length.
    pub fn destination_len(&self) -> usize {
        staged_len(self)
    }

    /// The route of this request without any context: the resident route
    /// of an equal earlier request, else the canonical core. A
    /// [`CoreRoute::Miss`] continues with
    /// [`TensorContractFusionExecutionContext::plan_staged_contract_beyond_core`],
    /// which publishes the route it plans.
    pub fn try_core(&self) -> Result<CoreRoute<R::Scalar>, OperationError> {
        let probe = self.route_probe()?;
        if let Some(resolution) = probe.as_ref().and_then(ContractRouteProbe::lookup) {
            return Ok(CoreRoute::Hit(resolution));
        }
        let route = staged_try_core::<R, MultiplicityFreeContractStage<R>>(self)?;
        if let (Some(probe), CoreRoute::Hit(resolution)) = (&probe, &route) {
            probe.publish(resolution);
        }
        Ok(route)
    }

    /// [`Self::try_core`] after `miss`, the caller's probe of its own
    /// destination, missed: when the staged destination is the probed one
    /// the staged key is the missed key, so it is not looked up again, and
    /// a core route is published under it.
    pub fn try_core_after(
        &self,
        miss: &ResidentRouteMiss<'_>,
    ) -> Result<CoreRoute<R::Scalar>, OperationError> {
        if !miss.probed(self.destination()) {
            return self.try_core();
        }
        let route = staged_try_core::<R, MultiplicityFreeContractStage<R>>(self)?;
        if let CoreRoute::Hit(resolution) = &route {
            miss.probe.publish(resolution);
        }
        Ok(route)
    }

    /// The route-cache key of this request ([`request_route_probe`]).
    pub(crate) fn route_probe(&self) -> Result<Option<ContractRouteProbe<'_>>, OperationError> {
        let parts = self.stage.parts();
        let (rule, space) =
            <MultiplicityFreeAdmissionMode as ContractStaging<R>>::contract_destination(
                &parts.stage,
                self.lhs,
            );
        let (lhs, rhs) = self.operands;
        request_route_probe(
            PlanTarget {
                rule,
                space,
                authority: parts.authority,
            },
            lhs,
            rhs,
            self.request,
        )
    }

    /// The derived destination, after the replay of `resolution`.
    pub fn commit(
        self,
        resolution: &StorageContractResolution<R::Scalar>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, OperationError> {
        staged_commit(self, resolution)
    }
}

/// The route-cache key of a multiplicity-free contraction or composition
/// into `target`, after the request check every planned route runs (so a
/// hit refuses what a build would). `None` for a planar request, which is
/// planned per call.
fn request_route_probe<'a, R>(
    target: PlanTarget<'a, R>,
    lhs: FusionOperand<'a>,
    rhs: FusionOperand<'a>,
    request: ContractRequest<'a>,
) -> Result<Option<ContractRouteProbe<'a>>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
{
    let (kind, axes) = match request {
        // The key carries the codomain rank only as the target's `nout`: a
        // request splitting the output elsewhere is never resident for this
        // target, and its staging rejects the target.
        ContractRequest::Contract { codomain_rank, .. } if codomain_rank != target.space.nout() => {
            return Ok(None)
        }
        ContractRequest::Contract { axes, .. } => (
            ContractKind::Contract,
            (
                axes.lhs_contracting_axes(),
                axes.rhs_contracting_axes(),
                spec_output_axes(axes, target.space.rank()),
            ),
        ),
        // The sides fix `mul!`'s axes (see the route cache's key).
        ContractRequest::Compose => (ContractKind::Compose, Default::default()),
        ContractRequest::Planar { .. } => return Ok(None),
    };
    validate_raw_contract_request::<MultiplicityFreeAdmissionMode, R>(target, lhs, rhs)?;
    let side = |space: &DynamicFusionMapSpace, adjoint: bool| {
        [
            space.structure().content_id(),
            space.nout(),
            space.nin(),
            usize::from(adjoint),
        ]
    };
    let (lhs_space, rhs_space, space) = (lhs.storage_space(), rhs.storage_space(), target.space);
    let publishable = publishable([
        lhs_space.structure().as_ref(),
        rhs_space.structure().as_ref(),
        space.structure().as_ref(),
    ]);
    Ok(Some(ContractRouteProbe::new(
        space.rule_identity(),
        kind,
        [
            side(lhs_space, lhs.storage_conjugate()),
            side(rhs_space, rhs.storage_conjugate()),
            side(space, false),
        ],
        axes,
        publishable,
    )))
}

/// The resident route of a multiplicity-free `request` from `lhs` and `rhs`
/// into the existing space `dst`, read without staging, else the miss that
/// the caller's staging continues from; `None` for a request that is never
/// resident for `dst` (planar, or splitting the output at another rank than
/// `dst`'s), which the caller stages without a probe.
///
/// Why no staging on a hit: the key fixes every structure, `nout`/`nin`
/// split, orientation, axis and the request kind the staging reads, so the
/// staging that published the route derived exactly `dst`'s structure, and
/// its operand checks (legs mutually dual, sectors, ranks) passed on the
/// same structures. The rule check still runs, as for every probe. On a
/// miss the caller must check its staged destination against `dst`.
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub fn resident_contract_route<'a, R>(
    dst: &'a BoundDynamicFusionMapSpace<R>,
    lhs: FusionOperand<'a>,
    rhs: FusionOperand<'a>,
    request: ContractRequest<'a>,
) -> Result<Option<ResidentRoute<'a, R::Scalar>>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
{
    let Some(probe) = request_route_probe(PlanTarget::bound(dst), lhs, rhs, request)? else {
        return Ok(None);
    };
    Ok(Some(match probe.lookup() {
        Some(resolution) => ResidentRoute::Hit(resolution),
        None => ResidentRoute::Miss(ResidentRouteMiss {
            probe,
            dst: dst.space().structure().content_id(),
        }),
    }))
}

/// What [`resident_contract_route`] found.
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
// Why not boxed: the value is a stack temporary, and a box would cost a
// heap allocation on every miss.
#[allow(clippy::large_enum_variant)]
pub enum ResidentRoute<'a, C> {
    Hit(StorageContractResolution<C>),
    Miss(ResidentRouteMiss<'a>),
}

/// A [`resident_contract_route`] miss: the probe of the caller's
/// destination, which the staging continues from
/// ([`StagedContract::try_core_after`]).
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub struct ResidentRouteMiss<'a> {
    probe: ContractRouteProbe<'a>,
    dst: usize,
}

impl ResidentRouteMiss<'_> {
    /// Publishes `resolution`, planned into the staged destination
    /// `staged`, under the caller's destination too when the two content
    /// ids differ: the staging publishes under the staged destination's
    /// key, and a destination built before a cache reset keeps its id while
    /// the staging interns a fresh one for equal content, so the staged key
    /// alone would never answer this caller again.
    pub fn publish<C: DenseBlockScalar>(
        self,
        staged: &DynamicFusionMapSpace,
        resolution: &StorageContractResolution<C>,
    ) {
        if !self.probed(staged) {
            self.probe.publish(resolution);
        }
    }

    /// Whether `staged` is the probed destination, so the staged request
    /// has the missed key.
    fn probed(&self, staged: &DynamicFusionMapSpace) -> bool {
        staged.structure().content_id() == self.dst
    }
}

/// The request check that both halves of the contraction route run: the
/// provider against the three spaces.
fn validate_raw_contract_request<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
) -> Result<(), M::Error>
where
    M: PlanningAlgebra<R>,
{
    M::validate_spaces(
        target.rule,
        target.authority,
        target.space,
        lhs.storage_space(),
        rhs.storage_space(),
    )
}

/// First half of the contraction route: validation and the canonical core
/// over the parent buffers — lazy adjoints as GEMM operand flags and a
/// uniform fermionic twist folded into per-job alpha. A [`CoreRoute::Miss`]
/// is the input of the rest of the planner
/// (`plan_contract_beyond_core_in`, behind
/// [`TensorContractFusionExecutionContext::plan_contract`]).
///
/// Free function, not a context method: this half resolves entirely from
/// the operands of a bound destination. Staged callers, the device path
/// among them, reach the same core through [`StagedContract::try_core`].
///
/// **Braiding precondition** as for [`StagedContract::multiplicity_free`].
#[doc(hidden)]
pub fn try_compile_storage_contract_core_route<R>(
    dst_space: &BoundDynamicFusionMapSpace<R>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
) -> Result<CoreRoute<R::Scalar>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
{
    try_compile_core_route::<MultiplicityFreeAdmissionMode, R>(
        PlanTarget::bound(dst_space),
        lhs,
        rhs,
        axes,
        ContractKind::Contract,
    )
}

/// [`plan_compose_in`] for a multiplicity-free rule.
#[cfg(test)]
pub(crate) fn plan_compose<R>(
    dst_space: &BoundDynamicFusionMapSpace<R>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
) -> Result<StorageContractResolution<R::Scalar>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
{
    plan_compose_in::<MultiplicityFreeAdmissionMode, R>(PlanTarget::bound(dst_space), lhs, rhs)
}

/// The planner for a composition, TensorKit 0.17.0 (cfaa073) `mul!(C, A, B)`
/// (`linalg.jl:330-370`): A's domain against B's codomain in
/// order, the identity output, no twist and no candidate walk, resolved to
/// `Core { swapped: false }` with unit job coefficients. The destination is
/// in its space's canonical coupled-sector layout by construction, as for
/// every contraction and composition entry; a composition the core declines
/// is [`OperationError::Internal`]: `mul!` has no transform route, so none is
/// planned.
///
/// The braiding check stays with the caller: `mul!` admits every braiding
/// style, since composition has no braid-dependent step.
///
/// Free function, not a context method: the core resolves entirely from
/// the operands, so planning a composition takes no execution context.
pub(crate) fn plan_compose_in<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
) -> Result<StorageContractResolution<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    debug_assert!(matches!(
        M::storage_layout_is_canonical(target.rule, target.space),
        Ok(true)
    ));
    match compose_core_route::<M, R>(target, lhs, rhs)? {
        CoreRoute::Hit(resolution) => Ok(resolution),
        CoreRoute::Miss(_) => Err(OperationError::Internal {
            message:
                "storage-direct composition supports only canonical fully-direct oriented operands",
        }
        .into()),
    }
}

/// The canonical core of `mul!(C, lhs, rhs)`: A's domain against B's
/// codomain in order, the identity output, no twist.
fn compose_core_route<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
) -> Result<CoreRoute<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let (left, right) = (lhs.oriented_homspace(), rhs.oriented_homspace());
    let lhs_axes: Vec<usize> = (left.nout()..left.rank()).collect();
    let rhs_axes: Vec<usize> = (0..right.nout()).collect();
    let axes = TensorContractSpec::new(
        &lhs_axes,
        &rhs_axes,
        symtn_operations::OutputAxisOrder::identity(),
    );
    try_compile_core_route::<M, R>(target, lhs, rhs, axes, ContractKind::Compose)
}

/// The first rung of a planar contraction, TensorKit `planarcontract!`: when
/// no operand needs a transpose and the output is the core's, the
/// composition core (`mul!` on both operands as stored); any other planar
/// spec goes to the `DynamicTree` artifact of its fixed plan.
fn try_planar_core_route<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    orders: &PlanarContractOrders,
) -> Result<CoreRoute<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let shape = |operand: FusionOperand<'_>| {
        let homspace = operand.oriented_homspace();
        (homspace.nout(), homspace.rank())
    };
    if !orders.is_composition(shape(lhs), shape(rhs)) {
        return Ok(CoreRoute::Miss(CoreMiss {
            requested_zero_copy: false,
        }));
    }
    compose_core_route::<M, R>(target, lhs, rhs)
}

/// [`TensorContractFusionExecutionContext::plan_contract`] in admission mode
/// `M`, deriving spaces and transformers under `cache` (the context's
/// planning state, or a checked call's transaction).
pub(crate) fn plan_contract_in<M, R>(
    engine: &mut dyn Engine,
    cache: &mut M::StructureCache,
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    (lhs_axes, rhs_axes, output_axes): (&[usize], &[usize], &[usize]),
) -> Result<StorageContractResolution<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    debug_assert!(matches!(
        M::storage_layout_is_canonical(target.rule, target.space),
        Ok(true)
    ));
    let axes = TensorContractSpec::new(
        lhs_axes,
        rhs_axes,
        symtn_operations::OutputAxisOrder::from_axes(output_axes),
    );
    let core = try_compile_core_route::<M, R>(target, lhs, rhs, axes, ContractKind::Contract)?;
    match core {
        CoreRoute::Hit(core) => Ok(core),
        CoreRoute::Miss(miss) => plan_contract_beyond_core_in::<M, R>(
            engine,
            cache,
            miss,
            target,
            lhs,
            rhs,
            (lhs_axes, rhs_axes, output_axes),
        ),
    }
}

fn plan_contract_beyond_core_in<M, R>(
    engine: &mut dyn Engine,
    cache: &mut M::StructureCache,
    miss: CoreMiss,
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    (lhs_axes, rhs_axes, output_axes): (&[usize], &[usize], &[usize]),
) -> Result<StorageContractResolution<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let order = super::resolution::copy_c_order(
        || M::contract_twist_possible(target.rule, target.authority),
        |homspace, axes| {
            super::resolution::contract_axes_require_twist::<M, R>(
                target.rule,
                target.authority,
                homspace,
                axes,
            )
        },
        &|space| M::storage_layout_is_canonical(target.rule, space),
        target.space,
        lhs,
        rhs,
        lhs_axes,
        rhs_axes,
        output_axes,
        Some(miss.requested_zero_copy),
        true,
    );
    if let Some(orientation) = order {
        if let Some(copy) = plan_copy_c_in::<M, R>(
            engine,
            cache,
            target,
            lhs,
            rhs,
            (lhs_axes, rhs_axes, output_axes),
            orientation,
        )? {
            return Ok(copy);
        }
    }
    let axes = TensorContractSpec::new(
        lhs_axes,
        rhs_axes,
        symtn_operations::OutputAxisOrder::from_axes(output_axes),
    );
    compile_dynamic_tree_in::<M, R>(engine, cache, target, lhs, rhs, axes, None)
}

/// The `CopyC` route in `orientation`, or `None` when its temporary has
/// no core the executor runs (the `DynamicTree` artifact then applies).
fn plan_copy_c_in<M, R>(
    engine: &mut dyn Engine,
    cache: &mut M::StructureCache,
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    (lhs_axes, rhs_axes, output_axes): (&[usize], &[usize], &[usize]),
    orientation: super::fusion::FusionContractOrientation,
) -> Result<Option<StorageContractResolution<M::Scalar>>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let swapped = orientation == super::fusion::FusionContractOrientation::RhsLhs;
    let ((first, first_axes), (second, second_axes)) = if swapped {
        ((rhs, rhs_axes), (lhs, lhs_axes))
    } else {
        ((lhs, lhs_axes), (rhs, rhs_axes))
    };
    let identity = symtn_operations::OutputAxisOrder::identity();
    // The temporary is `first·second`'s own default-order result over the
    // oriented HomSpaces, as any contraction result is, derived under the
    // destination's authority (the request was validated against its
    // provider).
    let first_open = first.storage_space().rank() - first_axes.len();
    let default_axes: smallvec::SmallVec<[usize; 16]> =
        (0..first_open + second.storage_space().rank() - second_axes.len()).collect();
    let temporary = M::copy_c_temporary(
        cache,
        target.authority,
        target.rule,
        first,
        second,
        first_axes,
        second_axes,
        &default_axes,
        first_open,
    )?;
    let temporary_target = PlanTarget {
        rule: target.rule,
        space: &temporary,
        authority: target.authority,
    };
    let core = try_compile_core_route::<M, R>(
        temporary_target,
        first,
        second,
        TensorContractSpec::new(first_axes, second_axes, identity),
        ContractKind::Contract,
    )?;
    let CoreRoute::Hit(core) = core else {
        return Ok(None);
    };
    let Some((core, core_swapped)) = core.direct_core() else {
        return Ok(None);
    };
    let operation = super::resolution::copy_c_output_transform(
        orientation,
        lhs.storage_space().rank(),
        rhs.storage_space().rank(),
        lhs_axes,
        rhs_axes,
        output_axes,
        target.space.nout(),
    );
    let temporary_structure = Arc::clone(temporary.structure());
    let transform = M::tree_structure(
        engine,
        M::contract_transform_cache(cache),
        target.rule,
        &operation,
        target.space.structure(),
        TreeStructureSource::Stored {
            structure: &temporary_structure,
            storage_conjugate: false,
        },
    )?;
    Ok(Some(StorageContractResolution::new(ContractRoute::CopyC(
        CopyCRoute {
            core: Arc::clone(core),
            swapped: core_swapped ^ swapped,
            temporary_nout: temporary.nout(),
            temporary: temporary_structure,
            transform,
            nout: target.space.nout(),
        },
    ))))
}

/// The last rung of the planner: the Host `DynamicTree` artifact for a
/// contraction the core declined (see
/// [`TensorContractFusionExecutionContext::compile_storage_contract_dynamic_tree`]).
///
/// `plan` is the fixed plan of a planar contraction; `None` selects the contraction's.
#[allow(clippy::too_many_arguments)]
fn compile_dynamic_tree_in<M, R>(
    engine: &mut dyn Engine,
    cache: &mut M::StructureCache,
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
    plan: Option<&FusionContractPlan>,
) -> Result<StorageContractResolution<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    // Re-run here, not only in the first half: this entry is callable on
    // its own, and the artifact compilers assume a validated request.
    validate_raw_contract_request::<M, R>(target, lhs, rhs)?;
    let artifact = if !lhs.storage_conjugate() && !rhs.storage_conjugate() {
        let (lhs_space, rhs_space) = (lhs.storage_space(), rhs.storage_space());
        compile_stored_dynamic_tree::<M, R>(
            engine,
            cache,
            target,
            (lhs, lhs_space, lhs_space.structure()),
            (rhs, rhs_space, rhs_space.structure()),
            axes,
            plan,
        )?
    } else {
        M::prelowered_dynamic_tree_artifact(engine, cache, target, lhs, rhs, axes, plan)?
    };
    Ok(StorageContractResolution::new(ContractRoute::DynamicTree(
        Arc::new(artifact),
    )))
}

/// The `DynamicTree` artifact over two sources given as the operand, the
/// logical space the artifact is compiled on and the storage structure replay
/// reads: a direct operand's own space and structure, or (checked Generic) a
/// lazy adjoint's logical space over its parent's storage. `plan` fixes the
/// plan instead of selecting one for `axes`.
pub(crate) fn compile_stored_dynamic_tree<M, R>(
    engine: &mut dyn Engine,
    cache: &mut M::StructureCache,
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    (lhs, lhs_space, lhs_structure): (
        FusionOperand<'_>,
        &DynamicFusionMapSpace,
        &Arc<BlockStructure>,
    ),
    (rhs, rhs_space, rhs_structure): (
        FusionOperand<'_>,
        &DynamicFusionMapSpace,
        &Arc<BlockStructure>,
    ),
    axes: TensorContractSpec<'_>,
    plan: Option<&FusionContractPlan>,
) -> Result<super::dynamic::DynamicTreeExecutionArtifact<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let PlanTarget {
        rule,
        space: dst_space,
        authority,
    } = target;
    let selected;
    let plan = match plan {
        Some(plan) => plan,
        None => {
            selected = M::dynamic_tree_plan(rule, authority, dst_space, lhs, rhs, axes)?;
            &selected
        }
    };
    super::dynamic::compile_dynamic_tree_execution_artifact::<M, R>(
        engine,
        cache,
        rule,
        authority,
        plan,
        dst_space,
        lhs_space,
        lhs_structure,
        rhs_space,
        rhs_structure,
    )
}

/// The multiplicity-free `DynamicTree` artifact of a contraction with a
/// lazy-adjoint operand: both operands prelowered to logical-key layouts
/// under the destination's primer; `plan` as in [`compile_stored_dynamic_tree`].
pub(crate) fn compile_prelowered_dynamic_tree<R>(
    engine: &mut dyn Engine,
    planning: &mut TreeTransformPlanning,
    target: PlanTarget<'_, R>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
    plan: Option<&FusionContractPlan>,
) -> Result<super::dynamic::DynamicTreeExecutionArtifact<R::Scalar>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar + MultiplicityFreePlanningScalar,
{
    let PlanTarget {
        rule,
        space: dst_space,
        authority: layout_primer,
    } = target;
    let lhs_layout = lhs.prepare(rule, layout_primer)?;
    let rhs_layout = rhs.prepare(rule, layout_primer)?;
    let selected;
    let plan = match plan {
        Some(plan) => plan,
        None => {
            selected = prepare_tensorcontract_fusion_plan_dyn_prelowered_canonical(
                rule,
                dst_space,
                &lhs_layout,
                &rhs_layout,
                axes,
                layout_primer,
            )?;
            &selected
        }
    };
    super::dynamic::compile_prelowered_dynamic_tree_execution_artifact(
        engine,
        planning,
        rule,
        layout_primer,
        plan,
        dst_space,
        &lhs_layout,
        &rhs_layout,
    )
}

fn try_compile_core_route<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
    kind: ContractKind,
) -> Result<CoreRoute<M::Scalar>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    validate_raw_contract_request::<M, R>(target, lhs, rhs)?;
    // A twist that is not uniform within one coupled-sector matrix has no
    // per-job alpha; the DynamicTree artifact applies it per block instead.
    let mut requested_zero_copy = false;
    let route = match kind {
        ContractKind::Contract => try_compile_oriented_storage_contract_candidate_plan::<M, R>(
            target,
            lhs,
            rhs,
            axes,
            &mut requested_zero_copy,
        )?,
        ContractKind::Compose => try_compile_oriented_storage_contract_plan::<M, R>(
            target, lhs, rhs, axes, kind,
        )?
        .map(|plan| ContractRoute::Core {
            plan,
            swapped: false,
        }),
    };
    Ok(match route {
        Some(route) => CoreRoute::Hit(StorageContractResolution::new(route)),
        None => CoreRoute::Miss(CoreMiss {
            requested_zero_copy,
        }),
    })
}

#[cfg(test)]
/// Canonical storage contraction over parent buffers with lazy operand
/// orientation. A miss is unsupported; this device route never prepares
/// logical-key projections or source transforms.
///
/// Free function, not a context method: the storage-direct route resolves and
/// replays entirely from the operands, so a device operation calling it needs
/// no execution context.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn tensorcontract_fusion_dyn_prelowered_direct_on_storage<R, G, D, DDst, DLhs, DRhs>(
    gemm: &mut G,
    dst_space: &BoundDynamicFusionMapSpace<R>,
    dst: &mut DDst,
    lhs: FusionOperand<'_>,
    lhs_storage: &DLhs,
    rhs: FusionOperand<'_>,
    rhs_storage: &DRhs,
    axes: TensorContractSpec<'_>,
) -> Result<(), OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
    D: DenseBlockScalar + RecouplingCoefficientAction<R::Scalar>,
    G: symtn_operations::fusion_replay::StorageGemm<D, DDst, DLhs, DRhs>,
    DDst: symtn_core::TensorStorage<D>,
    DLhs: symtn_core::TensorStorage<D>,
    DRhs: symtn_core::TensorStorage<D>,
{
    let target = PlanTarget::bound(dst_space);
    validate_raw_contract_request::<MultiplicityFreeAdmissionMode, R>(target, lhs, rhs)?;
    let plan = try_compile_oriented_storage_contract_plan::<MultiplicityFreeAdmissionMode, R>(
        target,
        lhs,
        rhs,
        axes,
        ContractKind::Contract,
    )?
    .ok_or_else(|| OperationError::Internal {
        message:
            "storage-direct contraction supports only canonical fully-direct oriented operands",
    })?;
    plan.execute_direct_on_storage_prezeroed(gemm, dst, lhs_storage, rhs_storage)
}
