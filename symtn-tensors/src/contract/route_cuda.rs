//! The one CUDA executor of a Host-compiled contraction route.
//!
//! Eager calls and member-batched replays of every route (Core, CopyC,
//! DynamicTree) run one stage sequence over the Host's [`RouteView`]: admit,
//! source transforms, core GEMMs, output transform. An eager call is one
//! member; a device part of a route replays eagerly only. What differs between the two is a provider ([`CudaRouteStage`])
//! and only at the seams that are genuinely different:
//!
//! - admission and resources: eager replays through the runtime's tree
//!   transform executor, contraction scratch and core GEMM tables (prepared
//!   once per plan, dtype and engine); a member replay through the
//!   caller-owned [`CudaContractMembersWorkspace`], prepared once per route
//!   and member count, so a warm member call never depends on the runtime's
//!   bounded structure cache, and admitted once per plan
//!   ([`StorageContractResolution::admit_cuda_members`]);
//! - kernels: eager transforms admit Single/Multi, conjugation, alpha and
//!   beta, and its GEMMs Adjoint operands and axpby; member transforms are
//!   prepared nonzero Single overwrite moves and its GEMMs run a trailing
//!   member axis inside the same launch, so the submission count does not
//!   depend on `B`.
//!
//! Both providers' core GEMMs are one grouped launch for the jobs the grouped
//! kernel runs fast plus one cuBLAS GEMM per other job
//! (TensorKit#611's `GroupedGemmPlan` split), prepared once per plan content,
//! dtype and engine in the engine's [`CudaCoreGemmTables`]. A member
//! workspace keeps a shared handle to its state, so its warm replays use it
//! whatever the bounded cache evicts.
//!
//! The core step ([`core_step`]) is not a provider seam: the choice between
//! the overwrite and the axpby GEMMs, which inactive blocks still need
//! `beta * dst`, and the fill kernel are one policy.
//!
//! Reference step order: TensorKit `blas_contract!`
//! (`tensoroperations.jl:378-447` @cfaa073): `tensoradd!`/`twist!` the
//! sources into temporaries, `mul!` into the destination or a temporary,
//! `tensoradd!(C, Cnew, pAB, false, α, β)`. QSpace `QSpace::contract`
//! (`QSpace.cc:4141-4263` @dd2cc7e): `permute_to` both operands, grouped
//! GEMMs, `Permute` of the result. Neither has a device or a member axis; at
//! `B = 1` the device runs the reference sequence.

use std::sync::Arc;

use symtn_core::BlockStructure;
use symtn_dense::CudaGemmMembers;
use symtn_dense::{cuda_region_scale, CudaDenseContext, CudaDenseStorage, CudaRegion, CudaScalar};
use symtn_operations::cuda::CudaStorage;
use symtn_operations::cuda_transform::{CudaMemberZeroRegions, CudaSingleMemberRegions};
use symtn_operations::fusion_replay::FusionBlockContractPlan;
use symtn_operations::{
    CudaCoreGemmHandle, CudaCoreGemmTables, CudaTransformSide, CudaTreeTransformDestination,
    CudaTreeTransformExecutor,
};

use super::dynamic::cuda::{grow, scratch_entry, CudaContractScratch, ScratchBuffers};
use super::resolution::{ContractRoute, StorageContractResolution, PART_IS_PLANNED_WHOLE};
use super::route_host::{RouteView, SourceStage, Stage};
use crate::{
    ContractDestinationInit, DenseBlockScalar, OperationError, RecouplingCoefficientAction,
    TreeTransformStructure,
};

/// The core GEMMs' operands: the core destination (the caller's, or a
/// stage-owned one), the left and right operands in core order, the inactive
/// destination regions [`core_step`] may fill, and the provider's prepared
/// GEMM state with how it addresses the members (`P`).
pub(super) struct CoreIo<'a, D: CudaScalar, P> {
    dst: &'a mut CudaStorage<D>,
    left: &'a CudaStorage<D>,
    right: &'a CudaStorage<D>,
    regions: &'a [CudaRegion],
    members: P,
}

/// Which storage-direct entry the core GEMMs replay.
#[derive(Clone, Copy)]
pub(super) enum CoreMode<D> {
    /// `dst = core` over the active blocks (`alpha = 1, beta = 0`).
    Overwrite,
    /// `dst = alpha * core + beta * dst` over the active blocks.
    Axpby(D, D),
}

/// One provider of the stage sequence. Crate-private and statically
/// dispatched: the entry point picks the provider, never a branch in
/// [`execute_route_cuda`].
pub(super) trait CudaRouteStage<D: CudaScalar, C> {
    /// The core GEMMs' prepared state and how they address the operands: the
    /// engine's plan-keyed cache for one member, the workspace's prepared
    /// state with the member extent and member lengths for a stacked replay.
    type Members<'a>;
    /// Whether a stage-owned core destination can hold stale inactive
    /// blocks, so [`core_step`] must zero them. The member stack is born zero
    /// and only GEMMs write it, so it never does.
    const STALE_CORE_DESTINATION: bool;

    /// Every check of this call that precedes the first submission.
    /// `core_init` is the destination init [`core_step`] will apply to the
    /// core destination, so a provider sizes its inactive-region list from
    /// the same decision the fill uses.
    #[allow(clippy::too_many_arguments)]
    fn admit(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        dst: (&Arc<BlockStructure>, &CudaStorage<D>),
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
        members: usize,
        alpha: D,
        init: ContractDestinationInit<D>,
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>;

    /// Overwrite-moves one non-borrowed source into its stage-owned buffer
    /// of `len` elements, the fermionic twist folded into the move.
    fn source(
        &mut self,
        ctx: &mut CudaDenseContext,
        side: Stage,
        source: &SourceStage<'_, C>,
        len: usize,
        payload: &CudaStorage<D>,
    ) -> Result<(), OperationError>;

    /// Both source stages of `route`, each as [`Self::source`]. The
    /// default runs them one after the other.
    fn sources(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
    ) -> Result<(), OperationError> {
        sources_apart(self, ctx, route, lhs, rhs)
    }

    /// The core operands: `caller` when the core writes the caller's
    /// destination, else the stage-owned core destination; each copied
    /// source's buffer, else the caller's payload.
    fn core_io<'a>(
        &'a mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        caller: Option<&'a mut CudaStorage<D>>,
        lhs: &'a CudaStorage<D>,
        rhs: &'a CudaStorage<D>,
    ) -> Result<CoreIo<'a, D, Self::Members<'a>>, OperationError>;

    /// The core GEMMs over `io`: one grouped launch for the small jobs, one
    /// cuBLAS GEMM per large one ([`CudaCoreGemmTables::execute`]).
    fn gemms<'a>(
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
        io: &mut CoreIo<'a, D, Self::Members<'a>>,
        mode: CoreMode<D>,
    ) -> Result<(), OperationError>;

    /// The output transform from the stage-owned core destination into `dst`.
    #[allow(clippy::too_many_arguments)]
    fn output(
        &mut self,
        ctx: &mut CudaDenseContext,
        transform: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        core_structure: &Arc<BlockStructure>,
        dst: &mut CudaStorage<D>,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>;
}

/// Replays `route` over `members` members on `ctx`'s device:
/// `dst = alpha * contract(lhs, rhs) + init(dst)` per member.
///
/// Every check that can reject the call runs in `admit`, before the first
/// submission; the last stage is the only one that writes `dst`.
///
/// Why alpha rides the output transform whenever there is one, and the core
/// otherwise: that is TensorKit's `copyC` placement (`mul!` into the
/// temporary, then `tensoradd!(C, Cnew, α, β)`), which the device has always
/// used. The Host DynamicTree puts alpha on its core instead; both are equal
/// within tolerance, and moving either changes either route's numerics.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_route_cuda<St, D, C>(
    stage: &mut St,
    ctx: &mut CudaDenseContext,
    route: RouteView<'_, C>,
    (dst_structure, dst): (&Arc<BlockStructure>, &mut CudaStorage<D>),
    lhs: &CudaStorage<D>,
    rhs: &CudaStorage<D>,
    members: usize,
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    St: CudaRouteStage<D, C>,
    D: CudaScalar + num_traits::Zero,
    C: DenseBlockScalar,
{
    // Before the stage admission, which may rebind and upload member scratch.
    ctx.ensure_owns("cuda_contract", &[&lhs.0, &rhs.0, &dst.0])
        .map_err(OperationError::Dense)?;
    let dst_structure = route.part_structures.map_or(dst_structure, |(dst, _)| dst);
    let (core_alpha, core_init) = match route.output {
        None => (alpha, init),
        Some(_) if St::STALE_CORE_DESTINATION => (D::ONE, ContractDestinationInit::Axpby(D::ZERO)),
        Some(_) => (D::ONE, ContractDestinationInit::Zeroed),
    };
    stage.admit(
        ctx,
        &route,
        (dst_structure, dst),
        lhs,
        rhs,
        members,
        alpha,
        init,
        core_init,
    )?;
    stage.sources(ctx, &route, lhs, rhs)?;
    let caller = route.output.is_none().then_some(&mut *dst);
    let io = stage.core_io(ctx, &route, caller, lhs, rhs)?;
    core_step::<St, D, C>(ctx, route.plan, io, core_alpha, core_init)?;
    if let Some((transform, core_structure)) = route.output {
        stage.output(
            ctx,
            transform,
            dst_structure,
            core_structure,
            dst,
            alpha,
            init,
        )?;
    }
    Ok(())
}

/// The transform executor's view of one source stage.
fn side<'a, D: CudaScalar, C>(
    source: &SourceStage<'a, C>,
    dst: &'a mut CudaStorage<D>,
    src: &'a CudaStorage<D>,
) -> CudaTransformSide<'a, D, C> {
    CudaTransformSide {
        structure: source.transform,
        dst_structure: source.structure,
        src_structure: source.payload_structure,
        dst,
        src,
        destination_scales: source.scales,
    }
}

/// [`CudaRouteStage::sources`] as two [`CudaRouteStage::source`] calls.
fn sources_apart<St, D, C>(
    stage: &mut St,
    ctx: &mut CudaDenseContext,
    route: &RouteView<'_, C>,
    lhs: &CudaStorage<D>,
    rhs: &CudaStorage<D>,
) -> Result<(), OperationError>
where
    St: CudaRouteStage<D, C> + ?Sized,
    D: CudaScalar,
{
    let [_, lhs_len, rhs_len] = route.core_lens();
    for (side, source, len, payload) in [
        (Stage::Lhs, &route.lhs_source, lhs_len, lhs),
        (Stage::Rhs, &route.rhs_source, rhs_len, rhs),
    ] {
        if let Some(source) = source {
            stage.source(ctx, side, source, len, payload)?;
        }
    }
    Ok(())
}

/// The core step of every provider: the GEMMs write the active blocks
/// (overwrite for `alpha = 1, beta = 0`, else axpby), then the inactive
/// blocks of a destination that is not born zero become `beta * dst` (a
/// zero fill for `beta = 0`, nothing for `beta = 1`).
///
/// The fill follows the GEMMs: the plan's inactive blocks are disjoint from
/// every block its GEMMs write, so either order gives the same values and
/// the same submissions, and after keeps the plan's own range validation
/// ahead of the first write to a caller's destination.
fn core_step<'a, St, D, C>(
    ctx: &mut CudaDenseContext,
    plan: &FusionBlockContractPlan<C>,
    mut io: CoreIo<'a, D, St::Members<'a>>,
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    St: CudaRouteStage<D, C>,
    D: CudaScalar + num_traits::Zero,
{
    let beta = init.active_beta();
    let mode = if alpha == D::ONE && beta == D::ZERO {
        CoreMode::Overwrite
    } else {
        CoreMode::Axpby(alpha, beta)
    };
    St::gemms(ctx, plan, &mut io, mode)?;
    if inactive_blocks_need_beta(init) {
        for region in io.regions {
            cuda_region_scale::<D>(ctx, &mut io.dst.0, region, beta)
                .map_err(OperationError::Dense)?;
        }
    }
    Ok(())
}

/// The `beta` of `init`: zero for a born-zero destination.
fn init_beta<D: CudaScalar>(init: ContractDestinationInit<D>) -> D {
    match init {
        ContractDestinationInit::Zeroed => D::ZERO,
        ContractDestinationInit::Axpby(beta) => beta,
    }
}

/// Whether a core destination's inactive blocks need `beta * dst`: not when
/// it is born zero, and not for `beta = 1`.
fn inactive_blocks_need_beta<D: CudaScalar>(init: ContractDestinationInit<D>) -> bool {
    matches!(init, ContractDestinationInit::Axpby(beta) if beta != D::ONE)
}

impl<D: CudaScalar> CoreMode<D> {
    /// `(alpha, beta)` of the core GEMMs.
    fn coefficients(self) -> (D, D) {
        match self {
            Self::Overwrite => (D::ONE, D::ZERO),
            Self::Axpby(alpha, beta) => (alpha, beta),
        }
    }
}

fn transform_destination<D>(init: ContractDestinationInit<D>) -> CudaTreeTransformDestination<D> {
    match init {
        ContractDestinationInit::Zeroed => CudaTreeTransformDestination::Overwrite,
        ContractDestinationInit::Axpby(beta) => CudaTreeTransformDestination::Axpby(beta),
    }
}

fn materialized<D: CudaScalar>(
    slot: Option<&CudaStorage<D>>,
) -> Result<&CudaStorage<D>, OperationError> {
    slot.ok_or(OperationError::InvalidArgument {
        message: "device contraction source was not materialized",
    })
}

// ---------------------------------------------------------------------------
// Eager provider
// ---------------------------------------------------------------------------

const EAGER_IS_ONE_MEMBER: OperationError = OperationError::Internal {
    message: "eager CUDA contraction replays exactly one member",
};

/// The eager provider: the runtime's tree transform executor and
/// contraction scratch.
struct EagerCudaStage<'a> {
    transforms: &'a mut CudaTreeTransformExecutor,
    scratch: &'a mut CudaContractScratch,
    core_gemms: &'a mut CudaCoreGemmTables,
}

impl<D, C> CudaRouteStage<D, C> for EagerCudaStage<'_>
where
    D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
    C: DenseBlockScalar,
{
    type Members<'a> = &'a mut CudaCoreGemmTables;
    /// The scratch is shared by every contraction of its dtype and context.
    const STALE_CORE_DESTINATION: bool = true;

    fn admit(
        &mut self,
        _: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        _: (&Arc<BlockStructure>, &CudaStorage<D>),
        _: &CudaStorage<D>,
        _: &CudaStorage<D>,
        members: usize,
        _: D,
        _: ContractDestinationInit<D>,
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        if members != 1 {
            return Err(EAGER_IS_ONE_MEMBER);
        }
        let inactive = route.plan.inactive_destination_regions();
        CudaMemberZeroRegions::admit(inactive)?;
        // The region list the core step fills, converted before the first
        // submission like every other check.
        if inactive_blocks_need_beta(core_init) {
            CudaMemberZeroRegions::fill_single(&mut self.scratch.zero_regions, inactive)?;
        } else {
            self.scratch.zero_regions.clear();
        }
        Ok(())
    }

    fn source(
        &mut self,
        ctx: &mut CudaDenseContext,
        side: Stage,
        source: &SourceStage<'_, C>,
        len: usize,
        payload: &CudaStorage<D>,
    ) -> Result<(), OperationError> {
        let (bytes, buffers) = scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        let slot = match side {
            Stage::Lhs => &mut buffers.lhs,
            Stage::Rhs => &mut buffers.rhs,
            Stage::Output => {
                return Err(OperationError::InvalidArgument {
                    message: "an output transform is not a source stage",
                })
            }
        };
        let buffer = grow(ctx, slot, bytes, len)?;
        self.transforms.replay_with_destination_scales(
            ctx,
            source.transform,
            source.structure,
            source.payload_structure,
            buffer,
            payload,
            D::ONE,
            CudaTreeTransformDestination::Overwrite,
            source.scales,
        )
    }

    /// Both sources in one replay of the shared transform executor, which
    /// launches each move-kernel entry once for both when neither has a
    /// buffered recoupling.
    fn sources(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
    ) -> Result<(), OperationError> {
        let (Some(lhs_source), Some(rhs_source)) = (&route.lhs_source, &route.rhs_source) else {
            return sources_apart(self, ctx, route, lhs, rhs);
        };
        let (bytes, buffers) = scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        let ScratchBuffers {
            lhs: lhs_slot,
            rhs: rhs_slot,
            ..
        } = buffers;
        let [_, lhs_len, rhs_len] = route.core_lens();
        let lhs_buffer = grow(ctx, lhs_slot, bytes, lhs_len)?;
        let rhs_buffer = grow(ctx, rhs_slot, bytes, rhs_len)?;
        self.transforms.replay_pair_with_destination_scales(
            ctx,
            [
                side(lhs_source, lhs_buffer, lhs),
                side(rhs_source, rhs_buffer, rhs),
            ],
            D::ONE,
            CudaTreeTransformDestination::Overwrite,
        )
    }

    fn core_io<'a>(
        &'a mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        caller: Option<&'a mut CudaStorage<D>>,
        lhs: &'a CudaStorage<D>,
        rhs: &'a CudaStorage<D>,
    ) -> Result<CoreIo<'a, D, &'a mut CudaCoreGemmTables>, OperationError> {
        let CudaContractScratch {
            entries,
            zero_regions,
        } = &mut *self.scratch;
        let (dst, lhs, rhs) = match (
            caller,
            route.lhs_source.is_some() || route.rhs_source.is_some(),
        ) {
            // The Core route touches no scratch entry.
            (Some(caller), false) => (caller, lhs, rhs),
            (caller, _) => {
                let (bytes, buffers) = scratch_entry::<D>(entries, ctx.identity())?;
                let ScratchBuffers {
                    lhs: lhs_slot,
                    rhs: rhs_slot,
                    dst: dst_slot,
                } = buffers;
                let dst = match (caller, route.output) {
                    (Some(caller), _) => caller,
                    (None, Some(_)) => grow(ctx, dst_slot, bytes, route.core_lens()[0])?,
                    (None, None) => {
                        return Err(OperationError::InvalidArgument {
                            message: "device contraction core destination is missing",
                        })
                    }
                };
                let lhs = if route.lhs_source.is_some() {
                    materialized(lhs_slot.as_ref())?
                } else {
                    lhs
                };
                let rhs = if route.rhs_source.is_some() {
                    materialized(rhs_slot.as_ref())?
                } else {
                    rhs
                };
                (dst, lhs, rhs)
            }
        };
        let (left, right) = route.core_order(lhs, rhs);
        Ok(CoreIo {
            dst,
            left,
            right,
            regions: zero_regions,
            members: &mut *self.core_gemms,
        })
    }

    fn gemms<'a>(
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<C>,
        io: &mut CoreIo<'a, D, &'a mut CudaCoreGemmTables>,
        mode: CoreMode<D>,
    ) -> Result<(), OperationError> {
        let (alpha, beta) = mode.coefficients();
        io.members.execute(
            ctx,
            plan,
            &mut io.dst.0,
            &io.left.0,
            &io.right.0,
            None,
            alpha,
            beta,
        )
    }

    fn output(
        &mut self,
        ctx: &mut CudaDenseContext,
        transform: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        core_structure: &Arc<BlockStructure>,
        dst: &mut CudaStorage<D>,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        let (_, buffers) = scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        let core = materialized(buffers.dst.as_ref())?;
        self.transforms.replay(
            ctx,
            transform,
            dst_structure,
            core_structure,
            dst,
            core,
            alpha,
            transform_destination(init),
        )
    }
}

/// Replays a Host-compiled storage contraction route on `ctx`'s device into
/// `dst`: `dst = alpha * contract(lhs, rhs) + beta * dst`, as one member of
/// the stage sequence ([`execute_route_cuda`]).
///
/// `init` is [`ContractDestinationInit::Zeroed`] when the caller provides
/// `dst` zero-filled (the returning path's freshly zeroed output), and otherwise
/// `Axpby(beta)` for a retained destination (`contract_into`). `beta` rides
/// whatever writes each element: the core GEMMs when they write `dst`
/// directly, or the output transform. Only the core plan's inactive blocks of
/// a directly written `dst` have no writer; they become `beta * dst` through
/// a zero-source region move. No pass reads or clears the whole destination.
///
/// A borrowed source is read in place, as on the host: an identity
/// transform of an operand already in core layout, or of a lazy adjoint
/// whose parent tiles canonical coupled-sector matrices, which the core
/// GEMM reads in its parent's storage with an adjoint op. The fermionic
/// contraction twist is folded into the source move writing each twisted
/// block (`replay_with_destination_scales`), as the Host folds it.
///
/// Every check that can reject the route runs before the first device
/// submission.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn execute_storage_contract_resolution_on_cuda<D, C>(
    ctx: &mut CudaDenseContext,
    transforms: &mut CudaTreeTransformExecutor,
    scratch: &mut CudaContractScratch,
    core_gemms: &mut CudaCoreGemmTables,
    resolution: &StorageContractResolution<C>,
    dst: (&Arc<BlockStructure>, &mut CudaStorage<D>),
    (lhs_structure, lhs): (&Arc<BlockStructure>, &CudaStorage<D>),
    (rhs_structure, rhs): (&Arc<BlockStructure>, &CudaStorage<D>),
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + num_traits::Zero + 'static,
    C: DenseBlockScalar,
{
    execute_route_cuda(
        &mut EagerCudaStage {
            transforms,
            scratch,
            core_gemms,
        },
        ctx,
        RouteView::of(&resolution.route, lhs_structure, rhs_structure),
        dst,
        lhs,
        rhs,
        1,
        alpha,
        init,
    )
}

// ---------------------------------------------------------------------------
// Member provider
// ---------------------------------------------------------------------------

/// Caller-owned device state of member-batched replays of one route:
/// validated member regions and core zero fills for the current `B`,
/// scaled-move coefficients, and the transformed-source and
/// core-destination stacks at their high-water member capacity. `S` is the
/// plan's device storage, so the holder needs no payload bound.
///
/// Retained capacity has no reference counterpart: TensorKit `cfaa073e`
/// `blas_contract!` takes its temporaries from a per-call allocator and QSpace
/// `dd2cc7e` `contract_matchAB_groupC` builds its buffers per call; neither
/// has a member axis to size.
#[doc(hidden)]
pub struct CudaContractMembersWorkspace<S> {
    /// The route (its resolution) and `B` the state below was prepared for.
    /// The resolution identifies every structure the state depends on: the
    /// core plan, each transform and borrow decision, and the core
    /// destination.
    prepared: Option<(Arc<StorageContractResolution<f64>>, usize)>,
    /// The engine ([`CudaDenseContext::identity`]) every device buffer below
    /// belongs to; a call on another engine starts from an empty workspace
    /// instead of submitting this engine's buffers.
    engine: Option<u64>,
    /// Members every stack in `buffers` holds; never below the prepared `B`.
    capacity: usize,
    /// lhs source, rhs source and output transform regions, by [`Stage`].
    stages: [Option<CudaSingleMemberRegions>; 3],
    /// Scaled-move coefficients per stage; structure-only, kept across `B`.
    coefficients: [Option<CudaDenseStorage>; 3],
    /// Transformed lhs, transformed rhs and core destination stacks; the core
    /// destination is a DynamicTree's or the CopyC temporary, born zero and
    /// written only by the core GEMMs. A member's offset is
    /// `B`-independent, so the first `B` members are the active stack and the
    /// rest is idle capacity.
    buffers: [Option<S>; 3],
    /// Core inactive blocks of a directly written destination, per member.
    core_zeros: Vec<CudaRegion>,
    /// The core plan's GEMM table and split on this engine, shared with the
    /// engine's cache: a warm replay uses it directly, so it never depends on
    /// that bounded cache. Independent of `B`.
    core_gemm: Option<CudaCoreGemmHandle>,
    /// Elements of the largest `core_zeros` block, before the member axis.
    core_zero_len: usize,
    /// Member lengths of the core destination, the core's left operand and
    /// its right operand.
    lens: [usize; 3],
    /// Test seam: the next output transform fails before it submits.
    #[cfg(any(test, feature = "testing"))]
    fail_before_output: bool,
}

impl<S> Default for CudaContractMembersWorkspace<S> {
    fn default() -> Self {
        Self {
            prepared: None,
            engine: None,
            capacity: 0,
            stages: [None, None, None],
            coefficients: [None, None, None],
            buffers: [None, None, None],
            core_zeros: Vec::new(),
            core_gemm: None,
            core_zero_len: 0,
            lens: [0; 3],
            #[cfg(any(test, feature = "testing"))]
            fail_before_output: false,
        }
    }
}

#[cfg(any(test, feature = "testing"))]
impl<S> CudaContractMembersWorkspace<S> {
    /// Test seam: makes the next replay of the prepared route fail after its
    /// core GEMMs and before its output transform, as a backend error there
    /// would, so failure recovery is testable after device work.
    #[doc(hidden)]
    pub fn fail_next_before_output(&mut self) {
        self.fail_before_output = true;
    }
}

impl<D: CudaScalar> CudaContractMembersWorkspace<CudaStorage<D>> {
    /// Retained device payload bytes, at stack capacity, plus Host region
    /// metadata.
    pub fn retained_bytes(&self) -> usize {
        let elements = self
            .buffers
            .iter()
            .flatten()
            .map(|buffer| buffer.0.len())
            .chain(
                self.coefficients
                    .iter()
                    .flatten()
                    .map(CudaDenseStorage::len),
            )
            .fold(0usize, usize::saturating_add);
        let regions = self
            .stages
            .iter()
            .flatten()
            .map(CudaSingleMemberRegions::retained_bytes)
            .chain(self.core_zeros.iter().map(CudaRegion::retained_heap_bytes))
            .chain(
                self.core_gemm
                    .iter()
                    .map(CudaCoreGemmHandle::retained_bytes),
            )
            .fold(
                self.core_zeros
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CudaRegion>()),
                usize::saturating_add,
            );
        elements
            .saturating_mul(std::mem::size_of::<D>())
            .saturating_add(regions)
    }
}

/// The per-call member contract every route's member replay admits, checked
/// without a device: at least one member.
fn admit_member_call(members: usize) -> Result<(), OperationError> {
    if members == 0 {
        return Err(OperationError::InvalidArgument {
            message: "a CUDA member contraction needs at least one member",
        });
    }
    Ok(())
}

fn stack_len(member_len: usize, members: usize) -> Result<usize, OperationError> {
    member_len
        .checked_mul(members)
        .ok_or(OperationError::ElementCountOverflow)
}

/// How a stacked GEMM addresses `B` members: member lengths of the core
/// destination, left and right operands, each also the member stride.
#[derive(Clone, Copy)]
struct Stacks {
    members: usize,
    lens: [usize; 3],
}

/// The member provider: one workspace bound to one resolution.
struct MemberCudaStage<'a, D: CudaScalar> {
    workspace: &'a mut CudaContractMembersWorkspace<CudaStorage<D>>,
    resolution: &'a Arc<StorageContractResolution<f64>>,
    core_gemms: &'a mut CudaCoreGemmTables,
}

impl<D> MemberCudaStage<'_, D>
where
    D: CudaScalar + RecouplingCoefficientAction<f64> + 'static,
{
    /// Validates every structure and region for `members` and
    /// installs them; nothing is submitted. A changed resolution or engine
    /// empties the workspace first, so a failure leaves nothing a later call
    /// trusts and no buffer of another engine is ever submitted.
    /// Stacks are replaced only above the high-water capacity.
    fn prepare(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, f64>,
        dst_structure: &Arc<BlockStructure>,
        members: usize,
    ) -> Result<(), OperationError> {
        let workspace = &mut *self.workspace;
        if workspace.engine != Some(ctx.identity())
            || !workspace
                .prepared
                .as_ref()
                .is_some_and(|(prepared, _)| Arc::ptr_eq(prepared, self.resolution))
        {
            *workspace = CudaContractMembersWorkspace::default();
            workspace.engine = Some(ctx.identity());
        }
        let dst_len = dst_structure.required_len()?;
        let core_structure = route.output.map_or(dst_structure, |(_, core)| core);
        let core_len = core_structure.required_len()?;
        let (left, right) = route.core_order(route.lhs_core, route.rhs_core);
        route
            .plan
            .validate_replay_structures(core_structure, left, right)?;
        let mut stages = [None, None, None];
        let [_, lhs_len, rhs_len] = route.core_lens();
        for (side, source, operand_len) in [
            (Stage::Lhs, &route.lhs_source, lhs_len),
            (Stage::Rhs, &route.rhs_source, rhs_len),
        ] {
            let Some(source) = source else {
                continue;
            };
            let source_len = source.payload_structure.required_len()?;
            stages[side as usize] = Some(CudaSingleMemberRegions::prepare_scaled(
                source.transform,
                source.structure,
                source.payload_structure,
                operand_len,
                source_len,
                stack_len(operand_len, members)?,
                stack_len(source_len, members)?,
                members,
                source.scales,
            )?);
        }
        if let Some((transform, core_structure)) = route.output {
            stages[Stage::Output as usize] = Some(CudaSingleMemberRegions::prepare(
                transform,
                dst_structure,
                core_structure,
                dst_len,
                core_len,
                stack_len(dst_len, members)?,
                stack_len(core_len, members)?,
                members,
            )?);
        }
        let mut core_zeros = Vec::new();
        let mut core_zero_len = 0;
        if route.output.is_none() {
            let zeros = CudaMemberZeroRegions::prepare(
                route.plan.inactive_destination_regions(),
                dst_len,
                members,
            )?;
            core_zero_len = zeros.max_zero_len();
            core_zeros = zeros.into_regions();
        }
        for (slot, stage) in workspace.coefficients.iter_mut().zip(&stages) {
            if let Some(stage) = stage.as_ref().filter(|stage| stage.has_scaled_moves()) {
                if slot.is_none() {
                    *slot = Some(
                        CudaStorage::<D>::upload_owned(ctx, stage.scaled_coefficients::<D>())?.0,
                    );
                }
            }
        }
        // Fresh device stacks cost one device memset each; their
        // contents are irrelevant except a core stack's inactive blocks.
        if members > workspace.capacity {
            let mut zeros = |present: bool, len: usize| -> Result<_, OperationError> {
                present
                    .then(|| {
                        stack_len(len, members)?;
                        CudaStorage::zeros_members(ctx, len, members)
                    })
                    .transpose()
            };
            workspace.buffers = [
                zeros(route.lhs_source.is_some(), lhs_len)?,
                zeros(route.rhs_source.is_some(), rhs_len)?,
                zeros(route.output.is_some(), core_len)?,
            ];
            workspace.capacity = members;
        }
        if workspace.core_gemm.is_none() {
            workspace.core_gemm = Some(self.core_gemms.prepare::<D, f64>(ctx, route.plan)?);
        }
        workspace.stages = stages;
        workspace.core_zeros = core_zeros;
        workspace.core_zero_len = core_zero_len;
        let [_, left_len, right_len] = route.plan.member_lens();
        workspace.lens = [core_len, left_len, right_len];
        workspace.prepared = Some((Arc::clone(self.resolution), members));
        Ok(())
    }
}

const UNPREPARED: OperationError = OperationError::InvalidArgument {
    message: "CUDA member stage is unprepared",
};

impl<D> CudaRouteStage<D, f64> for MemberCudaStage<'_, D>
where
    D: CudaScalar + RecouplingCoefficientAction<f64> + 'static,
{
    type Members<'a> = (Stacks, &'a CudaCoreGemmHandle);
    const STALE_CORE_DESTINATION: bool = false;

    fn admit(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, f64>,
        (dst_structure, dst): (&Arc<BlockStructure>, &CudaStorage<D>),
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
        members: usize,
        alpha: D,
        init: ContractDestinationInit<D>,
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        admit_member_call(members)?;
        // A copied source reads the caller's payload layout; a borrowed one is
        // the core layout.
        let lhs_payload = route
            .lhs_source
            .as_ref()
            .map_or(route.lhs_core, |source| source.payload_structure);
        let rhs_payload = route
            .rhs_source
            .as_ref()
            .map_or(route.rhs_core, |source| source.payload_structure);
        for (storage, structure) in [(dst, dst_structure), (lhs, lhs_payload), (rhs, rhs_payload)] {
            let expected = stack_len(structure.required_len()?, members)?;
            if storage.0.len() != expected {
                return Err(OperationError::ElementCountMismatch {
                    expected,
                    actual: storage.0.len(),
                });
            }
        }
        let prepared = self
            .workspace
            .prepared
            .as_ref()
            .is_some_and(|(resolution, prepared)| {
                *prepared == members && Arc::ptr_eq(resolution, self.resolution)
            })
            && self.workspace.engine == Some(ctx.identity());
        if !prepared {
            self.prepare(ctx, route, dst_structure, members)?;
        }
        // The templates this call reads, which the context's owner keeps (for
        // symtn's calls, the caller's engine) so a later call uploads none of
        // them. A zero fill (the transform stages always
        // run with `beta = 0`, and an `Axpby(0)` core fill) reads one resident
        // zero and is not reserved here; only a `beta` other than 0 and 1
        // reads the zero template packed over its region, together with the
        // `1`, and the output's contraction-route moves read the `1`.
        let workspace = &*self.workspace;
        let scaled = |beta: D| beta != D::ZERO && beta != D::ONE;
        let output_beta = init_beta(init);
        let core_fill = matches!(core_init, ContractDestinationInit::Axpby(beta) if scaled(beta))
            && !workspace.core_zeros.is_empty();
        let output_fill = match &workspace.stages[Stage::Output as usize] {
            Some(output) if scaled(output_beta) => {
                // An `alpha = 0` output scales every written region instead of
                // reading the core.
                let written = if alpha == D::ZERO {
                    output.max_write_len()
                } else {
                    0
                };
                output.max_zero_len().max(written)
            }
            _ => 0,
        };
        let zero_len = output_fill.max(if core_fill {
            workspace.core_zero_len
        } else {
            0
        });
        if zero_len > 0 {
            ctx.reserve_zero_template::<D>(stack_len(zero_len, members)?)
                .map_err(OperationError::Dense)?;
        }
        let output_contracts = route.output.is_some()
            && alpha != D::ZERO
            && (alpha != D::ONE || output_beta != D::ZERO);
        if output_contracts || zero_len > 0 {
            ctx.reserve_ones_template::<D>(1)
                .map_err(OperationError::Dense)?;
        }
        Ok(())
    }

    fn source(
        &mut self,
        ctx: &mut CudaDenseContext,
        side: Stage,
        _: &SourceStage<'_, f64>,
        _: usize,
        payload: &CudaStorage<D>,
    ) -> Result<(), OperationError> {
        let workspace = &mut *self.workspace;
        let index = side as usize;
        let (Some(stage), Some(buffer)) = (&workspace.stages[index], &mut workspace.buffers[index])
        else {
            return Err(UNPREPARED);
        };
        stage.execute(
            ctx,
            payload,
            workspace.coefficients[index].as_ref(),
            D::ONE,
            D::ZERO,
            buffer,
        )
    }

    fn core_io<'a>(
        &'a mut self,
        _: &mut CudaDenseContext,
        route: &RouteView<'_, f64>,
        caller: Option<&'a mut CudaStorage<D>>,
        lhs: &'a CudaStorage<D>,
        rhs: &'a CudaStorage<D>,
    ) -> Result<CoreIo<'a, D, (Stacks, &'a CudaCoreGemmHandle)>, OperationError> {
        let CudaContractMembersWorkspace {
            prepared,
            buffers: [lhs_buffer, rhs_buffer, core_buffer],
            core_zeros,
            core_gemm,
            lens,
            ..
        } = &mut *self.workspace;
        let members = prepared.as_ref().ok_or(UNPREPARED)?.1;
        let dst = match caller {
            Some(caller) => caller,
            None => core_buffer.as_mut().ok_or(UNPREPARED)?,
        };
        let lhs = if route.lhs_source.is_some() {
            lhs_buffer.as_ref().ok_or(UNPREPARED)?
        } else {
            lhs
        };
        let rhs = if route.rhs_source.is_some() {
            rhs_buffer.as_ref().ok_or(UNPREPARED)?
        } else {
            rhs
        };
        let (left, right) = route.core_order(lhs, rhs);
        Ok(CoreIo {
            dst,
            left,
            right,
            regions: core_zeros,
            members: (
                Stacks {
                    members,
                    lens: *lens,
                },
                core_gemm.as_ref().ok_or(UNPREPARED)?,
            ),
        })
    }

    fn gemms<'a>(
        ctx: &mut CudaDenseContext,
        plan: &FusionBlockContractPlan<f64>,
        io: &mut CoreIo<'a, D, (Stacks, &'a CudaCoreGemmHandle)>,
        mode: CoreMode<D>,
    ) -> Result<(), OperationError> {
        let (
            Stacks {
                members,
                lens: [dst_len, left_len, right_len],
            },
            core_gemm,
        ) = io.members;
        let (alpha, beta) = mode.coefficients();
        core_gemm.execute(
            ctx,
            plan,
            &mut io.dst.0,
            &io.left.0,
            &io.right.0,
            Some(CudaGemmMembers {
                count: members,
                strides: [left_len, right_len, dst_len],
            }),
            alpha,
            beta,
        )
    }

    fn output(
        &mut self,
        ctx: &mut CudaDenseContext,
        _: &TreeTransformStructure<f64>,
        _: &Arc<BlockStructure>,
        _: &Arc<BlockStructure>,
        dst: &mut CudaStorage<D>,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        let workspace = &mut *self.workspace;
        #[cfg(any(test, feature = "testing"))]
        if std::mem::take(&mut workspace.fail_before_output) {
            return Err(OperationError::InvalidArgument {
                message: "injected CUDA member failure before the output transform",
            });
        }
        let output = Stage::Output as usize;
        let (Some(stage), Some(core)) = (&workspace.stages[output], &workspace.buffers[output])
        else {
            return Err(UNPREPARED);
        };
        stage.execute(
            ctx,
            core,
            workspace.coefficients[output].as_ref(),
            alpha,
            init_beta(init),
            dst,
        )
    }
}

/// Overwrites each of `members` member-major destination members with its
/// contraction, `dst = alpha · contract(lhs, rhs) + init(dst)`, through the
/// stage sequence of every eager call. `init` is
/// [`ContractDestinationInit::Zeroed`] for a stack whose core inactive
/// blocks are already zero (they get no fill, and the call reserves no
/// template for one). The caller admits the route
/// once, for every `B`, with [`StorageContractResolution::admit_cuda_members`].
///
/// Every structural and region check finishes before the first device
/// submission; a warm call at an unchanged `B`, on a context whose scalar
/// templates its owner kept from the previous call (symtn's calls keep them
/// in the engine), transfers nothing, and a
/// changed `B` at or below the high-water capacity allocates no stack. The
/// submission count does not depend on `B`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn execute_storage_contract_members_cuda<D>(
    ctx: &mut CudaDenseContext,
    resolution: &Arc<StorageContractResolution<f64>>,
    dst: (&Arc<BlockStructure>, &mut CudaStorage<D>),
    (lhs_structure, lhs): (&Arc<BlockStructure>, &CudaStorage<D>),
    (rhs_structure, rhs): (&Arc<BlockStructure>, &CudaStorage<D>),
    workspace: &mut CudaContractMembersWorkspace<CudaStorage<D>>,
    core_gemms: &mut CudaCoreGemmTables,
    members: usize,
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    D: CudaScalar + RecouplingCoefficientAction<f64> + num_traits::Zero + 'static,
{
    if matches!(resolution.route, ContractRoute::Part(_)) {
        return Err(PART_IS_PLANNED_WHOLE);
    }
    execute_route_cuda(
        &mut MemberCudaStage {
            workspace,
            resolution,
            core_gemms,
        },
        ctx,
        RouteView::of(&resolution.route, lhs_structure, rhs_structure),
        dst,
        lhs,
        rhs,
        members,
        alpha,
        init,
    )
}

#[cfg(test)]
mod tests;
