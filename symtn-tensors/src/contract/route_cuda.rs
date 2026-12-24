//! The one CUDA executor of a Host-compiled contraction route.
//!
//! Eager calls and member-batched replays of every route (Core, CopyC,
//! DynamicTree) run one stage sequence over the Host's [`RouteView`]: admit,
//! source transforms, core GEMMs, output transform. An eager call is one
//! member; a device part of a route replays eagerly only. Both run on the
//! caller's engine state: its transform executor, its contraction scratch and
//! its core GEMM tables. What differs between the two is a provider
//! ([`CudaRouteStage`]) and only at the seams that are genuinely different:
//!
//! - transforms: eager ones admit Single/Multi, conjugation, alpha and beta
//!   and launch a prepared move table; member ones are nonzero Single moves,
//!   each one submission over a trailing member axis, so the submission count
//!   does not depend on `B`;
//! - the inactive blocks of the scratch core destination: an eager call
//!   zeroes them every time, a member call only when the engine's scratch does
//!   not already hold them as zeros.
//!
//! The core GEMMs are one grouped launch for the jobs the grouped
//! kernel runs fast plus one cuBLAS GEMM per other job
//! (TensorKit#611's `GroupedGemmPlan` split), prepared once per plan content,
//! dtype and engine in the engine's [`CudaCoreGemmTables`]; members are a
//! trailing axis inside the same launches.
//!
//! The core step ([`core_step`]) is not a provider seam: the choice between
//! the overwrite and the axpby GEMMs, which inactive blocks still need
//! `beta * dst`, and the fill kernel are one policy.
//!
//! Reference step order: TensorKit 0.17.0 (cfaa073) `blas_contract!`
//! (`tensoroperations.jl:378-447`): `tensoradd!`/`twist!` the
//! sources into temporaries, `mul!` into the destination or a temporary,
//! `tensoradd!(C, Cnew, pAB, false, α, β)`. QSpace dd2cc7e `QSpace::contract`
//! (`QSpace.cc:4141-4263`): `permute_to` both operands, grouped
//! GEMMs, `Permute` of the result. Neither has a device or a member axis; at
//! `B = 1` the device runs the reference sequence.

use std::sync::Arc;

use symtn_core::BlockStructure;
use symtn_dense::CudaGemmMembers;
use symtn_dense::{cuda_region_scale, CudaDenseContext, CudaRegion, CudaScalar};
use symtn_operations::cuda::CudaStorage;
use symtn_operations::cuda_transform::{CudaMemberZeroRegions, CudaSingleMemberRegions};
use symtn_operations::fusion_replay::FusionBlockContractPlan;
use symtn_operations::{
    CudaCoreGemmTables, CudaTransformSide, CudaTreeTransformDestination, CudaTreeTransformExecutor,
};

use super::dynamic::cuda::{
    grow, scratch_entry, CudaContractScratch, ScratchBuffers, ScratchEntry, ScratchSlots,
};
use super::resolution::{ContractRoute, StorageContractResolution, PART_IS_PLANNED_WHOLE};
use super::route_host::{stack_len, RouteView, SourceStage, Stage};
use crate::{
    ContractDestinationInit, DenseBlockScalar, OperationError, RecouplingCoefficientAction,
    TreeTransformStructure,
};

/// The core GEMMs' operands: the core destination (the caller's, or the
/// engine's scratch), the left and right operands in core order, the inactive
/// destination regions [`core_step`] may fill, the engine's GEMM tables and,
/// for a stacked replay, the member axis.
pub(super) struct CoreIo<'a, D: CudaScalar> {
    dst: &'a mut CudaStorage<D>,
    left: &'a CudaStorage<D>,
    right: &'a CudaStorage<D>,
    regions: &'a [CudaRegion],
    core_gemms: &'a mut CudaCoreGemmTables,
    members: Option<CudaGemmMembers>,
}

/// One provider of the stage sequence. Crate-private and statically
/// dispatched: the entry point picks the provider, never a branch in
/// [`execute_route_cuda`].
pub(super) trait CudaRouteStage<D: CudaScalar, C> {
    /// Every check of this call that precedes the first submission.
    /// `core_init` is the destination init [`core_step`] will apply to the
    /// core destination, so a provider sizes its inactive-region list from
    /// the same decision the fill uses; `output_alpha` is the alpha the
    /// output transform, if any, will apply.
    #[allow(clippy::too_many_arguments)]
    fn admit(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        dst: (&Arc<BlockStructure>, &CudaStorage<D>),
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
        members: usize,
        output_alpha: D,
        init: ContractDestinationInit<D>,
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>;

    /// Overwrite-moves one non-borrowed source into its scratch buffer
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
    /// destination, else the scratch core destination; each copied
    /// source's buffer, else the caller's payload.
    fn core_io<'a>(
        &'a mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, C>,
        caller: Option<&'a mut CudaStorage<D>>,
        lhs: &'a CudaStorage<D>,
        rhs: &'a CudaStorage<D>,
    ) -> Result<CoreIo<'a, D>, OperationError>;

    /// The output transform from the scratch core destination into `dst`.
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
/// submission; the last stage is the only one that writes `dst`. Alpha
/// rides as [`RouteView::output_alpha`] says, as on the Host.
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
    D: CudaScalar + RecouplingCoefficientAction<C> + num_traits::Zero + 'static,
    C: DenseBlockScalar,
{
    ctx.ensure_owns("cuda_contract", &[&lhs.0, &rhs.0, &dst.0])
        .map_err(OperationError::Dense)?;
    let dst_structure = route.part_structures.map_or(dst_structure, |(dst, _)| dst);
    let (core_alpha, output_alpha) = if route.output_alpha {
        (D::ONE, alpha)
    } else {
        (alpha, D::ONE)
    };
    let core_init = match route.output {
        None => init,
        Some(_) => ContractDestinationInit::Axpby(D::ZERO),
    };
    stage.admit(
        ctx,
        &route,
        (dst_structure, dst),
        lhs,
        rhs,
        members,
        output_alpha,
        init,
        core_init,
    )?;
    stage.sources(ctx, &route, lhs, rhs)?;
    let caller = route.output.is_none().then_some(&mut *dst);
    let io = stage.core_io(ctx, &route, caller, lhs, rhs)?;
    core_step(ctx, route.plan, io, core_alpha, core_init)?;
    if let Some((transform, core_structure)) = route.output {
        stage.output(
            ctx,
            transform,
            dst_structure,
            core_structure,
            dst,
            output_alpha,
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

/// The core step of every provider: the GEMMs write the active blocks, then
/// the inactive blocks of a destination that is not born zero become
/// `beta * dst` (a zero fill for `beta = 0`, nothing for `beta = 1`).
///
/// The fill follows the GEMMs: the plan's inactive blocks are disjoint from
/// every block its GEMMs write, so either order gives the same values and
/// the same submissions, and after keeps the plan's own range validation
/// ahead of the first write to a caller's destination.
fn core_step<D, C>(
    ctx: &mut CudaDenseContext,
    plan: &FusionBlockContractPlan<C>,
    io: CoreIo<'_, D>,
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    D: CudaScalar + RecouplingCoefficientAction<C> + num_traits::Zero + 'static,
    C: DenseBlockScalar,
{
    let beta = init.active_beta();
    io.core_gemms.execute(
        ctx,
        plan,
        &mut io.dst.0,
        &io.left.0,
        &io.right.0,
        io.members,
        alpha,
        beta,
    )?;
    if inactive_blocks_need_beta(init) {
        for region in io.regions {
            cuda_region_scale::<D>(ctx, &mut io.dst.0, region, beta)
                .map_err(OperationError::Dense)?;
        }
    }
    Ok(())
}

/// The core destination in the engine's scratch.
struct ScratchCore<'a> {
    /// [`ScratchSlots::core_zeros`] of the buffer.
    zeros: &'a mut Vec<CudaRegion>,
    /// Whether this call allocated the buffer, so it is all zero.
    fresh: bool,
}

/// The core GEMMs' `(dst, left, right)` over `members` members, and the
/// scratch state of `dst` unless it is `caller`.
#[allow(clippy::type_complexity)]
fn core_operands<'a, D: CudaScalar + 'static, C>(
    ctx: &mut CudaDenseContext,
    entries: &'a mut Vec<ScratchEntry>,
    route: &RouteView<'_, C>,
    members: usize,
    caller: Option<&'a mut CudaStorage<D>>,
    lhs: &'a CudaStorage<D>,
    rhs: &'a CudaStorage<D>,
) -> Result<
    (
        [&'a CudaStorage<D>; 2],
        &'a mut CudaStorage<D>,
        Option<ScratchCore<'a>>,
    ),
    OperationError,
> {
    let sources = [&route.lhs_source, &route.rhs_source].map(|source| source.is_some());
    let (dst, lhs, rhs, core) = match caller {
        // The Core route touches no scratch entry.
        Some(caller) if sources == [false; 2] => (caller, lhs, rhs, None),
        caller => {
            let ScratchSlots {
                bytes,
                core_zeros,
                buffers:
                    ScratchBuffers {
                        lhs: lhs_slot,
                        rhs: rhs_slot,
                        dst: dst_slot,
                    },
            } = scratch_entry::<D>(entries, ctx.identity())?;
            let (dst, core) = match caller {
                Some(caller) => (caller, None),
                None if route.output.is_some() => {
                    let len = stack_len(route.core_lens()[0], members)?;
                    let (dst, fresh) = grow(ctx, dst_slot, bytes, len)?;
                    let core = ScratchCore {
                        zeros: core_zeros,
                        fresh,
                    };
                    (dst, Some(core))
                }
                None => {
                    return Err(OperationError::InvalidArgument {
                        message: "device contraction core destination is missing",
                    })
                }
            };
            let lhs = if sources[0] {
                materialized(lhs_slot.as_ref())?
            } else {
                lhs
            };
            let rhs = if sources[1] {
                materialized(rhs_slot.as_ref())?
            } else {
                rhs
            };
            (dst, lhs, rhs, core)
        }
    };
    let (left, right) = route.core_order(lhs, rhs);
    Ok(([left, right], dst, core))
}

/// Grows the scratch buffer of source stage `side` to `len` elements.
fn source_buffer<'a, D: CudaScalar + 'static>(
    ctx: &mut CudaDenseContext,
    entries: &'a mut Vec<ScratchEntry>,
    side: Stage,
    len: usize,
) -> Result<&'a mut CudaStorage<D>, OperationError> {
    let ScratchSlots { bytes, buffers, .. } = scratch_entry::<D>(entries, ctx.identity())?;
    let slot = match side {
        Stage::Lhs => &mut buffers.lhs,
        Stage::Rhs => &mut buffers.rhs,
        Stage::Output => {
            return Err(OperationError::InvalidArgument {
                message: "an output transform is not a source stage",
            })
        }
    };
    grow(ctx, slot, bytes, len).map(|(buffer, _)| buffer)
}

/// Whether a core destination's inactive blocks need `beta * dst`: not when
/// it is born zero, and not for `beta = 1`.
fn inactive_blocks_need_beta<D: CudaScalar>(init: ContractDestinationInit<D>) -> bool {
    matches!(init, ContractDestinationInit::Axpby(beta) if beta != D::ONE)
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

/// The eager provider: the engine's tree transform executor and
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
        let buffer = source_buffer(ctx, &mut self.scratch.entries, side, len)?;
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
        let ScratchSlots { bytes, buffers, .. } =
            scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        let ScratchBuffers {
            lhs: lhs_slot,
            rhs: rhs_slot,
            ..
        } = buffers;
        let [_, lhs_len, rhs_len] = route.core_lens();
        let (lhs_buffer, _) = grow(ctx, lhs_slot, bytes, lhs_len)?;
        let (rhs_buffer, _) = grow(ctx, rhs_slot, bytes, rhs_len)?;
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
    ) -> Result<CoreIo<'a, D>, OperationError> {
        let CudaContractScratch {
            entries,
            zero_regions,
        } = &mut *self.scratch;
        let ([left, right], dst, core) = core_operands(ctx, entries, route, 1, caller, lhs, rhs)?;
        if let Some(core) = core {
            core.zeros.clear();
        }
        Ok(CoreIo {
            dst,
            left,
            right,
            regions: zero_regions,
            core_gemms: &mut *self.core_gemms,
            members: None,
        })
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
        let ScratchSlots { buffers, .. } =
            scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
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

/// The member provider: the engine state of an eager call, and the regions of
/// this call, which [`CudaRouteStage::admit`] validates and installs. They are
/// Host metadata proportional to the moves, not to `B`.
///
/// References: TensorKit 0.17.0 (cfaa073) `blas_contract!` takes its
/// temporaries from a per-call allocator and QSpace dd2cc7e
/// `contract_matchAB_groupC` builds its buffers per call; neither has a member
/// axis to size.
struct MemberCudaStage<'a> {
    transforms: &'a mut CudaTreeTransformExecutor,
    scratch: &'a mut CudaContractScratch,
    core_gemms: &'a mut CudaCoreGemmTables,
    members: usize,
    /// lhs source, rhs source and output transform regions, by [`Stage`].
    stages: [Option<CudaSingleMemberRegions>; 3],
    /// The core destination's inactive blocks over the member axis.
    core_zeros: Vec<CudaRegion>,
}

const UNPREPARED: OperationError = OperationError::Internal {
    message: "CUDA member stage is unprepared",
};

/// Whether the blocks `known` to hold zeros include those a call `needs`:
/// the same blocks, for at least as many members (the last axis).
fn zeros_cover(known: &[CudaRegion], needs: &[CudaRegion]) -> bool {
    known.len() == needs.len()
        && known.iter().zip(needs).all(|(known, needs)| {
            known.offset() == needs.offset()
                && known.strides() == needs.strides()
                && match (known.dims().split_last(), needs.dims().split_last()) {
                    (Some((held, block)), Some((members, needed))) => {
                        block == needed && held >= members
                    }
                    _ => false,
                }
        })
}

impl<D> CudaRouteStage<D, f64> for MemberCudaStage<'_>
where
    D: CudaScalar + RecouplingCoefficientAction<f64> + num_traits::Zero + 'static,
{
    fn admit(
        &mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, f64>,
        (dst_structure, dst): (&Arc<BlockStructure>, &CudaStorage<D>),
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
        members: usize,
        output_alpha: D,
        init: ContractDestinationInit<D>,
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError> {
        admit_member_call(members)?;
        self.members = members;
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
            let expected = stack_len(structure.required_len(), members)?;
            if storage.0.len() != expected {
                return Err(OperationError::ElementCountMismatch {
                    expected,
                    actual: storage.0.len(),
                });
            }
        }
        let core_structure = route.output.map_or(dst_structure, |(_, core)| core);
        let (left, right) = route.core_order(route.lhs_core, route.rhs_core);
        route
            .plan
            .validate_replay_structures(core_structure, left, right)?;
        let [_, lhs_len, rhs_len] = route.core_lens();
        for (side, source, operand_len) in [
            (Stage::Lhs, &route.lhs_source, lhs_len),
            (Stage::Rhs, &route.rhs_source, rhs_len),
        ] {
            let Some(source) = source else {
                continue;
            };
            let source_len = source.payload_structure.required_len();
            self.stages[side as usize] = Some(CudaSingleMemberRegions::prepare_scaled(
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
        let core_len = core_structure.required_len();
        if let Some((transform, core_structure)) = route.output {
            let dst_len = dst_structure.required_len();
            self.stages[Stage::Output as usize] = Some(CudaSingleMemberRegions::prepare(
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
        let mut core_zero_len = 0;
        if inactive_blocks_need_beta(core_init) {
            let zeros = CudaMemberZeroRegions::prepare(
                route.plan.inactive_destination_regions(),
                core_len,
                members,
            )?;
            core_zero_len = zeros.max_zero_len();
            self.core_zeros = zeros.into_regions();
        }
        // The templates this call reads, which the context's owner keeps (for
        // symtn's calls, the caller's engine) so a later call uploads none of
        // them. A zero fill (the transform stages always
        // run with `beta = 0`, and an `Axpby(0)` core fill) reads one resident
        // zero and is not reserved here; only a `beta` other than 0 and 1
        // reads the zero template packed over its region, together with the
        // `1`, and the output's contraction-route moves read the `1`.
        let scaled = |beta: D| beta != D::ZERO && beta != D::ONE;
        let output_beta = init.active_beta();
        let core_fill = if scaled(core_init.active_beta()) {
            core_zero_len
        } else {
            0
        };
        let output_fill = match &self.stages[Stage::Output as usize] {
            Some(output) if scaled(output_beta) => {
                // An `alpha = 0` output scales every written region instead of
                // reading the core.
                let written = if output_alpha == D::ZERO {
                    output.max_write_len()
                } else {
                    0
                };
                output.max_zero_len().max(written)
            }
            _ => 0,
        };
        let zero_len = output_fill.max(core_fill);
        if zero_len > 0 {
            ctx.reserve_zero_template::<D>(stack_len(zero_len, members)?)
                .map_err(OperationError::Dense)?;
        }
        let output_contracts = route.output.is_some()
            && output_alpha != D::ZERO
            && (output_alpha != D::ONE || output_beta != D::ZERO);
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
        len: usize,
        payload: &CudaStorage<D>,
    ) -> Result<(), OperationError> {
        let len = stack_len(len, self.members)?;
        let buffer = source_buffer(ctx, &mut self.scratch.entries, side, len)?;
        self.stages[side as usize]
            .as_ref()
            .ok_or(UNPREPARED)?
            .execute(self.transforms, ctx, payload, D::ONE, D::ZERO, buffer)
    }

    fn core_io<'a>(
        &'a mut self,
        ctx: &mut CudaDenseContext,
        route: &RouteView<'_, f64>,
        caller: Option<&'a mut CudaStorage<D>>,
        lhs: &'a CudaStorage<D>,
        rhs: &'a CudaStorage<D>,
    ) -> Result<CoreIo<'a, D>, OperationError> {
        let members = self.members;
        let entries = &mut self.scratch.entries;
        let ([left, right], dst, core) =
            core_operands(ctx, entries, route, members, caller, lhs, rhs)?;
        let mut regions = self.core_zeros.as_slice();
        if let Some(core) = core {
            if !core.fresh && zeros_cover(core.zeros, regions) {
                regions = &[];
            } else {
                core.zeros.clear();
                if core.fresh {
                    regions = &[];
                }
            }
        }
        let [dst_len, left_len, right_len] = route.plan.member_lens();
        Ok(CoreIo {
            dst,
            left,
            right,
            regions,
            core_gemms: &mut *self.core_gemms,
            members: Some(CudaGemmMembers {
                count: members,
                strides: [left_len, right_len, dst_len],
            }),
        })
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
        let ScratchSlots {
            core_zeros,
            buffers,
            ..
        } = scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        // The core step finished: its inactive blocks hold zeros, and no
        // later GEMM of a plan with the same blocks writes them.
        if core_zeros.is_empty() {
            *core_zeros = std::mem::take(&mut self.core_zeros);
        }
        let core = materialized(buffers.dst.as_ref())?;
        self.stages[Stage::Output as usize]
            .as_ref()
            .ok_or(UNPREPARED)?
            .execute(self.transforms, ctx, core, alpha, init.active_beta(), dst)
    }
}

/// Overwrites each of `members` member-major destination members with its
/// contraction, `dst = alpha · contract(lhs, rhs) + init(dst)`, through the
/// stage sequence of every eager call. `init` is
/// [`ContractDestinationInit::Zeroed`] for a stack whose core inactive
/// blocks are already zero (they get no fill, and the call reserves no
/// template for one). The caller admits the route with
/// [`StorageContractResolution::admit_cuda_members`].
///
/// Every structural and region check finishes before the first device
/// submission. The device state comes from the caller's engine, as for
/// [`execute_storage_contract_resolution_on_cuda`]: while the engine keeps it,
/// a repeated call allocates and transfers nothing. The submission count does
/// not depend on `B`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn execute_storage_contract_members_cuda<D>(
    ctx: &mut CudaDenseContext,
    transforms: &mut CudaTreeTransformExecutor,
    scratch: &mut CudaContractScratch,
    core_gemms: &mut CudaCoreGemmTables,
    resolution: &StorageContractResolution<f64>,
    dst: (&Arc<BlockStructure>, &mut CudaStorage<D>),
    (lhs_structure, lhs): (&Arc<BlockStructure>, &CudaStorage<D>),
    (rhs_structure, rhs): (&Arc<BlockStructure>, &CudaStorage<D>),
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
            transforms,
            scratch,
            core_gemms,
            members,
            stages: [None, None, None],
            core_zeros: Vec::new(),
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
