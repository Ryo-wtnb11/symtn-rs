//! The one CUDA executor of a Host-compiled contraction route.
//!
//! Eager calls and member-batched replays of every route (Core, CopyC,
//! DynamicTree) run one stage sequence over the Host's [`RouteView`]: admit,
//! source transforms, core GEMMs, output transform. An eager call is one
//! member; a device part of a route replays eagerly only. Both run on the
//! caller's engine state: its transform executor, its contraction scratch and
//! its core GEMM tables. The transforms are one path: a prepared move table,
//! which describes one member, launched over the member count and strides, so
//! neither the launches nor the Host work depend on `B`. What differs between
//! the two is a provider ([`CudaRouteStage`]):
//!
//! - admission: a member call takes nonzero Single transforms only
//!   ([`admit_member_transform`]), an eager one every transform;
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
use symtn_operations::cuda_transform::CudaMemberZeroRegions;
use symtn_operations::fusion_replay::FusionBlockContractPlan;
use symtn_operations::{
    CudaCoreGemmTables, CudaTransformSide, CudaTreeTransformDestination, CudaTreeTransformExecutor,
    TreeTransformBlock,
};

use super::dynamic::cuda::{
    grow, scratch_entry, CudaContractScratch, ScratchBuffers, ScratchEntry, ScratchSlots,
};
use super::resolution::{ContractRoute, StorageContractResolution, PART_IS_PLANNED_WHOLE};
use super::route_host::{stack_len, RouteView, SourceStage};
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
        core_init: ContractDestinationInit<D>,
    ) -> Result<(), OperationError>;

    /// The engine state the transforms run on.
    fn transforms(&mut self) -> (&mut CudaTreeTransformExecutor, &mut CudaContractScratch);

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

    /// Runs after the core GEMMs and fills of a scratch core destination.
    fn core_filled(&mut self, _: &CudaDenseContext) -> Result<(), OperationError> {
        Ok(())
    }
}

/// Replays `route` over `members` members on `ctx`'s device:
/// `dst = alpha * contract(lhs, rhs) + init(dst)` per member.
///
/// Every check that can reject the call runs before the first write to `dst`,
/// the route's in `admit` and a transform's layout checks at its own stage;
/// the last stage is the only one that writes `dst`. Alpha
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
        core_init,
    )?;
    let (transforms, scratch) = stage.transforms();
    replay_sources(ctx, transforms, scratch, &route, lhs, rhs, members)?;
    let caller = route.output.is_none().then_some(&mut *dst);
    let io = stage.core_io(ctx, &route, caller, lhs, rhs)?;
    core_step(ctx, route.plan, io, core_alpha, core_init)?;
    if let Some((transform, core_structure)) = route.output {
        stage.core_filled(ctx)?;
        let (transforms, scratch) = stage.transforms();
        let ScratchSlots { buffers, .. } =
            scratch_entry::<D>(&mut scratch.entries, ctx.identity())?;
        transforms.replay_with_destination_scales(
            ctx,
            transform,
            dst_structure,
            core_structure,
            dst,
            materialized(buffers.dst.as_ref())?,
            output_alpha,
            transform_destination(init),
            &[],
            members,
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

/// Overwrite-moves every non-borrowed source of `route` into its scratch
/// buffer, the fermionic twist folded into the moves. Two sources take one
/// replay of the shared transform executor, which launches each move-kernel
/// entry once for both when neither has a buffered recoupling.
fn replay_sources<D, C>(
    ctx: &mut CudaDenseContext,
    transforms: &mut CudaTreeTransformExecutor,
    scratch: &mut CudaContractScratch,
    route: &RouteView<'_, C>,
    lhs: &CudaStorage<D>,
    rhs: &CudaStorage<D>,
    members: usize,
) -> Result<(), OperationError>
where
    D: CudaScalar + RecouplingCoefficientAction<C> + 'static,
    C: DenseBlockScalar,
{
    let sources = [
        route.lhs_source.as_ref().map(|source| (source, lhs)),
        route.rhs_source.as_ref().map(|source| (source, rhs)),
    ];
    if sources.iter().all(Option::is_none) {
        return Ok(());
    }
    let ScratchSlots { bytes, buffers, .. } =
        scratch_entry::<D>(&mut scratch.entries, ctx.identity())?;
    let [_, lhs_len, rhs_len] = route.core_lens();
    let mut buffer = |slot, len| -> Result<_, OperationError> {
        grow(ctx, slot, bytes, stack_len(len, members)?).map(|(buffer, _)| buffer)
    };
    let mode = CudaTreeTransformDestination::Overwrite;
    let one = match sources {
        [Some((lhs_source, lhs)), Some((rhs_source, rhs))] => {
            let sides = [
                side(lhs_source, buffer(&mut buffers.lhs, lhs_len)?, lhs),
                side(rhs_source, buffer(&mut buffers.rhs, rhs_len)?, rhs),
            ];
            return transforms.replay_pair_with_destination_scales(
                ctx,
                sides,
                D::ONE,
                mode,
                members,
            );
        }
        [Some((source, payload)), None] => {
            side(source, buffer(&mut buffers.lhs, lhs_len)?, payload)
        }
        [None, Some((source, payload))] => {
            side(source, buffer(&mut buffers.rhs, rhs_len)?, payload)
        }
        [None, None] => return Ok(()),
    };
    transforms.replay_with_destination_scales(
        ctx,
        one.structure,
        one.dst_structure,
        one.src_structure,
        one.dst,
        one.src,
        D::ONE,
        mode,
        one.destination_scales,
        members,
    )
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

    fn transforms(&mut self) -> (&mut CudaTreeTransformExecutor, &mut CudaContractScratch) {
        (self.transforms, self.scratch)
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
/// Every check that can reject the route runs before the first write to
/// `dst`.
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

/// Checks, without a device, that a member replay takes `transform`: every
/// block an unconjugated Single move whose coefficient, and θ in `scales`, is
/// nonzero.
pub(super) fn admit_member_transform(
    transform: &TreeTransformStructure<f64>,
    scales: &[(usize, f64)],
) -> Result<(), OperationError> {
    let nonzero = |block: &TreeTransformBlock| match *block {
        TreeTransformBlock::Single { coefficient, .. } => transform
            .single_coefficient(coefficient)
            .is_some_and(|coefficient| coefficient != 0.0),
        TreeTransformBlock::Multi { .. } => false,
    };
    if transform.storage_conjugate()
        || !transform.blocks().iter().all(nonzero)
        || scales.iter().any(|&(_, theta)| theta == 0.0)
    {
        return Err(OperationError::UnsupportedDeviceTreeTransform {
            message: "CUDA member replay requires unconjugated nonzero Single moves",
        });
    }
    Ok(())
}

/// The member provider: the engine state of an eager call, and the inactive
/// core regions of this call, which [`CudaRouteStage::admit`] validates and
/// installs.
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
    /// The core destination's inactive blocks over the member axis.
    core_zeros: Vec<CudaRegion>,
}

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

/// The regions of `needs` a call must zero in a scratch core destination that
/// `known` records. The record is emptied before the call writes other blocks,
/// so a replay that fails halfway leaves none; [`CudaRouteStage::core_filled`]
/// writes the new one.
fn regions_to_zero<'a>(
    known: &mut Vec<CudaRegion>,
    fresh: bool,
    needs: &'a [CudaRegion],
) -> &'a [CudaRegion] {
    let covered = !fresh && zeros_cover(known, needs);
    if !covered {
        known.clear();
    }
    if fresh || covered {
        &[]
    } else {
        needs
    }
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
        let core_len = core_structure.required_len();
        if inactive_blocks_need_beta(core_init) {
            let zeros = CudaMemberZeroRegions::prepare(
                route.plan.inactive_destination_regions(),
                core_len,
                members,
            )?;
            // A `beta` other than 0 and 1 reads the zero template packed over a
            // region together with the `1`; the context's owner keeps both (for
            // symtn's calls, the caller's engine), so a later call uploads
            // neither. A zero fill reads one resident zero.
            if core_init.active_beta() != D::ZERO && zeros.max_zero_len() > 0 {
                ctx.reserve_zero_template::<D>(stack_len(zeros.max_zero_len(), members)?)
                    .map_err(OperationError::Dense)?;
                ctx.reserve_ones_template::<D>(1)
                    .map_err(OperationError::Dense)?;
            }
            self.core_zeros = zeros.into_regions();
        }
        Ok(())
    }

    fn transforms(&mut self) -> (&mut CudaTreeTransformExecutor, &mut CudaContractScratch) {
        (self.transforms, self.scratch)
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
        let needs = self.core_zeros.as_slice();
        let regions = core.map_or(needs, |core| regions_to_zero(core.zeros, core.fresh, needs));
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

    /// The core's inactive blocks now hold zeros, and no later GEMM of a plan
    /// with the same blocks writes them.
    fn core_filled(&mut self, ctx: &CudaDenseContext) -> Result<(), OperationError> {
        let ScratchSlots { core_zeros, .. } =
            scratch_entry::<D>(&mut self.scratch.entries, ctx.identity())?;
        if core_zeros.is_empty() {
            *core_zeros = std::mem::take(&mut self.core_zeros);
        }
        Ok(())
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
/// Every check that can reject the call finishes before the first write to
/// `dst`. The device state comes from the caller's engine, as for
/// [`execute_storage_contract_resolution_on_cuda`]: while the engine keeps it,
/// a repeated call allocates and transfers nothing. The transforms cost a
/// constant number of launches, whatever the number of blocks and members.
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
