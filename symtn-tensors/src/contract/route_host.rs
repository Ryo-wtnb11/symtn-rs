//! The one Host executor of every contraction route — Core, CopyC and
//! DynamicTree, and one device's part of any of them (eager only).
//!
//! Eager and member replays run the same stage sequence: source transforms,
//! core GEMMs, output transform. An eager call is a
//! one-member replay. The member count `B` matters only at two seams, each a
//! structural identity at `B = 1` (a trailing member axis of extent one
//! addresses the same elements):
//!
//! - the core: `B = 1` replays the plan's own jobs (`execute_raw*`); `B > 1`
//!   submits the same jobs once with the member count
//!   ([`StackedDirectReplay`]);
//! - the transforms: `B = 1` is the ordinary replay; `B > 1` the member
//!   replay, which only the dense tree backend provides
//!   ([`HostTreeStage`]).
//!
//! Reference step order: TensorKit 0.17.0 (cfaa073) `blas_contract!`
//! (`tensoroperations.jl:378-447`): copy and twist the sources,
//! `mul!` into the destination or a temporary, `tensoradd!` the temporary
//! into the destination. QSpace dd2cc7e `contract` (`QSpace.cc:4141-4263`)
//! has no member axis either; `B = 1` is the reference sequence.

use std::ops::Neg;
use std::sync::Arc;
use symtn_dense::Engine;

use symtn_core::{BlockStructure, Placement, TensorStorage};
use symtn_dense::DenseExecutor;
use symtn_operations::fusion_replay::FusionBlockContractPlan;

use symtn_operations::stacked::{StackedDirectReplay, StackedStorageView, StackedStorageViewMut};
use symtn_operations::{
    admit_tree_transform_members_overwrite_raw, tree_transform_members_raw,
    ContractDestinationInit, DenseTreeTransformOperations, Rank2Gemm, TreeTransformWorkspace,
};

use crate::host_scratch::HostScratchBuffer;
use crate::{
    DenseBlockScalar, DenseRecouplingScalar, OperationError, RecouplingCoefficientAction,
    TreeTransformBackend, TreeTransformStructure,
};

use super::dynamic::{DynamicFusionTransformedSourceEntry, DynamicTreeExecutionArtifact};
use super::fusion_block::FusionBlockContractWorkspace;
use super::resolution::{ContractRoute, PartSource, StorageContractResolution};

/// One tree-transform stage of a route; each owns its member workspace.
#[derive(Clone, Copy, Debug)]
pub(super) enum Stage {
    Lhs = 0,
    Rhs = 1,
    Output = 2,
}

/// The tree-transform half of a Host route replay.
///
/// Why a trait and not a branch: eager entries are generic over the public
/// [`TreeTransformBackend`], while the member replay (`B > 1`) needs the
/// dense executor only [`DenseTreeTransformOperations`] exposes. Widening the
/// public trait for one internal caller is not justified.
pub(super) trait HostTreeStage<D, C>
where
    D: DenseRecouplingScalar,
    C: Copy,
{
    type Backend: TreeTransformBackend<D, C>;

    /// The backend and the workspace stage `stage` replays into at `B = 1`.
    fn ordinary(
        &mut self,
        stage: Stage,
    ) -> (
        &mut Self::Backend,
        &mut <Self::Backend as TreeTransformBackend<D, C>>::Workspace,
    );

    /// Admits one `B > 1` overwrite stage before any write.
    #[allow(clippy::too_many_arguments)]
    fn admit_members(
        &mut self,
        stage: Stage,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_len: usize,
        src_len: usize,
        members: usize,
    ) -> Result<(), OperationError>;

    /// One `B > 1` stage over member-major stacks,
    /// `dst = alpha · transform(src) + beta · dst`.
    #[allow(clippy::too_many_arguments)]
    fn transform_members(
        &mut self,
        engine: &mut dyn Engine,
        stage: Stage,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst: &mut [D],
        src: &[D],
        members: usize,
        destination_scales: &[(usize, C)],
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>;

    /// The `B > 1` replay of `plan`.
    fn stacked_replay(
        &mut self,
        plan: &Arc<FusionBlockContractPlan<C>>,
        members: usize,
    ) -> Result<StackedDirectReplay<C>, OperationError>;

    /// Replays a `B > 1` core over member-major stacks, `dst = alpha · core +
    /// beta · dst`; with `scale_inactive` the inactive layouts become
    /// `beta · dst`, else the caller proves them zero.
    #[allow(clippy::too_many_arguments)]
    fn stacked_core<G: Rank2Gemm<D>>(
        &mut self,
        engine: &mut dyn Engine,
        replay: &StackedDirectReplay<C>,
        gemm: &mut G,
        dst: &mut [D],
        left: &[D],
        right: &[D],
        scale_inactive: bool,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>;
}

/// The destination of one route replay. `B` and `W` are the output
/// stage's backend and workspace.
pub(super) enum RouteDestination<'d, D, B, W, C> {
    /// `dst = alpha * contract(lhs, rhs) + init(dst)` into an existing
    /// payload.
    Into(&'d mut [D], ContractDestinationInit<D>),
    /// `alpha * contract(lhs, rhs)` into a fresh payload stored in `output`
    /// on success (one member only).
    Owned {
        output: &'d mut Vec<D>,
        /// The output transform's owned writer: a payload written once
        /// under its overwrite proof, or `None` before allocating when the
        /// destination has no proof.
        overwrite: OwnedOverwrite<B, W, D, C>,
        /// The allocator-zeroed payload the output transform overwrites
        /// when `overwrite` has no proof.
        zeroed: fn(usize) -> Vec<D>,
    },
}

/// The signature of
/// [`DenseTreeTransformOperations::try_tree_transform_structure_overwrite_owned_raw`].
pub(super) type OwnedOverwrite<B, W, D, C> = fn(
    &mut B,
    &mut dyn Engine,
    &mut W,
    &TreeTransformStructure<C>,
    &Arc<BlockStructure>,
    &Arc<BlockStructure>,
    usize,
    &[D],
    D,
) -> Result<Option<Vec<D>>, OperationError>;

/// The destination of a route replay through stage `S`.
type StageDestination<'d, S, D, C> = RouteDestination<
    'd,
    D,
    <S as HostTreeStage<D, C>>::Backend,
    <<S as HostTreeStage<D, C>>::Backend as TreeTransformBackend<D, C>>::Workspace,
    C,
>;

const EAGER_IS_ONE_MEMBER: OperationError = OperationError::Internal {
    message: "eager Host contraction replays exactly one member",
};

/// The eager stage: each stage replays into its own workspace, as the member
/// stage does, so a warm call finds each stage's coefficient pack installed.
///
/// Why not one shared workspace: its pack is keyed by one structure identity,
/// so the lhs, rhs and output stages would evict each other every call.
/// Why not a structure cache: the pack is the completed
/// transformer's matrices converted to the payload scalar `D` in its
/// layout-ordered job order; the composed-coefficient key has no layout, and
/// the transformer entry is typed by the coefficient scalar only.
pub(super) struct EagerTreeStage<'a, B, W> {
    pub(super) backend: &'a mut B,
    pub(super) workspaces: &'a mut [W; 3],
}

impl<D, C, BT> HostTreeStage<D, C> for EagerTreeStage<'_, BT, BT::Workspace>
where
    D: DenseRecouplingScalar,
    C: Copy,
    BT: TreeTransformBackend<D, C>,
{
    type Backend = BT;

    fn ordinary(&mut self, stage: Stage) -> (&mut BT, &mut BT::Workspace) {
        (self.backend, &mut self.workspaces[stage as usize])
    }

    fn admit_members(
        &mut self,
        _: Stage,
        _: &TreeTransformStructure<C>,
        _: &Arc<BlockStructure>,
        _: &Arc<BlockStructure>,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<(), OperationError> {
        Err(EAGER_IS_ONE_MEMBER)
    }

    fn transform_members(
        &mut self,
        _engine: &mut dyn Engine,
        _: Stage,
        _: &TreeTransformStructure<C>,
        _: &Arc<BlockStructure>,
        _: &Arc<BlockStructure>,
        _: &mut [D],
        _: &[D],
        _: usize,
        _: &[(usize, C)],
        _: D,
        _: D,
    ) -> Result<(), OperationError> {
        Err(EAGER_IS_ONE_MEMBER)
    }

    fn stacked_replay(
        &mut self,
        _: &Arc<FusionBlockContractPlan<C>>,
        _: usize,
    ) -> Result<StackedDirectReplay<C>, OperationError> {
        Err(EAGER_IS_ONE_MEMBER)
    }

    fn stacked_core<G: Rank2Gemm<D>>(
        &mut self,
        _: &mut dyn Engine,
        _: &StackedDirectReplay<C>,
        _: &mut G,
        _: &mut [D],
        _: &[D],
        _: &[D],
        _: bool,
        _: D,
        _: D,
    ) -> Result<(), OperationError> {
        Err(EAGER_IS_ONE_MEMBER)
    }
}

/// The member stage: each stage replays into its own workspace at every `B`,
/// so a warm replay finds each stage's coefficient pack installed.
pub(super) struct MemberTreeStage<'a, E, D> {
    pub(super) backend: &'a mut DenseTreeTransformOperations<E>,
    pub(super) workspaces: &'a mut [TreeTransformWorkspace<D>; 3],
}

impl<E, D, C> HostTreeStage<D, C> for MemberTreeStage<'_, E, D>
where
    E: DenseExecutor,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar + Neg<Output = C>,
{
    type Backend = DenseTreeTransformOperations<E>;

    fn ordinary(
        &mut self,
        stage: Stage,
    ) -> (
        &mut DenseTreeTransformOperations<E>,
        &mut TreeTransformWorkspace<D>,
    ) {
        (self.backend, &mut self.workspaces[stage as usize])
    }

    fn admit_members(
        &mut self,
        stage: Stage,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_len: usize,
        src_len: usize,
        members: usize,
    ) -> Result<(), OperationError> {
        admit_tree_transform_members_overwrite_raw::<D, C>(
            &mut self.workspaces[stage as usize],
            structure,
            dst_structure,
            src_structure,
            dst_len,
            src_len,
            members,
        )
    }

    fn transform_members(
        &mut self,
        engine: &mut dyn Engine,
        stage: Stage,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst: &mut [D],
        src: &[D],
        members: usize,
        destination_scales: &[(usize, C)],
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError> {
        tree_transform_members_raw(
            engine,
            &mut crate::StridedHostKernelAdapter::default(),
            self.backend.dense_mut(),
            &mut self.workspaces[stage as usize],
            structure,
            dst_structure,
            src_structure,
            dst,
            src,
            members,
            destination_scales,
            alpha,
            beta,
        )
    }

    fn stacked_replay(
        &mut self,
        plan: &Arc<FusionBlockContractPlan<C>>,
        members: usize,
    ) -> Result<StackedDirectReplay<C>, OperationError> {
        StackedDirectReplay::new_signed(Arc::clone(plan), members)
    }

    fn stacked_core<G: Rank2Gemm<D>>(
        &mut self,
        engine: &mut dyn Engine,
        replay: &StackedDirectReplay<C>,
        gemm: &mut G,
        dst: &mut [D],
        left: &[D],
        right: &[D],
        scale_inactive: bool,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError> {
        let members = replay.members();
        let [dst_len, left_len, right_len] = replay.member_lens();
        let (left, right) = (ReadSlice(left), ReadSlice(right));
        let left = StackedStorageView::new::<D>(&left, left_len, members, left_len)?;
        let right = StackedStorageView::new::<D>(&right, right_len, members, right_len)?;
        let mut dst = WriteSlice(dst);
        let mut dst = StackedStorageViewMut::new::<D>(&mut dst, dst_len, members, dst_len)?;
        replay.execute_signed_host(
            engine,
            gemm,
            &mut dst,
            &left,
            &right,
            scale_inactive,
            alpha,
            beta,
        )
    }
}

struct ReadSlice<'a, D>(&'a [D]);
struct WriteSlice<'a, D>(&'a mut [D]);

impl<D> TensorStorage<D> for ReadSlice<'_, D> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn placement(&self) -> Placement {
        Placement::Host
    }
}
impl<D> symtn_core::HostReadableStorage<D> for ReadSlice<'_, D> {
    fn as_slice(&self) -> &[D] {
        self.0
    }
}
impl<D> TensorStorage<D> for WriteSlice<'_, D> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn placement(&self) -> Placement {
        Placement::Host
    }
}
impl<D> symtn_core::HostReadableStorage<D> for WriteSlice<'_, D> {
    fn as_slice(&self) -> &[D] {
        self.0
    }
}
impl<D> symtn_core::HostWritableStorage<D> for WriteSlice<'_, D> {
    fn as_mut_slice(&mut self) -> &mut [D] {
        self.0
    }
}

/// The Host scratch one route replay writes: owned source copies, the core
/// destination of a non-identity output, and the core replay the last
/// `B > 1` call used, which an equal replay reuses. Nothing proves the
/// core destination's inactive blocks zero, so the core writes them on every
/// call.
pub(super) struct HostRouteScratch<'a, D, C> {
    pub(super) lhs: &'a mut HostScratchBuffer<D>,
    pub(super) rhs: &'a mut HostScratchBuffer<D>,
    pub(super) core_dst: &'a mut HostScratchBuffer<D>,
    pub(super) stacked: &'a mut Option<StackedDirectReplay<C>>,
}

/// Makes the initialized prefix `[..len]` available: kept as is when it is
/// long enough (never shrunk, never cleared), otherwise replaced by `len`
/// allocator zeros. Every reader first runs a replay that writes the `[..len]`
/// prefix it reads, so stale contents are never observed.
///
/// Returns whether the buffer is new, all zeros in pages nothing has written.
/// The replay that makes it writes the whole prefix, so the pages of a kept
/// buffer are present, also for a shorter prefix.
///
/// Why not `resize_filled`: growing in place copies old contents nothing
/// reads and writes the new tail with an element loop, and shrinking makes a
/// later regrowth refill the tail. Why the initialized length rather than the
/// capacity: a reused buffer may hold spare capacity past its length.
pub(super) fn prepare<D: crate::ZeroBytes>(buffer: &mut HostScratchBuffer<D>, len: usize) -> bool {
    let grow = buffer.len() < len;
    if grow {
        *buffer = HostScratchBuffer::zeroed(len);
    }
    grow
}

fn member_len<D>(structure: &Arc<BlockStructure>, members: usize) -> Result<usize, OperationError> {
    host_stack_len::<D>(structure.required_len(), members)
}

/// `members` stacked buffers of `len` elements each.
pub(super) fn stack_len(len: usize, members: usize) -> Result<usize, OperationError> {
    len.checked_mul(members)
        .ok_or(OperationError::ElementCountOverflow)
}

/// [`stack_len`] for a host allocation of `D`, which also bounds the bytes.
fn host_stack_len<D>(len: usize, members: usize) -> Result<usize, OperationError> {
    let total = stack_len(len, members)?;
    core::alloc::Layout::array::<D>(total).map_err(|_| OperationError::ElementCountOverflow)?;
    Ok(total)
}

fn exact_len(actual: usize, expected: usize) -> Result<(), OperationError> {
    if actual == expected {
        Ok(())
    } else {
        Err(OperationError::ElementCountMismatch { expected, actual })
    }
}

/// `overwrite` one stage: `dst = T(src)`, the move writing destination block
/// `b` scaled by `θ_b` from `destination_scales`.
#[allow(clippy::too_many_arguments)]
fn overwrite_stage<S, D, C>(
    engine: &mut dyn Engine,
    stage: &mut S,
    slot: Stage,
    structure: &TreeTransformStructure<C>,
    dst_structure: &Arc<BlockStructure>,
    src_structure: &Arc<BlockStructure>,
    dst: &mut [D],
    src: &[D],
    members: usize,
    destination_scales: &[(usize, C)],
) -> Result<(), OperationError>
where
    S: HostTreeStage<D, C>,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: Copy,
{
    if members != 1 {
        return stage.transform_members(
            engine,
            slot,
            structure,
            dst_structure,
            src_structure,
            dst,
            src,
            members,
            destination_scales,
            D::one(),
            D::zero(),
        );
    }
    let (backend, workspace) = stage.ordinary(slot);
    backend.tree_transform_structure_overwrite_into_raw(
        engine,
        workspace,
        structure,
        dst_structure,
        src_structure,
        dst,
        src,
        D::one(),
        destination_scales,
    )
}

/// An owned source copy: the transform writing a core operand from the
/// caller's payload (TensorKit `blas_contract!`'s `copyA`/`copyB`).
pub(super) struct SourceStage<'r, C> {
    pub(super) transform: &'r TreeTransformStructure<C>,
    /// The structure the transform writes: the core operand's for a whole
    /// route, its part's for a device part.
    pub(super) structure: &'r Arc<BlockStructure>,
    pub(super) payload_structure: &'r Arc<BlockStructure>,
    pub(super) scales: &'r [(usize, C)],
}

/// The stage sequence of one route, read from its resolution: which
/// operands are copied, the core plan and operand order, and the output
/// transform out of the scratch core destination, if any.
pub(super) struct RouteView<'r, C> {
    /// The structures the core GEMMs read for the physical lhs and rhs.
    pub(super) lhs_core: &'r Arc<BlockStructure>,
    pub(super) rhs_core: &'r Arc<BlockStructure>,
    /// `None`: the core reads the caller's payload in place.
    pub(super) lhs_source: Option<SourceStage<'r, C>>,
    pub(super) rhs_source: Option<SourceStage<'r, C>>,
    /// The core's left operand is the physical rhs.
    swapped: bool,
    pub(super) plan: &'r Arc<FusionBlockContractPlan<C>>,
    /// `(output transform, core-destination structure)`; `None` when the
    /// core writes the caller's destination.
    pub(super) output: Option<(&'r TreeTransformStructure<C>, &'r Arc<BlockStructure>)>,
    /// The destination's codomain rank, read only with `output`.
    output_nout: usize,
    /// [`ContractRoute::output_alpha`], read by every executor.
    pub(super) output_alpha: bool,
    /// A device part's own destination and core-plan structures, in place of
    /// the caller's destination structure: `(output destination, the
    /// structure the core plan is bound to)`. `None` for a whole route.
    pub(super) part_structures: Option<(&'r Arc<BlockStructure>, &'r Arc<BlockStructure>)>,
}

impl<'r, C: DenseBlockScalar> RouteView<'r, C> {
    fn dynamic_tree(artifact: &'r DynamicTreeExecutionArtifact<C>) -> Self {
        let [lhs_scales, rhs_scales] = artifact.stage_scales();
        let source = |entry: &'r DynamicFusionTransformedSourceEntry<C>,
                      borrowed: bool,
                      scales: &'r [(usize, C)]| {
            // A copied source always has its transformer (checked when the
            // artifact is assembled).
            entry
                .transform_structure
                .as_ref()
                .filter(|_| !borrowed)
                .map(|transform| SourceStage {
                    transform,
                    structure: entry.space.structure(),
                    payload_structure: &entry.replay_structure,
                    scales,
                })
        };
        Self {
            lhs_core: artifact.core_source_structure(true),
            rhs_core: artifact.core_source_structure(false),
            lhs_source: source(&artifact.lhs_transform, artifact.lhs_borrowed, lhs_scales),
            rhs_source: source(&artifact.rhs_transform, artifact.rhs_borrowed, rhs_scales),
            swapped: artifact.core_order(false, true).0,
            plan: &artifact.block_plan,
            output: artifact
                .core_dst
                .as_ref()
                .map(|entry| (&entry.output_transform_structure, entry.space.structure())),
            output_nout: artifact
                .core_dst
                .as_ref()
                .map_or(0, |entry| entry.output_nout),
            output_alpha: false,
            part_structures: None,
        }
    }

    pub(super) fn of(
        route: &'r ContractRoute<C>,
        lhs: &'r Arc<BlockStructure>,
        rhs: &'r Arc<BlockStructure>,
    ) -> Self {
        let direct = |plan, swapped, output, output_nout| Self {
            lhs_core: lhs,
            rhs_core: rhs,
            lhs_source: None,
            rhs_source: None,
            swapped,
            plan,
            output,
            output_nout,
            output_alpha: route.output_alpha(),
            part_structures: None,
        };
        match route {
            ContractRoute::Core { plan, swapped } => direct(plan, *swapped, None, 0),
            ContractRoute::CopyC(copy) => direct(
                &copy.core,
                copy.swapped,
                Some((&copy.transform, &copy.temporary)),
                copy.nout,
            ),
            ContractRoute::DynamicTree(artifact) => Self::dynamic_tree(artifact),
            ContractRoute::Part(part) => {
                let source = |source: &'r Option<PartSource<C>>| {
                    source.as_ref().map(|source| {
                        let transform = source.subset.transform();
                        SourceStage {
                            transform,
                            structure: transform.dst_structure(),
                            payload_structure: transform.src_structure(),
                            scales: &source.scales,
                        }
                    })
                };
                let output = part.output.as_ref();
                let transform = output.map(|output| output.subset.transform());
                Self {
                    lhs_core: &part.lhs_core,
                    rhs_core: &part.rhs_core,
                    lhs_source: source(&part.lhs_source),
                    rhs_source: source(&part.rhs_source),
                    swapped: part.swapped,
                    plan: &part.plan,
                    output: transform.map(|transform| (transform, transform.src_structure())),
                    output_nout: output.map_or(0, |output| output.nout),
                    output_alpha: route.output_alpha(),
                    part_structures: output
                        .zip(transform)
                        .map(|(output, transform)| (transform.dst_structure(), &output.core)),
                }
            }
        }
    }
}

impl<C> RouteView<'_, C> {
    #[inline]
    pub(super) fn core_order<T>(&self, lhs: T, rhs: T) -> (T, T) {
        if self.swapped {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        }
    }

    /// One member's buffer lengths `[core destination, lhs, rhs]` (caller
    /// order), read from the plan: a device part's buffers are its parts,
    /// not its identity structures.
    pub(super) fn core_lens(&self) -> [usize; 3] {
        let [dst, left, right] = self.plan.member_lens();
        let (lhs, rhs) = self.core_order(left, right);
        [dst, lhs, rhs]
    }
}

/// Replays one route over `members` member-major stacks:
/// `dst = alpha * contract(lhs, rhs) + init(dst)` per member, as TensorKit
/// `blas_contract!` orders it — copy (and twist) the sources, `mul!` into
/// the destination or a temporary, `tensoradd!` the temporary into the
/// destination.
///
/// `B > 1` checks every structure, length and transform before the first
/// write. At `B = 1` each stage
/// validates its inputs before its first write and only the last stage writes
/// `dst`, so a validation error leaves `dst` unchanged at every `B`.
///
/// Beta rides the stage that writes `dst`: the core for Core and an identity
/// output, else the output transform. Alpha rides as
/// [`ContractRoute::output_alpha`] says.
#[allow(clippy::too_many_arguments)]
fn execute_route_view<S, G, D, C>(
    engine: &mut dyn Engine,
    stage: &mut S,
    gemm: &mut G,
    fusion_block_workspace: &mut FusionBlockContractWorkspace,
    scratch: HostRouteScratch<'_, D, C>,
    route: RouteView<'_, C>,
    (dst_structure, destination): (&Arc<BlockStructure>, StageDestination<'_, S, D, C>),
    lhs_data: &[D],
    rhs_data: &[D],
    members: usize,
    alpha: D,
) -> Result<(), OperationError>
where
    S: HostTreeStage<D, C>,
    G: Rank2Gemm<D>,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
{
    let (mut dst_data, mut owned, init) = match destination {
        RouteDestination::Into(data, init) => (Some(data), None, init),
        RouteDestination::Owned {
            output,
            overwrite,
            zeroed,
        } => {
            if members != 1 {
                return Err(EAGER_IS_ONE_MEMBER);
            }
            (
                None,
                Some((output, overwrite, zeroed)),
                ContractDestinationInit::Zeroed,
            )
        }
    };
    let HostRouteScratch {
        lhs: lhs_scratch,
        rhs: rhs_scratch,
        core_dst,
        stacked,
    } = scratch;
    let (lhs_core, rhs_core) = (route.lhs_core, route.rhs_core);
    let dst_structure = route.part_structures.map_or(dst_structure, |(dst, _)| dst);
    let core_dst_structure = route
        .output
        .map_or(dst_structure, |(_, structure)| structure);
    // A part's core plan keeps its parent's structures; its buffers are parts.
    let plan_dst_structure = route
        .part_structures
        .map_or(core_dst_structure, |(_, core)| core);
    let plan = route.plan;
    let [core_dst_len, lhs_core_len, rhs_core_len] = route.core_lens();
    let core_dst_len = host_stack_len::<D>(core_dst_len, members)?;
    let lhs_core_len = host_stack_len::<D>(lhs_core_len, members)?;
    let rhs_core_len = host_stack_len::<D>(rhs_core_len, members)?;
    let (core_alpha, output_alpha) = if route.output_alpha {
        (D::one(), alpha)
    } else {
        (alpha, D::one())
    };

    if members != 1 {
        let dst_len = member_len::<D>(dst_structure, members)?;
        for (source, core, data) in [
            (&route.lhs_source, lhs_core, lhs_data),
            (&route.rhs_source, rhs_core, rhs_data),
        ] {
            let payload = source
                .as_ref()
                .map_or(core, |source| source.payload_structure);
            exact_len(data.len(), member_len::<D>(payload, members)?)?;
        }
        exact_len(dst_data.as_deref().map_or(0, <[D]>::len), dst_len)?;
        let replay = match stacked.take() {
            Some(replay) if replay.members() == members && Arc::ptr_eq(replay.plan(), plan) => {
                replay
            }
            _ => stage.stacked_replay(plan, members)?,
        };
        let replay = stacked.insert(replay);
        let (left_structure, right_structure) = route.core_order(lhs_core, rhs_core);
        // The stacked lengths above are the plan's own, so the structures
        // are the remaining check.
        replay.plan().validate_replay_structures(
            plan_dst_structure,
            left_structure,
            right_structure,
        )?;
        for (slot, source, core_len, data_len) in [
            (Stage::Lhs, &route.lhs_source, lhs_core_len, lhs_data.len()),
            (Stage::Rhs, &route.rhs_source, rhs_core_len, rhs_data.len()),
        ] {
            if let Some(source) = source {
                stage.admit_members(
                    slot,
                    source.transform,
                    source.structure,
                    source.payload_structure,
                    core_len,
                    data_len,
                    members,
                )?;
            }
        }
        if let Some((transform, _)) = route.output {
            stage.admit_members(
                Stage::Output,
                transform,
                dst_structure,
                core_dst_structure,
                dst_len,
                core_dst_len,
                members,
            )?;
        }
    }

    if route.lhs_source.is_some() {
        prepare(lhs_scratch, lhs_core_len);
    }
    if route.rhs_source.is_some() {
        prepare(rhs_scratch, rhs_core_len);
    }
    // A kept core destination's inactive blocks hold an earlier call's
    // values, so the core writes them.
    let new_core_dst = route.output.is_some() && prepare(core_dst, core_dst_len);
    let core_init = if route.output.is_none() {
        init
    } else if new_core_dst && members == 1 {
        ContractDestinationInit::Zeroed
    } else {
        ContractDestinationInit::Axpby(D::zero())
    };

    if let Some(source) = &route.lhs_source {
        overwrite_stage(
            engine,
            stage,
            Stage::Lhs,
            source.transform,
            source.structure,
            source.payload_structure,
            &mut lhs_scratch.as_mut_slice()[..lhs_core_len],
            lhs_data,
            members,
            source.scales,
        )?;
    }
    if let Some(source) = &route.rhs_source {
        overwrite_stage(
            engine,
            stage,
            Stage::Rhs,
            source.transform,
            source.structure,
            source.payload_structure,
            &mut rhs_scratch.as_mut_slice()[..rhs_core_len],
            rhs_data,
            members,
            source.scales,
        )?;
    }

    let physical_lhs = if route.lhs_source.is_some() {
        &lhs_scratch.as_slice()[..lhs_core_len]
    } else {
        lhs_data
    };
    let physical_rhs = if route.rhs_source.is_some() {
        &rhs_scratch.as_slice()[..rhs_core_len]
    } else {
        rhs_data
    };
    let (left, right) = route.core_order(physical_lhs, physical_rhs);
    let (left_structure, right_structure) = route.core_order(lhs_core, rhs_core);
    // `None`: the core writes a fresh owned output.
    let core_out = if route.output.is_some() {
        Some(&mut core_dst.as_mut_slice()[..core_dst_len])
    } else {
        dst_data.as_deref_mut()
    };
    if members == 1 {
        let mut kernels = crate::StridedHostKernelAdapter::default();
        let Some(core_out) = core_out else {
            let (output, _, _) = owned.as_mut().ok_or(OperationError::InvalidArgument {
                message: "contraction route has no destination",
            })?;
            #[cfg(test)]
            crate::probe::hit(crate::probe::Event::OwnedCoreReplay);
            **output = plan.execute_owned(
                engine,
                gemm,
                fusion_block_workspace,
                plan_dst_structure,
                left_structure,
                left,
                right_structure,
                right,
                core_alpha,
            )?;
            return Ok(());
        };
        // Why write zeros over zeros: pages left absent here would be made
        // present by the threads of the next call's fill, each clearing a
        // whole huge page.
        if new_core_dst {
            plan.zero_inactive_blocks(&mut kernels, core_out)?;
        }
        match core_init {
            ContractDestinationInit::Zeroed => plan.execute_raw_zeroed(
                engine,
                &mut kernels,
                gemm,
                plan_dst_structure,
                core_out,
                left_structure,
                left,
                right_structure,
                right,
                core_alpha,
            ),
            ContractDestinationInit::Axpby(beta) => plan.execute_raw(
                engine,
                &mut kernels,
                gemm,
                plan_dst_structure,
                core_out,
                left_structure,
                left,
                right_structure,
                right,
                core_alpha,
                beta,
            ),
        }?;
    } else {
        let Some(replay) = stacked else {
            return Err(OperationError::Internal {
                message: "member contraction lost its installed stacked replay",
            });
        };
        let Some(core_out) = core_out else {
            return Err(EAGER_IS_ONE_MEMBER);
        };
        stage.stacked_core(
            engine,
            replay,
            gemm,
            core_out,
            left,
            right,
            matches!(core_init, ContractDestinationInit::Axpby(_)),
            core_alpha,
            core_init.active_beta(),
        )?;
    }

    let Some((transform, _)) = route.output else {
        return Ok(());
    };
    if members != 1 {
        let Some(dst_data) = dst_data else {
            return Err(EAGER_IS_ONE_MEMBER);
        };
        return stage.transform_members(
            engine,
            Stage::Output,
            transform,
            dst_structure,
            core_dst_structure,
            dst_data,
            &core_dst.as_slice()[..core_dst_len],
            members,
            &[],
            output_alpha,
            init.active_beta(),
        );
    }
    let (backend, workspace) = stage.ordinary(Stage::Output);
    let source = &core_dst.as_slice()[..core_dst_len];
    let mut zeroed_output = None;
    let dst_data = match (dst_data, owned.as_mut()) {
        (Some(data), _) => data,
        (None, Some((output, overwrite, zeroed))) => {
            if let Some(data) = overwrite(
                backend,
                engine,
                workspace,
                transform,
                dst_structure,
                core_dst_structure,
                route.output_nout,
                source,
                output_alpha,
            )? {
                #[cfg(test)]
                crate::probe::hit(crate::probe::Event::OwnedOutputOverwrite);
                **output = data;
                return Ok(());
            }
            // No overwrite proof (padding, non-tiling coupled regions): the
            // transform overwrites an allocator-zeroed payload, which
            // covers what no block writes.
            #[cfg(test)]
            crate::probe::hit(crate::probe::Event::OwnedOutputZeroedFallback);
            zeroed_output.insert(zeroed(member_len::<D>(dst_structure, 1)?))
        }
        (None, None) => {
            return Err(OperationError::InvalidArgument {
                message: "contraction route has no destination",
            })
        }
    };
    let written = match init {
        ContractDestinationInit::Zeroed => backend.tree_transform_structure_overwrite_into_raw(
            engine,
            workspace,
            transform,
            dst_structure,
            core_dst_structure,
            dst_data,
            source,
            output_alpha,
            &[],
        ),
        ContractDestinationInit::Axpby(beta) => backend.tree_transform_structure_into_raw(
            engine,
            workspace,
            transform,
            dst_structure,
            core_dst_structure,
            dst_data,
            source,
            output_alpha,
            beta,
        ),
    };
    written?;
    if let (Some((output, _, _)), Some(data)) = (owned, zeroed_output) {
        *output = data;
    }
    Ok(())
}

/// Replays `resolution` through the one stage sequence of every route; the
/// physical operands' structures are read only by a route whose core reads
/// the caller's payload in place.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_route_host<S, G, D, C>(
    engine: &mut dyn Engine,
    stage: &mut S,
    gemm: &mut G,
    fusion_block_workspace: &mut FusionBlockContractWorkspace,
    scratch: HostRouteScratch<'_, D, C>,
    resolution: &StorageContractResolution<C>,
    dst: (&Arc<BlockStructure>, StageDestination<'_, S, D, C>),
    (lhs_structure, lhs_data): (&Arc<BlockStructure>, &[D]),
    (rhs_structure, rhs_data): (&Arc<BlockStructure>, &[D]),
    members: usize,
    alpha: D,
) -> Result<(), OperationError>
where
    S: HostTreeStage<D, C>,
    G: Rank2Gemm<D>,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
{
    execute_route_view(
        engine,
        stage,
        gemm,
        fusion_block_workspace,
        scratch,
        RouteView::of(&resolution.route, lhs_structure, rhs_structure),
        dst,
        lhs_data,
        rhs_data,
        members,
        alpha,
    )
}

/// [`execute_route_host`] of one `DynamicTree` artifact, whose sources are
/// read through its own core structures.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_dynamic_tree_route_host<S, G, D, C>(
    engine: &mut dyn Engine,
    stage: &mut S,
    gemm: &mut G,
    fusion_block_workspace: &mut FusionBlockContractWorkspace,
    scratch: HostRouteScratch<'_, D, C>,
    artifact: &DynamicTreeExecutionArtifact<C>,
    dst: (&Arc<BlockStructure>, &mut [D]),
    lhs_data: &[D],
    rhs_data: &[D],
    members: usize,
    alpha: D,
    init: ContractDestinationInit<D>,
) -> Result<(), OperationError>
where
    S: HostTreeStage<D, C>,
    G: Rank2Gemm<D>,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C>,
    C: DenseBlockScalar,
{
    execute_route_view(
        engine,
        stage,
        gemm,
        fusion_block_workspace,
        scratch,
        RouteView::dynamic_tree(artifact),
        (dst.0, RouteDestination::Into(dst.1, init)),
        lhs_data,
        rhs_data,
        members,
        alpha,
    )
}

/// A test's own stage workspaces and route scratch, which a lane holds in
/// production.
#[cfg(test)]
pub(crate) type MemberScratch<D> = (
    [TreeTransformWorkspace<D>; 3],
    super::scratch::DynamicFusionScratchWorkspace<D>,
);

/// The member replay of one DynamicTree artifact (a test seam).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_dynamic_tree_execution_artifact_members_host<E, EC, D>(
    engine: &mut dyn Engine,
    tree_backend: &mut DenseTreeTransformOperations<E>,
    contract_backend: &mut DenseTreeTransformOperations<EC>,
    contract_workspace: &mut super::backend::TensorContractWorkspace<D>,
    fusion_block_workspace: &mut FusionBlockContractWorkspace,
    artifact: &DynamicTreeExecutionArtifact<f64>,
    dst_structure: &Arc<BlockStructure>,
    (workspaces, scratch): &mut MemberScratch<D>,
    dst: &mut [D],
    lhs: &[D],
    rhs: &[D],
    members: usize,
) -> Result<(), OperationError>
where
    E: DenseExecutor,
    EC: DenseExecutor,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<f64>,
{
    execute_dynamic_tree_route_host(
        engine,
        &mut MemberTreeStage {
            backend: tree_backend,
            workspaces,
        },
        &mut super::fusion_block::BackendRank2Gemm::<_, _, f64>::new(
            contract_backend,
            contract_workspace,
        ),
        fusion_block_workspace,
        scratch.route_scratch(),
        artifact,
        (dst_structure, dst),
        lhs,
        rhs,
        members,
        D::one(),
        ContractDestinationInit::Axpby(D::zero()),
    )
}
