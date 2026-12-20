//! Eager contraction route compilation.
//!
//! Ordinary multiplicity-free contractions keep the resolved route in the
//! completed-transformer cache, derived from the entries it is assembled
//! from, so a warm call is one lookup (`tree_transform::cache::contract_route`);
//! compositions, planar and checked Generic requests resolve per operation,
//! as TensorKit and QSpace do. Explicit prepared handles own the returned
//! [`StorageContractResolution`] for lookup-free replay.

#[cfg(test)]
use crate::su2::su2_rule;
use std::cmp::Ordering;
use std::sync::Arc;

use symtn_core::{
    BlockStructure, FusionTreeHomSpace, FusionTreePairOrientation, MultiplicityFreeRigidSymbols,
    OrientedFusionTreeHomSpace,
};

use crate::mode::PlanningAlgebra;
use crate::{DenseBlockScalar, OperationError};
use symtn_operations::axis::{OutputAxisOrder, TensorContractSpec};
use symtn_operations::fusion_replay::FusionBlockContractPlan;
use symtn_operations::{TreeTransformStructure, TreeTransformSubset};

use super::context::PlanTarget;
use super::dynamic_space::{DynamicFusionMapSpace, FusionOperand};
use super::fusion::{
    contracted_axis_order_candidates, contracted_legs_twist,
    min_dynamic_tree_materialized_elements, FusionContractOrientation, CACHED_ORIENTATIONS,
};
use super::fusion_block::{
    compile_fusion_block_contract_plan_core_geometry, try_compile_oriented_canonical_core_plan,
    try_compile_scaled_canonical_core_plan, CoreContractPreflight, ValidatedCoreContract,
};

/// Host-compiled, owned route of one contraction, replayed by Host eager,
/// device and `ContractPlan` execution alike: everything categorical — route
/// choice, orientation and axis order, source/output transform structures,
/// borrow decisions, core plan and twist classification — is decided here, on
/// the host; a storage executor only replays it.
///
/// Created by
/// [`TensorContractFusionExecutionContext::plan_contract`](super::TensorContractFusionExecutionContext::plan_contract).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct StorageContractResolution<C = f64> {
    pub(crate) route: ContractRoute<C>,
}

impl<C: DenseBlockScalar> ContractRoute<C> {
    /// The core plan whose GEMMs this route runs.
    pub(crate) fn block_plan(&self) -> &FusionBlockContractPlan<C> {
        match self {
            Self::Core { plan, .. } => plan,
            Self::DynamicTree(artifact) => artifact.block_plan(),
            Self::CopyC(copy) => &copy.core,
            Self::Part(part) => &part.plan,
        }
    }

    /// Where alpha rides, for the Host, CUDA and mixed-residency executors
    /// alike: on the output transform for CopyC, whole or as a device part
    /// with that output folded in (TensorKit `copyC`: `mul!` into the
    /// temporary, then `tensoradd!(C, Cnew, α, β)`); on the core GEMMs for
    /// every other route, a DynamicTree with an output transform included.
    pub(crate) fn output_alpha(&self) -> bool {
        match self {
            Self::CopyC(_) => true,
            Self::Part(part) => part.output.as_ref().is_some_and(|output| output.alpha),
            Self::Core { .. } | Self::DynamicTree(_) => false,
        }
    }
}

/// The one route vocabulary of a multiplicity-free storage contraction,
/// chosen by `plan_contract` (TensorKit 0.17.0 (cfaa073) `contract!` /
/// `blas_contract!`, `tensoroperations.jl:314-447`).
#[derive(Clone, Debug)]
pub(crate) enum ContractRoute<C> {
    /// Canonical fully-direct coupled-sector GEMM batch over the parent
    /// buffers (lazy adjoints as GEMM operand flags, a uniform fermionic twist
    /// as per-job alpha). `swapped` runs the B·A candidate: the plan's left
    /// operand is the caller's rhs (TensorKit's
    /// `blas_contract!(C, B, reverse(pB), A, reverse(pA), pAB′)`).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Core {
        plan: Arc<FusionBlockContractPlan<C>>,
        swapped: bool,
    },
    /// Source tree transforms → fully-direct core GEMM → output transform.
    DynamicTree(Arc<super::dynamic::DynamicTreeExecutionArtifact<C>>),
    /// TensorKit 0.17.0 (cfaa073) `copyC` (`blas_contract!`, `tensoroperations.jl:436-446`):
    /// a zero-copy core into a temporary in its own default output, then one
    /// tree transform into the destination.
    CopyC(CopyCRoute<C>),
    /// One device's share of a planned route
    /// ([`ContractStages::restrict`](super::ContractStages::restrict)): its
    /// restricted source transforms and core, and its output stage when that
    /// reads only this device's core part.
    Part(Box<RoutePart<C>>),
}

/// The stages of a [`ContractRoute::Part`]. The core structures identify
/// the parent plan's operands; the restricted plan reads its part buffers'
/// lengths, not theirs.
#[derive(Clone, Debug)]
pub(crate) struct RoutePart<C> {
    pub(crate) plan: Arc<FusionBlockContractPlan<C>>,
    /// Whether the core's left operand is the caller's rhs.
    pub(crate) swapped: bool,
    /// The structures the parent core reads for the caller's lhs and rhs.
    pub(crate) lhs_core: Arc<BlockStructure>,
    pub(crate) rhs_core: Arc<BlockStructure>,
    /// `None`: the core reads the operand buffer in place.
    pub(crate) lhs_source: Option<PartSource<C>>,
    pub(crate) rhs_source: Option<PartSource<C>>,
    /// `None`: the core writes the caller's buffer.
    pub(crate) output: Option<PartOutput<C>>,
}

/// The output transform of a device part, restricted to read only that
/// device's core part ([`SubsetSource::Part`](symtn_operations::SubsetSource::Part)),
/// which the core writes into the executor's kept scratch.
#[derive(Clone, Debug)]
pub(crate) struct PartOutput<C> {
    pub(crate) subset: Arc<TreeTransformSubset<C>>,
    /// The structure the parent core writes, which the restricted core plan
    /// is bound to; the subset's source is the part of it on this device.
    pub(crate) core: Arc<BlockStructure>,
    /// The destination's codomain rank.
    pub(crate) nout: usize,
    /// The parent route's [`ContractRoute::output_alpha`].
    pub(crate) alpha: bool,
}

/// A copied operand's source transform restricted to one device, and the
/// call's θ list rebased onto its destination part.
#[derive(Clone, Debug)]
pub(crate) struct PartSource<C> {
    pub(crate) subset: Arc<TreeTransformSubset<C>>,
    pub(crate) scales: Box<[(usize, C)]>,
}

/// A device part of a route replays eagerly only: commits, member replays
/// and their admissions take the whole route it was restricted from.
pub(crate) const PART_IS_PLANNED_WHOLE: OperationError = OperationError::Internal {
    message: "a device part of a contraction route has no commit or member replay",
};

/// Which TensorKit operation a planned contraction is, decided before route
/// planning: the axes alone cannot tell them apart, because a fermionic
/// composition and the contraction over the same legs differ by the
/// supertrace twist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ContractKind {
    /// TensorKit 0.17.0 (cfaa073) `tensorcontract!` / `blas_contract!`
    /// (`tensoroperations.jl:383-452`): the candidate walk, the
    /// supertrace twist on dual rhs-contracted legs, then Core, `copyC` and
    /// `DynamicTree`.
    Contract,
    /// TensorKit 0.17.0 (cfaa073) `mul!` (`linalg.jl:330-370`): A's domain against
    /// B's codomain in order and the identity output, with no twist, no
    /// candidate walk and no transform route, so only the canonical Core.
    Compose,
}

/// The planner's first rung: the canonical core over the parent buffers, or
/// what its candidate walk learned for the rest of the planner.
#[doc(hidden)]
pub enum CoreRoute<C> {
    Hit(StorageContractResolution<C>),
    Miss(CoreMiss),
}

#[cfg(test)]
impl<C> CoreRoute<C> {
    pub(crate) fn hit(self) -> Option<StorageContractResolution<C>> {
        match self {
            Self::Hit(resolution) => Some(resolution),
            Self::Miss(_) => None,
        }
    }
}

/// A canonical-core miss of one contraction request: the input of
/// `plan_contract_beyond_core_in` for that same request, carrying whether the
/// requested order had a zero-copy candidate (the core rung then declined
/// it), so the planner walks the requested order once.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct CoreMiss {
    pub(crate) requested_zero_copy: bool,
}

/// The plans of a [`ContractRoute::CopyC`] route: shared plans, held inline
/// (one allocation fewer per planned contraction).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct CopyCRoute<C> {
    /// The core into the temporary, over the caller's operands.
    pub(crate) core: Arc<FusionBlockContractPlan<C>>,
    /// Whether the core's left operand is the caller's rhs.
    pub(crate) swapped: bool,
    pub(crate) temporary: Arc<BlockStructure>,
    /// The temporary's codomain rank.
    pub(crate) temporary_nout: usize,
    /// Permutes the temporary into the destination's order and split.
    pub(crate) transform: TreeTransformStructure<C>,
    /// The destination's codomain rank.
    pub(crate) nout: usize,
}

#[cfg(any(test, feature = "testing"))]
impl<C> CopyCRoute<C> {
    #[doc(hidden)]
    pub fn temporary_structure(&self) -> &Arc<BlockStructure> {
        &self.temporary
    }

    /// Elements of one temporary.
    #[doc(hidden)]
    pub fn temporary_len(&self) -> usize {
        self.temporary.required_len()
    }

    #[doc(hidden)]
    pub fn transform(&self) -> &TreeTransformStructure<C> {
        &self.transform
    }
}

impl<C: DenseBlockScalar> StorageContractResolution<C> {
    /// Conservative charge of a cache that keeps this resolution: the route
    /// and everything it pins, charged in full: core plans with their
    /// structures, the CopyC temporary, spaces, and each transformer's core
    /// with its two structures, every structure with the region memos it
    /// has materialized when the route is published. The structure and
    /// transformer caches may hold the same values; counting them twice
    /// keeps the bound safe when those entries are evicted first.
    ///
    /// Known minor exclusions: a space's lazily derived adjoint HomSpace
    /// memo, region memos materialized after publication, and `Arc`
    /// headers.
    pub(crate) fn charged_bytes(&self) -> usize {
        let pinned = match &self.route {
            ContractRoute::Core { plan, .. } => plan.charged_bytes(),
            ContractRoute::DynamicTree(artifact) => artifact.charged_bytes(),
            ContractRoute::CopyC(copy) => copy
                .core
                .charged_bytes()
                .saturating_add(structure_charge(&copy.temporary))
                .saturating_add(transform_charge(&copy.transform)),
            ContractRoute::Part(part) => {
                core::mem::size_of::<RoutePart<C>>().saturating_add(part.plan.charged_bytes())
            }
        };
        core::mem::size_of::<Self>().saturating_add(pinned)
    }

    /// Whether every transformer this route replays is a resident cache
    /// entry, so a cache keeping the route holds no transformer the cache
    /// itself refused. A device part is never kept.
    pub(crate) fn transformers_cached(&self) -> bool {
        match &self.route {
            ContractRoute::Core { .. } => true,
            ContractRoute::DynamicTree(artifact) => artifact.transformers_cached(),
            ContractRoute::CopyC(copy) => copy.transform.is_cached(),
            ContractRoute::Part(_) => false,
        }
    }

    /// Backend-neutral: a Host resolution never runs a device check, so it
    /// resolves identically with and without the `cuda` feature. Device
    /// replays admit the core's inactive blocks themselves
    /// ([`Self::admit_cuda_inactive_regions`]).
    pub(crate) fn new(route: ContractRoute<C>) -> Self {
        Self { route }
    }

    /// The CUDA admission of the core plan's inactive destination blocks:
    /// each must have a device zero region (unsigned strides and offset).
    /// Run by [`Self::admit_cuda_members`] before device work.
    #[cfg(feature = "cuda")]
    pub(crate) fn admit_cuda_inactive_regions(&self) -> Result<(), OperationError>
    where
        C: Copy + PartialEq + num_traits::One,
    {
        symtn_operations::cuda_transform::CudaMemberZeroRegions::admit(
            self.route.block_plan().inactive_destination_regions(),
        )
    }

    #[cfg(test)]
    /// True when the route needs the fermionic contraction twist of one
    /// materialized operand: some non-empty block of that operand's
    /// transformed source has `θ_b ≠ 1`. Host and device alike fold `θ_b`
    /// into the source-transform move writing block `b`. A twist that falls
    /// only on zero-element blocks scales no data and reports `false`.
    pub(crate) fn requires_source_twist(&self) -> bool {
        match &self.route {
            ContractRoute::Core { .. } | ContractRoute::CopyC(_) => false,
            ContractRoute::DynamicTree(artifact) => artifact.requires_source_twist(),
            ContractRoute::Part(part) => [&part.lhs_source, &part.rhs_source]
                .into_iter()
                .flatten()
                .any(|source| !source.scales.is_empty()),
        }
    }

    /// The core plan's inactive destination blocks when the core GEMMs write
    /// the caller's destination directly (the `Core` route, or an identity
    /// output); `None` when an output transform writes it.
    #[cfg(test)]
    pub(crate) fn direct_destination_inactive_blocks(&self) -> Option<usize> {
        match &self.route {
            ContractRoute::Core { plan, .. } => Some(plan.inactive_destination_regions().len()),
            ContractRoute::Part(part) => part
                .output
                .is_none()
                .then(|| part.plan.inactive_destination_regions().len()),
            ContractRoute::DynamicTree(artifact) => artifact.direct_destination_inactive_blocks(),
            ContractRoute::CopyC(_) => None,
        }
    }

    /// The core plan whose GEMMs this route runs. A `DynamicTree` core is
    /// unit-coefficient: the fermionic twist rides its source transforms.
    /// Member replays state their admission on it once, independent of `B`.
    #[doc(hidden)]
    pub fn core_plan(&self) -> &FusionBlockContractPlan<C> {
        self.route.block_plan()
    }

    /// True when the route runs source/output tree transforms around the core.
    pub fn is_dynamic_tree(&self) -> bool {
        matches!(self.route, ContractRoute::DynamicTree(_))
    }

    /// The core plan whose GEMMs read the caller's operands directly (the
    /// `Core` and `CopyC` routes), and whether the plan's left operand is the
    /// caller's rhs; `None` for a DynamicTree route. Under `CopyC` the core
    /// writes the temporary ([`Self::copy_c`]). Callers state the replay
    /// contract they need on the plan (`require_identity_(signed_)direct_replay`)
    /// or build it (`StackedDirectReplay::new_signed`).
    #[doc(hidden)]
    pub fn direct_core(&self) -> Option<(&Arc<FusionBlockContractPlan<C>>, bool)> {
        match &self.route {
            ContractRoute::Core { plan, swapped } => Some((plan, *swapped)),
            ContractRoute::CopyC(copy) => Some((&copy.core, copy.swapped)),
            ContractRoute::DynamicTree(_) | ContractRoute::Part(_) => None,
        }
    }

    /// The temporary and output transform of a `CopyC` route.
    #[doc(hidden)]
    pub fn copy_c(&self) -> Option<&CopyCRoute<C>> {
        match &self.route {
            ContractRoute::CopyC(copy) => Some(copy),
            ContractRoute::Core { .. } | ContractRoute::DynamicTree(_) | ContractRoute::Part(_) => {
                None
            }
        }
    }

    /// The derived intermediates this route replays over: a `CopyC`
    /// temporary, or a `DynamicTree`'s core sources and core destination.
    ///
    /// # Errors
    ///
    /// `Internal` for a device part, which is never committed: its parent
    /// route was.
    pub(crate) fn derived_structures(
        &self,
    ) -> Result<smallvec::SmallVec<[&Arc<BlockStructure>; 3]>, OperationError> {
        Ok(match &self.route {
            ContractRoute::Core { .. } => smallvec::SmallVec::new(),
            ContractRoute::Part(_) => return Err(PART_IS_PLANNED_WHOLE),
            ContractRoute::CopyC(copy) => smallvec::smallvec![&copy.temporary],
            ContractRoute::DynamicTree(artifact) => {
                let mut structures = smallvec::smallvec![
                    artifact.lhs_transform.space.structure(),
                    artifact.rhs_transform.space.structure()
                ];
                if let Some(core) = &artifact.core_dst {
                    structures.push(core.space.structure());
                }
                structures
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn is_swapped_core(&self) -> bool {
        matches!(self.route, ContractRoute::Core { swapped: true, .. })
    }
}

#[cfg(feature = "cuda")]
impl StorageContractResolution<f64> {
    /// Checks, without a device, that this route has a CUDA member replay.
    ///
    /// Core and CopyC admit exact +1/-1 job coefficients; a DynamicTree core
    /// must be unit, its fermionic twist riding the source moves. Every
    /// transform stage must be unconjugated nonzero Single moves.
    #[doc(hidden)]
    pub fn admit_cuda_members(&self) -> Result<(), OperationError> {
        use symtn_operations::cuda_transform::CudaSingleMemberRegions;
        match &self.route {
            ContractRoute::Core { plan, .. } => {
                plan.require_identity_signed_direct_replay()?;
                self.admit_cuda_inactive_regions()
            }
            ContractRoute::CopyC(copy) => {
                copy.core.require_identity_signed_direct_replay()?;
                CudaSingleMemberRegions::admit(&copy.transform)?;
                self.admit_cuda_inactive_regions()
            }
            ContractRoute::Part(_) => Err(PART_IS_PLANNED_WHOLE),
            ContractRoute::DynamicTree(artifact) => {
                self.admit_cuda_inactive_regions()?;
                artifact.block_plan.require_identity_direct_replay()?;
                let [lhs_scales, rhs_scales] = artifact.stage_scales();
                for (borrowed, transform, scales) in [
                    (artifact.lhs_borrowed, &artifact.lhs_transform, lhs_scales),
                    (artifact.rhs_borrowed, &artifact.rhs_transform, rhs_scales),
                ] {
                    if let (false, Some(structure)) = (borrowed, &transform.transform_structure) {
                        CudaSingleMemberRegions::admit_scaled(structure, scales)?;
                    }
                }
                if let Some(output) = &artifact.core_dst {
                    CudaSingleMemberRegions::admit(&output.output_transform_structure)?;
                }
                Ok(())
            }
        }
    }
}

/// Runs `compile` on the TensorKit `contract!` candidates
/// (`_contract_candidates`: pairs sorted by lhs or by rhs keys, times A·B or
/// B·A) that need no source or output materialization, in TensorKit's tie
/// order m1..m4, and returns the first compiled route.
///
/// A candidate qualifies when, over the *oriented* operand HomSpaces, its
/// core-left operand contracts exactly its domain and its core-right operand
/// exactly its codomain, both in order, and its output is the identity: the
/// core GEMM then reads both parent buffers, a lazy adjoint as a GEMM
/// adjoint flag. This is TensorKit 0.17.1 (f87ca7f) `_contract_memcost == 0` with
/// `has_shared_permute(::AdjointTensorMap)` (`indexmanipulations.jl:282`)
/// delegating to the parent: a lazy adjoint whose permuted index order is its
/// natural adjoint order is free. Unless `twist_consumable`, a candidate
/// whose core-right contracted legs carry the fermionic supertrace twist is
/// excluded, since `blas_contract!` must then copy one operand to twist it.
///
/// Why before the DynamicTree scorer, not inside it: a zero-cost candidate
/// runs on the Core route with no DynamicTree artifact.
/// Every qualifying candidate has cost zero, the global minimum, so taking
/// the first in tie order selects what `select_best_scored_contract_candidate`
/// would under TensorKit's cost; when none compiles, the DynamicTree scorer
/// runs unchanged. The checks here are axis and dual-flag comparisons only;
/// `compile` runs the categorical preflight for a qualifying candidate.
///
/// `candidate_seen` becomes true when some candidate qualifies (passes the
/// geometry checks, and the twist check unless `twist_consumable`): the
/// question the `copyC` decision asks of the requested order, answered by
/// this walk so the planner walks it once. `twist_possible` answers whether
/// the rule's braiding can twist at all (Fermionic), asked once per walk
/// that reaches the candidates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_zero_copy_contract_candidates<'a, T, E>(
    twist_possible: impl FnOnce() -> Result<bool, E>,
    dst_nout: usize,
    lhs: FusionOperand<'a>,
    rhs: FusionOperand<'a>,
    axes: TensorContractSpec<'_>,
    twist_consumable: bool,
    candidate_seen: &mut bool,
    mut compile: impl FnMut(
        FusionOperand<'a>,
        FusionOperand<'a>,
        TensorContractSpec<'_>,
        FusionContractOrientation,
    ) -> Result<Option<T>, E>,
) -> Result<Option<T>, E>
where
    E: From<OperationError>,
{
    #[cfg(test)]
    crate::probe::hit(crate::probe::Event::CandidateWalk);
    let (lhs_axes, rhs_axes) = (axes.lhs_contracting_axes(), axes.rhs_contracting_axes());
    let contracted = lhs_axes.len();
    let (lhs_rank, rhs_rank) = (lhs.storage_space().rank(), rhs.storage_space().rank());
    if contracted != rhs_axes.len() || contracted > lhs_rank || contracted > rhs_rank {
        return Ok(None);
    }
    let lhs_open = lhs_rank - contracted;
    let open = lhs_open + rhs_rank - contracted;
    let output_is = |expected: &mut dyn Iterator<Item = usize>| match axes.output_permutation() {
        OutputAxisOrder::Identity => (0..open).eq(expected),
        OutputAxisOrder::Axes(output) => output.iter().copied().eq(expected),
    };
    // pAB′: B·A writes (rhs open | lhs open).
    let output_ok = [
        output_is(&mut (0..open)),
        output_is(&mut (lhs_open..open).chain(0..lhs_open)),
    ];
    if !output_ok.contains(&true) {
        return Ok(None);
    }
    let fermionic = twist_possible()?;
    let candidates = contracted_axis_order_candidates(lhs_axes, rhs_axes);
    for (orientation, output_ok) in CACHED_ORIENTATIONS.into_iter().zip(output_ok) {
        if !output_ok {
            continue;
        }
        for candidate in &candidates {
            let (core_lhs, core_rhs, core_lhs_axes, core_rhs_axes) = match orientation {
                FusionContractOrientation::LhsRhs => (lhs, rhs, candidate.lhs(), candidate.rhs()),
                FusionContractOrientation::RhsLhs => (rhs, lhs, candidate.rhs(), candidate.lhs()),
            };
            let (left, right) = (core_lhs.oriented_homspace(), core_rhs.oriented_homspace());
            if dst_nout != left.nout()
                || !core_lhs_axes.iter().copied().eq(left.nout()..left.rank())
                || !core_rhs_axes.iter().copied().eq(0..right.nout())
            {
                continue;
            }
            let twisted = contracted_legs_twist(fermionic, right, core_rhs_axes)?;
            if twisted && !twist_consumable {
                continue;
            }
            *candidate_seen = true;
            let core_axes =
                TensorContractSpec::new(core_lhs_axes, core_rhs_axes, OutputAxisOrder::identity());
            if let Some(route) = compile(core_lhs, core_rhs, core_axes, orientation)? {
                return Ok(Some(route));
            }
        }
    }
    Ok(None)
}

/// The canonical core with a uniform fermionic twist as per-job alpha. A
/// twist that varies within one RHS coupled-sector matrix has no per-job
/// alpha: the core declines (`Ok(None)`), so the `DynamicTree` artifact
/// applies it per block.
fn try_compile_scaled_storage_contract_plan<M, R>(
    rule: &R,
    authority: M::SpaceAuthority<'_>,
    validated: &ValidatedCoreContract<'_, R>,
    dst: &DynamicFusionMapSpace,
    lhs: &DynamicFusionMapSpace,
    rhs: &DynamicFusionMapSpace,
    rhs_orientation: FusionTreePairOrientation,
) -> Result<Option<FusionBlockContractPlan<M::Scalar>>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let Some(regions) = rhs
        .structure()
        .coupled_sector_regions(rhs.nout())
        .map_err(OperationError::from_core_preserving_context)?
    else {
        return Ok(None);
    };
    let mut alpha_by_coupled = Vec::with_capacity(regions.len());
    for region in regions.iter() {
        let row_trees = match rhs_orientation {
            FusionTreePairOrientation::Direct => region.row_trees(),
            FusionTreePairOrientation::Adjoint => region.col_trees(),
        };
        let Some(alpha) = M::core_alpha(
            rule,
            authority,
            validated.rhs_homspace(),
            validated.rhs_contracting_axes(),
            row_trees.iter().map(|extent| extent.tree()),
        )?
        else {
            return Ok(None);
        };
        alpha_by_coupled.push((region.coupled(), alpha));
    }
    Ok(try_compile_scaled_canonical_core_plan(
        validated,
        dst,
        lhs,
        rhs,
        &alpha_by_coupled,
    )?)
}

/// Compiles the core plan of one zero-copy candidate from parent spaces and
/// lazy operand orientation: the canonical coupled-region plan, or `None`
/// when the operands' coupled-sector matrices do not line up. A twisted [`ContractKind::Contract`] candidate takes only the
/// canonical scaled plan; a [`ContractKind::Compose`] is never twisted.
#[allow(clippy::type_complexity)]
pub(crate) fn try_compile_oriented_storage_contract_plan<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
    kind: ContractKind,
) -> Result<Option<Arc<FusionBlockContractPlan<M::Scalar>>>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    let PlanTarget {
        rule,
        space: dst,
        authority,
    } = target;
    let preflight = CoreContractPreflight::compile_oriented(
        rule,
        dst.homspace(),
        lhs.oriented_homspace(),
        rhs.oriented_homspace(),
        axes,
    )?;
    let Some(validated) = preflight.validate_core_geometry_in::<M>()? else {
        return Ok(None);
    };
    let twisted = kind == ContractKind::Contract
        && validated_rhs_contract_requires_twist::<M, R>(&validated, authority)?;
    let plan = if twisted {
        try_compile_scaled_storage_contract_plan::<M, R>(
            rule,
            authority,
            &validated,
            dst,
            lhs.storage_space(),
            rhs.storage_space(),
            rhs.orientation(),
        )?
    } else {
        try_compile_oriented_canonical_core_plan(
            &validated,
            dst,
            lhs.storage_space(),
            rhs.storage_space(),
        )?
    };
    Ok(plan.map(Arc::new))
}

/// [`try_compile_oriented_storage_contract_plan`] over every zero-copy
/// TensorKit candidate ([`try_zero_copy_contract_candidates`]); a uniform
/// twist is consumed as per-job alpha, and a nonuniform one declines (the
/// next candidate, or `DynamicTree`, applies — TensorKit's `mul!` takes
/// every candidate, so declining never rejects).
pub(crate) fn try_compile_oriented_storage_contract_candidate_plan<M, R>(
    target: PlanTarget<'_, R, M::SpaceAuthority<'_>>,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    axes: TensorContractSpec<'_>,
    candidate_seen: &mut bool,
) -> Result<Option<ContractRoute<M::Scalar>>, M::Error>
where
    M: PlanningAlgebra<R>,
    M::Scalar: DenseBlockScalar,
{
    try_zero_copy_contract_candidates(
        || M::contract_twist_possible(target.rule, target.authority),
        target.space.nout(),
        lhs,
        rhs,
        axes,
        true,
        candidate_seen,
        |core_lhs, core_rhs, core_axes, orientation| {
            let plan = try_compile_oriented_storage_contract_plan::<M, R>(
                target,
                core_lhs,
                core_rhs,
                core_axes,
                ContractKind::Contract,
            )?;
            Ok(plan.map(|plan| ContractRoute::Core {
                plan,
                swapped: orientation == FusionContractOrientation::RhsLhs,
            }))
        },
    )
}

/// Compiles the coupled block plan of the core operands a
/// [`FusionContractPlan`](crate::contract::fusion::FusionContractPlan) derived from an already validated contraction.
///
/// Why no second [`CoreContractPreflight`]: the plan's source transforms
/// place each operand's open and contracted legs in core order and its core
/// axes are the canonical `(open, contracted) x (contracted, open)` pairing,
/// so the core source and output form hold by construction. The core
/// destination is either derived from these two operands with those core
/// axes or, for an identity output transform, the destination whose
/// contracted HomSpace the plan compile already checked. The contracted leg
/// pairs are the checked pairs in candidate order, and every derived space
/// is bound to `rule`. Re-running the preflight would only repeat those
/// checks on every warm call.
pub(crate) fn compile_derived_core_plan<R>(
    rule: &R,
    dst: &DynamicFusionMapSpace,
    lhs: &DynamicFusionMapSpace,
    rhs: &DynamicFusionMapSpace,
    core_axes: TensorContractSpec<'_>,
) -> Result<Arc<FusionBlockContractPlan<R::Scalar>>, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
    R::Scalar: DenseBlockScalar,
{
    // Debug builds re-check the construction argument above, so an internal
    // inconsistency (a wrong space-cache entry, diverging HomSpace
    // derivations) still fails loudly in tests instead of reaching the block
    // plan.
    #[cfg(debug_assertions)]
    super::fusion_block::debug_assert_core_geometry(rule, dst, lhs, rhs, core_axes);
    #[cfg(not(debug_assertions))]
    let _ = (rule, core_axes);
    compile_fusion_block_contract_plan_core_geometry(dst, lhs, rhs).map(Arc::new)
}

fn validated_rhs_contract_requires_twist<M, R>(
    validated: &ValidatedCoreContract<'_, R>,
    authority: M::SpaceAuthority<'_>,
) -> Result<bool, M::Error>
where
    M: PlanningAlgebra<R>,
{
    Ok(contracted_legs_twist(
        M::contract_twist_possible(validated.rule(), authority)?,
        validated.rhs_homspace(),
        validated.rhs_contracting_axes(),
    )?)
}

/// True when the fermionic supertrace twist can be nontrivial: such
/// contractions take the dynamic route, where the twist is applied during
/// rhs materialization; the core direct-GEMM route stays
/// coefficient-free (TensorKit mul! parity).
pub(crate) fn rhs_contract_homspace_requires_twist<R>(
    rule: &R,
    rhs: &FusionTreeHomSpace,
    axes: TensorContractSpec<'_>,
) -> Result<bool, OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    contracted_legs_twist(
        rule.braiding_style() == symtn_core::BraidingStyleKind::Fermionic,
        OrientedFusionTreeHomSpace::new(rhs, FusionTreePairOrientation::Direct),
        axes.rhs_contracting_axes(),
    )
}

/// The permute a TensorKit 0.17.0 (cfaa073) `copyC` (`blas_contract!`,
/// `tensoroperations.jl:436-446`) applies to its temporary: the temporary is
/// `first·second` in `orientation` with its own default output (`first`'s
/// open axes, then `second`'s), and this operation moves those axes into the
/// caller's `output_axes`, split after `codomain_rank`.
#[doc(hidden)]
pub fn copy_c_output_transform(
    orientation: FusionContractOrientation,
    lhs_rank: usize,
    rhs_rank: usize,
    lhs_contract: &[usize],
    rhs_contract: &[usize],
    output_axes: &[usize],
    codomain_rank: usize,
) -> crate::TreeTransformOperation {
    let lhs_open = lhs_rank - lhs_contract.len();
    let rhs_open = rhs_rank - rhs_contract.len();
    let (lhs_offset, rhs_offset) = match orientation {
        FusionContractOrientation::LhsRhs => (0, 0),
        FusionContractOrientation::RhsLhs => (rhs_open, lhs_open),
    };
    let position = |axis: usize| {
        if axis < lhs_open {
            axis + lhs_offset
        } else {
            axis - rhs_offset
        }
    };
    let (codomain, domain) = output_axes.split_at(codomain_rank);
    crate::TreeTransformOperation::permute(
        codomain.iter().copied().map(position),
        domain.iter().copied().map(position),
    )
}

/// Whether a contraction into `dst`, the destination of the requested
/// `output_axes`, takes TensorKit `blas_contract!`'s `copyC` shape, and in
/// which operand order: the returned order's default-output contraction runs
/// a zero-copy candidate (see [`try_zero_copy_contract_candidates`]) into a
/// temporary, and one permute into `dst` then gives `output_axes`. `LhsRhs`
/// contracts `lhs·rhs`, `RhsLhs` contracts `rhs·lhs`. A lazy adjoint stays a
/// GEMM flag there (`has_shared_permute(::AdjointTensorMap)`).
///
/// The choice is TensorKit 0.17.1 (f87ca7f) `contract!`'s (`tensoroperations.jl:318-357`)
/// under `_contract_memcost` (`:378`): `copyC` costs `dim(C)`, the required
/// length of `dst` (the temporary has the same blocks), and it is taken only
/// when that is no more than the cheapest DynamicTree candidate for the
/// requested order ([`min_dynamic_tree_materialized_elements`], the real
/// selector's scorer). Ties go to the earlier candidate in TensorKit's
/// order: a B·A `copyC` (m3/m4) loses a tie to an A·B DynamicTree candidate
/// (m1/m2) and wins one against a B·A candidate, whose equal cost is then
/// the same output-only copy. A large `C` from small operands therefore
/// keeps the one-call route, which copies the operands instead.
///
/// `None` also when `output_axes` is not a permutation of the open axes,
/// when it is already zero-copy, or when no candidate is: the one-call
/// route then applies and keeps its errors.
/// Candidate checks are axis and dual-flag comparisons, with the fermionic
/// twist declined as on the Host Core route.
///
/// The requested-order question is optionally answered (`requested_zero_copy`: the `candidate_seen`
/// of the planner's core walk over the requested order, which therefore runs
/// once) and the twist rule of the core the temporary will run.
///
/// `twist_possible` answers whether the rule can twist at all, `twist`
/// whether given core-right contracted legs carry the twist (both read
/// where the walk and the scorer ask, as their rule reads were).
///
/// `twist_consumable`: the planner's core carries a twist uniform per RHS
/// coupled sector as per-job alpha, so a twisted default order is
/// still a zero-copy temporary for it (a nonuniform one makes the
/// temporary's core decline, and `DynamicTree` applies). TensorKit 0.17.0 (cfaa073)
/// `blas_contract!` instead copies an operand to twist it
/// (`tensoroperations.jl:399-429`), which `false` keeps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_c_order<E>(
    twist_possible: impl Fn() -> Result<bool, E> + Copy,
    twist: impl Fn(&FusionTreeHomSpace, &[usize]) -> Result<bool, E> + Copy,
    canonical: &dyn Fn(&DynamicFusionMapSpace) -> Result<bool, E>,
    dst: &DynamicFusionMapSpace,
    lhs: FusionOperand<'_>,
    rhs: FusionOperand<'_>,
    lhs_axes: &[usize],
    rhs_axes: &[usize],
    output_axes: &[usize],
    requested_zero_copy: Option<bool>,
    twist_consumable: bool,
) -> Option<FusionContractOrientation>
where
    E: From<OperationError>,
{
    let lhs_open = lhs.storage_space().rank().checked_sub(lhs_axes.len())?;
    let rhs_open = rhs.storage_space().rank().checked_sub(rhs_axes.len())?;
    let open = lhs_open + rhs_open;
    if output_axes.len() != open || !(0..open).all(|axis| output_axes.contains(&axis)) {
        return None;
    }
    let zero_copy = |lhs, rhs, lhs_axes, rhs_axes, output, dst_nout| {
        matches!(
            try_zero_copy_contract_candidates(
                twist_possible,
                dst_nout,
                lhs,
                rhs,
                TensorContractSpec::new(lhs_axes, rhs_axes, output),
                twist_consumable,
                &mut false,
                |_, _, _, _| Ok(Some(())),
            ),
            Ok(Some(()))
        )
    };
    let requested = OutputAxisOrder::from_axes(output_axes);
    // The requested split is `dst`'s; only the temporaries below use the
    // default one.
    if requested_zero_copy
        .unwrap_or_else(|| zero_copy(lhs, rhs, lhs_axes, rhs_axes, requested, dst.nout()))
    {
        return None;
    }
    let identity = OutputAxisOrder::identity();
    let order = if zero_copy(lhs, rhs, lhs_axes, rhs_axes, identity, lhs_open) {
        FusionContractOrientation::LhsRhs
    } else if zero_copy(rhs, lhs, rhs_axes, lhs_axes, identity, rhs_open) {
        FusionContractOrientation::RhsLhs
    } else {
        return None;
    };
    let output_len = dst.required_len();
    let dynamic = |orientation| {
        min_dynamic_tree_materialized_elements(
            twist,
            canonical,
            dst,
            lhs,
            rhs,
            TensorContractSpec::new(lhs_axes, rhs_axes, requested),
            &[orientation],
        )
        .ok()
    };
    let scored = || -> Option<bool> {
        let (a_b, b_a) = (
            dynamic(FusionContractOrientation::LhsRhs)?,
            dynamic(FusionContractOrientation::RhsLhs)?,
        );
        Some(match order {
            FusionContractOrientation::LhsRhs => output_len <= a_b.min(b_a),
            FusionContractOrientation::RhsLhs => output_len < a_b && output_len <= b_a,
        })
    };
    // Why not always score: a DynamicTree candidate that copies nothing is a
    // zero-copy candidate for `output_axes` (the same axis, borrowability and
    // twist conditions), which returned `None` above, so every candidate
    // copies an operand (at least `operand_len`) or the output
    // (`output_len`). Under `RhsLhs` no A·B candidate borrows both operands
    // either, or the `LhsRhs` walk would have found it, so every A·B
    // candidate costs at least `operand_len`, plus `output_len` unless
    // `output_axes` is the identity (its only output-free order). Only an
    // `RhsLhs` tie of the two lengths with an identity (or empty) output
    // needs scores, and only the A·B ones: the B·A ones are then at least
    // `output_len`.
    let operand_len = lhs
        .storage_space()
        .required_len()
        .min(rhs.storage_space().required_len());
    let identity_output = output_axes.iter().copied().eq(0..open) && dst.nout() == lhs_open;
    let copy_c = match (order, output_len.cmp(&operand_len)) {
        (FusionContractOrientation::LhsRhs, Ordering::Less | Ordering::Equal)
        | (FusionContractOrientation::RhsLhs, Ordering::Less) => Some(true),
        (FusionContractOrientation::RhsLhs, Ordering::Equal)
            if output_len > 0 && !identity_output =>
        {
            Some(true)
        }
        (FusionContractOrientation::RhsLhs, Ordering::Equal) => {
            Some(dynamic(FusionContractOrientation::LhsRhs).is_some_and(|a_b| output_len < a_b))
        }
        _ => None,
    };
    debug_assert!(
        copy_c.is_none() || copy_c == Some(scored() == Some(true)),
        "copyC shortcut disagrees with full candidate scoring"
    );
    copy_c.or_else(scored).unwrap_or(false).then_some(order)
}

/// Whether the core-right contracted legs `rhs_contracting_axes` of
/// `homspace` carry the fermionic supertrace twist of TensorKit 0.17.0 (cfaa073)
/// `blas_contract!` (`tensoroperations.jl:398-410`) in mode `M`: the rule
/// can twist and one of them is dual.
pub(crate) fn contract_axes_require_twist<M, R>(
    rule: &R,
    authority: M::SpaceAuthority<'_>,
    homspace: &FusionTreeHomSpace,
    rhs_contracting_axes: &[usize],
) -> Result<bool, M::Error>
where
    M: PlanningAlgebra<R>,
{
    Ok(contracted_legs_twist(
        M::contract_twist_possible(rule, authority)?,
        OrientedFusionTreeHomSpace::new(homspace, FusionTreePairOrientation::Direct),
        rhs_contracting_axes,
    )?)
}

#[cfg(test)]
mod tests;

/// A transformer's charge in full: its replay core and both structures.
pub(crate) fn transform_charge<C>(transform: &TreeTransformStructure<C>) -> usize {
    transform
        .replay_core()
        .charged_bytes()
        .saturating_add(structure_charge(transform.dst_structure()))
        .saturating_add(structure_charge(transform.src_structure()))
}

/// A pinned structure's charge: its layout and its materialized region
/// memos.
pub(crate) fn structure_charge(structure: &BlockStructure) -> usize {
    structure
        .charged_retained_bytes()
        .saturating_add(structure.materialized_region_bytes() as usize)
}

/// A space's charge in full: the value, its HomSpace and its structure.
pub(crate) fn space_charge(space: &DynamicFusionMapSpace) -> usize {
    core::mem::size_of::<DynamicFusionMapSpace>()
        .saturating_add(space.homspace().charged_retained_bytes())
        .saturating_add(structure_charge(space.structure()))
}
