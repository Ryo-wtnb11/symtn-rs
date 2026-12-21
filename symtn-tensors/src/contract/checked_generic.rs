use std::sync::Arc;
use symtn_dense::Engine;

use num_traits::Zero;
use symtn_core::{
    BlockStructure, BraidingStyleKind, CheckedGenericAdmissionMode, CheckedGenericFusion,
    CheckedGenericPivotal, CheckedGenericRigidSymbols, CoreError, FusionTreeHomSpace,
    PermutedMemoTicket, SectorId, StructurallyValidatedFusionTreeSubset,
};
#[cfg(test)]
use symtn_operations::OutputAxisOrder;
use symtn_operations::TensorContractSpec;

use crate::mode::{ContractRequest, ContractSide, ContractStaging, StagedContraction};
use crate::tree_transform::{CheckedGenericPlanError, CheckedPendingCoefficients};
use crate::BraidingOp;
use crate::{
    ConjugateValue, DenseRecouplingScalar, DenseTreeTransformOperations, OperationError,
    RecouplingCoefficientAction, ZeroBytes,
};

use super::backend::TensorContractBackend;
use super::context::TensorContractFusionExecutionContext;
#[cfg(test)]
use super::context::{plan_contract_in, PlanTarget};
use super::context::{
    stage_contract, staged_commit, staged_destination, staged_len, staged_plan_beyond_core,
    staged_require_destination, staged_try_core, ContractStageParts, StageParts, StagedContract,
};
use super::dynamic_space::{
    BoundDynamicFusionMapSpace, DynamicFusionMapSpace, FusionOperand, FusionSource,
    PreparedCheckedGenericDynamicSpace,
};
use super::resolution::StorageContractResolution;
use super::resolution::{CoreMiss, CoreRoute};
use super::structure::TensorContractAxisPlan;
use crate::tree_transform::TreeTransformPlanning;

#[cfg(test)]
type CheckedContractResult<P, D> = Result<
    (BoundDynamicFusionMapSpace<P>, Vec<D>),
    CheckedGenericPlanError<<P as symtn_core::CheckedGenericFusion>::Error>,
>;

/// What the checked planner derives spaces under (its
/// `PlanningAlgebra::SpaceAuthority`): the left binding, whose provider
/// admission stages every derived space, the entry's answer to whether a
/// contraction twist exists, and each operand's logical space.
///
/// Why the answer and the logical spaces travel here rather than being
/// derived where the planner asks: a provider read inside the planner would
/// follow the destination's staging. A lazy adjoint's canonical
/// logical layout is the space its view already holds; re-enumerating it
/// needs the provider, and the multiplicity-free layout primer that derives
/// it there has no checked counterpart.
pub(crate) struct CheckedAuthority<'a, P: CheckedGenericFusion> {
    pub(crate) binding: &'a BoundDynamicFusionMapSpace<P>,
    twist: ContractTwist<P>,
    sides: [CheckedSide<'a>; 2],
}

pub(crate) enum ContractTwist<P: CheckedGenericFusion> {
    Unasked,
    Free,
    Fermionic(fn(&P, SectorId) -> Result<f64, P::Error>),
}

impl<P: CheckedGenericFusion> Clone for ContractTwist<P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: CheckedGenericFusion> Copy for ContractTwist<P> {}

/// One operand of a checked request: its storage operand and logical space.
pub(crate) type CheckedSide<'a> = (FusionOperand<'a>, &'a DynamicFusionMapSpace);

// Why manual: a derive would bound `P: Copy`.
impl<P: CheckedGenericFusion> Clone for CheckedAuthority<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: CheckedGenericFusion> Copy for CheckedAuthority<'_, P> {}

impl<'a, P> CheckedAuthority<'a, P>
where
    P: CheckedGenericRigidSymbols<Scalar = f64>,
{
    /// Canonical composition (TensorKit `mul!`) crosses no legs, so it never
    /// asks the twist question and the authority holds no answer: asked, it
    /// fails closed.
    pub(crate) fn crossing_free(
        binding: &'a BoundDynamicFusionMapSpace<P>,
        sides: [CheckedSide<'a>; 2],
    ) -> Self {
        Self {
            binding,
            twist: ContractTwist::Unasked,
            sides,
        }
    }

    /// Ordinary contraction admits symmetric braiding and captures the
    /// provider's Fermionic twist before staging any destination.
    pub(crate) fn contraction(
        binding: &'a BoundDynamicFusionMapSpace<P>,
        sides: [CheckedSide<'a>; 2],
    ) -> Result<Self, CheckedGenericPlanError<P::Error>>
    where
        P: CheckedGenericPivotal<Scalar = f64>,
    {
        let style = binding.provider().braiding_style();
        crate::admission::admit_braiding(BraidingOp::Contraction, style)?;
        let twist = if style == BraidingStyleKind::Fermionic {
            ContractTwist::Fermionic(P::try_twist_scalar)
        } else {
            ContractTwist::Free
        };
        Ok(Self {
            binding,
            twist,
            sides,
        })
    }

    pub(crate) fn twist(self) -> ContractTwist<P> {
        self.twist
    }

    /// The logical space of a request operand. Both operands may be one
    /// tensor; storage and orientation then name the same space.
    pub(crate) fn logical_of(
        self,
        operand: FusionOperand<'_>,
    ) -> Result<&'a DynamicFusionMapSpace, CheckedGenericPlanError<P::Error>> {
        self.sides
            .iter()
            .find(|(side, _)| {
                std::ptr::eq(side.storage_space(), operand.storage_space())
                    && side.storage_conjugate() == operand.storage_conjugate()
            })
            .map(|&(_, logical)| logical)
            .ok_or_else(|| unknown_operand().into())
    }

    /// The storage operand of a request operand's logical space.
    pub(crate) fn operand_of(
        self,
        logical: &DynamicFusionMapSpace,
    ) -> Result<FusionOperand<'a>, CheckedGenericPlanError<P::Error>> {
        self.sides
            .iter()
            .find(|&&(_, side)| std::ptr::eq(side, logical))
            .map(|&(operand, _)| operand)
            .ok_or_else(|| unknown_operand().into())
    }
}

fn unknown_operand() -> OperationError {
    OperationError::StructureMismatch {
        tensor: "checked contraction operand",
    }
}

#[cfg(test)]
impl<'a, P: CheckedGenericFusion> PlanTarget<'a, P, CheckedAuthority<'a, P>> {
    /// The checked destination `space` (a staged preview) planned under
    /// `authority`, whose binding's provider is the rule.
    pub(crate) fn checked(
        authority: CheckedAuthority<'a, P>,
        space: &'a DynamicFusionMapSpace,
    ) -> Self {
        Self {
            rule: authority.binding.provider(),
            space,
            authority,
        }
    }
}

/// One checked contraction's transaction: its staged intermediate
/// spaces and its staged coefficients and transformers. Nothing staged is
/// published before [`Self::commit`]; dropping it publishes nothing.
pub(crate) struct CheckedContractTxn {
    coefficients: CheckedPendingCoefficients,
    // Why inline three: a contraction stages at most its two sources and its
    // core destination, or one copyC temporary. A derived source permute
    // carries its destination-memo publication.
    staged: smallvec::SmallVec<[StagedSpace; 3]>,
}

type StagedSpace = (
    PreparedCheckedGenericDynamicSpace,
    Arc<BlockStructure>,
    Option<PermutedMemoTicket>,
);

impl CheckedContractTxn {
    /// Captures the reset epoch: create it before the call's first build.
    pub(crate) fn new() -> Self {
        Self {
            coefficients: CheckedPendingCoefficients::new(),
            staged: smallvec::SmallVec::new(),
        }
    }

    pub(crate) fn coefficients(&mut self) -> &mut CheckedPendingCoefficients {
        &mut self.coefficients
    }

    /// Stages one derived space, with the destination-memo publication of a
    /// derived source permute, and returns the preview the planner reads.
    pub(crate) fn stage(
        &mut self,
        prepared: PreparedCheckedGenericDynamicSpace,
        memo: Option<PermutedMemoTicket>,
    ) -> DynamicFusionMapSpace {
        let preview = prepared.preview();
        self.staged
            .push((prepared, Arc::clone(preview.structure()), memo));
        preview
    }

    /// Publishes after the fallible destination commit (`destination`:
    /// its preview and committed structures): commits only the staged
    /// intermediates in `used` (the replayed route's derived structures), in
    /// staging order, then flushes coefficients and transformers keyed by
    /// committed ids, then the committed source permutes' destination memos.
    /// A stage the planner declined is dropped unpublished.
    pub(crate) fn commit(
        self,
        destination: (Arc<BlockStructure>, Arc<BlockStructure>),
        used: &[&Arc<BlockStructure>],
    ) {
        let mut committed: smallvec::SmallVec<[_; 4]> = smallvec::smallvec![destination];
        let mut memos: smallvec::SmallVec<[_; 2]> = smallvec::SmallVec::new();
        for (prepared, preview, memo) in self.staged {
            if used
                .iter()
                .any(|structure| Arc::ptr_eq(structure, &preview))
            {
                let (homspace, structure) = prepared.commit_structure();
                if let (Some(memo), Some(homspace)) = (memo, homspace) {
                    memos.push((memo, homspace, Arc::clone(&structure)));
                }
                committed.push((preview, structure));
            }
        }
        self.coefficients.flush_committed(&committed);
        for (memo, homspace, structure) in memos {
            memo.publish(&homspace, &structure);
        }
    }
}

fn validate_contract_local<P>(
    (lhs_source, lhs_len): ContractSide<'_, P>,
    (rhs_source, rhs_len): ContractSide<'_, P>,
    axes: TensorContractSpec<'_>,
    dst_nout: usize,
) -> Result<TensorContractAxisPlan, CheckedGenericPlanError<P::Error>>
where
    P: CheckedGenericRigidSymbols<Scalar = f64>,
{
    let (lhs, rhs) = (lhs_source.logical(), rhs_source.logical());
    let axis_plan =
        TensorContractAxisPlan::compile_open(lhs.space().rank(), rhs.space().rank(), axes)?;
    let output_rank = axis_plan.output_axes.len();
    if dst_nout > output_rank {
        return Err(CoreError::StructureRankMismatch {
            expected: output_rank,
            actual: dst_nout,
        }
        .into());
    }
    for (len, source) in [(lhs_len, lhs_source), (rhs_len, rhs_source)] {
        let storage = source.storage().space();
        let expected = storage.required_len();
        if len != expected {
            return Err(OperationError::ElementCountMismatch {
                expected,
                actual: len,
            }
            .into());
        }
        // Why not re-check the structure here: a `DynamicFusionMapSpace` is
        // structurally valid by construction (see its type docs), so this
        // O(blocks * rank) walk could not fail for any reachable operand.
        // Foreign structure is proved where it enters (bind, core tuple APIs).
        debug_assert!(
            StructurallyValidatedFusionTreeSubset::try_new(storage.homspace(), storage.structure())
                .is_ok(),
            "checked operand structure must match its HomSpace by construction"
        );
    }
    Ok(axis_plan)
}

/// A lazy adjoint is a storage-conjugate operand, as in the
/// multiplicity-free mode; its relation to its logical space holds by
/// construction ([`crate::LazyAdjointSpace`]). The staging order is the provider-event order: local
/// validation, pair admission, the contraction's braiding check, then the
/// staged destination, whose producer derives the HomSpace from the
/// logical spaces.
impl<P> ContractStaging<P> for CheckedGenericAdmissionMode
where
    P: CheckedGenericPivotal<Scalar = f64>,
{
    /// The staged destination and the preview the planner targets.
    type ContractStage = (PreparedCheckedGenericDynamicSpace, DynamicFusionMapSpace);

    fn stage_contraction<'a>(
        lhs_side: ContractSide<'a, P>,
        rhs_side: ContractSide<'a, P>,
        request: ContractRequest<'_>,
    ) -> Result<
        StagedContraction<Self::ContractStage, CheckedAuthority<'a, P>, CheckedContractTxn>,
        CheckedGenericPlanError<P::Error>,
    > {
        let (lhs, lhs_operand) = (lhs_side.0.logical(), lhs_side.0.operand());
        let (rhs, rhs_operand) = (rhs_side.0.logical(), rhs_side.0.operand());
        let compose_axes;
        let (axes, codomain_rank) = match request {
            ContractRequest::Contract {
                axes,
                codomain_rank,
            }
            | ContractRequest::Planar {
                axes,
                codomain_rank,
                ..
            } => (axes, codomain_rank),
            ContractRequest::Compose => {
                let lhs_nout = lhs.space().nout();
                compose_axes = (
                    (lhs_nout..lhs.space().rank()).collect::<Vec<_>>(),
                    (0..rhs.space().nout()).collect::<Vec<_>>(),
                );
                (
                    TensorContractSpec::with_default_output_order(&compose_axes.0, &compose_axes.1),
                    lhs_nout,
                )
            }
        };
        let axis_plan = validate_contract_local(lhs_side, rhs_side, axes, codomain_rank)?;
        let provider = crate::admission::admit_checked_generic_pair(lhs, rhs)?;
        let sides = [(lhs_operand, lhs.space()), (rhs_operand, rhs.space())];
        let authority = match request {
            ContractRequest::Contract { .. } => CheckedAuthority::contraction(lhs, sides)?,
            ContractRequest::Compose | ContractRequest::Planar { .. } => {
                CheckedAuthority::crossing_free(lhs, sides)
            }
        };
        let destination = lhs.prepare_final_homspace_generic_from_checked(provider, || {
            FusionTreeHomSpace::try_tensorcontract_homspace_generic_checked(
                provider,
                lhs.space().homspace(),
                rhs.space().homspace(),
                axes.lhs_contracting_axes(),
                axes.rhs_contracting_axes(),
                &axis_plan.output_axes,
                codomain_rank,
            )
            .map_err(CheckedGenericPlanError::from)
        })?;
        let preview = destination.preview();
        let len = destination.required_len();
        Ok(StagedContraction {
            stage: (destination, preview),
            authority,
            txn: CheckedContractTxn::new(),
            len,
        })
    }

    fn contract_destination_matches(
        (destination, _): &Self::ContractStage,
        dst: &DynamicFusionMapSpace,
    ) -> bool {
        destination.matches(dst)
    }

    fn contract_destination<'s>(
        (_, preview): &'s Self::ContractStage,
        lhs: &'s BoundDynamicFusionMapSpace<P>,
    ) -> (&'s P, &'s DynamicFusionMapSpace) {
        (lhs.provider(), preview)
    }

    /// Only after the fallible destination commit: a failed call commits no
    /// intermediate and publishes nothing. These commits cannot fail; a lost
    /// or refused admission leaves its preview unpublishable.
    fn commit_contraction(
        lhs: &BoundDynamicFusionMapSpace<P>,
        (destination, preview): Self::ContractStage,
        txn: CheckedContractTxn,
        resolution: &StorageContractResolution<f64>,
    ) -> Result<BoundDynamicFusionMapSpace<P>, CheckedGenericPlanError<P::Error>> {
        let used = resolution.derived_structures()?;
        let destination = lhs.commit_final_homspace_generic_bound_checked(destination)?;
        txn.commit(
            (
                Arc::clone(preview.structure()),
                Arc::clone(destination.space().structure()),
            ),
            &used,
        );
        Ok(destination)
    }
}

/// A checked Generic contraction's staged destination and preview, its
/// planning authority and its call transaction, held opaque until
/// [`StagedContract::commit`].
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub struct CheckedContractStage<'a, P: CheckedGenericFusion>(
    StagedContraction<
        (PreparedCheckedGenericDynamicSpace, DynamicFusionMapSpace),
        CheckedAuthority<'a, P>,
        CheckedContractTxn,
    >,
);

impl<'a, P> ContractStageParts<'a, P> for CheckedContractStage<'a, P>
where
    P: CheckedGenericPivotal<Scalar = f64> + 'a,
{
    type M = CheckedGenericAdmissionMode;
    fn wrap(parts: StageParts<'a, P, Self::M>) -> Self {
        Self(parts)
    }
    fn parts(&self) -> &StageParts<'a, P, Self::M> {
        &self.0
    }
    fn parts_mut(&mut self) -> &mut StageParts<'a, P, Self::M> {
        &mut self.0
    }
    fn into_parts(self) -> StageParts<'a, P, Self::M> {
        self.0
    }
}

impl<'a, P> StagedContract<'a, P, CheckedContractStage<'a, P>>
where
    P: CheckedGenericPivotal<Scalar = f64> + 'a,
{
    /// Admits checked Generic operands and stages the destination of
    /// `request`; operands as in [`StagedContract::multiplicity_free`]. The
    /// staging validates the stored lengths.
    ///
    /// Ordinary contraction admits Bosonic and Fermionic braiding after pair
    /// admission; planar contraction and composition admit every style.
    #[allow(clippy::type_complexity)]
    pub fn checked_generic(
        lhs: (FusionSource<'a, P>, usize),
        rhs: (FusionSource<'a, P>, usize),
        request: ContractRequest<'a>,
    ) -> Result<Self, CheckedGenericPlanError<P::Error>> {
        stage_contract(lhs, rhs, request)
    }

    /// The staged preview's `spacecheck_contract`.
    pub fn require_destination(&self, dst: &DynamicFusionMapSpace) -> Result<(), OperationError> {
        staged_require_destination(self, dst)
    }

    /// The staged destination preview the route writes.
    pub fn destination(&self) -> &DynamicFusionMapSpace {
        staged_destination(self)
    }

    /// The staged destination's payload length.
    pub fn destination_len(&self) -> usize {
        staged_len(self)
    }

    /// The canonical core route, resolved without any context.
    pub fn try_core(&self) -> Result<CoreRoute<f64>, CheckedGenericPlanError<P::Error>> {
        staged_try_core::<P, CheckedContractStage<'a, P>>(self)
    }

    /// The rest of the planner after a core miss, under the call's own
    /// transaction (it needs no context).
    pub fn plan_beyond_core(
        &mut self,
        engine: &mut dyn Engine,
        miss: CoreMiss,
    ) -> Result<StorageContractResolution<f64>, CheckedGenericPlanError<P::Error>> {
        // The checked planner never reads the context's planning state.
        staged_plan_beyond_core::<P, CheckedContractStage<'a, P>>(
            engine,
            self,
            miss,
            &mut TreeTransformPlanning::default(),
        )
    }

    /// Commits the staged destination after the replay of `resolution`, then
    /// the intermediates and transformers that route used.
    pub fn commit(
        self,
        resolution: &StorageContractResolution<f64>,
    ) -> Result<BoundDynamicFusionMapSpace<P>, CheckedGenericPlanError<P::Error>> {
        staged_commit(self, resolution)
    }
}

/// The owned checked entries, over the dense tree backend whose owned writer
/// their output transform uses.
impl<D, X, BC> TensorContractFusionExecutionContext<D, DenseTreeTransformOperations<X>, BC>
where
    D: DenseRecouplingScalar
        + RecouplingCoefficientAction<f64>
        + ConjugateValue
        + Copy
        + Zero
        + ZeroBytes,
    X: symtn_dense::DenseExecutor,
    BC: TensorContractBackend<D, f64>,
{
    #[cfg(test)]
    /// Contracts two checked Generic tensors, the result split after its
    /// first `codomain_rank` output axes (TensorOperations `pAB`) and owned
    /// by the left provider allocation. Each operand is its source (a lazy
    /// adjoint is read storage-conjugate) and its storage payload, as in the
    /// multiplicity-free entry; the conjugation flags are the operands'.
    ///
    /// It plans through the shared [`plan_contract`] ladder in the checked
    /// mode (the canonical core, TensorKit's `copyC`, the `DynamicTree`
    /// artifact) and replays on the Host route executor. The destination and
    /// every intermediate are staged and planned over as previews; only after
    /// the replay succeeds is the destination committed, then the
    /// intermediates the route used, then the staged transformers.
    ///
    ///
    /// [`plan_contract`]: TensorContractFusionExecutionContext::plan_contract
    #[allow(clippy::type_complexity)]
    pub(crate) fn tensorcontract_checked_generic_in<P>(
        &mut self,
        engine: &mut dyn Engine,
        lhs: (FusionSource<'_, P>, &[D]),
        rhs: (FusionSource<'_, P>, &[D]),
        (lhs_axes, rhs_axes, output_order): (&[usize], &[usize], OutputAxisOrder<'_>),
        codomain_rank: usize,
    ) -> CheckedContractResult<P, D>
    where
        P: CheckedGenericPivotal<Scalar = f64>,
    {
        self.tensorcontract_staged_in(
            engine,
            lhs,
            rhs,
            ContractRequest::Contract {
                axes: TensorContractSpec::new(lhs_axes, rhs_axes, output_order),
                codomain_rank,
            },
        )
    }

    #[cfg(test)]
    /// Canonical composition (TensorKit `mul!`) of two checked Generic
    /// tensors: `lhs.domain` is glued to `rhs.codomain` in order; operands
    /// as in [`Self::tensorcontract_checked_generic_in`].
    ///
    /// It plans through the shared [`plan_compose`](super::plan_compose)
    /// rung in the checked mode and replays on the Host route executor: one
    /// coefficient-free block GEMM per coupled sector. No leg crosses another,
    /// hence no braiding style is required. The destination is staged,
    /// planned over as a preview, and committed only after the replay
    /// succeeds.
    #[allow(clippy::type_complexity)]
    pub(crate) fn tensorcompose_checked_generic_in<P>(
        &mut self,
        engine: &mut dyn Engine,
        lhs: (FusionSource<'_, P>, &[D]),
        rhs: (FusionSource<'_, P>, &[D]),
    ) -> CheckedContractResult<P, D>
    where
        P: CheckedGenericPivotal<Scalar = f64>,
    {
        self.tensorcontract_staged_in(engine, lhs, rhs, ContractRequest::Compose)
    }

    #[cfg(test)]
    /// The owned checked Generic contraction or composition on the steps of
    /// the production body: stage, [`StagedContract::try_core`], on a miss
    /// [`StagedContract::plan_beyond_core`], the Host replay into a fresh
    /// owned payload, then [`StagedContract::commit`].
    fn tensorcontract_staged_in<'a, P>(
        &mut self,
        engine: &mut dyn Engine,
        (lhs, lhs_data): (FusionSource<'a, P>, &[D]),
        (rhs, rhs_data): (FusionSource<'a, P>, &[D]),
        request: ContractRequest<'a>,
    ) -> CheckedContractResult<P, D>
    where
        P: CheckedGenericPivotal<Scalar = f64>,
    {
        let mut staged =
            StagedContract::checked_generic((lhs, lhs_data.len()), (rhs, rhs_data.len()), request)?;
        let resolution = match staged.try_core()? {
            CoreRoute::Hit(core) => core,
            CoreRoute::Miss(miss) => staged.plan_beyond_core(engine, miss)?,
        };
        let data = self.execute_contract_resolution_host_owned(
            engine,
            &resolution,
            staged.destination().structure(),
            (lhs.storage().space().structure(), lhs_data),
            (rhs.storage().space().structure(), rhs_data),
        )?;
        Ok((staged.commit(&resolution)?, data))
    }
}

#[cfg(test)]
mod tests;
