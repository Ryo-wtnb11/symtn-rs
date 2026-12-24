//! Prepared contraction and composition of CUDA stacks.
//!
//! The route is planned by the body the Host methods run
//! ([`contract_stacks`]); the plan keeps it with the per-stack checks, and
//! the workspace keeps the device scratch and the output.

use super::contract_batch::{admit_contraction, common_members, contract_stacks, stacked_len};
use super::*;
use crate::engine_lease::CudaCall;
use crate::typed::{cuda_engine, ensure_cuda_owns, ContractSpec, Dest, Engines, ExecContext};
use symtn_tensors::{
    ContractDestinationInit, CudaContractMembersWorkspace, StorageContractResolution,
};

/// A contraction prepared for CUDA stacks of two signatures.
///
/// A Host stack is contracted by [`StackedTensorMap::contract`] and
/// [`StackedTensorMap::contract_into`], which need no plan. A CUDA stack
/// needs this one: its [`ContractWorkspace`] keeps the device scratch and the
/// output, which the engine does not keep for stacks.
///
/// The route is the one the device [`TensorMap::contract`] replays. A stack
/// admits Core, `copyC` and transformed-tree routes whose core is fully
/// direct with exact +1/-1 coefficients (+1 alone for a transformed tree) and
/// whose moves are unconjugated nonzero Single tasks. Admission does not
/// depend on the member count, which the plan does not fix: the member axis
/// is a dense stride of every submission, so the GEMMs, region moves and zero
/// fills of a call do not grow with it. A plan can be shared across threads.
pub struct ContractPlan<R, D> {
    lhs: StructureSignature,
    rhs: StructureSignature,
    output_signature: StructureSignature,
    space: BoundDynamicFusionMapSpace<R>,
    pub(super) resolution: Arc<StorageContractResolution<f64>>,
    member_len: usize,
    _payload: PhantomData<D>,
}

impl<R, D> core::fmt::Debug for ContractPlan<R, D> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ContractPlan")
            .field("output_signature", &self.output_signature)
            .field("member_len", &self.member_len)
            .finish_non_exhaustive()
    }
}

/// Caller-owned output and device scratch of a [`ContractPlan`] or
/// [`ComposePlan`].
///
/// The output's inactive blocks (those no core GEMM writes) stay zero for the
/// buffer's whole life, so `execute` never refills them: the buffer is born
/// zero, a changed member count replaces it, the inactive set is fixed by the
/// bound plan, a partial write touches active blocks only, and an output
/// transform overwrites the whole destination. `execute_into` cannot rely on
/// this for a caller's destination and writes `beta · out` there.
///
/// The device state belongs to one engine: used with another engine, the
/// workspace drops it, the output included, and rebuilds it there.
pub struct ContractWorkspace<R, D: CudaPayload> {
    binding: Arc<StorageContractResolution<f64>>,
    output: OutputSlot<StackedTensorMap<R, D, CudaStorage<D>>>,
    pub(super) members: CudaContractMembersWorkspace<CudaStorage<D>>,
    /// The engine ([`symtn_dense::CudaDenseContext::identity`]) the device
    /// state above belongs to; `None` while it holds none.
    engine: Option<u64>,
}

impl<R, D: CudaPayload> core::fmt::Debug for ContractWorkspace<R, D> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ContractWorkspace")
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

impl<R, D: CudaPayload> ContractWorkspace<R, D> {
    /// Moves the output of the last successful call to the caller; `None`
    /// after a failed call (the batched module's failure rule).
    pub fn take_output(&mut self) -> Option<StackedTensorMap<R, D, CudaStorage<D>>> {
        self.output.take_output()
    }

    /// Drops the outputs, the spare and the member scratch and templates, and
    /// binds the emptied workspace to `engine`.
    fn drop_device_state(&mut self, engine: Option<u64>) {
        self.output = OutputSlot::default();
        self.members = Default::default();
        self.engine = engine;
    }

    /// Opens a call on the engine that runs `operand`, dropping the state of
    /// any other engine first, so no later error of the call keeps it.
    fn lease<'e>(
        &mut self,
        engines: &'e mut Engines<'_>,
        operand: &CudaStorage<D>,
    ) -> Result<CudaCall<'e>, Error> {
        let lease = match crate::engine_lease::cuda_call(cuda_engine(engines, operand)) {
            Ok(lease) => lease,
            Err(error) => {
                self.drop_device_state(None);
                return Err(error);
            }
        };
        if self.engine != Some(lease.identity()) {
            self.drop_device_state(Some(lease.identity()));
        }
        Ok(lease)
    }
}

impl<R, D: CudaPayload> ContractWorkspace<R, D> {
    /// Device payload of the output and the scratch, and the Host layout
    /// scratch. The zero and `1` templates of the fills are not counted: they
    /// are bounded by the largest fill of one call, not by what the member
    /// count sizes.
    pub fn retained_bytes(&self) -> usize {
        self.members.retained_bytes()
            + self
                .output
                .buffers()
                .map(|output| {
                    output
                        .members
                        .saturating_mul(output.member_len)
                        .saturating_mul(std::mem::size_of::<D>())
                })
                .sum::<usize>()
    }
}

/// Refuses a call whose operand or destination belongs to another engine than
/// the lease's.
fn admit_owner<D: CudaPayload>(
    lease: &CudaCall<'_>,
    buffers: &[&CudaStorage<D>],
) -> Result<(), Error> {
    for buffer in buffers {
        ensure_cuda_owns(lease, "prepared_contract", &[&buffer.0])?;
    }
    Ok(())
}

impl<R, D> ContractPlan<R, D>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaPayload,
{
    /// Prepares the contraction `spec` of stacks with `lhs`'s and `rhs`'s
    /// signatures. Their payloads are not read.
    ///
    /// # Errors
    ///
    /// Those of [`TensorMap::contract`]; [`Error::InvalidArgument`] for stacks
    /// of different member counts, [`Error::PlacementMismatch`] for stacks on
    /// different devices, and [`Error::UnsupportedOnDevice`] for transforms
    /// with a recoupling or zero-coefficient move.
    pub fn new(
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        spec: ContractSpec<'_>,
    ) -> Result<Self, Error> {
        admit_contraction(lhs)?;
        Self::prepare(&mut cx.engines(), lhs, rhs, Some(spec))
    }

    /// The one constructor of both prepared operations: the contraction
    /// `spec`, or the composition without one.
    fn prepare(
        engines: &mut Engines<'_>,
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        spec: Option<ContractSpec<'_>>,
    ) -> Result<Self, Error> {
        common_members(lhs, rhs)?;
        let placement = lhs.signature.placement;
        if rhs.signature.placement != placement {
            return Err(Error::PlacementMismatch);
        }
        let (space, resolution) = contract_stacks(engines, lhs, rhs, spec, None, |_, replay| {
            Ok(replay.resolution.clone())
        })?;
        // One admission for every route and member count: a plan accepted at
        // B = 1 replays at any B.
        resolution
            .core_plan()
            .require_identity_signed_direct_replay()?;
        resolution.admit_cuda_members()?;
        Ok(Self {
            lhs: lhs.signature.clone(),
            rhs: rhs.signature.clone(),
            output_signature: StructureSignature::of_space(&space, placement),
            member_len: space.space().required_len(),
            space,
            resolution: Arc::new(resolution),
            _payload: PhantomData,
        })
    }

    /// Signature required of every output member.
    pub fn output_signature(&self) -> &StructureSignature {
        &self.output_signature
    }

    fn check_workspace(&self, workspace: &ContractWorkspace<R, D>) -> Result<(), Error> {
        if Arc::ptr_eq(&self.resolution, &workspace.binding) {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "workspace belongs to another plan".into(),
            ))
        }
    }

    /// Checks one stack against the signature its place requires.
    fn check_stack(
        stack: &StackedTensorMap<R, D, CudaStorage<D>>,
        expected: &StructureSignature,
    ) -> Result<(), Error> {
        if let Some(field) = expected.first_mismatch(&stack.signature) {
            return Err(Error::BatchSignatureMismatch {
                member: None,
                field,
            });
        }
        if stack.storage.len() != stacked_len::<D>(stack.member_len, stack.members)? {
            return Err(internal_layout_error(
                "stacked payload length differs from its structure",
            ));
        }
        Ok(())
    }

    /// Checks both operand stacks and returns their common member count.
    fn check(
        &self,
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
    ) -> Result<usize, Error> {
        Self::check_stack(lhs, &self.lhs)?;
        Self::check_stack(rhs, &self.rhs)?;
        common_members(lhs, rhs)
    }

    /// Creates independent mutable state; the member count can change later.
    /// It allocates nothing: device buffers are created by the first
    /// execution that needs them.
    pub fn workspace(&self) -> Result<ContractWorkspace<R, D>, Error> {
        Ok(ContractWorkspace {
            binding: Arc::clone(&self.resolution),
            output: OutputSlot::default(),
            members: Default::default(),
            engine: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn replay(
        &self,
        members_workspace: &mut CudaContractMembersWorkspace<CudaStorage<D>>,
        lease: &mut CudaCall<'_>,
        dst: &mut CudaStorage<D>,
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        members: usize,
        alpha: D,
        init: ContractDestinationInit<D>,
    ) -> Result<(), Error> {
        let (cuda, _, _, core_gemms) = lease.split_contract();
        symtn_tensors::execute_storage_contract_members_cuda(
            cuda,
            &self.resolution,
            (self.space.space().structure(), dst),
            (lhs.space.space().structure(), &lhs.storage),
            (rhs.space.space().structure(), &rhs.storage),
            members_workspace,
            core_gemms,
            members,
            alpha,
            init,
        )?;
        Ok(())
    }

    /// Overwrites the workspace-owned output and borrows it until the next
    /// call. Any error follows the batched module's failure rule.
    ///
    /// A new member count, or an engine other than the one the retained
    /// output belongs to, allocates one zeroed output buffer; an output of
    /// another engine is dropped, never written or kept. A reused buffer,
    /// including one kept after a failed call, transfers no payload.
    ///
    /// # Errors
    ///
    /// [`Error::BatchSignatureMismatch`] with `member: None` for a stack of
    /// another signature, [`Error::InvalidArgument`] for operand stacks of
    /// different member counts or a workspace of another plan, and
    /// [`Error::PlacementMismatch`] for operands of another engine, all before
    /// any allocation.
    pub fn execute<'a>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        workspace: &'a mut ContractWorkspace<R, D>,
    ) -> Result<&'a StackedTensorMap<R, D, CudaStorage<D>>, Error> {
        self.check_workspace(workspace)?;
        let mut engines = cx.engines();
        let mut lease = match workspace.lease(&mut engines, &lhs.storage) {
            Ok(lease) => lease,
            Err(error) => return Err(workspace.output.hide(error)),
        };
        let buffers = workspace.output.take();
        let prepared = self.check(lhs, rhs).and_then(|members| {
            stacked_len::<D>(self.member_len, members)?;
            admit_owner(&lease, &[&lhs.storage, &rhs.storage])?;
            Ok(members)
        });
        let members = match prepared {
            Ok(members) => members,
            Err(error) => return Err(workspace.output.fail(buffers, error)),
        };
        let mut output = match buffers.filter(|output| output.members == members) {
            Some(output) => output,
            None => StackedTensorMap {
                space: self.space.clone(),
                signature: self.output_signature.clone(),
                storage: CudaStorage::zeros_members(&mut lease, self.member_len, members)?,
                members,
                member_len: self.member_len,
                _payload: PhantomData,
            },
        };
        let result = self.replay(
            &mut workspace.members,
            &mut lease,
            &mut output.storage,
            lhs,
            rhs,
            members,
            D::one(),
            ContractDestinationInit::Zeroed,
        );
        drop(lease);
        workspace.output.settle(output, result)
    }

    /// Writes every member's contraction into a checked caller destination,
    /// `out = alpha · contract(lhs, rhs) + beta · out` per member ([`Dest`]).
    /// `out` carries [`Self::output_signature`] and the operands' member
    /// count. Each block no GEMM writes becomes `beta · out` (a zero fill for
    /// `beta = 0`, nothing for `beta = 1`); `beta = 0` never reads `out`.
    ///
    /// The first call that zero-fills an inactive region uploads the
    /// workspace's one-element zero; with a `beta` other than 0 and 1, the
    /// first call at a new high-water member count grows the zero template it
    /// scales from. Later calls transfer nothing.
    ///
    /// # Errors
    ///
    /// Those of [`Self::execute`], and the same ones for `dst`. Validation and
    /// capability errors leave the destination unchanged; after a backend
    /// error its payload may be partially overwritten.
    pub fn execute_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        workspace: &mut ContractWorkspace<R, D>,
        dst: Dest<'_, StackedTensorMap<R, D, CudaStorage<D>>, D>,
    ) -> Result<(), Error> {
        let (dst, alpha, beta) = dst.into_parts();
        self.check_workspace(workspace)?;
        let mut engines = cx.engines();
        let mut lease = match workspace.lease(&mut engines, &lhs.storage) {
            Ok(lease) => lease,
            Err(error) => return Err(workspace.output.hide(error)),
        };
        let result = self.check(lhs, rhs).and_then(|members| {
            Self::check_stack(dst, &self.output_signature)?;
            if dst.members != members {
                return Err(Error::InvalidArgument(
                    "destination member count differs from operands".into(),
                ));
            }
            admit_owner(&lease, &[&lhs.storage, &rhs.storage, &dst.storage])?;
            self.replay(
                &mut workspace.members,
                &mut lease,
                &mut dst.storage,
                lhs,
                rhs,
                members,
                alpha,
                ContractDestinationInit::Axpby(beta),
            )
        });
        result.map_err(|error| workspace.output.hide(error))
    }
}

/// A composition prepared for CUDA stacks of two signatures: per member the
/// eager [`TensorMap::compose`]. Host stacks compose by
/// [`StackedTensorMap::compose`], which needs no plan.
///
/// It is a [`ContractPlan`] whose request is the composition, with that
/// plan's workspace and failure rule. It always resolves to the canonical
/// fully-direct core with unit coefficients, one batched GEMM per coupled
/// sector and call whatever the member count. An adjoint operand must be
/// materialized before it is packed.
pub struct ComposePlan<R, D>(pub(super) ContractPlan<R, D>);

impl<R, D> core::fmt::Debug for ComposePlan<R, D> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ComposePlan")
            .field("output_signature", &self.0.output_signature)
            .field("member_len", &self.0.member_len)
            .finish_non_exhaustive()
    }
}

impl<R, D> ComposePlan<R, D>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaPayload,
{
    /// Prepares the composition of stacks with `lhs`'s and `rhs`'s
    /// signatures. Their payloads are not read.
    ///
    /// # Errors
    ///
    /// Those of [`TensorMap::compose`]; [`Error::PlacementMismatch`] for
    /// operands on different devices and [`Error::InvalidArgument`] for stacks
    /// of different member counts.
    pub fn new(
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
    ) -> Result<Self, Error> {
        ContractPlan::prepare(&mut cx.engines(), lhs, rhs, None).map(Self)
    }

    /// The signature of every output member.
    pub fn output_signature(&self) -> &StructureSignature {
        self.0.output_signature()
    }

    /// [`ContractPlan::workspace`].
    pub fn workspace(&self) -> Result<ContractWorkspace<R, D>, Error> {
        self.0.workspace()
    }

    /// [`ContractPlan::execute`] of the composition.
    pub fn execute<'a>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        workspace: &'a mut ContractWorkspace<R, D>,
    ) -> Result<&'a StackedTensorMap<R, D, CudaStorage<D>>, Error> {
        self.0.execute(cx, lhs, rhs, workspace)
    }

    /// [`ContractPlan::execute_into`] of the composition.
    pub fn execute_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        rhs: &StackedTensorMap<R, D, CudaStorage<D>>,
        workspace: &mut ContractWorkspace<R, D>,
        dst: Dest<'_, StackedTensorMap<R, D, CudaStorage<D>>, D>,
    ) -> Result<(), Error> {
        self.0.execute_into(cx, lhs, rhs, workspace, dst)
    }
}

#[cfg(test)]
#[path = "cuda_contract_plan_tests.rs"]
mod tests;
