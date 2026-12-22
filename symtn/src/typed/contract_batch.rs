//! Restricted binding for one ordinary contraction over owned-dense stacks.

use super::*;
#[cfg(test)]
use crate::su2::{su2_irrep, su2_rule};
use crate::typed::Engines;
use crate::typed::PreparedExec;
use crate::typed::{Dest, ExecContext};
use symtn_tensors::{HostContractMembersWorkspace, OutputAxisOrder, StorageContractResolution};

#[cfg(test)]
#[path = "compose_plan_tests.rs"]
mod compose_plan_tests;
#[cfg(test)]
#[path = "contract_batch_copy_c.rs"]
mod copy_c;
#[cfg(test)]
#[path = "contract_batch_members.rs"]
mod members;

/// Immutable contraction structure for owned-dense Host or CUDA stacks.
///
/// The route is the contraction planner's (`plan_contract`), the one the
/// device [`TensorMap::contract`] replays. This binding admits Core, CopyC
/// and owned-source transformed-tree routes whose core is fully direct with
/// exact +1/-1 coefficients, checked once at construction so the admitted
/// set does not depend on the member count. CUDA admits CopyC when every
/// output move is an unconjugated nonzero Single task, and transformed-tree
/// routes whose source and output moves are all such tasks over a unit-alpha
/// direct core. Direct
/// composition is served by [`ComposePlan`]. The plan fixes structure and
/// axes, but not member count. On CUDA the member axis is a dense stride of
/// every submission, so the GEMMs, region moves and zero fills of a call do
/// not depend on the member count.
pub struct ContractPlan<R, D, S = Vec<D>> {
    pub(in crate::typed) runtime: Runtime,
    lhs: StructureSignature,
    rhs: StructureSignature,
    output_signature: StructureSignature,
    pub(in crate::typed) space: BoundDynamicFusionMapSpace<R>,
    pub(in crate::typed) resolution: Arc<StorageContractResolution<f64>>,
    member_len: usize,
    _payload: PhantomData<(D, S)>,
}

impl<R, D, S> core::fmt::Debug for ContractPlan<R, D, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ContractPlan")
            .field("output_signature", &self.output_signature)
            .field("member_len", &self.member_len)
            .finish_non_exhaustive()
    }
}

/// Caller-owned output and execution resources for a [`ContractPlan`].
///
/// The workspace-owned output's inactive blocks (those no core GEMM writes)
/// are zero for the buffer's whole life, so `execute` never refills them.
/// This is a Rust-specific deviation: TensorKit `mul!` rescales
/// every block with no product by `β` on each call, because its destination
/// is the caller's; here the workspace owns the buffer, and its inactive
/// blocks are provably zero: the buffer is born zero, and a changed member
/// count replaces it with a fresh zero buffer; the inactive set is fixed,
/// because the workspace is bound to one resolution (`Arc::ptr_eq`); a route
/// whose core writes the output directly (Core and DynamicTree identity
/// output) has GEMMs that write only the active blocks, a disjoint tiling, so a failure
/// part-way leaves only partial active writes, which the next call
/// overwrites; a CopyC or DynamicTree output transform overwrites the whole
/// destination; and the caller never reaches the buffer mutably until
/// `take_output` moves it out for good. `execute_into` cannot rely on any of
/// this for a caller's destination. `execute_into` instead zeroes inactive
/// destination blocks when β = 0, scales them by β when β ∉ {0, 1}, and leaves
/// them unchanged when β = 1 (`Dest::accumulate`).
///
/// On Host with the faer provider, the dense GEMM plans of the grouped core
/// submissions are not workspace state: the block GEMM kernel takes them
/// from the process-global geometry-plan cache
/// ([`StructureCacheKind::GemmPlans`](crate::cache::StructureCacheKind::GemmPlans)),
/// shared by every workspace, member count and eager call, so a warm call
/// prepares no grouped core plan while the cache keeps it. The workspace's
/// dense executor keeps the kernel's per-call staging, so a warm call on a
/// serial engine allocates nothing; [`Self::retained_bytes`] includes that
/// staging, which keeps its high-water capacity. One-job and affine
/// core batches keep Tenferro's binary-plan cache, whose misses are outside
/// this guarantee.
pub struct ContractWorkspace<R, D, S = Vec<D>> {
    binding: Arc<StorageContractResolution<f64>>,
    pub(super) output: OutputSlot<StackedTensorMap<R, D, S>>,
    pub(in crate::typed) members: HostContractMembersWorkspace<D>,
    /// The Host replay's execution scratch (tree and contract lanes), kept
    /// for this workspace's replays instead of rebuilt per call.
    pub(in crate::typed) host_context: crate::runtime::ContextLease,
    #[cfg(feature = "cuda")]
    pub(in crate::typed) members_cuda: symtn_tensors::CudaContractMembersWorkspace<S>,
    /// The engine ([`symtn_dense::CudaDenseContext::identity`]) the device
    /// state above belongs to; `None` while it holds none.
    #[cfg(feature = "cuda")]
    pub(in crate::typed) cuda_engine: Option<u64>,
}

impl<R, D, S: PreparedExec<R, D>> core::fmt::Debug for ContractWorkspace<R, D, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ContractWorkspace")
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl<R, D, S> ContractWorkspace<R, D, S> {
    /// Drops the outputs, the spare and the member scratch and templates, and
    /// binds the emptied workspace to `engine`.
    pub(in crate::typed) fn drop_device_state(&mut self, engine: Option<u64>) {
        self.output = OutputSlot::default();
        self.members_cuda = Default::default();
        self.cuda_engine = engine;
    }
}

impl<R, D, S> ContractPlan<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
    S: PreparedExec<R, D>,
{
    /// Fixes an ordinary contraction without reading operand payloads.
    /// CUDA admits exact-sign direct Core/SwappedCore, nonzero Single CopyC,
    /// and transformed-tree routes whose transforms are nonzero Single moves.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedOnDevice`] on CUDA stacks whose transforms need a
    /// recoupling or zero-coefficient move; the Host plan replays them.
    pub fn new(
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        spec: &super::super::ContractSpec<'_>,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        Self::new_impl(engines, lhs, rhs, spec)
    }

    fn new_impl(
        engines: &mut Engines<'_>,
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        spec: &super::super::ContractSpec<'_>,
    ) -> Result<Self, Error> {
        Self::prepare(engines, lhs, rhs, Some(spec))
    }

    /// The one constructor of both prepared operations: `Some(spec)` is the
    /// contraction ([`Self::new`]), `None` the composition
    /// ([`ComposePlan::new`]). The kind is fixed here, before planning,
    /// because a fermionic composition and the contraction over the same
    /// legs differ by the supertrace twist.
    fn prepare(
        engines: &mut Engines<'_>,
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        spec: Option<&super::super::ContractSpec<'_>>,
    ) -> Result<Self, Error> {
        if !lhs.runtime.same_runtime(&rhs.runtime) {
            return Err(Error::RuntimeMismatch);
        }
        if lhs.members != rhs.members {
            return Err(Error::InvalidArgument(
                "operand stacks have different member counts".into(),
            ));
        }
        let placement = lhs.signature.placement;
        if rhs.signature.placement != placement {
            return Err(Error::PlacementMismatch);
        }
        let operands = (
            FusionOperand::direct(lhs.space.space()),
            FusionOperand::direct(rhs.space.space()),
        );
        let (space, resolution) = match spec {
            Some(spec) => {
                symtn_tensors::admit_braiding(
                    symtn_tensors::BraidingOp::Contraction,
                    lhs.space.provider().braiding_style(),
                )?;
                let output_axes = spec.output_axes();
                let order = OutputAxisOrder::from_axes(&output_axes);
                let space = BoundDynamicFusionMapSpace::contracted_multiplicity_free_partitioned(
                    &lhs.space,
                    &rhs.space,
                    spec.lhs,
                    spec.rhs,
                    order,
                    spec.codomain.len(),
                )?;
                let mut lease = crate::runtime::ContextLease::new();
                let lane = lease.context().multiplicity_free_lane::<D>()?;
                let resolution = lane.plan_contract::<_>(
                    crate::typed::resolve_engine::<S>(engines),
                    &space,
                    operands.0,
                    operands.1,
                    spec.lhs,
                    spec.rhs,
                    &output_axes,
                )?;
                (space, resolution)
            }
            None => {
                // The composition's core needs no context state, so planning
                // it builds no execution context.
                let (left, right) = (lhs.space.space(), rhs.space.space());
                let lhs_axes: Vec<usize> = (left.nout()..left.nout() + left.nin()).collect();
                let rhs_axes: Vec<usize> = (0..right.nout()).collect();
                let space = BoundDynamicFusionMapSpace::contracted_multiplicity_free(
                    &lhs.space, &rhs.space, &lhs_axes, &rhs_axes,
                )?;
                let resolution = symtn_tensors::plan_compose::<_>(&space, operands.0, operands.1)?;
                (space, resolution)
            }
        };
        // One admission for every route and member count: a plan accepted at
        // B = 1 replays at any B.
        resolution
            .core_plan()
            .require_identity_signed_direct_replay()?;
        #[cfg(feature = "cuda")]
        if matches!(placement, Placement::Cuda(_)) {
            resolution.admit_cuda_members()?;
        }
        let member_len = space.space().required_len();
        Ok(Self {
            runtime: lhs.runtime.clone(),
            lhs: lhs.signature.clone(),
            rhs: rhs.signature.clone(),
            output_signature: StructureSignature::of_space(&space, placement, &lhs.runtime),
            space,
            resolution: Arc::new(resolution),
            member_len,
            _payload: PhantomData,
        })
    }

    #[cfg(test)]
    fn copy_c(&self) -> Option<&symtn_tensors::CopyCRoute<f64>> {
        self.resolution.copy_c()
    }

    /// Signature required of every output member.
    pub fn output_signature(&self) -> &StructureSignature {
        &self.output_signature
    }

    fn check_workspace(&self, workspace: &ContractWorkspace<R, D, S>) -> Result<(), Error> {
        if Arc::ptr_eq(&self.resolution, &workspace.binding) {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "workspace belongs to another plan".into(),
            ))
        }
    }

    /// Checks both operand stacks and returns their common member count.
    fn check(
        &self,
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
    ) -> Result<usize, Error> {
        for (actual, expected) in [(&lhs.signature, &self.lhs), (&rhs.signature, &self.rhs)] {
            if let Some(field) = expected.first_mismatch(actual) {
                return Err(Error::BatchSignatureMismatch {
                    member: None,
                    field,
                });
            }
        }
        if lhs.members != rhs.members {
            return Err(Error::InvalidArgument(
                "operand stacks have different member counts".into(),
            ));
        }
        for (len, actual) in [
            (lhs.member_len, lhs.storage.len()),
            (rhs.member_len, rhs.storage.len()),
        ] {
            if actual != self.total_len(len, lhs.members)? {
                return Err(internal_layout_error(
                    "stacked payload length differs from its structure",
                ));
            }
        }
        Ok(lhs.members)
    }

    fn check_destination(
        &self,
        dst: &StackedTensorMap<R, D, S>,
        members: usize,
    ) -> Result<(), Error> {
        if let Some(field) = self.output_signature.first_mismatch(&dst.signature) {
            return Err(Error::BatchSignatureMismatch {
                member: None,
                field,
            });
        }
        if dst.members != members {
            return Err(Error::InvalidArgument(
                "destination member count differs from operands".into(),
            ));
        }
        if dst.storage.len() != self.total_len(self.member_len, members)? {
            return Err(internal_layout_error(
                "destination payload length differs from its structure",
            ));
        }
        Ok(())
    }

    /// Refuses a call whose operand or destination belongs to another engine
    /// than the lease's, before any output, template or scratch upload.
    fn admit_members(lease: &S::MembersLease<'_>, buffers: &[&S]) -> Result<(), Error> {
        if buffers
            .iter()
            .all(|buffer| S::owns_output(EXEC, lease, buffer))
        {
            Ok(())
        } else {
            Err(Error::PlacementMismatch)
        }
    }

    fn total_len(&self, len: usize, members: usize) -> Result<usize, Error> {
        let total = len.checked_mul(members).ok_or_else(|| {
            Error::InvalidArgument("stacked payload length overflows usize".into())
        })?;
        std::alloc::Layout::array::<D>(total).map_err(|_| {
            Error::InvalidArgument("stacked payload allocation overflows usize".into())
        })?;
        Ok(total)
    }

    /// Creates independent mutable state; member count can change later. It
    /// allocates nothing: device buffers are created by the first execution
    /// that needs them.
    pub fn workspace(&self) -> Result<ContractWorkspace<R, D, S>, Error> {
        Ok(ContractWorkspace {
            binding: Arc::clone(&self.resolution),
            output: OutputSlot::default(),
            members: HostContractMembersWorkspace::default(),
            host_context: crate::runtime::ContextLease::new(),
            #[cfg(feature = "cuda")]
            members_cuda: Default::default(),
            #[cfg(feature = "cuda")]
            cuda_engine: None,
        })
    }

    /// Overwrites the workspace-owned output and borrows it until the next
    /// call. Any error follows the batched module's failure rule. The
    /// output's inactive blocks are not rewritten: they are already zero
    /// (see [`ContractWorkspace`]).
    ///
    /// On CUDA a new member count, or an engine other than the one the
    /// retained output belongs to, allocates one zeroed output buffer;
    /// an output of another engine is dropped, never written or kept. A
    /// reused buffer, including one kept after a failed call, transfers no
    /// payload. Operands of another engine are refused
    /// ([`Error::PlacementMismatch`]) before any allocation.
    pub fn execute<'a>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        workspace: &'a mut ContractWorkspace<R, D, S>,
    ) -> Result<&'a StackedTensorMap<R, D, S>, Error> {
        let engines = &mut cx.engines();
        self.execute_impl(engines, lhs, rhs, workspace)
    }

    fn execute_impl<'a>(
        &self,
        engines: &mut Engines<'_>,
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        workspace: &'a mut ContractWorkspace<R, D, S>,
    ) -> Result<&'a StackedTensorMap<R, D, S>, Error> {
        self.check_workspace(workspace)?;
        // First, so no later error of this call keeps another engine's state.
        let mut lease = match S::lease_members(EXEC, engines, &lhs.storage, workspace) {
            Ok(lease) => lease,
            Err(error) => return Err(workspace.output.hide(error)),
        };
        let buffers = workspace.output.take();
        let prepared = self.check(lhs, rhs).and_then(|members| {
            let total = self.total_len(self.member_len, members)?;
            Self::admit_members(&lease, &[&lhs.storage, &rhs.storage])?;
            Ok((members, total))
        });
        let (members, total) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return Err(workspace.output.fail(buffers, error)),
        };
        let mut output = match buffers.filter(|output| output.members == members) {
            Some(output) => output,
            None => StackedTensorMap {
                runtime: self.runtime.clone(),
                space: self.space.clone(),
                signature: self.output_signature.clone(),
                storage: S::zeroed_members(EXEC, &mut lease, total, self.member_len, members)?,
                members,
                member_len: self.member_len,
                _payload: PhantomData,
            },
        };
        let result = S::contract_members(
            EXEC,
            self,
            workspace,
            &mut lease,
            &mut output.storage,
            (lhs.space.space().structure(), &lhs.storage),
            (rhs.space.space().structure(), &rhs.storage),
            members,
            D::one(),
            symtn_tensors::ContractDestinationInit::Zeroed,
        );
        drop(lease);
        workspace.output.settle(output, result)
    }

    /// Writes every member's contraction into a checked caller destination,
    /// `out = alpha · contract(lhs, rhs) + beta · out` per member ([`Dest`]).
    /// `alpha` and `beta` ride the same GEMM and output-transform epilogues
    /// as [`Self::execute`], so no mode adds a pass; each block no GEMM
    /// writes becomes `beta · out` (a zero fill for `beta = 0`, nothing for
    /// `beta = 1`). `beta = 0` never reads `out`.
    ///
    /// Validation and capability errors leave the destination unchanged;
    /// after a backend error its payload may be partially overwritten while
    /// its metadata stays valid. Any error follows the batched module's
    /// failure rule.
    ///
    /// On CUDA the first call that zero-fills an inactive region uploads the
    /// workspace's one-element zero; with a `beta` other than 0 and 1, the
    /// first call at a new high-water member count grows the zero template it
    /// scales from. Later calls transfer nothing.
    pub fn execute_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        dst: Dest<'_, StackedTensorMap<R, D, S>, D>,
        workspace: &mut ContractWorkspace<R, D, S>,
    ) -> Result<(), Error> {
        let engines = &mut cx.engines();
        self.execute_into_impl(engines, lhs, rhs, dst, workspace)
    }

    fn execute_into_impl(
        &self,
        engines: &mut Engines<'_>,
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        dst: Dest<'_, StackedTensorMap<R, D, S>, D>,
        workspace: &mut ContractWorkspace<R, D, S>,
    ) -> Result<(), Error> {
        let (dst, alpha, beta) = dst.into_parts();
        self.check_workspace(workspace)?;
        // First, so no later error of this call keeps another engine's state.
        let mut lease = match S::lease_members(EXEC, engines, &lhs.storage, workspace) {
            Ok(lease) => lease,
            Err(error) => return Err(workspace.output.hide(error)),
        };
        let result = self.check(lhs, rhs).and_then(|members| {
            self.check_destination(dst, members)?;
            Self::admit_members(&lease, &[&lhs.storage, &rhs.storage, &dst.storage])?;
            S::contract_members(
                EXEC,
                self,
                workspace,
                &mut lease,
                &mut dst.storage,
                (lhs.space.space().structure(), &lhs.storage),
                (rhs.space.space().structure(), &rhs.storage),
                members,
                alpha,
                symtn_tensors::ContractDestinationInit::Axpby(beta),
            )
        });
        result.map_err(|error| workspace.output.hide(error))
    }
}

/// Immutable structural plan for composing every member pair of two stacks.
///
/// Per member it is the eager [`TensorMap::compose`]: TensorKit `mul!`
/// (`linalg.jl:330-370` @cfaa073), `A`'s domain against `B`'s codomain in
/// order, with no twist, for every braiding style. It is a [`ContractPlan`]
/// whose kind is fixed to composition before planning, so it shares that
/// plan's planner, executors, workspace and failure rule; the composition
/// always resolves to the canonical fully-direct core with unit
/// coefficients, compiled once here for every member count. The member
/// axis exists only as a dense stride:
///
/// - **CUDA**: one batched GEMM per coupled sector per call, independent of
///   the member count `B`.
/// - **Host**: one grouped GEMM submission per call over all `B × blocks`
///   matrices, through the Runtime's dense backend.
///
/// The plan is independent of `B` and can be shared across threads. Each
/// caller owns a separate [`ContractWorkspace`] for the mutable output,
/// replay layout and CUDA templates. Inputs and an optional
/// destination are bound and validated on every call.
///
/// # Supported scope
///
/// Identity orientation only: an adjoint operand must be materialized before
/// it is packed.
///
/// [`Self::workspace`] creates the B-dependent state. On CUDA each workspace
/// also keeps the zero and `1` templates of its fills, bound to the engine
/// that created them: used with another engine, it drops its device state,
/// retained outputs included, and rebuilds it there.
///
/// ```
/// use std::sync::Arc;
/// use symtn::sector::{U1FusionRule, U1Irrep};
/// use symtn::typed::{ComposePlan, Dest, Error, GradedSpace, Runtime, StackedTensorMap, TensorMap};
///
/// # fn main() -> Result<(), Error> {
/// let engine = &mut symtn::typed::CpuEngine::serial();
/// let runtime = Runtime::new();
/// let rule = Arc::new(U1FusionRule);
/// let v = GradedSpace::try_new(Arc::clone(&rule), [(U1Irrep::new(0).unwrap(), 2)])?;
/// let w = GradedSpace::try_new(rule, [(U1Irrep::new(0).unwrap(), 3)])?;
/// let lhs = StackedTensorMap::pack(&[TensorMap::<_, f64>::zeros(engine,
///     &runtime, [&v, &v], [&w],
/// )?])?;
/// let rhs = StackedTensorMap::pack(&[TensorMap::<_, f64>::zeros(engine,
///     &runtime, [&w], [&v],
/// )?])?;
/// let mut destination = StackedTensorMap::pack(&[TensorMap::<_, f64>::zeros(engine,
///     &runtime, [&v, &v], [&v],
/// )?])?;
///
/// let plan = ComposePlan::new(engine, &lhs, &rhs)?;
/// let mut workspace = plan.workspace()?;
/// let _output = plan.execute(engine, &lhs, &rhs, &mut workspace)?;
/// plan.execute_into(engine, &lhs, &rhs, Dest::overwrite(&mut destination), &mut workspace)?;
/// # Ok(())
/// # }
/// ```
pub struct ComposePlan<R, D, S = Vec<D>>(ContractPlan<R, D, S>);

impl<R, D, S> core::fmt::Debug for ComposePlan<R, D, S> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ComposePlan")
            .field("output_signature", &self.0.output_signature)
            .field("member_len", &self.0.member_len)
            .finish_non_exhaustive()
    }
}

impl<R, D, S> ComposePlan<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: TensorScalar,
    S: PreparedExec<R, D>,
{
    /// Prepares the composition of stacks with `lhs`'s and `rhs`'s
    /// signatures. Their payloads are not read, and `B` is not fixed.
    ///
    /// # Errors
    ///
    /// [`Error::RuntimeMismatch`] and [`Error::PlacementMismatch`] for
    /// operands of different Runtimes or placements;
    /// [`Error::InvalidArgument`] for stacks of different member counts; the
    /// eager composition's structural errors for spaces that do not compose;
    /// and [`Error::UnsupportedOnDevice`] on CUDA stacks whose transforms need
    /// a recoupling or zero-coefficient move, which the Host plan replays.
    pub fn new(
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
    ) -> Result<Self, Error> {
        ContractPlan::prepare(&mut cx.engines(), lhs, rhs, None).map(Self)
    }

    /// The signature of every output member.
    pub fn output_signature(&self) -> &StructureSignature {
        self.0.output_signature()
    }

    /// Creates independent mutable execution state for this plan; on CUDA,
    /// the B-dependent output and zero-fill buffers, created by the first
    /// execution that needs them.
    pub fn workspace(&self) -> Result<ContractWorkspace<R, D, S>, Error> {
        self.0.workspace()
    }

    /// Composes every member pair into the workspace-owned output and borrows
    /// it for the workspace borrow's lifetime; [`ContractPlan::execute`]. On
    /// CUDA: one batched GEMM per coupled sector, and no transfer on a warm
    /// call.
    ///
    /// # Errors
    ///
    /// [`Error::BatchSignatureMismatch`] with `member: None` for a stack of
    /// another signature, and [`Error::InvalidArgument`] for operand stacks
    /// of different member counts, all before any work. Any error follows
    /// the batched module's failure rule.
    pub fn execute<'a>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        workspace: &'a mut ContractWorkspace<R, D, S>,
    ) -> Result<&'a StackedTensorMap<R, D, S>, Error> {
        self.0.execute_impl(&mut cx.engines(), lhs, rhs, workspace)
    }

    /// Composes every member pair into the caller's `dst`,
    /// `out = alpha · compose(lhs, rhs) + beta · out` per member;
    /// [`ContractPlan::execute_into`]. `dst` must carry
    /// [`Self::output_signature`] and the operands' member count. The blocks
    /// no GEMM writes become `beta · out` on every call (a zero fill for
    /// `beta = 0`; on CUDA one fill per inactive block over all members).
    ///
    /// # Errors
    ///
    /// As [`Self::execute`], plus the same typed errors for `dst`, before
    /// any write; any error follows the batched module's failure rule.
    pub fn execute_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        lhs: &StackedTensorMap<R, D, S>,
        rhs: &StackedTensorMap<R, D, S>,
        dst: Dest<'_, StackedTensorMap<R, D, S>, D>,
        workspace: &mut ContractWorkspace<R, D, S>,
    ) -> Result<(), Error> {
        self.0
            .execute_into_impl(&mut cx.engines(), lhs, rhs, dst, workspace)
    }
}

impl<R, D, S> ContractWorkspace<R, D, S> {
    /// Moves the output of the last successful call to the caller; `None`
    /// after a failed call (the batched module's failure rule).
    pub fn take_output(&mut self) -> Option<StackedTensorMap<R, D, S>> {
        self.output.take_output()
    }
}

impl<R, D, S: PreparedExec<R, D>> ContractWorkspace<R, D, S> {
    /// Retained output payload and replay scratch (on CUDA, device payload
    /// and Host layout scratch), plus on Host the dense executors' kept GEMM
    /// staging (job records, geometry index, plan-handle slots, costs and
    /// lane tables, charged by capacity). GEMM plans are not counted: they
    /// live in the process-global geometry-plan cache. On CUDA the zero and
    /// `1` templates of the fills are not counted: they are bounded by the
    /// largest fill of one call, not by what the member count sizes.
    pub fn retained_bytes(&self) -> usize {
        self.members.retained_bytes()
            + self.host_context.dense_scratch_bytes()
            + S::retained_scratch_bytes(EXEC, self)
            + self
                .output
                .buffers()
                .map(|output| {
                    S::retained_payload_bytes(
                        EXEC,
                        &output.storage,
                        output.members.saturating_mul(output.member_len),
                    )
                })
                .sum::<usize>()
    }
}

#[cfg(test)]
#[path = "contract_batch/failure_tests.rs"]
mod failure_tests;

#[cfg(test)]
#[path = "contract_batch/fermionic_unit_tests.rs"]
mod fermionic_unit_tests;
