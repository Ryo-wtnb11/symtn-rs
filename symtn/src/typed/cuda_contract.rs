use super::cuda_storage::CudaAdmission;
use super::*;

/// The device trace kernel: the terms compiled on the Host, replayed on the
/// caller's CUDA engine, the placement checked first. Device coefficients
/// are `f64`, so a rule with complex symbols does not compile here:
///
/// ```compile_fail,E0599
/// use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory};
/// use symtn::{Complex64, CudaStorage, Engine, TensorMap};
/// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;
///
/// fn no_table_device_trace(engine: &mut dyn Engine, t: &TensorMap<Table, Complex64, CudaStorage<Complex64>>) {
///     let _ = t.trace_pairs(engine, &[(0, 1)]);
/// }
/// ```
impl<R, D> TraceExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    /// The zeroed device output, then every term accumulates (`beta = 1`), so
    /// no `beta` pass is submitted.
    fn trace_owned<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        structure: &symtn_tensors::TensorTraceFusionStructure<C>,
        _dst_nout: usize,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let src = cuda_trace_source(source, compact)?;
        let required_len = structure.dst_structure().required_len();
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, src))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, "trace", &[&src.0])?;
        // The accumulating replay starts from these zeros.
        let mut output = CudaStorage::zeros(cuda, required_len).map_err(Error::from)?;
        symtn_tensors::tensortrace_fusion_structure_into_on_cuda(
            cuda,
            structure,
            structure.dst_structure(),
            &mut output,
            source.storage_body().space.space().structure(),
            src,
            alpha,
            D::from_real(1.0),
        )
        .map_err(TransformExecError::Replay)?;
        drop(lease);
        Ok(output)
    }

    /// The executor admits every region before its first submission, so a
    /// rejected replay leaves the caller's destination byte-identical.
    fn trace_into<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        structure: &symtn_tensors::TensorTraceFusionStructure<C>,
        compact: Option<D>,
        source: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let src = cuda_trace_source(source, compact)?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, src))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, "trace_into", &[&src.0, &destination.0])?;
        symtn_tensors::tensortrace_fusion_structure_into_on_cuda(
            cuda,
            structure,
            structure.dst_structure(),
            destination,
            source.storage_body().space.space().structure(),
            src,
            alpha,
            beta,
        )
        .map_err(TransformExecError::Replay)
    }
}

/// The dense device payload a trace reads. Device tensors hold no compact
/// data, so the compact arm never answers on the device.
fn cuda_trace_source<R, D: CudaPayload>(
    source: &TensorMap<R, D, CudaStorage<D>>,
    compact: Option<D>,
) -> Result<&CudaStorage<D>, Error> {
    match compact {
        None => cuda_contract_operand(source),
        Some(_) => Err(internal_layout_error("CUDA tensors hold no compact data")),
    }
}

/// The CUDA operation context a prepared stack replay holds from its output
/// upload through its replay. Nominally public only to name
/// [`PreparedExec::MembersLease`]; it is not reachable outside the crate.
#[doc(hidden)]
pub struct CudaMembersLease<'e>(crate::engine_lease::CudaCall<'e>);

/// The device prepared-batch kernels: the members' plan entries, lease,
/// upload and replay of the one prepared plan body.
impl<R, D> PreparedExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission<Mode = MultiplicityFreeAdmissionMode>
        + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaPayload,
{
    type MembersLease<'e> = CudaMembersLease<'e>;

    fn lease_members<'e>(
        engines: &'e mut Engines<'_>,
        operand: &Self,
        workspace: &mut ContractWorkspace<R, D, Self>,
    ) -> Result<CudaMembersLease<'e>, Error> {
        let lease =
            match crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, operand)) {
                Ok(lease) => lease,
                Err(error) => {
                    workspace.drop_device_state(None);
                    return Err(error);
                }
            };
        if workspace.cuda_engine != Some(lease.identity()) {
            workspace.drop_device_state(Some(lease.identity()));
        }
        Ok(CudaMembersLease(lease))
    }

    fn zeroed_members(
        lease: &mut CudaMembersLease<'_>,
        total: usize,
        member_len: usize,
        members: usize,
    ) -> Result<Self, Error> {
        debug_assert_eq!(member_len.checked_mul(members), Some(total));
        Ok(CudaStorage::zeros_members(
            &mut lease.0,
            member_len,
            members,
        )?)
    }

    fn contract_members(
        plan: &ContractPlan<R, D, Self>,
        workspace: &mut ContractWorkspace<R, D, Self>,
        lease: &mut CudaMembersLease<'_>,
        dst: &mut Self,
        lhs: (&Arc<BlockStructure>, &Self),
        rhs: (&Arc<BlockStructure>, &Self),
        members: usize,
        alpha: D,
        init: symtn_tensors::ContractDestinationInit<D>,
    ) -> Result<(), Error> {
        let (cuda, _, _, core_gemms) = lease.0.split_contract();
        symtn_tensors::execute_storage_contract_members_cuda(
            cuda,
            &plan.resolution,
            (plan.space.space().structure(), dst),
            lhs,
            rhs,
            &mut workspace.members_cuda,
            core_gemms,
            members,
            alpha,
            init,
        )?;
        Ok(())
    }

    fn owns_output(lease: &CudaMembersLease<'_>, buffer: &Self) -> bool {
        ensure_cuda_owns(&lease.0, "prepared_contract", &[&buffer.0]).is_ok()
    }

    fn retained_scratch_bytes(workspace: &ContractWorkspace<R, D, Self>) -> usize {
        workspace.members_cuda.retained_bytes()
    }

    fn retained_payload_bytes(_payload: &Self, len: usize) -> usize {
        len.saturating_mul(std::mem::size_of::<D>())
    }
}

/// The device contraction kernel: the route planned on the Host, replayed on
/// the device. Every transform structure, core plan, borrow decision and the
/// destination come from the one planner the Host uses, with the
/// fully-direct-core capabilities of the device executor.
impl<R, D> ContractExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn contract_owned<C: symtn_tensors::DenseBlockScalar>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: ContractReplay<'_, D, C>,
        lhs: &TensorMap<R, D, Self>,
        rhs: &TensorMap<R, D, Self>,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let (lhs, rhs) = (cuda_contract_operand(lhs)?, cuda_contract_operand(rhs)?);
        let ContractReplay {
            resolution,
            destination,
            destination_len,
            lhs: lhs_structure,
            rhs: rhs_structure,
            ..
        } = replay;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, lhs))?;
        let (cuda, transforms, scratch, core_gemms) = lease.split_contract();
        ensure_cuda_owns(cuda, "contract", &[&lhs.0, &rhs.0])?;
        let mut dst = CudaStorage::zeros(cuda, destination_len).map_err(Error::from)?;
        symtn_tensors::execute_storage_contract_resolution_on_cuda(
            cuda,
            transforms,
            scratch,
            core_gemms,
            resolution,
            (destination, &mut dst),
            (lhs_structure, lhs),
            (rhs_structure, rhs),
            D::from_real(1.0),
            symtn_tensors::ContractDestinationInit::Zeroed,
        )
        .map_err(TransformExecError::Replay)?;
        drop(lease);
        Ok(dst)
    }

    /// The route executor admits every region before its first submission,
    /// so a rejected replay leaves the caller's destination byte-identical.
    fn contract_into<C: symtn_tensors::DenseBlockScalar>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: ContractReplay<'_, D, C>,
        lhs: &TensorMap<R, D, Self>,
        rhs: &TensorMap<R, D, Self>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let (lhs, rhs) = (cuda_contract_operand(lhs)?, cuda_contract_operand(rhs)?);
        let ContractReplay {
            resolution,
            destination: destination_structure,
            lhs: lhs_structure,
            rhs: rhs_structure,
            ..
        } = replay;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, lhs))?;
        let (cuda, transforms, scratch, core_gemms) = lease.split_contract();
        ensure_cuda_owns(cuda, "contract_into", &[&lhs.0, &rhs.0, &destination.0])?;
        symtn_tensors::execute_storage_contract_resolution_on_cuda(
            cuda,
            transforms,
            scratch,
            core_gemms,
            resolution,
            (destination_structure, destination),
            (lhs_structure, lhs),
            (rhs_structure, rhs),
            alpha,
            symtn_tensors::ContractDestinationInit::Axpby(beta),
        )
        .map_err(TransformExecError::Replay)
    }
}

/// The dense device payload a contraction operand stores: its own, or a
/// lazy adjoint's parent's. Device tensors hold no compact data — `place`
/// densifies and every device kernel outputs dense.
fn cuda_contract_operand<R, D: CudaPayload>(
    t: &TensorMap<R, D, CudaStorage<D>>,
) -> Result<&CudaStorage<D>, Error> {
    match t.storage_body().data.as_ref() {
        TypedData::Dense(storage) => Ok(storage),
        TypedData::Diagonal(_) => Err(internal_layout_error("CUDA tensors hold no compact data")),
    }
}
