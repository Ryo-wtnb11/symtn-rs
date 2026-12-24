use super::cuda_storage::CudaAdmission;
use super::*;
use crate::typed::batched::{stacked_len, StackContractExec};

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

/// The device member replay. Its transformed operands and core destination
/// live in the engine's contraction scratch, as an eager contraction's do.
impl<R, D> StackContractExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn contract_members_owned(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        lhs: &Self,
        rhs: &Self,
    ) -> Result<Self, TransformExecError> {
        stacked_len::<D>(replay.destination_len, members)?;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, lhs))?;
        ensure_cuda_owns(&lease, "contract", &[&lhs.0, &rhs.0])?;
        replay.resolution.admit_cuda_members()?;
        // Zeroed: an output no transform writes keeps its inactive blocks.
        let mut dst = CudaStorage::zeros_members(&mut lease, replay.destination_len, members)?;
        let init = symtn_tensors::ContractDestinationInit::Zeroed;
        let one = D::from_real(1.0);
        replay_members(&mut lease, &replay, members, &mut dst, lhs, rhs, one, init)?;
        drop(lease);
        Ok(dst)
    }

    /// The route and every region are admitted before the first write to `dst`,
    /// so a rejected replay leaves the caller's destination byte-identical.
    fn contract_members_into(
        engines: &mut Engines<'_>,
        replay: ContractReplay<'_, D, f64>,
        members: usize,
        dst: &mut Self,
        lhs: &Self,
        rhs: &Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError> {
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, lhs))?;
        ensure_cuda_owns(&lease, "contract_into", &[&lhs.0, &rhs.0, &dst.0])?;
        replay.resolution.admit_cuda_members()?;
        let init = symtn_tensors::ContractDestinationInit::Axpby(beta);
        replay_members(&mut lease, &replay, members, dst, lhs, rhs, alpha, init)
    }
}

#[allow(clippy::too_many_arguments)]
fn replay_members<D: CudaPayload>(
    lease: &mut crate::engine_lease::CudaCall<'_>,
    replay: &ContractReplay<'_, D, f64>,
    members: usize,
    dst: &mut CudaStorage<D>,
    lhs: &CudaStorage<D>,
    rhs: &CudaStorage<D>,
    alpha: D,
    init: symtn_tensors::ContractDestinationInit<D>,
) -> Result<(), TransformExecError> {
    let (cuda, transforms, scratch, core_gemms) = lease.split_contract();
    symtn_tensors::execute_storage_contract_members_cuda(
        cuda,
        transforms,
        scratch,
        core_gemms,
        replay.resolution,
        (replay.destination, dst),
        (replay.lhs, lhs),
        (replay.rhs, rhs),
        members,
        alpha,
        init,
    )
    .map_err(TransformExecError::Replay)
}
