use super::cuda_storage::CudaAdmission;
use super::transform_ops::TransformIntoSource;
use super::twist_flip::TwistExec;
use super::*;

/// The device replay of the one tree-transform body
/// ([`TensorMap::permute`], [`TensorMap::permute_into`] and their siblings).
///
/// The device replay does not use the staging's Host context, and nothing
/// reached under the device lease leases again
/// (`std::sync::Mutex` is not re-entrant); the placement check is the first
/// thing under it, before any device write.
///
/// Rules of either admission mode with `f64` categorical coefficients have
/// it, checked Generic (outer multiplicity) included:
///
/// ```
/// use symtn::sector::LieGroupFusionRule;
/// use symtn::{CudaStorage, TensorMap};
/// use symtn::bounds::CudaPayload;
///
/// fn checked_generic_device_transforms<D: CudaPayload>(engine: &mut dyn symtn::Engine, tensor: &TensorMap<LieGroupFusionRule, D, CudaStorage<D>>) {
///     let _ = tensor.permute(engine, &[1], &[0]);
///     let _ = tensor.braid(engine, &[1], &[0], &[0, 1]);
///     let _ = tensor.transpose(engine, &[1], &[0]);
///     let _ = tensor.repartition(engine, 0);
/// }
/// ```
///
/// A provider with complex categorical coefficients is excluded by this
/// impl's bound, so it is a compile-time boundary:
///
/// ```compile_fail
/// use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory};
/// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;
/// use symtn::{CudaStorage, TensorMap};
///
/// fn no_generic_cuda_permute(engine: &mut dyn symtn::Engine, tensor: &TensorMap<Table, f64, CudaStorage>) {
///     let _ = tensor.permute(engine, &[1], &[0]);
/// }
/// ```
///
/// The multiplicity-free device methods compile, for either device payload:
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::{CudaStorage, TensorMap};
/// use symtn::bounds::CudaPayload;
///
/// fn device_permute<D: CudaPayload>(engine: &mut dyn symtn::Engine, tensor: &TensorMap<U1FusionRule, D, CudaStorage<D>>) {
///     let _ = tensor.permute(engine, &[1], &[0]);
///     let _ = tensor.braid(engine, &[1], &[0], &[0, 1]);
///     let _ = tensor.transpose(engine, &[1], &[0]);
///     let _ = tensor.repartition(engine, 0);
/// }
/// ```
impl<R, D> TransformExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn replay_owned<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: TreeReplay<'_, D, C>,
        t: &TensorMap<R, D, Self>,
        alpha: D,
    ) -> Result<Self, TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let source = cuda_transform_source(t.owned_body().map(|body| body.data.as_ref()))?;
        let required_len = replay.destination.required_len();
        let TreeReplay {
            structure,
            destination,
            source: source_structure,
            ..
        } = replay;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let (cuda, executor) = lease.split();
        ensure_cuda_owns(cuda, "transform", &[&source.0])?;
        // Why not report an inexpressible destination layout before spending
        // this allocation: a returning transform cannot produce one. Its
        // destination is the staged one, i.e. the canonical final-homspace
        // layout, never derived from the source's strides, and block strides
        // are `usize`, so both arms of the executor's layout rejection are
        // unreachable here; the buffer is this kernel's own and is dropped on
        // any error, so no caller-visible state is touched either way. An
        // existing destination is the caller's, so `replay_into` has no such
        // argument and the executor validates before it writes.
        let mut output = CudaStorage::zeros(cuda, required_len).map_err(Error::from)?;
        executor
            .replay(
                cuda,
                structure,
                destination,
                source_structure,
                &mut output,
                source,
                alpha,
                CudaTreeTransformDestination::Overwrite,
            )
            .map_err(TransformExecError::Replay)?;
        drop(lease);
        Ok(output)
    }

    /// The executor admits the task, the prepared-structure layout and the
    /// prepared workspace before its first submission, so a rejected
    /// replay leaves the caller's destination byte-identical.
    fn replay_into<C: Copy + Send + Sync + 'static>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        replay: TreeReplay<'_, D, C>,
        source: TransformIntoSource<'_, D, Self, C>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), TransformExecError>
    where
        D: RecouplingCoefficientAction<C>,
    {
        let TransformIntoSource::Stored(source) = source else {
            return Err(internal_layout_error("CUDA tensors hold no compact data").into());
        };
        let TreeReplay {
            structure,
            destination: destination_structure,
            source: source_structure,
            ..
        } = replay;
        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let (cuda, executor) = lease.split();
        ensure_cuda_owns(cuda, "transform_into", &[&source.0, &destination.0])?;
        executor
            .replay(
                cuda,
                structure,
                destination_structure,
                source_structure,
                destination,
                source,
                alpha,
                CudaTreeTransformDestination::Axpby(beta),
            )
            .map_err(TransformExecError::Replay)
    }
}

/// The dense device payload of an owned transform input. Device tensors hold
/// no compact data — `place` densifies and every device kernel outputs
/// dense — and a lazy adjoint is lowered onto its parent before staging.
fn cuda_transform_source<D: CudaPayload>(
    data: Option<&TypedData<D, CudaStorage<D>>>,
) -> Result<&CudaStorage<D>, Error> {
    match data {
        Some(TypedData::Dense(storage)) => Ok(storage),
        _ => Err(internal_layout_error("owned dense CUDA transform input")),
    }
}

impl<R, D> TwistExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn scale_blocks<C: TwistCoefficient<D>>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        factor_of: &dyn Fn(&BlockKey) -> C,
        operation: &'static str,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let src = t.direct_cuda_storage(operation)?;
        let space = t.logical_space().clone();
        let required_len = space.space().required_len();
        let blocks = cuda_twist_regions::<D, C, _>(
            space.space(),
            symtn_core::AllRegions,
            &|_, key| factor_of(key),
            operation,
        )?;

        let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, src))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, operation, &[&src.0])?;
        TensorMap::<R, D, Self>::validate_cuda_owned_len(required_len, src.len())?;
        let mut dst = CudaStorage::zeros(cuda, required_len)?;
        cuda_scale_regions_into(cuda, src, &blocks, &mut dst)?;
        drop(lease);
        Ok(TensorMap {
            repr: owned_repr(TypedTensorBody::dense(space, dst)),
        })
    }
}

/// `dst` region by region: each `(region, factor)` of `src` scaled into the
/// same region of a zeroed `dst`; the device twist body on a whole payload or
/// one part.
pub(super) fn cuda_scale_regions_into<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    src: &CudaStorage<D>,
    blocks: &[(symtn_dense::CudaRegion, D)],
    dst: &mut CudaStorage<D>,
) -> Result<(), Error> {
    {
        for (region, factor) in blocks {
            // A ribbon twist is never zero, so the factor rides the descriptor
            // scale: no coefficient buffer, and CUDA still has to read the
            // source rather than skipping it as it may for a zero alpha. That
            // keeps NaN and real infinities propagating as on Host. A factor-1
            // block is the primitive's bit-exact copy, as on Host; a complex
            // infinity under a factor -1 follows the device multiply.
            symtn_dense::cuda_region_axpby::<D>(
                cuda,
                &src.0,
                region,
                false,
                *factor,
                symtn_dense::CudaRegionCoefficient::One,
                symtn_dense::CudaRegionBeta::Overwrite,
                &mut dst.0,
                region,
            )
            .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))?;
        }
    }
    Ok(())
}

/// The device lowering of a twist, on the Host before the lease: one region
/// per block with that block's factor as the descriptor scale. A block whose
/// factor is 1 still has to be moved — the output starts as zeros, where the
/// Host started from a copy of the source. No provider is queried here.
pub(super) fn cuda_twist_regions<D, C, S>(
    space: &DynamicFusionMapSpace,
    subset: S,
    factor_of: &dyn Fn(usize, &BlockKey) -> C,
    operation: &'static str,
) -> Result<Vec<(symtn_dense::CudaRegion, D)>, Error>
where
    D: CudaPayload,
    C: TwistCoefficient<D>,
    S: symtn_core::RegionSubset,
{
    let structure = space.structure();
    let mut blocks = Vec::with_capacity(structure.block_count());
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let Some(offset) = subset.locate_block(block.key(), block.offset()) else {
            continue;
        };
        let region =
            symtn_dense::CudaRegion::new(block.shape().to_vec(), block.strides().to_vec(), offset)
                .and_then(|region| region.validate_as_destination(operation).map(|()| region))
                .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))?;
        blocks.push((region, factor_of(index, block.key()).as_data()));
    }
    Ok(blocks)
}
