use super::cuda_storage::CudaAdmission;
use super::*;

/// Placing for a `CudaEngine` uploads a Host payload of every base-family
/// dtype: `f64`, `Complex64`, `f32` and `Complex32`. Single precision moves
/// exactly half the bytes of its double-precision twin for the same fixture,
/// in the same number of transfer and allocation calls. What single precision
/// does *not* open is the device factorization family — see
/// [`CudaFactorizationPayload`].
///
/// ```
/// use num_complex::Complex32;
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{CudaEngine, TensorMap};
///
/// fn c32_upload(engine: &mut CudaEngine, tensor: &TensorMap<U1FusionRule, Complex32>) {
///     let _ = tensor.place(engine);
/// }
/// ```
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{CudaEngine, TensorMap};
///
/// fn f32_upload(engine: &mut CudaEngine, tensor: &TensorMap<U1FusionRule, f32>) {
///     let _ = tensor.place(engine);
/// }
/// ```
///
/// A rule with complex categorical coefficients has no device path. The
/// payload itself uploads (storage only), but every device operation
/// needs `Scalar = f64` symbols, so using it is a compile-time boundary
/// rather than a runtime error:
///
/// ```compile_fail
/// use num_complex::Complex64;
/// use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory};
/// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;
/// use symtn::typed::{CudaEngine, Error, TensorMap};
///
/// fn no_table_device_svd(engine: &mut CudaEngine, tensor: &TensorMap<Table, Complex64>) -> Result<(), Error> {
///     let device = tensor.place(engine)?;
///     let _ = device.svd_compact(engine, &[0], &[1]);
///     Ok(())
/// }
/// ```
///
/// The Host `twist` of such a rule exists, but the device twist keeps
/// its `Scalar = f64` bound:
///
/// ```compile_fail
/// use num_complex::Complex64;
/// use symtn::sector::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode, TableCategory};
/// type Table = CategoryRule<TableCategory, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;
/// use symtn::typed::{CudaEngine, Direction, Error, TensorMap};
///
/// fn no_table_device_twist(engine: &mut CudaEngine, tensor: &TensorMap<Table, Complex64>) -> Result<(), Error> {
///     let device = tensor.place(engine)?;
///     let _ = device.twist(engine, &[0], Direction::Forward);
///     Ok(())
/// }
/// ```
impl<D: CudaPayload> PlaceExec<D, CudaEngine> for Vec<D> {
    type Dest = CudaStorage<D>;

    fn place_tensor<R>(
        engine: &mut CudaEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D, CudaStorage<D>>, Error> {
        let mut lease = crate::runtime::cuda_call(engine)?;
        let body = tensor.storage_body();
        let elements = match body.data.as_ref() {
            TypedData::Dense(data) => data.len(),
            TypedData::Diagonal(_) => body.space.space().required_len()?,
        };
        admit_device_bytes::<D>(&lease, elements)?;
        let cuda = &mut *lease;
        let upload = |body: &Arc<TypedTensorBody<R, D>>| {
            let storage = match body.data.as_ref() {
                TypedData::Dense(data) => CudaStorage::upload(cuda, data)?,
                TypedData::Diagonal(spectrum) => {
                    let dense = symtn_matrixalgebra::seam::diagonal_bond_data(
                        body.space.space(),
                        spectrum,
                        &|value| value,
                    )?;
                    CudaStorage::upload_owned(cuda, dense)?
                }
            };
            Ok::<_, Error>(Arc::new(TypedTensorBody::dense(
                body.space.clone(),
                storage,
            )))
        };

        let repr = match &tensor.repr {
            TypedTensorRepr::Owned(body) => TypedTensorRepr::Owned(upload(body)?),
            TypedTensorRepr::Adjoint(view) => TypedTensorRepr::Adjoint(Arc::new(
                TypedAdjointView::new(upload(&view.parent)?, view.adjoint.clone()),
            )),
        };
        Ok(TensorMap {
            runtime: tensor.runtime.clone(),
            repr,
        })
    }

    fn place_stack<R>(
        engine: &mut CudaEngine,
        _: ExecToken,
        stack: &StackedTensorMap<R, D>,
    ) -> Result<StackedTensorMap<R, D, CudaStorage<D>>, Error> {
        let lease = crate::runtime::cuda_call(engine)?;
        admit_device_bytes::<D>(&lease, stack.storage.len())?;
        let storage = CudaStorage::upload_members(
            &lease,
            stack.storage.clone(),
            stack.member_len,
            stack.members,
        )?;
        Ok(stack.with_storage(storage, stack.members))
    }
}

impl<D: CudaPayload> PlaceExec<D, CudaEngine> for CudaStorage<D> {
    type Dest = Self;

    fn place_tensor<R>(
        engine: &mut CudaEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let lease = crate::runtime::cuda_call(engine)?;
        let TypedData::Dense(storage) = tensor.storage_body().data.as_ref() else {
            unreachable!("typed CUDA storage is never compact")
        };
        ensure_cuda_owns(&lease, "place", &[&storage.0])?;
        Ok(tensor.clone())
    }

    fn place_stack<R>(
        engine: &mut CudaEngine,
        _: ExecToken,
        stack: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, Self>, Error> {
        let mut lease = crate::runtime::cuda_call(engine)?;
        ensure_cuda_owns(&lease, "place", &[&stack.storage.0])?;
        admit_device_bytes::<D>(&lease, stack.member_len * stack.members)?;
        // Why not an identity `gather_members`: it uploads its index table,
        // so staying put would cross the boundary. One device-to-device
        // copy of the `[member_len, members]` buffer moves nothing to or
        // from the Host. The new buffer is zeroed first only because the
        // backend allocates no uninitialized device buffer.
        let mut storage =
            CudaStorage::<D>::zeros_members(&mut lease, stack.member_len, stack.members)?;
        cuda_copy_region_into::<D>(
            &mut lease,
            &mut storage.0,
            0,
            stack.member_len,
            &stack.storage.0,
            stack.member_len,
            stack.members,
        )
        .map_err(dense_err)?;
        Ok(stack.with_storage(storage, stack.members))
    }
}

/// Device storage is never implicitly host-readable; placing for a
/// [`CpuEngine`] is the download:
///
/// ```compile_fail
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{CudaStorage, TensorMap};
///
/// fn no_device_slice(tensor: &TensorMap<U1FusionRule, f64, CudaStorage>) {
///     let _ = tensor.dense_data();
/// }
/// ```
impl<D: CudaPayload> PlaceExec<D, CpuEngine> for CudaStorage<D> {
    type Dest = Vec<D>;

    fn place_tensor<R>(
        engine: &mut CpuEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D>, Error> {
        admit_host_engine(&mut Engines::single(engine))?;
        let download = |body: &Arc<TypedTensorBody<R, D, CudaStorage<D>>>| {
            let TypedData::Dense(storage) = body.data.as_ref() else {
                unreachable!("typed CUDA storage is never compact")
            };
            let data = storage.download_by_owner()?;
            Ok::<_, Error>(Arc::new(TypedTensorBody::dense(body.space.clone(), data)))
        };

        let repr = match &tensor.repr {
            TypedTensorRepr::Owned(body) => TypedTensorRepr::Owned(download(body)?),
            TypedTensorRepr::Adjoint(view) => TypedTensorRepr::Adjoint(Arc::new(
                TypedAdjointView::new(download(&view.parent)?, view.adjoint.clone()),
            )),
        };
        Ok(TensorMap {
            runtime: tensor.runtime.clone(),
            repr,
        })
    }

    fn place_stack<R>(
        engine: &mut CpuEngine,
        _: ExecToken,
        stack: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D>, Error> {
        admit_host_engine(&mut Engines::single(engine))?;
        let storage = stack.storage.download_by_owner()?;
        Ok(stack.with_storage(storage, stack.members))
    }
}

/// Refuses a placement that allocates `elements` of `D` on the engine's
/// device when they exceed what that device has available
/// ([`Error::DeviceMemory`]), before anything is allocated or transferred.
pub(super) fn admit_device_bytes<D>(
    lease: &symtn_dense::CudaDenseContext<'_>,
    elements: usize,
) -> Result<(), Error> {
    if elements == 0 {
        return Ok(());
    }
    let needed = elements.saturating_mul(std::mem::size_of::<D>());
    let available = lease.available_bytes();
    if needed > available {
        return Err(Error::DeviceMemory {
            device: symtn_core::Device::Cuda(lease.device()),
            needed,
            available,
        });
    }
    Ok(())
}

impl<R, D: CudaPayload> TensorMap<R, D, CudaStorage<D>> {
    pub(super) fn direct_cuda_storage(
        &self,
        operation: &'static str,
    ) -> Result<&CudaStorage<D>, Error> {
        match &self.repr {
            TypedTensorRepr::Owned(body) => match body.data.as_ref() {
                TypedData::Dense(storage) => Ok(storage),
                TypedData::Diagonal(_) => Err(Error::UnsupportedOnDevice(format!(
                    "{operation} requires dense CUDA storage"
                ))),
            },
            TypedTensorRepr::Adjoint(_) => Err(Error::UnsupportedOnDevice(format!(
                "{operation} does not support lazy adjoint CUDA operands"
            ))),
        }
    }

    /// The payload-length half of a CUDA operand's admission; its engine
    /// ownership is [`ensure_cuda_owns`], checked first.
    pub(super) fn validate_cuda_owned_len(
        required_len: usize,
        actual_len: usize,
    ) -> Result<(), Error> {
        if actual_len != required_len {
            return Err(internal_layout_error(
                "CUDA payload length does not match its admitted tensor space",
            ));
        }
        Ok(())
    }

    /// An owned dense result on this operand's logical space.
    pub(super) fn with_owned_cuda_storage(&self, storage: CudaStorage<D>) -> Self {
        Self {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(
                self.logical_space().clone(),
                storage,
            )),
        }
    }
}

impl<R, D> MaterializeExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn materialize(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        source: &Self,
        map: Option<&symtn_tensors::AdjointBlockMap<'_>>,
    ) -> Result<Self, Error> {
        let required_len = t.logical_space().space().required_len()?;
        let adjoint = map
            .map(|map| {
                ensure_adjoint_blocks_disjoint(map)?;
                cuda_adjoint_lowering(map, symtn_core::AllRegions, symtn_core::AllRegions, 0)
            })
            .transpose()?;

        let mut lease = crate::runtime::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, "materialize", &[&source.0])?;
        let output = cuda_materialize(cuda, source, required_len, adjoint)?;
        drop(lease);
        Ok(output)
    }
}

/// The device materialize body on a whole payload or one part of
/// `len` elements: a copy of `source`, or with `adjoint` its lowered
/// transpose (conjugated for a complex payload) in one launch of the move
/// kernel, whose table holds one item per block.
pub(super) fn cuda_materialize<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    len: usize,
    adjoint: Option<CudaAdjointLowering>,
) -> Result<CudaStorage<D>, Error> {
    let dense_err = |err| Error::from(symtn_tensors::OperationError::Dense(err));
    let Some(CudaAdjointLowering { copies }) = adjoint else {
        return Ok(source.gather_members(cuda, len, 1, &[0])?);
    };
    // Every check runs before the first device call.
    let items = adjoint_move_items(&copies, len, D::IS_COMPLEX)?;
    let host = adjoint_move_table(&items)?;
    // Zero-filled only because the backend allocates no uninitialized
    // device buffer; the launch overwrites every element.
    let mut output = CudaStorage::<D>::zeros(cuda, len)?;
    let Some(table) = symtn_dense::CudaMoveTable::upload(cuda, &host).map_err(dense_err)? else {
        return Ok(output);
    };
    // `CudaMoveTableHost::build`'s obligation, that distinct items write
    // disjoint elements: the items' destinations are the blocks of the
    // adjoint layout, which the caller admitted through
    // [`ensure_adjoint_blocks_disjoint`], i.e.
    // `symtn_core::validate_block_storage_injective` (the check that raises
    // `CoreError::OverlappingBlockStorage`); a part's held regions are
    // rebased without overlap by `symtn_core::PartRegions::new`, which
    // raises the same error. Source and destination are distinct
    // allocations, since the output is fresh.
    symtn_dense::cuda_move_launch::<D>(
        cuda,
        &table,
        0,
        symtn_dense::CudaMoveOperands {
            source: &source.0,
            destination: &mut output.0,
            workspace: None,
            coefficients: None,
            second: None,
        },
        D::ONE,
        symtn_dense::CudaRegionBeta::Overwrite,
    )
    .map_err(dense_err)?;
    Ok(output)
}

/// The adjoint blocks are the destinations of one move launch, whose items
/// must write disjoint elements (`CudaMoveTableHost::build`); a reader of
/// the copies owes no such proof. O(1) for a canonical layout, which records
/// its tiling proof when built.
pub(super) fn ensure_adjoint_blocks_disjoint(
    map: &symtn_tensors::AdjointBlockMap<'_>,
) -> Result<(), Error> {
    Ok(symtn_core::validate_block_storage_injective(
        map.adjoint_space().structure(),
    )?)
}

/// One unit-coefficient move per lowered block, conjugating the read for a
/// complex payload. A unit move under `alpha = 1` and overwrite stores the
/// source bits, and the kernel's conjugate negates the imaginary part, so
/// the result is the Host's bit for bit (no multiplication by a complex
/// `1`, which would turn an infinite part into NaN and lose `-0`).
///
/// The blocks must tile the `len`-element output, since nothing else
/// writes it.
pub(super) fn adjoint_move_items(
    copies: &[(usize, symtn_dense::CudaRegion, symtn_dense::CudaRegion)],
    len: usize,
    conjugate: bool,
) -> Result<Vec<symtn_dense::CudaMoveItem>, Error> {
    let covered: usize = copies
        .iter()
        .map(|(_, _, destination)| destination.dims().iter().product::<usize>())
        .sum();
    if covered != len {
        return Err(internal_layout_error(
            "adjoint blocks do not tile the payload",
        ));
    }
    Ok(copies
        .iter()
        .map(|(_, source, destination)| symtn_dense::CudaMoveItem {
            kind: symtn_dense::CudaMoveKind::Move,
            dims: destination.dims().to_vec(),
            dst_strides: destination.strides().to_vec(),
            src_strides: source.strides().to_vec(),
            dst_offset: destination.offset(),
            src_offset: source.offset(),
            coefficient: None,
            theta_bits: None,
            conjugate,
            sources: None,
        })
        .collect())
}

/// The move table of `items`. An adjoint whose rank or block count the
/// encoding cannot hold is a device capability boundary; the other
/// rejections mean the lowering broke a layout invariant.
pub(super) fn adjoint_move_table(
    items: &[symtn_dense::CudaMoveItem],
) -> Result<symtn_dense::CudaMoveTableHost, Error> {
    use symtn_dense::CudaMoveTableError;
    symtn_dense::CudaMoveTableHost::build([items, &[]], &[]).map_err(|error| match error {
        CudaMoveTableError::TooLarge => Error::UnsupportedOnDevice(
            "materialize: the adjoint exceeds the move table's rank or count limits".to_string(),
        ),
        CudaMoveTableError::Overflow => {
            Error::from(symtn_tensors::OperationError::ElementCountOverflow)
        }
        CudaMoveTableError::NotInjective
        | CudaMoveTableError::OverlappingDestinations
        | CudaMoveTableError::Malformed => {
            internal_layout_error("an adjoint block is not an injective strided move")
        }
    })
}

/// The device lowering of an [`symtn_tensors::AdjointBlockMap`], on the Host
/// before the lease: the strided copies that transpose the parent (the
/// caller conjugates), for the adjoint blocks `adjoint` holds, read from the
/// parent buffer `parent` describes (both [`symtn_core::AllRegions`] for
/// whole payloads). Every adjoint block has a parent block: an admitted
/// adjoint layout is the canonical adjoint of its parent, which holds every
/// swapped tree pair. `materialize` turns the copies into one move-kernel
/// launch ([`adjoint_move_items`]); the elementwise kernels conjugate in the
/// strided read itself.
pub(super) struct CudaAdjointLowering {
    /// (parent region, output region) per block.
    /// Each tagged with the caller's `buffer` index, the buffer it reads
    /// in a multi-buffer read.
    pub(super) copies: Vec<(usize, symtn_dense::CudaRegion, symtn_dense::CudaRegion)>,
}

pub(super) fn cuda_adjoint_lowering<P, A>(
    map: &symtn_tensors::AdjointBlockMap<'_>,
    parent: P,
    adjoint: A,
    buffer: usize,
) -> Result<CudaAdjointLowering, Error>
where
    P: symtn_core::RegionSubset,
    A: symtn_core::RegionSubset,
{
    let region = |dims: Vec<usize>, strides: Vec<usize>, offset: usize| {
        symtn_dense::CudaRegion::new(dims, strides, offset)
            .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))
    };
    let space = map.adjoint_space();
    let canonical_len = space.required_len()?;
    if map.parent_space().required_len()? != canonical_len {
        return Err(internal_layout_error(
            "an adjoint layout has its parent's payload length",
        ));
    }
    let structure = space.structure();
    let mut copies = Vec::new();
    let mut covered = 0usize;
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let Some(offset) = adjoint.locate_block(block.key(), block.offset()) else {
            continue;
        };
        let shape = block.shape();
        covered += shape.iter().product::<usize>();
        let destination = region(shape.to_vec(), block.strides().to_vec(), offset)?;
        let Some(source) = map.source(block)? else {
            return Err(internal_layout_error(
                "an adjoint block has no parent block",
            ));
        };
        // Adjoint block `c` reads parent block `c`: the same coupled sector.
        let Some(source_offset) = parent.locate_block(block.key(), source.offset()) else {
            return Err(internal_layout_error(
                "the parent part does not hold a held adjoint block's parent block",
            ));
        };
        let source_strides = (0..shape.len())
            .map(|axis| source.stride(axis))
            .collect::<Result<Vec<_>, _>>()?;
        copies.push((
            buffer,
            region(shape.to_vec(), source_strides, source_offset)?,
            destination,
        ));
    }
    // Every held block is written once, so the blocks must tile exactly the
    // held regions: all of a whole payload or a part, a part's subset of its
    // regions (with gaps) when the read is split across buffers.
    if covered != adjoint.held_len(canonical_len) {
        return Err(internal_layout_error(
            "adjoint blocks do not tile the payload",
        ));
    }
    Ok(CudaAdjointLowering { copies })
}
