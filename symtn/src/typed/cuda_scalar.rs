use super::cuda_storage::CudaAdmission;
use super::*;

/// Device transfer, arithmetic, reductions, and contraction over a
/// [`CudaStorage`] payload.
///
/// The payload dtype is the only degree of freedom: structural coefficients
/// stay real (`f64` in either admission mode), and operand conjugation is
/// carried as a GEMM flag, never as a materialized conjugated buffer. All four
/// payload dtypes are admitted; see [`CudaPayload`].
///
/// Checked Generic providers have them too, with `inner` and `norm` weighted by
/// the mode's `dim(c)`:
///
/// ```
/// use symtn::sector::LieGroupFusionRule;
/// use symtn::typed::{CudaStorage, TensorMap};
///
/// fn checked_generic_device_operations(engine: &mut dyn symtn::typed::Engine,
///     lhs: &TensorMap<LieGroupFusionRule, f64, CudaStorage>,
///     rhs: &TensorMap<LieGroupFusionRule, f64, CudaStorage>,
/// ) {
///     let _ = lhs.norm(engine, 2.0);
///     let _ = lhs.inner(engine, rhs);
///     let _ = lhs.scale(engine, 2.0);
///     let _ = lhs.axpby(engine, 2.0, rhs, -3.0);
///     let _ = lhs.zeros_like(engine);
///     let _ = lhs.compose(engine, rhs);
///     let _ = lhs.trace_pairs(engine, &[(0, 1)]);
/// }
/// ```
impl<R, D: CudaPayload> TensorMap<R, D, CudaStorage<D>> {
    fn cuda_zeros_owned(
        &self,
        engines: &mut Engines<'_>,
        required_len: usize,
        source: &CudaStorage<D>,
    ) -> Result<CudaStorage<D>, Error> {
        let mut lease = crate::runtime::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, "zeros_like", &[&source.0])?;
        Self::validate_cuda_owned_len(required_len, source.len())?;
        let output = CudaStorage::zeros(cuda, required_len)?;
        #[cfg(test)]
        probe::hit(probe::Event::CudaZeroOutput);
        Ok(output)
    }
}

impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    /// Quantum-dimension-weighted Frobenius reduction over owned CUDA storage,
    /// **conjugate-linear in `lhs`** like the Host `coupled_region_inner`,
    /// returned in the wide `f64` lane before any narrowing to `D`.
    ///
    /// The conjugation is the GEMM operand flag `MatrixOp::Adjoint`: the left
    /// row-vector view of a coupled region has extent 1 along its first axis,
    /// so the adjoint strides `[len, 1]` address exactly the same elements as
    /// the identity strides `[1, 1]`, and the orientation only sets
    /// `lhs_conj`. For `D = f64` that flag is a no-op, so the reduction has
    /// the same operands and produces the same values as the unconjugated
    /// form it replaces.
    ///
    /// The device returns one scalar per coupled sector. Category weights stay
    /// with the tensor and are applied only after releasing the Runtime lock.
    ///
    /// # Accumulation contract
    ///
    /// Like the Host `coupled_region_inner`, which widens every entry, the sum
    /// accumulates in `f64` within *and* across coupled sectors at every
    /// payload dtype, so an `f32`/`Complex32` result is finite wherever the
    /// Host's is, for `norm` and `inner` alike.
    ///
    /// * **Within one coupled sector** the sum runs on the device inside the
    ///   backend GEMM, in the dtype of its operands. Tenferro offers no
    ///   widening dot or reduction: `dot_general` dispatches on the one dtype
    ///   shared by both operands and the destination (tenferro-gpu
    ///   `src/cuda/structural.rs` `dot_general_read_into_accum`), and
    ///   `DotGeneralAccumulation` carries no compute type; `vdot_read` folds
    ///   the elementwise product with the same reduce kernel, which runs in
    ///   the payload dtype (`src/cuda/structural.rs` `reduce_axes`). A
    ///   single-precision payload is therefore widened on the device first
    ///   ([`CudaStorage::widened`], Tenferro's `cast`; exact, since every
    ///   `f32` is an `f64`) and reduced in `f64`. That costs one device
    ///   allocation of twice the payload bytes and one elementwise pass per
    ///   *distinct* operand buffer — one for `norm` or `inner(a, a)`, two for
    ///   `inner(a, b)` — and no host transfer. `f64`/`Complex64` payloads take
    ///   the reduction directly and pay nothing extra.
    /// * **Across coupled sectors** the quantum-dimension weighting and the
    ///   final sum run on the host in `WideScalar::Wide`, the accumulator the
    ///   Host reductions use.
    ///
    /// Why not TensorKit's accumulation: TensorKit 0.17.1 `dot`
    /// (`src/tensors/linalg.jl`) sums `dim(c) * dot(b1, b2)` in the payload
    /// type, a `Float32` BLAS `sdot` per block, so it saturates exactly where
    /// a payload-dtype device sum would. symtn's Host semantics are strictly wider,
    /// and the device must agree with its own Host.
    fn weighted_inner_cuda(
        &self,
        engines: &mut Engines<'_>,
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
    ) -> Result<num_complex::Complex64, FacadeError<R>> {
        let space = self.logical_space().space();
        let provider = self.logical_space().provider();
        let blocks = sector_regions(space.structure(), space.nout())?
            .iter()
            .map(|region| {
                let dim =
                    <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, region.coupled())?;
                let offset = region.range().start;
                Ok((offset, 0, offset, region.rows() * region.cols(), dim))
            })
            .collect::<Result<Vec<_>, FacadeError<R>>>()?;
        Ok(cuda_weighted_inner(
            crate::typed::cuda_engine(engines, lhs),
            lhs,
            rhs,
            &blocks,
        )?)
    }
}

/// `sum_b weight_b * <lhs_b, rhs_b>` over the `(offset, len, weight)`
/// blocks of two buffers on one engine, **conjugate-linear in `lhs`** like
/// the Host `coupled_region_inner`, returned in the wide `f64` lane.
///
/// The conjugation is the GEMM operand flag `MatrixOp::Adjoint`: the left
/// row-vector view of a block has extent 1 along its first axis, so the
/// adjoint strides `[len, 1]` address exactly the same elements as the
/// identity strides `[1, 1]`, and the orientation only sets `lhs_conj`. For
/// `D = f64` that flag is a no-op.
///
/// The device returns one scalar per block; the weights are applied on the
/// Host.
///
/// # Accumulation contract
///
/// Like the Host `coupled_region_inner`, which widens every entry, the sum
/// accumulates in `f64` within *and* across blocks at every payload dtype,
/// so an `f32`/`Complex32` result is finite wherever the Host's is, for
/// `norm` and `inner` alike.
///
/// * **Within one block** the sum runs on the device inside the backend
///   GEMM, in the dtype of its operands. Tenferro offers no widening dot or
///   reduction: `dot_general` dispatches on the one dtype shared by both
///   operands and the destination (tenferro-gpu `src/cuda/structural.rs`
///   `dot_general_read_into_accum`), and `DotGeneralAccumulation` carries no
///   compute type; `vdot_read` folds the elementwise product with the same
///   reduce kernel, which runs in the payload dtype (`src/cuda/structural.rs`
///   `reduce_axes`). A single-precision payload is therefore widened on the
///   device first ([`CudaStorage::widened`], Tenferro's `cast`; exact, since
///   every `f32` is an `f64`) and reduced in `f64`. That costs one device
///   allocation of twice the payload bytes and one elementwise pass per
///   *distinct* operand buffer — one for `norm` or `inner(a, a)`, two for
///   `inner(a, b)` — and no host transfer. `f64`/`Complex64` payloads take
///   the reduction directly and pay nothing extra.
/// * **Across blocks** the weighting and the final sum run on the host in
///   `WideScalar::Wide`, the accumulator the Host reductions use.
///
/// Why not TensorKit's accumulation: TensorKit 0.17.1 `dot`
/// (`src/tensors/linalg.jl`) sums `dim(c) * dot(b1, b2)` in the payload
/// type, a `Float32` BLAS `sdot` per block, so it saturates exactly where a
/// payload-dtype device sum would. symtn's Host semantics are strictly
/// wider, and the device must agree with its own Host.
pub(super) fn cuda_weighted_inner<D: CudaPayload>(
    engine: &mut dyn Engine,
    lhs: &CudaStorage<D>,
    rhs: &CudaStorage<D>,
    blocks: &[InnerBlock],
) -> Result<num_complex::Complex64, Error> {
    let mut total = num_complex::Complex64::new(0.0, 0.0);
    cuda_block_inners(engine, lhs, &[rhs], blocks, |_, value| total += value)?;
    Ok(total)
}

/// One block of a weighted inner: `(lhs offset, rhs buffer, rhs offset,
/// len, weight)`.
pub(super) type InnerBlock = (usize, usize, usize, usize, f64);

/// [`cuda_weighted_inner`] block by block, the rhs read from one of the
/// buffers `rhs`: `each(index, weight * <lhs_b, rhs_b>)` in block order, in
/// the wide `f64` lane. Summed in block order from zero, the values give
/// [`cuda_weighted_inner`] bit for bit.
pub(super) fn cuda_block_inners<D: CudaPayload>(
    engine: &mut dyn Engine,
    lhs: &CudaStorage<D>,
    rhs: &[&CudaStorage<D>],
    blocks: &[InnerBlock],
    each: impl FnMut(usize, num_complex::Complex64),
) -> Result<(), Error> {
    match D::DTYPE {
        symtn_dense::DenseDType::F32 => {
            cuda_weighted_inner_widened::<D, f64>(engine, lhs, rhs, blocks, each)
        }
        symtn_dense::DenseDType::C32 => {
            cuda_weighted_inner_widened::<D, num_complex::Complex64>(engine, lhs, rhs, blocks, each)
        }
        _ => cuda_weighted_inner_wide(engine, lhs, rhs, blocks, each),
    }
}

/// [`cuda_weighted_inner`] for a single-precision payload: both operands
/// widened to the double-precision lane `E` on the device, one cast when
/// they are the same buffer.
///
/// Why widen rather than rescale by `norm(Inf)`: the reference only needs
/// *some* overflow-safe sum — LinearAlgebra's `generic_norm2` accumulates a
/// `Float32` sum in `Float64` and rescales by `normInf` only when
/// `length * maxabs^2` leaves the payload range — and the Host already meets
/// it by accumulating every square in `f64`, where an `f32` payload can
/// neither overflow nor underflow. Widening reproduces that Host arithmetic
/// exactly in one extra device pass; a scaled norm would need a max-abs
/// pass, a host round trip for the scale and a scaled copy before the same
/// reduction, and would still round each square in `f32`.
///
/// The selected reference dispatches are narrower. Julia routes a strided
/// `BlasFloat` array of `length >= NRM2_CUTOFF` to `BLAS.nrm2`
/// (`LinearAlgebra/src/dense.jl:107`), a scaled sum in the payload
/// precision. TensorKit 0.17.1 `norm` (`src/tensors/linalg.jl:277`) takes
/// `norm(t.data)` for `UniqueFusion` and otherwise `_norm` (`:261`), which
/// adds `dim(c) * norm(b)^2` in `float(real(scalartype))` — `Float32` for a
/// `Float32` tensor — so it returns `Inf` once one weighted block square
/// exceeds `f32::MAX` (the "big" SU(2) fixture of
/// `typed_cuda_single_precision`). The Host and this device norm accumulate
/// every square and the cross-block combine in `f64`, which is strictly
/// wider than that dispatch. For `inner` a rescale is not even available: a
/// cancelling sum has no scale that keeps every product in range and the
/// result accurate.
fn cuda_weighted_inner_widened<D: CudaPayload, E: CudaPayload>(
    engine: &mut dyn Engine,
    lhs: &CudaStorage<D>,
    rhs: &[&CudaStorage<D>],
    blocks: &[InnerBlock],
    each: impl FnMut(usize, num_complex::Complex64),
) -> Result<(), Error> {
    let mut lease = crate::runtime::cuda_call(&mut *engine)?;
    let owned: smallvec::SmallVec<[_; 3]> = std::iter::once(&lhs.0)
        .chain(rhs.iter().map(|rhs| &rhs.0))
        .collect();
    ensure_cuda_owns(&lease, "inner", &owned)?;
    let wide_lhs = lhs.widened::<E>(&mut lease)?;
    let wide_rhs = rhs
        .iter()
        .map(|&rhs| {
            Ok(if std::ptr::eq(lhs, rhs) {
                None
            } else {
                Some(rhs.widened::<E>(&mut lease)?)
            })
        })
        .collect::<Result<smallvec::SmallVec<[_; 2]>, Error>>()?;
    drop(lease);
    let wide_rhs: smallvec::SmallVec<[&CudaStorage<E>; 2]> = wide_rhs
        .iter()
        .map(|wide| wide.as_ref().unwrap_or(&wide_lhs))
        .collect();
    cuda_weighted_inner_wide(engine, &wide_lhs, &wide_rhs, blocks, each)
}

/// [`cuda_block_inners`] over operands already in the lane `E`: each
/// block's weighted product in `E`'s wide accumulator, widened to
/// `Complex64`.
fn cuda_weighted_inner_wide<E: CudaPayload>(
    engine: &mut dyn Engine,
    lhs: &CudaStorage<E>,
    rhs: &[&CudaStorage<E>],
    blocks: &[InnerBlock],
    mut each: impl FnMut(usize, num_complex::Complex64),
) -> Result<(), Error> {
    let mut lease = crate::runtime::cuda_call(engine)?;
    let cuda = &mut *lease;
    let owned: smallvec::SmallVec<[_; 3]> = std::iter::once(&lhs.0)
        .chain(rhs.iter().map(|rhs| &rhs.0))
        .collect();
    ensure_cuda_owns(cuda, "inner", &owned)?;
    let mut partials = CudaStorage::zeros(cuda, blocks.len().max(1))?;
    {
        let mut gemm = CudaStorageGemm::new(cuda);
        for (index, &(lhs_offset, source, rhs_offset, len, _)) in blocks.iter().enumerate() {
            if len == 0 {
                continue;
            }
            gemm.matmul_range_with_ops_scaled_into(
                &mut partials,
                index,
                lhs,
                lhs_offset,
                rhs[source],
                rhs_offset,
                1,
                len,
                1,
                symtn_dense::MatrixOp::Adjoint,
                symtn_dense::MatrixOp::Identity,
                E::from_real(1.0),
            )?;
        }
    }
    let values = download_cuda_reduction_partials(&partials, cuda)?;
    drop(lease);
    for (index, (&(_, _, _, _, weight), value)) in blocks.iter().zip(values).enumerate() {
        let weighted = value.widen()
            * <<E as symtn_tensors::WideScalar>::Wide as FactorScalar>::from_real(weight);
        each(index, weighted.widen_complex());
    }
    Ok(())
}

impl<R, D> ReduceExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R> + TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    fn dense_norm(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        p: f64,
    ) -> Result<f64, FacadeError<R>> {
        if p != 2.0 {
            return Err(Error::UnsupportedOnDevice(format!(
                "device norm supports only p = 2, got {p}"
            ))
            .into());
        }
        let storage = t.direct_cuda_storage("norm")?;
        // `<t, t>` is real up to rounding; the norm is its real part's root,
        // matching the Host norm.
        Ok(t.weighted_inner_cuda(engines, storage, storage)?.re.sqrt())
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<D, FacadeError<R>> {
        let lhs = x.direct_cuda_storage("inner")?;
        let rhs = y.direct_cuda_storage("inner")?;
        x.weighted_inner_cuda(engines, lhs, rhs)
            .map(D::from_complex64)
    }
}

impl<R, D> ElementwiseExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload,
{
    fn zeros(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let required_len = t.logical_space().space().required_len()?;
        let source = t.direct_cuda_storage("zeros_like")?;
        let output = t.cuda_zeros_owned(engines, required_len, source)?;
        Ok(t.with_owned_cuda_storage(output))
    }

    fn combine(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        alpha: D,
        y: Option<(&TensorMap<R, D, Self>, D)>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let required_len = x.logical_space().space().required_len()?;
        let operation = if y.is_some() { "axpby" } else { "scale" };
        // Every representation takes one body, as TensorKit's
        // blockwise `add!`: each nonzero-coefficient operand is read in its
        // logical orientation (an owned one as one packed region, a lazy one
        // through its parent's strided, conjugated blocks; two lazy operands
        // never reach here), the first overwriting and the second
        // accumulating, its coefficient as the descriptor scale. A zero
        // coefficient drops its operand, as on the Host; every operand is
        // still validated, whatever its coefficient.
        let reads = std::iter::once((x, alpha))
            .chain(y)
            .map(|(t, coefficient)| Ok((t.cuda_oriented_read(operation)?, coefficient)))
            .collect::<Result<Vec<_>, Error>>()?;
        let mut lease =
            crate::runtime::cuda_call(crate::typed::cuda_engine(engines, reads[0].0.sources[0]))?;
        let cuda = &mut *lease;
        let sources: Vec<_> = reads
            .iter()
            .flat_map(|(read, _)| read.sources.iter().map(|source| &source.0))
            .collect();
        ensure_cuda_owns(cuda, operation, &sources)?;
        for (read, _) in &reads {
            for source in &read.sources {
                TensorMap::<R, D, Self>::validate_cuda_owned_len(required_len, source.len())?;
            }
        }
        let mut output = CudaStorage::zeros(cuda, required_len)?;
        #[cfg(test)]
        probe::hit(probe::Event::CudaZeroOutput);
        cuda_combine_into(cuda, &reads, &mut output)?;
        drop(lease);
        Ok(x.with_owned_cuda_storage(output))
    }

    /// `beta = 0` never reads the destination, and a zero `alpha` does not
    /// read `x` (the destination becomes `beta * destination`, a zero fill
    /// for `beta = 0`).
    fn axpby_into(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        destination: &mut TensorMap<R, D, Self>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        let read = x.cuda_oriented_read("axpby_into")?;
        let source = read.sources[0];
        let TypedTensorRepr::Owned(destination_body) = &mut destination.repr else {
            return Err(internal_layout_error(
                "ordinary CUDA destination checked above",
            ));
        };
        let destination_data = Arc::get_mut(destination_body)
            .and_then(|body| Arc::get_mut(&mut body.data))
            .ok_or_else(|| internal_layout_error("unique CUDA destination checked above"))?;
        let TypedData::Dense(destination_data) = destination_data else {
            return Err(internal_layout_error(
                "dense CUDA destination checked above",
            ));
        };
        let mut lease = crate::runtime::cuda_call(crate::typed::cuda_engine(engines, source))?;
        let cuda = &mut *lease;
        ensure_cuda_owns(cuda, "axpby_into", &[&source.0, &destination_data.0])?;
        cuda_axpby_read_into(cuda, &read, destination_data, alpha, beta)
    }
}

/// `output = sum_i coefficient_i * read_i` into a zeroed `output`, the first
/// nonzero-coefficient read overwriting and the rest accumulating: the
/// kernel of [`ElementwiseExec::combine`] on a CUDA payload or a CUDA part.
pub(super) fn cuda_combine_into<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    reads: &[(CudaOrientedRead<'_, D>, D)],
    output: &mut CudaStorage<D>,
) -> Result<(), Error> {
    let dense_err = |err| Error::from(symtn_tensors::OperationError::Dense(err));
    let mut mode = symtn_dense::CudaRegionBeta::Overwrite;
    for (read, coefficient) in reads.iter().filter(|(_, c)| !c.is_zero()) {
        for (source, source_region, output_region) in &read.moves {
            symtn_dense::cuda_region_axpby::<D>(
                cuda,
                &read.sources[*source].0,
                source_region,
                read.conj,
                *coefficient,
                symtn_dense::CudaRegionCoefficient::One,
                mode,
                &mut output.0,
                output_region,
            )
            .map_err(dense_err)?;
            #[cfg(test)]
            if !source_region.is_empty() {
                probe::hit(probe::Event::CudaArithmeticKernel);
            }
        }
        mode = symtn_dense::CudaRegionBeta::Accumulate;
    }
    Ok(())
}

/// `destination = alpha * read + beta * destination`: the kernel of
/// [`ElementwiseExec::axpby_into`] on a CUDA payload or a CUDA part.
pub(super) fn cuda_axpby_read_into<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    read: &CudaOrientedRead<'_, D>,
    destination_data: &mut CudaStorage<D>,
    alpha: D,
    beta: D,
) -> Result<(), Error> {
    let len = TensorStorage::len(destination_data);
    if len == 0 {
        return Ok(());
    }
    let dense_err = |err| Error::from(symtn_tensors::OperationError::Dense(err));
    if alpha.is_zero() {
        let region = symtn_dense::CudaRegion::packed(&[len], 0).map_err(dense_err)?;
        return symtn_dense::cuda_region_scale::<D>(cuda, &mut destination_data.0, &region, beta)
            .map_err(dense_err);
    }
    let beta = if beta.is_zero() {
        symtn_dense::CudaRegionBeta::Overwrite
    } else if beta == D::from_real(1.0) {
        symtn_dense::CudaRegionBeta::Accumulate
    } else {
        symtn_dense::CudaRegionBeta::Scale(beta)
    };
    for (source, source_region, destination_region) in &read.moves {
        symtn_dense::cuda_region_axpby::<D>(
            cuda,
            &read.sources[*source].0,
            source_region,
            read.conj,
            alpha,
            symtn_dense::CudaRegionCoefficient::One,
            beta,
            &mut destination_data.0,
            destination_region,
        )
        .map_err(dense_err)?;
    }
    Ok(())
}

/// A dense CUDA operand read in its logical orientation: the buffers that
/// hold its stored payload (one for a whole payload; a part's own blocks
/// and the blocks staged to it for a part of a mixed-residency payload)
/// and the (buffer, stored region, logical region) moves that cover its
/// logical layout, read conjugated when `conj`.
pub(super) struct CudaOrientedRead<'a, D: CudaPayload> {
    pub(super) sources: smallvec::SmallVec<[&'a CudaStorage<D>; 2]>,
    pub(super) moves: Vec<(usize, symtn_dense::CudaRegion, symtn_dense::CudaRegion)>,
    pub(super) conj: bool,
}

impl<'a, D: CudaPayload> CudaOrientedRead<'a, D> {
    /// An owned packed payload: one move over the whole buffer.
    pub(super) fn packed(source: &'a CudaStorage<D>) -> Result<Self, Error> {
        let region = symtn_dense::CudaRegion::packed(&[TensorStorage::len(source)], 0)
            .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))?;
        Ok(Self {
            sources: smallvec::smallvec![source],
            moves: vec![(0, region.clone(), region)],
            conj: false,
        })
    }

    /// An owned operand read from `sources` by `(buffer, offset there,
    /// offset in the output, len)` runs.
    pub(super) fn runs(
        sources: smallvec::SmallVec<[&'a CudaStorage<D>; 2]>,
        runs: &[(usize, usize, usize, usize)],
    ) -> Result<Self, Error> {
        let region = |len: usize, offset: usize| {
            symtn_dense::CudaRegion::packed(&[len], offset)
                .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))
        };
        let moves = runs
            .iter()
            .map(|&(source, from, at, len)| Ok((source, region(len, from)?, region(len, at)?)))
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            sources,
            moves,
            conj: false,
        })
    }
}

impl<R, D: CudaPayload> TensorMap<R, D, CudaStorage<D>> {
    /// An owned payload is one packed move. A lazy adjoint is its parent's
    /// blocks through the one [`symtn_tensors::AdjointBlockMap`] lowering
    /// (`materialize` uses the same), conjugated in the strided read: the
    /// Host oriented kernels' per-block `(f₁, f₂) → (f₂, f₁)` read, without
    /// materializing the adjoint.
    fn cuda_oriented_read(
        &self,
        operation: &'static str,
    ) -> Result<CudaOrientedRead<'_, D>, Error> {
        let TypedTensorRepr::Adjoint(view) = &self.repr else {
            return CudaOrientedRead::packed(self.direct_cuda_storage(operation)?);
        };
        let TypedData::Dense(source) = view.parent.data.as_ref() else {
            return Err(Error::UnsupportedOnDevice(format!(
                "{operation} requires dense CUDA storage"
            )));
        };
        let lowering = super::cuda_transfer::cuda_adjoint_lowering(
            &view.adjoint.block_map(),
            false,
            symtn_core::AllRegions,
            symtn_core::AllRegions,
        )?;
        Ok(CudaOrientedRead {
            sources: smallvec::smallvec![source],
            moves: lowering
                .copies
                .into_iter()
                .map(|(from, to)| (0, from, to))
                .collect(),
            conj: true,
        })
    }
}
