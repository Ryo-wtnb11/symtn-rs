use super::cuda_storage::CudaAdmission;
use super::*;

/// Device transfer, arithmetic, dtype conversion, reductions, and contraction over a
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
///     let _ = lhs.norm(engine);
///     let _ = lhs.inner(engine, rhs);
///     let _ = lhs.scale(engine, 2.0);
///     let _ = lhs.axpby(engine, 2.0, rhs, -3.0);
///     let _ = lhs.zeros_like(engine);
///     let _ = lhs.compose(engine, rhs);
///     let _ = lhs.trace_pairs(engine, &[(0, 1)]);
///     let _ = lhs.convert::<f32>(engine);
/// }
/// ```
impl<R, D: CudaPayload> TensorMap<R, D, CudaStorage<D>> {
    fn cuda_zeros_owned(
        &self,
        engines: &mut Engines<'_>,
        required_len: usize,
        source: &CudaStorage<D>,
    ) -> Result<CudaStorage<D>, Error> {
        let mut cuda = crate::runtime::cuda_context(crate::typed::cuda_engine(engines, source))?;
        ensure_cuda_owns(&cuda, "zeros_like", &[&source.0])?;
        Self::validate_cuda_owned_len(required_len, source.len())?;
        let output = CudaStorage::zeros(&mut cuda, required_len)?;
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
    /// returned in the wide `f64` lane before any narrowing to `D`: one
    /// [`cuda_weighted_inner`] over the packed coupled-sector regions, each
    /// weighted by `dim(c)`. See there for the accumulation contract.
    fn weighted_inner_cuda(
        &self,
        engines: &mut Engines<'_>,
        lhs: &CudaStorage<D>,
        rhs: &CudaStorage<D>,
    ) -> Result<num_complex::Complex64, Error> {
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
            .collect::<Result<Vec<_>, Error>>()?;
        cuda_weighted_inner(crate::typed::cuda_engine(engines, lhs), lhs, rhs, &blocks)
    }
}

impl<R, D> TensorMap<R, D, CudaStorage<D>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    /// The device `norm(t, 2)` of owned CUDA storage, in the payload's real
    /// dtype: [`cuda_block_norms`] over the packed coupled-sector regions,
    /// each weighted by `dim(c)`, rescued by the maximum magnitude through
    /// [`rescaled_power_norm`] as the Host norm is.
    fn norm_cuda(
        &self,
        engines: &mut Engines<'_>,
        x: &CudaStorage<D>,
    ) -> Result<<D as FactorScalar>::Real, Error> {
        let space = self.logical_space().space();
        let provider = self.logical_space().provider();
        let regions = sector_regions(space.structure(), space.nout())?;
        let weights = regions
            .iter()
            .map(|region| {
                <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, region.coupled())
            })
            .collect::<Result<Vec<f64>, Error>>()?;
        let blocks: Vec<_> = regions
            .iter()
            .map(|region| (region.range().start, region.rows() * region.cols()))
            .collect();
        let engine = crate::typed::cuda_engine(engines, x);
        let pass = |engine: &mut dyn Engine, scale| {
            let values = cuda_block_norms(engine, x, &blocks, scale)?;
            Ok::<_, Error>(weighted_block_norms(
                weights
                    .iter()
                    .zip(values)
                    .map(|(&w, (sum, max))| (w, sum, max)),
            ))
        };
        let (sum, max) = pass(&mut *engine, FactorScalar::from_real(1.0))?;
        rescaled_power_norm(
            sum,
            2.0,
            || max,
            |scale| pass(&mut *engine, scale).map(|(sum, _)| sum),
        )
    }
}

/// `(Σ_b weight_b · sum_b, max_b max_b)` in block order from zero, in the
/// norm's real dtype: the device norm's combination of per-block values, as
/// TensorKit's `_norm` adds `dim(c) * norm(b)^2` (`linalg.jl:266-270`).
pub(super) fn weighted_block_norms<F: Float + FactorScalar>(
    values: impl IntoIterator<Item = (f64, F, F)>,
) -> (F, F) {
    values.into_iter().fold(
        (F::zero(), F::zero()),
        |(total, peak), (weight, sum, max)| {
            (
                total + F::from_real(weight) * sum,
                super::numeric::max_propagating_nan(peak, max),
            )
        },
    )
}

/// One block's `(sum, max)` in the real dtype of a `D` norm.
pub(super) type BlockNorm<D> = (<D as FactorScalar>::Real, <D as FactorScalar>::Real);

/// Per `(offset, len)` block of `x`, `(Σ_i |x_i / scale|², max_i
/// max(|re x_i|, |im x_i|))` in the payload's real dtype, `scale = 1` for
/// the unscaled sum: one [`symtn_dense::cuda_block_norms`] launch and one
/// download, whatever the block count, plus one table upload on the
/// engine's first call with a block structure. The maximum is within a
/// factor `√2` below `max |x_i|`, which the rescue's scale may be.
pub(super) fn cuda_block_norms<D: CudaPayload>(
    engine: &mut dyn Engine,
    x: &CudaStorage<D>,
    blocks: &[(usize, usize)],
    scale: <D as FactorScalar>::Real,
) -> Result<Vec<BlockNorm<D>>, Error> {
    let mut lease = crate::runtime::cuda_call(engine)?;
    let (cuda, tables) = lease.split_block_dots();
    ensure_cuda_owns(cuda, "norm", &[&x.0])?;
    let values = symtn_dense::cuda_block_norms::<D>(cuda, tables, &x.0, blocks, scale.into())
        .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))?;
    #[cfg(test)]
    if blocks.iter().any(|&(_, len)| len > 0) {
        probe::hit(probe::Event::CudaReductionDownload);
    }
    // Each value is a value of the real dtype carried in an `f64`, so the
    // narrowing is exact.
    Ok(values
        .into_iter()
        .map(|(sum, max)| (FactorScalar::from_real(sum), FactorScalar::from_real(max)))
        .collect())
}

/// `sum_b weight_b * <lhs_b, rhs_b>` over the `(offset, len, weight)`
/// blocks of two buffers on one engine, **conjugate-linear in `lhs`** like
/// the Host `coupled_region_inner`, returned in the wide `f64` lane.
///
/// # Accumulation contract
///
/// Like the Host `coupled_region_inner`, which widens every entry, the sum
/// accumulates in `f64` within *and* across blocks at every payload dtype,
/// so an `f32`/`Complex32` result is finite wherever the Host's is.
///
/// * **Within one block** the sum runs on the device in one launch for all
///   blocks ([`symtn_dense::cuda_block_dots`]): each term is the Host's
///   `adjoint(l.widen()) * r.widen()`, widened per element (no widened copy
///   of either operand), summed in a fixed tile order documented there. A
///   replay is bitwise reproducible; the result is not bitwise the Host's
///   (another grouping of the same `f64` terms).
/// * **Across blocks** the weighting (`value * dim(c)`, as the Host) and
///   the final sum run on the host in `Complex64`, blocks added in block
///   order from zero.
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
///
/// One [`symtn_dense::cuda_block_dots`] launch over every block and every
/// rhs buffer (a whole payload has one, a part of a mixed-residency payload
/// at most two: its own blocks and the staged ones) and one download,
/// whatever the block count. The engine keeps the block list's table and
/// tile-sum buffer, so only the first call with a block structure uploads
/// a table (of `O(blocks)` words) and allocates.
pub(super) fn cuda_block_inners<D: CudaPayload>(
    engine: &mut dyn Engine,
    lhs: &CudaStorage<D>,
    rhs: &[&CudaStorage<D>],
    blocks: &[InnerBlock],
    mut each: impl FnMut(usize, num_complex::Complex64),
) -> Result<(), Error> {
    let mut lease = crate::runtime::cuda_call(engine)?;
    let (cuda, tables) = lease.split_block_dots();
    let rhs: smallvec::SmallVec<[_; 2]> = rhs.iter().map(|rhs| &rhs.0).collect();
    let owned: smallvec::SmallVec<[_; 3]> =
        std::iter::once(&lhs.0).chain(rhs.iter().copied()).collect();
    ensure_cuda_owns(cuda, "inner", &owned)?;
    let dots: Vec<_> = blocks
        .iter()
        .map(|&(lhs_offset, piece, rhs_offset, len, _)| (lhs_offset, piece, rhs_offset, len))
        .collect();
    let values = symtn_dense::cuda_block_dots::<D>(cuda, tables, &lhs.0, &rhs, &dots)
        .map_err(|err| Error::from(symtn_tensors::OperationError::Dense(err)))?;
    #[cfg(test)]
    if dots.iter().any(|&(.., len)| len > 0) {
        probe::hit(probe::Event::CudaReductionDownload);
    }
    drop(lease);
    for (index, (&(_, _, _, _, weight), value)) in blocks.iter().zip(values).enumerate() {
        each(index, value * weight);
    }
    Ok(())
}

impl<R, D> ReduceExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R> + TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    type Norm = <D as FactorScalar>::Real;
    type Inner = D;

    fn host_norm(_: ExecToken, _: <D as FactorScalar>::Real) -> Result<Self::Norm, Error> {
        Err(Error::Internal("a device tensor has no compact arm"))
    }

    fn host_inner(_: ExecToken, _: D) -> Result<D, Error> {
        Err(Error::Internal("a device tensor has no compact arm"))
    }

    fn dense_norm(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        p: f64,
    ) -> Result<Self::Norm, Error> {
        if p != 2.0 {
            return Err(Error::UnsupportedOnDevice(format!(
                "device norm supports only p = 2, got {p}"
            )));
        }
        let storage = t.direct_cuda_storage("norm")?;
        t.norm_cuda(engines, storage)
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<D, Error> {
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
        let required_len = t.logical_space().space().required_len();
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
        let required_len = x.logical_space().space().required_len();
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
            symtn_core::AllRegions,
            symtn_core::AllRegions,
            0,
        )?;
        Ok(CudaOrientedRead {
            sources: smallvec::smallvec![source],
            moves: lowering.copies,
            conj: true,
        })
    }
}
