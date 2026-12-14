//! The elementwise family on [`Mixed`] payloads: each part computes where it
//! lives, through the one orchestrator ([`run_stage`]).
//!
//! An owned result keeps the receiver's residency (`self`'s, §3.1 of the
//! design: the elementwise families move nothing at equal residency); an
//! `_into` destination keeps its own, and a second operand on another
//! residency is first staged to it on the calling thread ([`Staging`]):
//! only its blocks on another device move (counted by the transfer
//! statistics), and each part reads its blocks that stay in place, beside
//! the moved ones. A lazy-adjoint operand that
//! reaches a kernel (one lazy operand of `axpby`, `axpby_into` or `inner`)
//! is [`Error::UnsupportedOnDevice`]. Its block `c` is the adjoint of its
//! parent's block `c`, on the same device, so nothing crosses parts; but the
//! oriented read (the elementwise device kernels' `cuda_adjoint_lowering`
//! copies, and the Host oriented kernels) is not given a part's subset yet,
//! so it would address the parent by its full canonical offsets.

use super::super::cuda_scalar::{
    cuda_axpby_read_into, cuda_block_inners, cuda_combine_into, CudaOrientedRead,
};
use super::super::cuda_storage::CudaAdmission;
use super::super::linear_ops::{axpby_slice, host_combine};
use super::stage::Read;
use super::*;

/// The only phase of an elementwise kernel.
pub(super) const COMPUTE: u8 = 0;

impl<R, D: CudaPayload> TypedStorage<R, D> for Mixed<D> {
    fn as_host(_: ExecToken, _: &TensorMap<R, D, Self>) -> Option<&TensorMap<R, D>> {
        None
    }

    fn as_host_mut(_: ExecToken, _: &mut TensorMap<R, D, Self>) -> Option<&mut TensorMap<R, D>> {
        None
    }

    fn from_host(_: ExecToken, _: TensorMap<R, D>) -> Result<TensorMap<R, D, Self>, Error> {
        Err(Error::Internal("a Mixed payload has no compact form"))
    }
}

/// The owned payload of an elementwise operand.
pub(super) fn owned<'t, R, D: CudaPayload>(
    t: &'t TensorMap<R, D, Mixed<D>>,
    operation: &str,
) -> Result<&'t Mixed<D>, Error> {
    match &t.repr {
        TypedTensorRepr::Owned(body) => match body.data.as_ref() {
            TypedData::Dense(mixed) => Ok(mixed),
            TypedData::Diagonal(_) => Err(internal_layout_error("Mixed storage is dense only")),
        },
        TypedTensorRepr::Adjoint(_) => Err(Error::UnsupportedOnDevice(format!(
            "{operation} of a lazy adjoint on Mixed storage: the oriented read addresses \
             full canonical offsets, not part offsets; materialize the operand first"
        ))),
    }
}

/// Every operand's device parts belong to their ordinal's engine, and the
/// CPU slot admits Host work when any operand has a Host part: the whole
/// admission, before any staging or work.
pub(super) fn admit_operands<D: CudaPayload>(
    engines: &mut Engines<'_>,
    operation: &'static str,
    operands: &[&Mixed<D>],
) -> Result<(), Error> {
    for mixed in operands {
        for storage in &mixed.devices {
            let lease = crate::runtime::cuda_call(crate::typed::cuda_engine(engines, storage))?;
            ensure_cuda_owns(&lease, operation, &[&storage.0])?;
        }
    }
    if operands
        .iter()
        .any(|mixed| mixed.residency.part_len(Device::Host) > 0)
    {
        admit_host_engine(engines)?;
    }
    Ok(())
}

/// An operand's blocks staged to a target residency: the blocks that
/// change device moved ([`stage::stage`]), the others read in place.
pub(super) struct Staging<'a, D: CudaPayload> {
    source: Source<'a, D>,
    plan: Plan,
    staged: stage::Staged<D>,
}

impl<'a, D: CudaPayload> Staging<'a, D> {
    /// Stages `operand` (laid out as `to`) to `to`'s residency.
    pub(super) fn new(
        engines: &mut Engines<'_>,
        operand: &'a Mixed<D>,
        to: &Residency,
    ) -> Result<Self, Error> {
        let source = Source::mixed(operand);
        let regions = sector_regions(&to.structure, to.nout)?;
        let plan = Plan::new(
            &source.region,
            regions.iter().map(|region| region.range().len()).collect(),
            to.devices().collect(),
        );
        let staged = stage::stage(engines, &source, &plan)?;
        Ok(Self {
            source,
            plan,
            staged,
        })
    }

    /// The reads of the part on `device` of `to`.
    fn host(&self, to: &Residency) -> Result<Read<'_, [D]>, Error> {
        stage::host_read(
            &self.plan,
            &self.source,
            &self.staged,
            to.starts(Device::Host),
        )
    }

    fn cuda(&self, to: &Residency, ordinal: usize) -> Result<Read<'_, CudaStorage<D>>, Error> {
        stage::cuda_read(
            &self.plan,
            &self.source,
            &self.staged,
            ordinal,
            to.starts(Device::Cuda(ordinal)),
        )
    }
}

/// The global index of the first block on `device`: the region a part's
/// fault reports.
pub(super) fn first_block(residency: &Residency, device: Device) -> usize {
    residency
        .region
        .iter()
        .position(|&(d, _)| d == device)
        .unwrap_or(0)
}

/// One part of `x` and, staged to `x`'s residency, of a second operand.
enum Operands<'a, D: CudaPayload> {
    Host(&'a [D], Option<Read<'a, [D]>>),
    Cuda(&'a CudaStorage<D>, Option<Read<'a, CudaStorage<D>>>),
}

/// The parts of `x` with the reads of `y` staged to it, Host first.
fn parts<'a, D: CudaPayload>(
    x: &'a Mixed<D>,
    y: Option<&'a Staging<'_, D>>,
) -> Result<Vec<(Device, Operands<'a, D>)>, Error> {
    let residency = &x.residency;
    let mut parts = Vec::with_capacity(x.devices.len() + 1);
    if residency.part_len(Device::Host) > 0 {
        let read = y.map(|y| y.host(residency)).transpose()?;
        parts.push((Device::Host, Operands::Host(x.host.as_slice(), read)));
    }
    for storage in &x.devices {
        let ordinal = storage.0.device();
        let read = y.map(|y| y.cuda(residency, ordinal)).transpose()?;
        parts.push((Device::Cuda(ordinal), Operands::Cuda(storage, read)));
    }
    Ok(parts)
}

/// One part of a result.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into the result"
)]
pub(super) enum PartOut<D: CudaPayload> {
    Host(Vec<D>),
    Cuda(CudaStorage<D>),
}

/// The result payload on `residency` from every part's output.
pub(super) fn collect<D: CudaPayload>(
    residency: &Arc<Residency>,
    outputs: Vec<(Device, PartOut<D>)>,
) -> Mixed<D> {
    let mut mixed = Mixed {
        host: Arc::new(Vec::new()),
        devices: SmallVec::new(),
        residency: Arc::clone(residency),
    };
    for (_, output) in outputs {
        match output {
            PartOut::Host(data) => mixed.host = Arc::new(data),
            PartOut::Cuda(storage) => mixed.devices.push(Arc::new(storage)),
        }
    }
    mixed
}

impl<R, D: CudaPayload> TensorMap<R, D, Mixed<D>> {
    pub(super) fn with_mixed(&self, mixed: Mixed<D>) -> Self {
        Self {
            runtime: self.runtime.clone(),
            repr: owned_repr(TypedTensorBody::dense(self.logical_space().clone(), mixed)),
        }
    }
}

/// A part's input with its device output allocated at admission.
type WithOutput<'a, D> = (Operands<'a, D>, Option<CudaStorage<D>>);

/// One zeroed output per device part of `x`, in part order, allocated on
/// the calling thread before any staging or work, so an exhausted device
/// refuses the call before any part works.
pub(super) fn allocate_outputs<D: CudaPayload>(
    engines: &mut Engines<'_>,
    x: &Mixed<D>,
) -> Result<SmallVec<[CudaStorage<D>; 1]>, Error> {
    x.devices
        .iter()
        .map(|storage| {
            let mut lease = crate::runtime::cuda_call(crate::typed::cuda_engine(engines, storage))?;
            Ok(CudaStorage::zeros(&mut lease, storage.len())?)
        })
        .collect()
}

/// `parts(x, y)` with each device part's preallocated output.
fn with_outputs<'a, D: CudaPayload>(
    parts: Vec<(Device, Operands<'a, D>)>,
    outputs: SmallVec<[CudaStorage<D>; 1]>,
) -> Vec<(Device, WithOutput<'a, D>)> {
    let mut outputs = outputs.into_iter();
    parts
        .into_iter()
        .map(|(label, operands)| {
            let output = match label {
                Device::Host => None,
                Device::Cuda(_) => outputs.next(),
            };
            (label, (operands, output))
        })
        .collect()
}

/// `alpha * x + beta * y` (or `alpha * x`) on every part of `x`'s residency.
fn combine_parts<D: CudaPayload>(
    engines: &mut Engines<'_>,
    x: &Mixed<D>,
    alpha: D,
    y: Option<(&Mixed<D>, D)>,
) -> Result<Mixed<D>, Error> {
    let outputs = allocate_outputs(engines, x)?;
    let staging = match y {
        Some((y, _)) => Some(Staging::new(engines, y, &x.residency)?),
        None => None,
    };
    let beta = y.map(|(_, beta)| beta);
    let inputs = with_outputs(parts(x, staging.as_ref())?, outputs);
    let residency = &x.residency;
    let outputs = run_stage(
        engines.stage(),
        inputs,
        |label, (operands, output): WithOutput<'_, D>, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
            match operands {
                Operands::Host(x, y) => host_combine_read(engine, x, alpha, y.as_ref().zip(beta))
                    .map(PartOut::Host)
                    .map_err(fault),
                Operands::Cuda(x, y) => {
                    let mut output =
                        output.ok_or_else(|| fault(Error::Internal("unallocated part")))?;
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                    let mut reads = vec![(CudaOrientedRead::packed(x).map_err(fault)?, alpha)];
                    if let (Some(y), Some(beta)) = (y, beta) {
                        let read = CudaOrientedRead::runs(y.pieces.clone(), &y.runs());
                        reads.push((read.map_err(fault)?, beta));
                    }
                    cuda_combine_into(&mut lease, &reads, &mut output).map_err(fault)?;
                    Ok(PartOut::Cuda(output))
                }
            }
        },
    )?;
    Ok(collect(residency, outputs))
}

/// `alpha * x + beta * y` (or `alpha * x`) on a Host part, `y` read from its
/// pieces: one pass either way, the same expression per element as
/// [`host_combine`].
pub(super) fn host_combine_read<D: CudaPayload>(
    engine: &mut dyn Engine,
    x: &[D],
    alpha: D,
    y: Option<(&Read<'_, [D]>, D)>,
) -> Result<Vec<D>, Error> {
    let Some((read, beta)) = y else {
        return host_combine(engine, x, alpha, None);
    };
    if let Some(y) = read.whole(x.len()) {
        return host_combine(engine, x, alpha, Some((y, beta)));
    }
    let pieces: Vec<&[D]> = read
        .runs()
        .into_iter()
        .map(|(piece, from, _, n)| &read.pieces[piece][from..from + n])
        .collect();
    let combine = move |x: D, y: D| scale_value(x, alpha) + scale_value(y, beta);
    Ok(symtn_operations::host_pool::vector_region(
        engine,
        x.len(),
        |exec| symtn_operations::host_vector::zip_pieces_owned(x, &pieces, combine, exec),
    )??)
}

/// `destination = alpha * source + beta * destination` on a Host part,
/// `source` read from its pieces, each run on the part's one token.
pub(super) fn host_axpby_read_into<D: CudaPayload>(
    engine: &mut dyn Engine,
    source: &Read<'_, [D]>,
    destination: &mut [D],
    alpha: D,
    beta: D,
) -> Result<(), Error> {
    symtn_operations::host_pool::vector_region(engine, destination.len(), |mut exec| {
        for (piece, from, at, n) in source.runs() {
            axpby_slice(
                &mut destination[at..at + n],
                &source.pieces[piece][from..from + n],
                alpha,
                beta,
                exec.reborrow(),
            )?;
        }
        Ok::<_, Error>(())
    })?
}

/// The elementwise kernels on a Mixed payload: each part computes on its own
/// device, the Host part on the calling thread and each device part on a
/// scoped thread of its engine. The output keeps `x`'s residency; a second
/// operand on another residency is staged to it first.
impl<R, D> ElementwiseExec<R, D> for Mixed<D>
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
        let x = owned(t, "zeros_like")?;
        admit_operands(engines, "zeros_like", &[x])?;
        // No part has work beyond its allocation, so nothing is staged or
        // spawned: device parts are the admitted outputs, and the Host part
        // is first touched by the CPU slot's team, as a Host payload is.
        let mut outputs: Vec<_> = allocate_outputs(engines, x)?
            .into_iter()
            .map(|storage| (Device::Cuda(storage.0.device()), PartOut::Cuda(storage)))
            .collect();
        let residency = &x.residency;
        let len = residency.part_len(Device::Host);
        if len > 0 {
            let host =
                super::super::placed_zeros(engines, len, || symtn_tensors::zeroed_payload(len))?;
            outputs.push((Device::Host, PartOut::Host(host)));
        }
        Ok(t.with_mixed(collect(residency, outputs)))
    }

    fn combine(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        alpha: D,
        y: Option<(&TensorMap<R, D, Self>, D)>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let operation = if y.is_some() { "axpby" } else { "scale" };
        let lhs = owned(x, operation)?;
        let rhs = y
            .map(|(y, beta)| Ok::<_, Error>((owned(y, operation)?, beta)))
            .transpose()?;
        let mut operands = vec![lhs];
        operands.extend(rhs.map(|(rhs, _)| rhs));
        admit_operands(engines, operation, &operands)?;
        Ok(x.with_mixed(combine_parts(engines, lhs, alpha, rhs)?))
    }

    /// The destination keeps its residency; `x`'s blocks on another device
    /// are staged to the destination's first (counted transfers).
    fn axpby_into(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        destination: &mut TensorMap<R, D, Self>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        let source = owned(x, "axpby_into")?;
        let into = owned(destination, "axpby_into")?;
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !into.parts_unique() {
            return Err(Error::DestinationShared);
        }
        admit_operands(engines, "axpby_into", &[source, into])?;
        let TypedTensorRepr::Owned(destination_body) = &mut destination.repr else {
            return Err(internal_layout_error("ordinary destination checked above"));
        };
        let Some(TypedData::Dense(destination)) =
            Arc::get_mut(destination_body).and_then(|body| Arc::get_mut(&mut body.data))
        else {
            return Err(internal_layout_error(
                "unique dense destination checked above",
            ));
        };
        let residency = Arc::clone(&destination.residency);
        let staging = Staging::new(engines, source, &residency)?;
        let mut inputs = Vec::with_capacity(destination.devices.len() + 1);
        if residency.part_len(Device::Host) > 0 {
            inputs.push((
                Device::Host,
                IntoPart::Host(
                    staging.host(&residency)?,
                    Arc::get_mut(&mut destination.host)
                        .ok_or_else(|| internal_layout_error("unique parts checked above"))?,
                ),
            ));
        }
        for destination in destination.devices.iter_mut() {
            let destination = Arc::get_mut(destination)
                .ok_or_else(|| internal_layout_error("unique parts checked above"))?;
            let ordinal = destination.0.device();
            inputs.push((
                Device::Cuda(ordinal),
                IntoPart::Cuda(staging.cuda(&residency, ordinal)?, destination),
            ));
        }
        run_stage(engines.stage(), inputs, |label, input, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(&residency, label), error);
            match input {
                IntoPart::Host(source, destination) => {
                    host_axpby_read_into(engine, &source, destination, alpha, beta).map_err(fault)
                }
                IntoPart::Cuda(source, destination) => {
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                    let read = CudaOrientedRead::runs(source.pieces.clone(), &source.runs())
                        .map_err(fault)?;
                    cuda_axpby_read_into(&mut lease, &read, destination, alpha, beta).map_err(fault)
                }
            }
        })?;
        Ok(())
    }
}

/// One part of an `axpby_into`: the staged source and the destination part.
enum IntoPart<'a, D: CudaPayload> {
    Host(Read<'a, [D]>, &'a mut Vec<D>),
    Cuda(Read<'a, CudaStorage<D>>, &'a mut CudaStorage<D>),
}

/// `inner(x, y)` weighted by each block's `dim(c)`, conjugate-linear in `x`,
/// `y` staged to `x`'s residency: each part's weighted per-block products in
/// the wide `f64` lane, summed from zero in global block order whatever part
/// holds each block ([`sum_in_block_order`]), the grouping of the serial Host
/// reduction over the whole payload.
fn weighted_inner<R, D>(
    engines: &mut Engines<'_>,
    x: &TensorMap<R, D, Mixed<D>>,
    lhs: &Mixed<D>,
    rhs: &Mixed<D>,
) -> Result<num_complex::Complex64, FacadeError<R>>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    let residency = &lhs.residency;
    let regions = sector_regions(&residency.structure, residency.nout)?;
    let provider = x.logical_space().provider();
    let weights = regions
        .iter()
        .map(|region| <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, region.coupled()))
        .collect::<Result<Vec<f64>, FacadeError<R>>>()?;
    let staging = Staging::new(engines, rhs, residency)?;
    let inputs = parts(lhs, Some(&staging))?;
    let weights = &weights;
    let partials = run_stage(
        engines.stage(),
        inputs,
        |label, operands: Operands<'_, D>, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
            match operands {
                Operands::Host(x, Some(y)) => {
                    host_block_inners(engine, x, &y, weights).map_err(fault)
                }
                Operands::Cuda(x, Some(y)) => {
                    let blocks: Vec<_> = y
                        .blocks
                        .iter()
                        .map(|b| (b.at, b.piece, b.from, b.len, weights[b.block]))
                        .collect();
                    let mut values = Vec::with_capacity(blocks.len());
                    cuda_block_inners(engine, x, &y.pieces, &blocks, |index, value| {
                        values.push((y.blocks[index].block, value));
                    })
                    .map_err(fault)?;
                    Ok(values)
                }
                Operands::Host(_, None) | Operands::Cuda(_, None) => Err(fault(Error::Internal(
                    "inner part without its second operand",
                ))),
            }
        },
    )?;
    Ok(sum_in_block_order(
        partials.into_iter().flat_map(|(_, values)| values),
    ))
}

/// The per-block values of every part, summed from zero in ascending
/// global block order.
///
/// Why block order rather than part order: the sum then groups as the
/// serial Host reduction over the whole payload does (block by block, in
/// block order), whatever the residency, so moving a block between devices
/// does not regroup the sum.
pub(super) fn sum_in_block_order(
    values: impl IntoIterator<Item = (usize, num_complex::Complex64)>,
) -> num_complex::Complex64 {
    let mut values: Vec<_> = values.into_iter().collect();
    values.sort_by_key(|&(block, _)| block);
    values.into_iter().fold(
        num_complex::Complex64::new(0.0, 0.0),
        |total, (_, value)| total + value,
    )
}

/// Per block of a Host part, `weight * <x_b, y_b>` in the wide `f64` lane,
/// in block order, `y` read from its pieces.
///
/// The part is split into the fixed chunks of the engine's team, as the
/// Host reduction splits a whole payload (`numeric::chunked_region_sum`): a
/// chunk sums each piece of a block it covers, and a block split across
/// chunks adds its pieces in chunk order. On a serial engine each block is
/// one piece, so its value is the serial Host reduction's term for it.
pub(super) fn host_block_inners<D: CudaPayload>(
    engine: &mut dyn Engine,
    x: &[D],
    y: &Read<'_, [D]>,
    weights: &[f64],
) -> Result<Vec<(usize, num_complex::Complex64)>, Error> {
    let blocks = &y.blocks;
    let chunks = symtn_operations::host_pool::vector_region(engine, x.len(), |exec| {
        symtn_operations::host_vector::reduce_chunks(x.len(), exec, |chunk| {
            let first = blocks.partition_point(|block| block.at + block.len <= chunk.start);
            let mut values: SmallVec<[(usize, num_complex::Complex64); 4]> = SmallVec::new();
            for block in &blocks[first..] {
                if block.at >= chunk.end {
                    break;
                }
                let start = block.at.max(chunk.start);
                let end = (block.at + block.len).min(chunk.end);
                if start >= end {
                    continue;
                }
                let from = block.from + (start - block.at);
                let rhs = &y.pieces[block.piece][from..from + (end - start)];
                let dot = super::super::numeric::wide_conj_dot(&x[start..end], rhs);
                values.push((block.block, dot.widen_complex() * weights[block.block]));
            }
            values
        })
    })??;
    let mut values: Vec<(usize, num_complex::Complex64)> = Vec::with_capacity(blocks.len());
    for (block, value) in chunks.into_iter().flatten() {
        match values.last_mut() {
            Some(last) if last.0 == block => last.1 += value,
            _ => values.push((block, value)),
        }
    }
    Ok(values)
}

/// The reductions on a Mixed payload: each part's weighted per-block
/// products on its own device (the Host part across the CPU slot's team),
/// combined on the Host in global block order. Like the CUDA norm, only
/// `p = 2` exists.
impl<R, D> ReduceExec<R, D> for Mixed<D>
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
        let x = owned(t, "norm")?;
        admit_operands(engines, "norm", &[x])?;
        // `<t, t>` is real up to rounding; the norm is its real part's root.
        Ok(weighted_inner(engines, t, x, x)?.re.sqrt())
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<D, FacadeError<R>> {
        let (lhs, rhs) = (owned(x, "inner")?, owned(y, "inner")?);
        admit_operands(engines, "inner", &[lhs, rhs])?;
        weighted_inner(engines, x, lhs, rhs).map(D::from_complex64)
    }
}
