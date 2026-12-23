//! The elementwise family on [`Mixed`] payloads: each part computes where it
//! lives, through the one orchestrator ([`run_stage`]).
//!
//! An owned result keeps the receiver's residency (`self`'s, so the
//! elementwise families move nothing at equal residency); an
//! `_into` destination keeps its own, and a second operand on another
//! residency is first staged to it on the calling thread ([`Staging`]):
//! only its blocks on another device move (counted by the transfer
//! statistics), and each part reads its blocks that stay in place, beside
//! the moved ones.
//!
//! One lazy-adjoint operand of `axpby` or `axpby_into` is read through its
//! parent: block `c` of the adjoint is the adjoint of the parent's block
//! `c`, so the parent's block `c` is staged to where the target's block `c`
//! lives, and each part reads it in the logical orientation through the
//! oriented kernels on the part's pieces (the Host oriented kernels on
//! [`PartRegions`], the device adjoint lowering per piece). A lazy `x`
//! keeps its parent's residency by sector, so nothing moves for it. `inner`
//! of a lazy adjoint is [`Error::UnsupportedOnDevice`], as on CUDA, whose
//! `inner` has no lazy-adjoint kernel.

use super::super::cuda_scalar::{
    cuda_axpby_read_into, cuda_block_inners, cuda_block_norms, cuda_combine_into,
    weighted_block_norms, CudaOrientedRead,
};
use super::super::cuda_storage::CudaAdmission;
use super::super::cuda_transfer::cuda_adjoint_lowering;
use super::super::linear_ops::{axpby_slice, host_combine};
use super::stage::Read;
use super::transform::{allocate_parts, DestinationPart, PartOutput};
use super::*;
use symtn_core::PartRegions;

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
    if let TypedTensorRepr::Adjoint(_) = &t.repr {
        return Err(Error::UnsupportedOnDevice(format!(
            "{operation} of a lazy adjoint on Mixed storage, as on CUDA storage: \
             materialize the operand first"
        )));
    }
    Ok(stored(t)?.0)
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
        admit_device_parts(engines, operation, mixed.devices.iter().map(|part| &**part))?;
    }
    if operands
        .iter()
        .any(|mixed| mixed.residency.part_len(Device::Host) > 0)
    {
        admit_host_engine(engines)?;
    }
    Ok(())
}

/// Every one of `parts` belongs to its ordinal's engine in the set; an
/// ordinal without its own engine is refused by that check.
pub(super) fn admit_device_parts<'p, D: CudaPayload + 'p>(
    engines: &mut Engines<'_>,
    operation: &'static str,
    parts: impl IntoIterator<Item = &'p CudaStorage<D>>,
) -> Result<(), Error> {
    for storage in parts {
        let cuda = crate::runtime::cuda_context(crate::typed::cuda_engine(engines, storage))?;
        ensure_cuda_owns(&cuda, operation, &[&storage.0])?;
    }
    Ok(())
}

/// An operand's blocks staged to a target residency: the blocks that
/// change device moved ([`stage::stage`]), the others read in place.
pub(super) struct Staging<'a, D: CudaPayload> {
    source: Source<'a, D>,
    plan: Plan,
    staged: stage::Staged<D>,
    /// Per stored block, the target block of the same coupled sector (a lazy
    /// adjoint's stored blocks are its parent's); `None` for the identity.
    map: Option<Box<[usize]>>,
}

impl<'a, D: CudaPayload> Staging<'a, D> {
    /// Stages `operand` (laid out as `to`) to `to`'s residency.
    pub(super) fn new(
        engines: &mut Engines<'_>,
        operand: &'a Mixed<D>,
        to: &Residency,
    ) -> Result<Self, Error> {
        // ponytail: builds the O(blocks) plan and per-part piece tables even
        // when `operand` already has `to`'s residency (`norm` stages `x` onto
        // itself), a fixed cost per light op on a Mixed payload. Upgrade if a
        // Krylov-pass breakdown shows the plan: an identity staging that reads
        // each part in place from `Residency::part_starts`, built without the
        // block walk.
        let regions = sector_regions(&to.structure, to.nout)?;
        Self::mapped(engines, operand, &regions, to, None)
    }

    /// Stages `operand`, laid out as `regions`, to `to`'s residency, its
    /// block `i` read where `to`'s block `map[i]` lives (`i` without `map`).
    fn mapped(
        engines: &mut Engines<'_>,
        operand: &'a Mixed<D>,
        regions: &[CoupledSectorRegion],
        to: &Residency,
        map: Option<Box<[usize]>>,
    ) -> Result<Self, Error> {
        let source = Source::mixed(operand);
        let target = |index: usize| map.as_ref().map_or(index, |map| map[index]);
        let plan = Plan::new(
            &source.region,
            regions.iter().map(|region| region.range().len()).collect(),
            (0..regions.len())
                .map(|index| to.region[target(index)].0)
                .collect(),
        );
        let staged = stage::stage(engines, &source, &plan)?;
        Ok(Self {
            source,
            plan,
            staged,
            map,
        })
    }

    /// The target block of stored block `index`.
    fn target(&self, index: usize) -> usize {
        self.map.as_ref().map_or(index, |map| map[index])
    }

    /// Per stored block, its offset in `to`'s part on `device`.
    fn at<'t>(
        &'t self,
        to: &'t Residency,
        device: Device,
    ) -> std::borrow::Cow<'t, [Option<usize>]> {
        let starts = to.starts(device);
        match &self.map {
            None => std::borrow::Cow::Borrowed(starts),
            Some(map) => map
                .iter()
                .map(|&target| starts.get(target).copied().flatten())
                .collect(),
        }
    }

    /// The reads of the Host part of `to`.
    fn host(&self, to: &Residency) -> Result<Read<'_, [D]>, Error> {
        let at = self.at(to, Device::Host);
        stage::host_read(&self.plan, &self.source, &self.staged, &at)
    }

    /// The reads of the part on CUDA `ordinal` of `to`.
    fn cuda(&self, to: &Residency, ordinal: usize) -> Result<Read<'_, CudaStorage<D>>, Error> {
        let at = self.at(to, Device::Cuda(ordinal));
        stage::cuda_read(&self.plan, &self.source, &self.staged, ordinal, &at)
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

/// The fault of the part on `device` of `residency` failing with an error.
pub(super) fn part_fault(
    residency: &Residency,
    device: Device,
) -> impl Fn(Error) -> Fault + Copy + '_ {
    move |error| Fault::new(COMPUTE, first_block(residency, device), error)
}

/// The Host replay context's lock was poisoned by a panicking part.
pub(super) fn poisoned<T>(_: T) -> Error {
    Error::Internal("the Host replay context is poisoned")
}

/// The fresh parts among every part's output.
pub(super) fn written<D: CudaPayload>(
    outputs: Vec<(Device, Option<PartOut<D>>)>,
) -> Vec<(Device, PartOut<D>)> {
    outputs
        .into_iter()
        .filter_map(|(label, output)| output.map(|output| (label, output)))
        .collect()
}

/// The Host part of `to`, laid out over `regions`.
fn host_regions<'r>(
    regions: &'r [CoupledSectorRegion],
    to: &'r Residency,
) -> Result<PartRegions<'r>, Error> {
    Ok(PartRegions::new(
        regions,
        to.starts(Device::Host),
        to.part_len(Device::Host),
    )?)
}

/// The unique dense payload of an `_into` destination; the caller checked
/// that it is ordinary and holds every part alone.
fn unique_mut<R, D: CudaPayload>(
    t: &mut TensorMap<R, D, Mixed<D>>,
) -> Result<&mut Mixed<D>, Error> {
    let TypedTensorRepr::Owned(body) = &mut t.repr else {
        return Err(internal_layout_error("ordinary destination checked above"));
    };
    match Arc::get_mut(body).and_then(|body| Arc::get_mut(&mut body.data)) {
        Some(TypedData::Dense(mixed)) => Ok(mixed),
        _ => Err(internal_layout_error(
            "unique dense destination checked above",
        )),
    }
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
    x.parts()
        .map(|(device, part)| {
            let operands = match part {
                Part::Host(data) => Operands::Host(data, y.map(|y| y.host(residency)).transpose()?),
                Part::Cuda(storage) => {
                    let read = y.map(|y| y.cuda(residency, storage.0.device()));
                    Operands::Cuda(storage, read.transpose()?)
                }
            };
            Ok::<_, Error>((device, operands))
        })
        .collect()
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

/// A part's input with its output allocated at admission.
type WithOutput<'a, D> = (Operands<'a, D>, PartOutput<'a, D>);

/// `alpha * x + beta * y` (or `alpha * x`) on every part of `x`'s residency.
fn combine_parts<D: CudaPayload>(
    engines: &mut Engines<'_>,
    x: &Mixed<D>,
    alpha: D,
    y: Option<(&Mixed<D>, D)>,
) -> Result<Mixed<D>, Error> {
    let outputs = allocate_parts(engines, &x.residency)?;
    let staging = match y {
        Some((y, _)) => Some(Staging::new(engines, y, &x.residency)?),
        None => None,
    };
    let beta = y.map(|(_, beta)| beta);
    let inputs: Vec<(Device, WithOutput<'_, D>)> = parts(x, staging.as_ref())?
        .into_iter()
        .zip(outputs)
        .map(|((label, operands), (_, output))| (label, (operands, output)))
        .collect();
    let residency = &x.residency;
    let outputs = run_stage(
        engines.stage(),
        inputs,
        |label, (operands, output): WithOutput<'_, D>, engine| {
            let fault = part_fault(residency, label);
            match operands {
                Operands::Host(x, y) => host_combine_read(engine, x, alpha, y.as_ref().zip(beta))
                    .map(PartOut::Host)
                    .map_err(fault),
                Operands::Cuda(x, y) => {
                    let PartOutput::CudaOwned(mut output) = output else {
                        return Err(fault(Error::Internal("unallocated part")));
                    };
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
        let residency = &x.residency;
        let mut outputs: Vec<_> = allocate_parts(engines, residency)?
            .into_iter()
            .filter_map(|(device, output)| match output {
                PartOutput::CudaOwned(storage) => Some((device, PartOut::Cuda(storage))),
                _ => None,
            })
            .collect();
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
        let lhs = stored(x)?;
        let rhs = y
            .map(|(y, beta)| stored(y).map(|y| (y, beta)))
            .transpose()?;
        let mut operands = vec![lhs.0];
        operands.extend(rhs.map(|((rhs, _), _)| rhs));
        admit_operands(engines, operation, &operands)?;
        match (lhs, rhs) {
            ((lhs, None), None) => Ok(x.with_mixed(combine_parts(engines, lhs, alpha, None)?)),
            ((lhs, None), Some(((rhs, None), beta))) => {
                Ok(x.with_mixed(combine_parts(engines, lhs, alpha, Some((rhs, beta)))?))
            }
            (lhs, Some((rhs, beta))) => {
                Ok(x.with_mixed(oriented_combine(engines, x, lhs, alpha, rhs, beta)?))
            }
            ((_, Some(_)), None) => Err(internal_layout_error(
                "a lazy adjoint is scaled through its parent",
            )),
        }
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
        let (source, lazy) = stored(x)?;
        let into = owned(destination, "axpby_into")?;
        // A re-placement shares its unchanged parts with its source, so the
        // destination is written only when it alone holds every part.
        if !into.parts_unique() {
            return Err(Error::DestinationShared);
        }
        admit_operands(engines, "axpby_into", &[source, into])?;
        if lazy.is_some() {
            return oriented_axpby_into(engines, (source, lazy), destination, alpha, beta);
        }
        let destination = unique_mut(destination)?;
        let residency = Arc::clone(&destination.residency);
        let staging = Staging::new(engines, source, &residency)?;
        let inputs = destination
            .parts_mut()?
            .into_iter()
            .map(|(device, part)| {
                let part = match part {
                    DestinationPart::Host(data) => IntoPart::Host(staging.host(&residency)?, data),
                    DestinationPart::Cuda(storage) => {
                        IntoPart::Cuda(staging.cuda(&residency, storage.0.device())?, storage)
                    }
                };
                Ok((device, part))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        run_stage(engines.stage(), inputs, |label, input, engine| {
            let fault = part_fault(&residency, label);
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
) -> Result<num_complex::Complex64, Error>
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
        .collect::<Result<Vec<f64>, Error>>()?;
    let staging = Staging::new(engines, rhs, residency)?;
    let inputs = parts(lhs, Some(&staging))?;
    let weights = &weights;
    let partials = run_stage(
        engines.stage(),
        inputs,
        |label, operands: Operands<'_, D>, engine| {
            let fault = part_fault(residency, label);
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

/// One pass of a Mixed `norm(t, 2)`: [`NormPass::Sum`] by a scale (`1` for
/// the unscaled sum) or [`NormPass::Max`].
#[derive(Clone, Copy)]
enum NormPass<F> {
    Sum(F),
    Max,
}

/// `norm(t, 2)` of a Mixed payload in the payload's real dtype: each part's
/// per-block sums of squares on its own device (the Host part across the
/// CPU slot's team), weighted by `dim(c)` and added from zero in global
/// block order, then [`rescaled_power_norm`]'s rescue, whose maximum and
/// scaled sum are one more pass each.
fn mixed_norm<R, D>(
    engines: &mut Engines<'_>,
    t: &TensorMap<R, D, Mixed<D>>,
    x: &Mixed<D>,
) -> Result<<D as FactorScalar>::Real, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: CudaPayload,
{
    let residency = &x.residency;
    let regions = sector_regions(&residency.structure, residency.nout)?;
    let provider = t.logical_space().provider();
    let weights = regions
        .iter()
        .map(|region| <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, region.coupled()))
        .collect::<Result<Vec<f64>, Error>>()?;
    let staging = Staging::new(engines, x, residency)?;
    let engines = std::cell::RefCell::new(engines);
    let pass = |kind: NormPass<<D as FactorScalar>::Real>| -> Result<_, Error> {
        let inputs = parts(x, Some(&staging))?;
        let mut engines = engines.borrow_mut();
        let partials = run_stage(
            engines.stage(),
            inputs,
            |label, operands: Operands<'_, D>, engine| {
                let fault = part_fault(residency, label);
                match operands {
                    Operands::Host(data, Some(y)) => {
                        host_block_norms(engine, data, &y, kind).map_err(fault)
                    }
                    Operands::Cuda(storage, Some(y)) => {
                        let scale = match kind {
                            NormPass::Sum(scale) => scale,
                            NormPass::Max => NormReal::from_f64(1.0),
                        };
                        let blocks: Vec<_> = y.blocks.iter().map(|b| (b.at, b.len)).collect();
                        let values =
                            cuda_block_norms(engine, storage, &blocks, scale).map_err(fault)?;
                        Ok(y.blocks
                            .iter()
                            .zip(values)
                            .map(|(b, (sum, max))| match kind {
                                NormPass::Sum(_) => (b.block, sum),
                                NormPass::Max => (b.block, max),
                            })
                            .collect())
                    }
                    Operands::Host(_, None) | Operands::Cuda(_, None) => {
                        Err(fault(Error::Internal("norm part without its staged read")))
                    }
                }
            },
        )?;
        let mut values: Vec<_> = partials
            .into_iter()
            .flat_map(|(_, values)| values)
            .collect();
        values.sort_by_key(|&(block, _)| block);
        let (sum, max) = weighted_block_norms(
            values
                .into_iter()
                .map(|(block, value)| (weights[block], value, value)),
        );
        Ok(match kind {
            NormPass::Sum(_) => sum,
            NormPass::Max => max,
        })
    };
    let sum = pass(NormPass::Sum(NormReal::from_f64(1.0)))?;
    // `rescaled_power_norm` takes an infallible scale; a failed maximum
    // returns NaN there (which ends the rescue) and is reported here.
    let mut failed = None;
    let norm = rescaled_power_norm(
        sum,
        2.0,
        || {
            pass(NormPass::Max).unwrap_or_else(|error| {
                failed = Some(error);
                NormReal::NAN
            })
        },
        |scale| pass(NormPass::Sum(scale)),
    )?;
    match failed {
        Some(error) => Err(error),
        None => Ok(norm),
    }
}

/// Per block of a Host part, in block order: the sum of `|x / scale|²` or
/// the maximum magnitude, in the payload's real dtype, split into the fixed
/// chunks of the engine's team as [`host_block_inners`] splits it. A block
/// split across chunks adds (or maximizes) its pieces in chunk order.
fn host_block_norms<D: CudaPayload>(
    engine: &mut dyn Engine,
    x: &[D],
    y: &Read<'_, [D]>,
    kind: NormPass<<D as FactorScalar>::Real>,
) -> Result<Vec<(usize, <D as FactorScalar>::Real)>, Error> {
    let blocks = &y.blocks;
    let combine = |a, b| match kind {
        NormPass::Sum(_) => a + b,
        NormPass::Max => super::super::numeric::max_propagating_nan(a, b),
    };
    let chunks = symtn_operations::host_pool::vector_region(engine, x.len(), |exec| {
        symtn_operations::host_vector::reduce_chunks(x.len(), exec, |chunk| {
            let first = blocks.partition_point(|block| block.at + block.len <= chunk.start);
            let mut values: SmallVec<[(usize, <D as FactorScalar>::Real); 4]> = SmallVec::new();
            for block in &blocks[first..] {
                if block.at >= chunk.end {
                    break;
                }
                let start = block.at.max(chunk.start);
                let end = (block.at + block.len).min(chunk.end);
                if start >= end {
                    continue;
                }
                let piece = &x[start..end];
                let value = match kind {
                    NormPass::Sum(scale) if scale == NormReal::from_f64(1.0) => {
                        lane_sum(piece, |value: D| value.abs2_real())
                    }
                    NormPass::Sum(scale) => lane_sum(piece, |value: D| value.scaled_abs2(scale)),
                    NormPass::Max => max_abs(piece.iter().copied()),
                };
                values.push((block.block, value));
            }
            values
        })
    })??;
    let mut values: Vec<(usize, <D as FactorScalar>::Real)> = Vec::with_capacity(blocks.len());
    for (block, value) in chunks.into_iter().flatten() {
        match values.last_mut() {
            Some(last) if last.0 == block => last.1 = combine(last.1, value),
            _ => values.push((block, value)),
        }
    }
    Ok(values)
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
        let x = owned(t, "norm")?;
        admit_operands(engines, "norm", &[x])?;
        mixed_norm(engines, t, x)
    }

    fn dense_inner(
        engines: &mut Engines<'_>,
        _: ExecToken,
        x: &TensorMap<R, D, Self>,
        y: &TensorMap<R, D, Self>,
    ) -> Result<D, Error> {
        let (lhs, rhs) = (owned(x, "inner")?, owned(y, "inner")?);
        admit_operands(engines, "inner", &[lhs, rhs])?;
        weighted_inner(engines, x, lhs, rhs).map(D::from_complex64)
    }
}
/// An operand on a target residency over the logical layout `regions`: its
/// stored regions (the parent's for a lazy adjoint) and its staging there,
/// each stored block `c` read where the target's block `c` lives.
struct LazyOperand<'a, R, D: CudaPayload> {
    lazy: Option<&'a symtn_tensors::LazyAdjointSpace<R>>,
    regions: Arc<[CoupledSectorRegion]>,
    staging: Staging<'a, D>,
}

impl<'a, R, D: CudaPayload> LazyOperand<'a, R, D> {
    fn new(
        engines: &mut Engines<'_>,
        (mixed, lazy): Stored<'a, R, D>,
        to: &Residency,
        to_regions: &[CoupledSectorRegion],
    ) -> Result<Self, Error> {
        let regions = match lazy {
            Some(lazy) => {
                let parent = lazy.parent().space();
                sector_regions(parent.structure(), parent.nout())?
            }
            None => sector_regions(&to.structure, to.nout)?,
        };
        let map = regions
            .iter()
            .map(|region| {
                to_regions
                    .binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled)
                    .map_err(|_| internal_layout_error("a stored block has a logical sector"))
            })
            .collect::<Result<Box<[usize]>, Error>>()?;
        let staging = Staging::mapped(engines, mixed, &regions, to, Some(map))?;
        Ok(Self {
            lazy,
            regions,
            staging,
        })
    }

    /// The operand's orientation over its stored layout.
    fn operand<'s>(
        &'s self,
        logical: &'s DynamicFusionMapSpace,
    ) -> symtn_tensors::FusionOperand<'s> {
        match self.lazy {
            Some(lazy) => lazy.operand(),
            None => symtn_tensors::FusionOperand::direct(logical),
        }
    }

    /// Every part's reads of the operand on `to`, Host first.
    fn reads(&self, to: &Residency) -> Result<Vec<(Device, PartRead<'_, D>)>, Error> {
        to.parts()
            .map(|(device, _)| {
                Ok((
                    device,
                    match device {
                        Device::Host => PartRead::Host(self.staging.host(to)?),
                        Device::Cuda(ordinal) => PartRead::Cuda(self.staging.cuda(to, ordinal)?),
                    },
                ))
            })
            .collect()
    }
}

/// A Host part's read as the oriented kernels' pieces: each buffer with
/// the stored regions it holds.
fn host_pieces<'r, D>(
    read: &'r Read<'_, [D]>,
    regions: &'r [CoupledSectorRegion],
) -> Result<Vec<(&'r [D], PartRegions<'r>)>, Error> {
    read.pieces
        .iter()
        .zip(&read.starts)
        .map(|(&piece, starts)| Ok((piece, PartRegions::new(regions, starts, piece.len())?)))
        .collect()
}

/// A device part's read in the operand's logical orientation: an owned
/// operand by runs, a lazy one through the adjoint lowering of each piece
/// (its parent blocks there, rebased, and the part's logical blocks they
/// give), conjugated in the read.
fn oriented_cuda_read<'r, R, D: CudaPayload>(
    operand: &LazyOperand<'_, R, D>,
    read: &'r Read<'_, CudaStorage<D>>,
    to: &Residency,
    to_regions: &[CoupledSectorRegion],
    device: Device,
) -> Result<CudaOrientedRead<'r, D>, Error> {
    let sources = read.pieces.iter().copied().collect();
    let Some(lazy) = operand.lazy else {
        return CudaOrientedRead::runs(sources, &read.runs());
    };
    let map = lazy.block_map();
    let at = to.starts(device);
    let mut moves = Vec::new();
    for (piece, (buffer, starts)) in read.pieces.iter().zip(&read.starts).enumerate() {
        let parent = PartRegions::new(&operand.regions, starts, buffer.len())?;
        let mut held = vec![None; to_regions.len()];
        for (index, start) in starts.iter().enumerate() {
            if start.is_some() {
                let logical = operand.staging.target(index);
                held[logical] = at[logical];
            }
        }
        let adjoint = PartRegions::new(to_regions, &held, to.part_len(device))?;
        let lowering = cuda_adjoint_lowering(&map, parent, adjoint, piece)?;
        if moves.is_empty() {
            moves = lowering.copies;
        } else {
            moves.extend(lowering.copies);
        }
    }
    Ok(CudaOrientedRead {
        sources,
        moves,
        conj: true,
    })
}

/// One part of `alpha * op(x) + beta * op(y)` with a lazy-adjoint operand:
/// on the Host each operand's pieces, on a device both reads and the
/// zeroed output.
#[expect(
    clippy::large_enum_variant,
    reason = "one value per part per operation, moved once into its thread"
)]
enum OrientedPart<'a, D: CudaPayload> {
    Host(
        Vec<(&'a [D], PartRegions<'a>)>,
        Vec<(&'a [D], PartRegions<'a>)>,
    ),
    Cuda(
        CudaOrientedRead<'a, D>,
        CudaOrientedRead<'a, D>,
        CudaStorage<D>,
    ),
}

/// `alpha * op(x) + beta * op(y)` with one lazy-adjoint operand, on the
/// residency of `x` in its logical layout: an owned `x`'s, or a lazy `x`'s
/// parent's mapped by coupled sector (block `c` of `x` lives with its
/// parent's block `c`). Each operand is staged to it as a stored payload,
/// a lazy one's parent blocks moving to where the target's block of the
/// same sector lives, and each part reads both in their logical
/// orientation: the Host part through the oriented kernel on its pieces, a
/// device part through the adjoint lowering of each piece.
fn oriented_combine<R, D: CudaPayload>(
    engines: &mut Engines<'_>,
    x: &TensorMap<R, D, Mixed<D>>,
    lhs: Stored<'_, R, D>,
    alpha: D,
    rhs: Stored<'_, R, D>,
    beta: D,
) -> Result<Mixed<D>, Error> {
    let logical = x.logical_space().space();
    let to_regions = sector_regions(logical.structure(), logical.nout())?;
    let to = match lhs.1 {
        None => Arc::clone(&lhs.0.residency),
        Some(lazy) => {
            let parent = lazy.parent().space();
            let parent_regions = sector_regions(parent.structure(), parent.nout())?;
            Arc::new(lhs.0.residency.by_sector(
                &parent_regions,
                Arc::clone(logical.structure()),
                logical.nout(),
                &to_regions,
            )?)
        }
    };
    // A lazy `x`'s device parts have its parent's ordinals and lengths.
    let outputs = allocate_parts(engines, &lhs.0.residency)?;
    let xs = LazyOperand::new(engines, lhs, &to, &to_regions)?;
    let ys = LazyOperand::new(engines, rhs, &to, &to_regions)?;
    let (x_reads, y_reads) = (xs.reads(&to)?, ys.reads(&to)?);
    let mut inputs = Vec::with_capacity(x_reads.len());
    for (((device, x_read), (_, y_read)), (part_device, output)) in
        x_reads.iter().zip(&y_reads).zip(outputs)
    {
        debug_assert_eq!(*device, part_device);
        let part = match (x_read, y_read) {
            (PartRead::Host(x_read), PartRead::Host(y_read)) => OrientedPart::Host(
                host_pieces(x_read, &xs.regions)?,
                host_pieces(y_read, &ys.regions)?,
            ),
            (PartRead::Cuda(x_read), PartRead::Cuda(y_read)) => OrientedPart::Cuda(
                oriented_cuda_read(&xs, x_read, &to, &to_regions, *device)?,
                oriented_cuda_read(&ys, y_read, &to, &to_regions, *device)?,
                match output {
                    PartOutput::CudaOwned(storage) => storage,
                    _ => return Err(Error::Internal("one output per device part")),
                },
            ),
            _ => return Err(internal_layout_error("both operands read on one device")),
        };
        inputs.push((*device, part));
    }
    let (x_operand, y_operand) = (xs.operand(logical), ys.operand(logical));
    let outputs = run_stage(engines.stage(), inputs, |label, part, engine| {
        let fault = part_fault(&to, label);
        match part {
            OrientedPart::Host(x_pieces, y_pieces) => symtn_tensors::oriented_fusion_add_owned(
                logical.structure(),
                host_regions(&to_regions, &to).map_err(fault)?,
                x_operand,
                &x_pieces,
                y_operand,
                &y_pieces,
                alpha,
                beta,
            )
            .map(PartOut::Host)
            .map_err(|error| fault(error.into())),
            OrientedPart::Cuda(x_read, y_read, mut output) => {
                let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                cuda_combine_into(&mut lease, &[(x_read, alpha), (y_read, beta)], &mut output)
                    .map_err(fault)?;
                Ok(PartOut::Cuda(output))
            }
        }
    })?;
    Ok(collect(&to, outputs))
}

/// One part of `destination = alpha * op(x) + beta * destination` with a
/// lazy-adjoint `x`.
enum OrientedInto<'a, D: CudaPayload> {
    Host(Vec<(&'a [D], PartRegions<'a>)>, &'a mut Vec<D>),
    Cuda(CudaOrientedRead<'a, D>, &'a mut CudaStorage<D>),
}

/// `destination = alpha * op(x) + beta * destination` for a lazy-adjoint
/// `x`: its parent's blocks staged to the destination's residency by
/// coupled sector, each part reading them in the logical orientation. The
/// caller admitted both payloads and checked that the destination holds
/// every part alone.
fn oriented_axpby_into<R, D: CudaPayload>(
    engines: &mut Engines<'_>,
    x: Stored<'_, R, D>,
    destination: &mut TensorMap<R, D, Mixed<D>>,
    alpha: D,
    beta: D,
) -> Result<(), Error> {
    let structure = Arc::clone(destination.logical_space().space().structure());
    let nout = destination.logical_space().space().nout();
    let to_regions = sector_regions(&structure, nout)?;
    let destination = unique_mut(destination)?;
    let to = Arc::clone(&destination.residency);
    let xs = LazyOperand::new(engines, x, &to, &to_regions)?;
    let reads = xs.reads(&to)?;
    let mut inputs = Vec::with_capacity(reads.len());
    for ((device, read), (part_device, part)) in reads.iter().zip(destination.parts_mut()?) {
        debug_assert_eq!(*device, part_device);
        let part = match (read, part) {
            (PartRead::Host(read), DestinationPart::Host(data)) => {
                OrientedInto::Host(host_pieces(read, &xs.regions)?, data)
            }
            (PartRead::Cuda(read), DestinationPart::Cuda(storage)) => OrientedInto::Cuda(
                oriented_cuda_read(&xs, read, &to, &to_regions, *device)?,
                storage,
            ),
            _ => return Err(internal_layout_error("a read and its part on one device")),
        };
        inputs.push((*device, part));
    }
    let operand = xs
        .lazy
        .ok_or_else(|| internal_layout_error("a lazy operand takes this path"))?
        .operand();
    run_stage(engines.stage(), inputs, |label, part, engine| {
        let fault = part_fault(&to, label);
        match part {
            OrientedInto::Host(pieces, destination) => {
                let host_out = host_regions(&to_regions, &to).map_err(fault)?;
                let mut axpby = |exec: symtn_operations::host_pool::Exec<'_>| {
                    symtn_tensors::oriented_fusion_axpby_into(
                        exec,
                        &structure,
                        host_out,
                        destination,
                        operand,
                        &pieces,
                        alpha,
                        beta,
                    )
                };
                // As on a Host payload: only a plain copy takes the team.
                if alpha.is_one() && beta.is_zero() {
                    symtn_operations::host_pool::region(
                        engine,
                        symtn_operations::host_pool::HostPoolSite::Strided,
                        axpby,
                    )
                    .map_err(|error| fault(error.into()))?
                    .map_err(|error| fault(error.into()))
                } else {
                    axpby(symtn_operations::host_pool::Exec::serial())
                        .map_err(|error| fault(error.into()))
                }
            }
            OrientedInto::Cuda(read, destination) => {
                let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                cuda_axpby_read_into(&mut lease, &read, destination, alpha, beta).map_err(fault)
            }
        }
    })?;
    Ok(())
}

/// A part's reads of one operand.
enum PartRead<'a, D: CudaPayload> {
    Host(Read<'a, [D]>),
    Cuda(Read<'a, CudaStorage<D>>),
}

/// Each part converts where it lives: the Host part elementwise as the Host
/// conversion, each device part by one device cast. The residency is kept.
impl<R, D, To> ConvertExec<R, D, To> for Mixed<D>
where
    R: TypedSectorAdmission,
    R::Mode: CudaAdmission<R>,
    D: CudaPayload + PayloadConversion<To>,
    To: CudaPayload,
{
    type Output = Mixed<To>;

    fn convert(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, To, Mixed<To>>, Error> {
        let owned_tensor;
        let t = if matches!(t.repr, TypedTensorRepr::Adjoint(_)) {
            owned_tensor = t.materialize(&mut *engines)?;
            &owned_tensor
        } else {
            t
        };
        let x = owned(t, "convert")?;
        admit_operands(engines, "convert", &[x])?;
        let residency = &x.residency;
        let outputs = run_stage(
            engines.stage(),
            x.parts().collect(),
            |label, part, engine| {
                let fault = part_fault(residency, label);
                match part {
                    Part::Host(data) => Ok(PartOut::Host(
                        data.iter()
                            .map(|&value| value.convert_value(EXEC))
                            .collect(),
                    )),
                    Part::Cuda(storage) => {
                        let mut cuda = crate::runtime::cuda_context(engine).map_err(fault)?;
                        let output = storage
                            .cast::<To>(&mut cuda)
                            .map_err(|err| fault(err.into()))?;
                        Ok(PartOut::Cuda(output))
                    }
                }
            },
        )?;
        Ok(t.published(t.logical_space().clone(), collect(residency, outputs)))
    }
}
