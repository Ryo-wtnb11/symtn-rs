//! The elementwise family on [`Mixed`] payloads: each part computes where it
//! lives, through the one orchestrator ([`run_stage`]).
//!
//! An owned result keeps the receiver's residency (`self`'s, §3.1 of the
//! design: the elementwise families move nothing at equal residency); an
//! `_into` destination keeps its own, and a second operand on another
//! residency is first staged to it, block by block, on the calling thread
//! (counted by the transfer statistics). A lazy-adjoint operand that
//! reaches a kernel (one lazy operand of `axpby`, `axpby_into` or `inner`)
//! is [`Error::UnsupportedOnDevice`]. Its block `c` is the adjoint of its
//! parent's block `c`, on the same device, so nothing crosses parts; but the
//! oriented read (the elementwise device kernels' `cuda_adjoint_lowering`
//! copies, and the Host oriented kernels) is not given a part's subset yet,
//! so it would address the parent by its full canonical offsets.

use super::super::cuda_scalar::{
    cuda_axpby_read_into, cuda_combine_into, cuda_weighted_inner, CudaOrientedRead,
};
use super::super::cuda_storage::CudaAdmission;
use super::super::linear_ops::{axpby_slice, host_combine};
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

/// `source` on `target`'s residency: itself when equal, else its blocks
/// staged there ([`assemble`]).
fn staged_to<D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &Mixed<D>,
    target: &Arc<Residency>,
) -> Result<Option<Mixed<D>>, Error> {
    if *source.residency == **target {
        return Ok(None);
    }
    let regions = sector_regions(&target.structure, target.nout)?;
    assemble(
        engines,
        &Source::mixed(source),
        &regions,
        Arc::clone(target),
    )
    .map(Some)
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

/// One part of up to two operands on one residency.
enum Operands<'a, D: CudaPayload> {
    Host(&'a [D], Option<&'a [D]>),
    Cuda(&'a CudaStorage<D>, Option<&'a CudaStorage<D>>),
}

/// The parts of `x` (and of `y`, on `x`'s residency), Host first.
fn parts<'a, D: CudaPayload>(
    x: &'a Mixed<D>,
    y: Option<&'a Mixed<D>>,
) -> Vec<(Device, Operands<'a, D>)> {
    let mut parts = Vec::with_capacity(x.devices.len() + 1);
    if x.residency.part_len(Device::Host) > 0 {
        parts.push((
            Device::Host,
            Operands::Host(&x.host, y.map(|y| y.host.as_slice())),
        ));
    }
    for (index, storage) in x.devices.iter().enumerate() {
        parts.push((
            Device::Cuda(storage.0.device()),
            Operands::Cuda(storage, y.map(|y| &y.devices[index])),
        ));
    }
    parts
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
        host: Vec::new(),
        devices: SmallVec::new(),
        residency: Arc::clone(residency),
    };
    for (_, output) in outputs {
        match output {
            PartOut::Host(data) => mixed.host = data,
            PartOut::Cuda(storage) => mixed.devices.push(storage),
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
    let staged = match y {
        Some((y, _)) => staged_to(engines, y, &x.residency)?,
        None => None,
    };
    let y_on_x = y.map(|(y, beta)| (staged.as_ref().unwrap_or(y), beta));
    let beta = y_on_x.map(|(_, beta)| beta);
    let inputs = with_outputs(parts(x, y_on_x.map(|(y, _)| y)), outputs);
    let residency = &x.residency;
    let outputs = run_stage(
        engines.stage(),
        inputs,
        |label, (operands, output): WithOutput<'_, D>, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
            match operands {
                Operands::Host(x, y) => host_combine(engine, x, alpha, y.zip(beta))
                    .map(PartOut::Host)
                    .map_err(fault),
                Operands::Cuda(x, y) => {
                    let mut output =
                        output.ok_or_else(|| fault(Error::Internal("unallocated part")))?;
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                    let mut reads = vec![(CudaOrientedRead::packed(x).map_err(fault)?, alpha)];
                    if let (Some(y), Some(beta)) = (y, beta) {
                        reads.push((CudaOrientedRead::packed(y).map_err(fault)?, beta));
                    }
                    cuda_combine_into(&mut lease, &reads, &mut output).map_err(fault)?;
                    Ok(PartOut::Cuda(output))
                }
            }
        },
    )?;
    Ok(collect(residency, outputs))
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
        admit_operands(
            engines,
            "axpby_into",
            &[source, owned(destination, "axpby_into")?],
        )?;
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
        let staged = staged_to(engines, source, &destination.residency)?;
        let source = staged.as_ref().unwrap_or(source);
        let residency = Arc::clone(&destination.residency);
        let mut inputs = Vec::with_capacity(destination.devices.len() + 1);
        if residency.part_len(Device::Host) > 0 {
            inputs.push((
                Device::Host,
                IntoPart::Host(source.host.as_slice(), &mut destination.host),
            ));
        }
        for (source, destination) in source.devices.iter().zip(destination.devices.iter_mut()) {
            inputs.push((
                Device::Cuda(destination.0.device()),
                IntoPart::Cuda(source, destination),
            ));
        }
        run_stage(engines.stage(), inputs, |label, input, engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(&residency, label), error);
            match input {
                IntoPart::Host(source, destination) => {
                    let len = source.len();
                    symtn_operations::host_pool::vector_region(engine, len, |exec| {
                        axpby_slice(destination, source, alpha, beta, exec)
                    })
                    .map_err(|error| fault(error.into()))?
                    .map_err(fault)
                }
                IntoPart::Cuda(source, destination) => {
                    let mut lease = crate::runtime::cuda_call(engine).map_err(fault)?;
                    let read = CudaOrientedRead::packed(source).map_err(fault)?;
                    cuda_axpby_read_into(&mut lease, &read, destination, alpha, beta).map_err(fault)
                }
            }
        })?;
        Ok(())
    }
}

/// One part of an `axpby_into`: the staged source and the destination part.
enum IntoPart<'a, D: CudaPayload> {
    Host(&'a [D], &'a mut Vec<D>),
    Cuda(&'a CudaStorage<D>, &'a mut CudaStorage<D>),
}

/// `inner(x, y)` weighted by each block's `dim(c)`, conjugate-linear in `x`:
/// each part's partial sum in the wide `f64` lane, summed in part order (Host
/// first, then ascending ordinals).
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
    let weighted = regions
        .iter()
        .zip(&*residency.region)
        .map(|(region, &(device, offset))| {
            let dim =
                <R::Mode as TypedSpaceModeDispatch<R>>::dim(EXEC, provider, region.coupled())?;
            Ok((device, (offset, region.range().len(), dim)))
        })
        .collect::<Result<Vec<_>, FacadeError<R>>>()?;
    let blocks_on = |device: Device| -> Vec<(usize, usize, f64)> {
        weighted
            .iter()
            .filter(|(d, _)| *d == device)
            .map(|&(_, block)| block)
            .collect()
    };
    let staged = staged_to(engines, rhs, residency)?;
    let rhs = staged.as_ref().unwrap_or(rhs);
    let inputs = parts(lhs, Some(rhs))
        .into_iter()
        .map(|(label, operands)| (label, (operands, blocks_on(label))))
        .collect();
    let partials = run_stage(
        engines.stage(),
        inputs,
        |label, (operands, blocks): (Operands<'_, D>, Vec<(usize, usize, f64)>), engine| {
            let fault = |error: Error| Fault::new(COMPUTE, first_block(residency, label), error);
            match operands {
                Operands::Host(x, Some(y)) => Ok(blocks.iter().fold(
                    num_complex::Complex64::new(0.0, 0.0),
                    |total, &(offset, len, weight)| {
                        let range = offset..offset + len;
                        total
                            + super::super::numeric::wide_conj_dot(&x[range.clone()], &y[range])
                                .widen_complex()
                                * weight
                    },
                )),
                Operands::Cuda(x, Some(y)) => {
                    cuda_weighted_inner(engine, x, y, &blocks).map_err(fault)
                }
                Operands::Host(_, None) | Operands::Cuda(_, None) => Err(fault(Error::Internal(
                    "inner part without its second operand",
                ))),
            }
        },
    )?;
    Ok(partials.into_iter().fold(
        num_complex::Complex64::new(0.0, 0.0),
        |total, (_, partial)| total + partial,
    ))
}

/// The reductions on a Mixed payload: each part's weighted partial sum on
/// its own device, combined on the Host in part order. Like the CUDA norm,
/// only `p = 2` exists.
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
