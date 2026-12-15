//! One CPU engine and CUDA engines as one execution context, and tensors
//! whose coupled-sector blocks live on more than one device.
//!
//! No operation makes a cost decision about where a block lives: placing
//! for [`HeteroEngine::by`] puts each block where an explicit rule says,
//! placing a [`Mixed`] tensor for a [`CpuEngine`] or a [`CudaEngine`]
//! gathers it into one storage again, and an operation's owned result lives
//! where fixed structural rules put it (the receiver's residency, or each
//! block on the device holding most of the data it reads).
//!
//! An operation on [`Mixed`] tensors runs each part where it lives, through
//! one orchestrator: every part is admitted before any works, the Host part
//! runs on the calling thread and each device part on a scoped thread of its
//! engine, and a part's CUDA transfer counters reach the caller's thread.
//! The elementwise family (`scale`, `axpby`, `axpby_into`, `zeros_like`,
//! `inner`, `norm`), `twist`, `materialize`, and `qr_compact`,
//! `svd_compact` and `eigh_full` (on the current split) exist, each body running on a part through its
//! [`symtn_core::PartRegions`]; the tree transforms (`permute`, `braid`,
//! `transpose`, `repartition` and their `_into`) and `trace_pairs` (and
//! `trace_pairs_into`) run each destination block on the device holding
//! it; `contract`, `compose` and `contract_into` run each coupled sector's
//! GEMM on one device, where its larger operand block lies (a
//! `symtn-network` network runs each step through it). `planar_contract`
//! and `planar_contract_into` compile for [`Mixed`] and return
//! [`Error::UnsupportedOnDevice`]; any other operation has no family trait
//! impl for [`Mixed`], so calling it is a compile error, never a fallback.
//! As on CUDA, they exist for the admission modes with device kernels.

use smallvec::SmallVec;
use symtn_core::{BlockStructure, CoupledSectorRegion, Device};

use super::storage::sealed;
use super::*;

mod contract;
mod elementwise;
mod factor;
mod materialize;
mod orchestrate;
#[cfg(test)]
mod partition_tests;
mod stage;
mod trace;
mod transform;
mod twist;
use super::cuda_transfer::admit_device_bytes;
pub(crate) use orchestrate::StageEngines;
use orchestrate::{run_stage, Fault};
use stage::{copy_runs, push_run, Part, Plan, Source};

/// A CPU engine and CUDA engines, at most one per device ordinal, owned as
/// one execution context.
///
/// Every operation takes it as its context: a Host tensor runs on the CPU
/// engine and a CUDA tensor on the engine of its ordinal. A CUDA tensor on an
/// ordinal the context holds no engine for is refused where its operation
/// admits the payload, with the error the wrong single engine gives, after
/// the operation's structural checks.
///
/// Reserve CPU width for the CUDA engines' submitting threads by building
/// the CPU engine from a pool narrowed by one thread per CUDA engine
/// (`CpuEngine::new(pool)`).
pub struct HeteroEngine {
    cpu: CpuEngine,
    cuda: SmallVec<[CudaEngine; 1]>,
    /// `cuda[i]` runs ordinal `ordinals[i]`.
    ordinals: SmallVec<[usize; 1]>,
}

impl HeteroEngine {
    /// Owns `cpu` and every engine of `cuda`. An engine holds execution
    /// resources only; it takes no description of the work it will run.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when two CUDA engines run on one ordinal.
    pub fn new(cpu: CpuEngine, cuda: impl IntoIterator<Item = CudaEngine>) -> Result<Self, Error> {
        let mut engines: SmallVec<[CudaEngine; 1]> = cuda.into_iter().collect();
        let mut ordinals = SmallVec::<[usize; 1]>::with_capacity(engines.len());
        for engine in &mut engines {
            let ordinal = crate::runtime::cuda_call(engine)?.device();
            if ordinals.contains(&ordinal) {
                return Err(Error::InvalidArgument(format!(
                    "HeteroEngine::new: two CUDA engines run on ordinal {ordinal}"
                )));
            }
            ordinals.push(ordinal);
        }
        Ok(Self {
            cpu,
            cuda: engines,
            ordinals,
        })
    }

    /// The CPU engine.
    pub fn cpu_mut(&mut self) -> &mut CpuEngine {
        &mut self.cpu
    }

    /// The CUDA engine of `ordinal`, if this context holds one.
    pub fn cuda_mut(&mut self, ordinal: usize) -> Option<&mut CudaEngine> {
        let slot = self.ordinals.iter().position(|&o| o == ordinal)?;
        Some(&mut self.cuda[slot])
    }

    /// The owned engines, CUDA engines in the order [`Self::new`] received
    /// them.
    pub fn into_parts(self) -> (CpuEngine, Vec<CudaEngine>) {
        (self.cpu, self.cuda.into_vec())
    }

    /// This context placing each coupled-sector block where `rule` says:
    /// `tensor.place(&mut hx.by(rule))` (see [`By`]).
    pub fn by<F>(&mut self, rule: F) -> By<'_, F>
    where
        F: Fn(BlockShape) -> Device,
    {
        By { hx: self, rule }
    }
}

impl ExecContext for HeteroEngine {
    fn engines(&mut self) -> Engines<'_> {
        Engines::hetero(&mut self.cpu, &mut self.cuda, &self.ordinals)
    }
}

/// One coupled-sector block as a placement rule sees it: its position in
/// the tensor's block order and its matrix shape, both as
/// [`TensorMap::blocks`] reports them (a lazy adjoint's blocks are its
/// parent's, transposed).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockShape {
    /// The block's position in ascending coupled-sector order.
    pub index: usize,
    /// Rows of the block matrix.
    pub rows: usize,
    /// Columns of the block matrix.
    pub cols: usize,
}

/// A [`HeteroEngine`] that places each block by an explicit rule
/// ([`HeteroEngine::by`]).
///
/// The rule returns a per-block [`Device`], which has no "mixed" variant, so
/// it cannot hand back a tensor-level placement:
///
/// ```compile_fail
/// use symtn::expert::Placement;
/// use symtn::typed::HeteroEngine;
///
/// fn mixed_rule(hx: &mut HeteroEngine) {
///     let _ = hx.by(|_| Placement::Mixed);
/// }
/// ```
pub struct By<'h, F> {
    hx: &'h mut HeteroEngine,
    rule: F,
}

/// Where each coupled-sector block of a [`Mixed`] payload lives.
///
/// Blocks are the regions of the payload's canonical layout, in ascending
/// coupled-sector order. Two residencies are equal when their block
/// structures, split and per-block devices are.
#[derive(Debug)]
pub struct Residency {
    structure: Arc<BlockStructure>,
    nout: usize,
    /// Per block: its device and its offset in that device's part.
    region: Box<[(Device, usize)]>,
    /// Per block, its device: `region`'s devices, kept as one slice so
    /// restriction keys and the core-site and follow-the-data rules borrow
    /// it.
    devices: Box<[Device]>,
    /// Per part with at least one block, ascending by device: its length.
    part_len: SmallVec<[(Device, usize); 2]>,
    /// Aligned with `part_len`: per block, its offset in that part (`None`
    /// for a block elsewhere), the starts of the part's
    /// [`symtn_core::PartRegions`].
    part_starts: SmallVec<[Box<[Option<usize>]>; 2]>,
}

impl Residency {
    fn new(
        structure: Arc<BlockStructure>,
        nout: usize,
        regions: &[CoupledSectorRegion],
        devices: &[Device],
    ) -> Self {
        let mut part_len: SmallVec<[(Device, usize); 2]> = SmallVec::new();
        let region = regions
            .iter()
            .zip(devices)
            .map(|(region, &device)| {
                let len = region.range().len();
                let slot = match part_len.binary_search_by_key(&device, |&(d, _)| d) {
                    Ok(slot) => slot,
                    Err(slot) => {
                        part_len.insert(slot, (device, 0));
                        slot
                    }
                };
                let offset = part_len[slot].1;
                part_len[slot].1 += len;
                (device, offset)
            })
            .collect::<Box<[_]>>();
        let part_starts = part_len
            .iter()
            .map(|&(device, _)| {
                region
                    .iter()
                    .map(|&(d, offset)| (d == device).then_some(offset))
                    .collect()
            })
            .collect();
        Self {
            structure,
            nout,
            devices: devices[..region.len()].into(),
            region,
            part_len,
            part_starts,
        }
    }

    /// The residency of another layout over the same coupled sectors (a
    /// factor's, an adjoint's) whose block `c` lives where this one's block
    /// `c` does: `regions` are that layout's, `from` this one's. Rebuilt per
    /// call in O(#regions).
    fn by_sector(
        &self,
        from: &[CoupledSectorRegion],
        structure: Arc<BlockStructure>,
        nout: usize,
        regions: &[CoupledSectorRegion],
    ) -> Result<Self, Error> {
        let devices = regions
            .iter()
            .map(|region| {
                let index = from
                    .binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled)
                    .map_err(|_| internal_layout_error("a mapped block has a source sector"))?;
                Ok(self.region[index].0)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self::new(structure, nout, regions, &devices))
    }

    /// Conservative bytes this residency retains: its allocation, its block
    /// structure and its per-block and per-part tables.
    fn charged_retained_bytes(&self) -> usize {
        let tables = self.region.len() * std::mem::size_of::<(Device, usize)>()
            + self.devices.len() * std::mem::size_of::<Device>()
            + self.part_len.capacity() * std::mem::size_of::<(Device, usize)>()
            + self.part_starts.capacity() * std::mem::size_of::<Box<[Option<usize>]>>()
            + self
                .part_starts
                .iter()
                .map(|starts| starts.len() * std::mem::size_of::<Option<usize>>())
                .sum::<usize>();
        (2 * std::mem::size_of::<usize>() + std::mem::size_of::<Self>())
            .saturating_add(self.structure.charged_retained_bytes())
            .saturating_add(tables)
    }

    /// The device of every block, in block order.
    pub fn devices(&self) -> impl ExactSizeIterator<Item = Device> + '_ {
        self.region.iter().map(|&(device, _)| device)
    }

    /// The device of every block, in block order, as a slice.
    pub(crate) fn device_list(&self) -> &[Device] {
        &self.devices
    }

    /// Per block, its offset in the part on `device` (`None` for a block
    /// elsewhere): the starts of that part's [`symtn_core::PartRegions`].
    /// Empty when no block lives on `device`.
    fn starts(&self, device: Device) -> &[Option<usize>] {
        self.part_len
            .iter()
            .position(|&(d, _)| d == device)
            .map_or(&[], |slot| &self.part_starts[slot])
    }

    /// The elements of the part on `device` (zero when no block lives there).
    pub fn part_len(&self, device: Device) -> usize {
        self.part_len
            .iter()
            .find(|&&(d, _)| d == device)
            .map_or(0, |&(_, len)| len)
    }
}

impl PartialEq for Residency {
    fn eq(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.structure, &other.structure) || self.structure == other.structure)
            && self.nout == other.nout
            && self.region == other.region
    }
}

impl Eq for Residency {}

/// A dense payload whose coupled-sector blocks live on more than one device:
/// the Host blocks compacted in block order into one Host buffer, and each
/// device's blocks into one buffer on that device. Built by placing for
/// [`HeteroEngine::by`] and as the owned result of an operation on a
/// [`Mixed`] tensor.
///
/// The elementwise family, `twist`, `materialize`, the factorizations
/// with a device route, the tree transforms, `trace_pairs` and the eager
/// contractions run on it; an operation outside them does not compile:
///
/// ```
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{HeteroEngine, Mixed, TensorMap};
///
/// fn mixed_elementwise(hx: &mut HeteroEngine, t: &TensorMap<U1FusionRule, f64, Mixed<f64>>) {
///     let _ = t.scale(hx, 2.0);
///     let _ = t.axpby(hx, 2.0, t, -1.0);
///     let _ = t.zeros_like(hx);
///     let _ = t.inner(hx, t);
///     let _ = t.norm(hx, 2.0);
///     let _ = t.materialize(hx);
///     let _ = t.qr_compact(hx, &[0], &[1]);
///     let _ = t.svd_compact(hx, &[0], &[1]);
///     let _ = t.eigh_full(hx, &[0], &[1], symtn::typed::HermitianTol::DEFAULT);
///     let _ = t.permute(hx, &[1], &[0]);
///     let _ = t.braid(hx, &[1], &[0], &[0, 1]);
///     let _ = t.transpose(hx, &[1], &[0]);
///     let _ = t.repartition(hx, 0);
///     let _ = t.trace_pairs(hx, &[(0, 1)]);
///     let _ = t.compose(hx, t);
///     let spec = symtn::typed::ContractSpec { lhs: &[1], rhs: &[0], codomain: &[0], domain: &[1] };
///     let _ = t.contract(hx, t, &spec);
/// }
/// ```
///
/// ```compile_fail
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{ContractPlan, ContractSpec, HeteroEngine, Mixed, StackedTensorMap};
///
/// fn no_mixed_plan(
///     hx: &mut HeteroEngine,
///     s: &StackedTensorMap<U1FusionRule, f64, Mixed<f64>>,
///     spec: &ContractSpec<'_>,
/// ) {
///     let _ = ContractPlan::new(hx, s, s, spec);
/// }
/// ```
///
/// ```compile_fail
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{Mixed, TensorMap};
///
/// fn no_mixed_slice(t: &TensorMap<U1FusionRule, f64, Mixed<f64>>) {
///     let _ = t.dense_data();
/// }
/// ```
pub struct Mixed<D: CudaPayload> {
    host: Arc<Vec<D>>,
    /// One per resident CUDA ordinal, ascending.
    devices: SmallVec<[Arc<CudaStorage<D>>; 1]>,
    residency: Arc<Residency>,
}

impl<D: CudaPayload> Mixed<D> {
    /// Whether no other payload shares a part: a re-placement shares the
    /// parts it leaves unchanged with its source.
    fn parts_unique(&self) -> bool {
        Arc::strong_count(&self.host) == 1
            && self.devices.iter().all(|part| Arc::strong_count(part) == 1)
    }
}

impl<D: CudaPayload> TensorStorage<D> for Mixed<D> {
    fn len(&self) -> usize {
        self.residency.part_len.iter().map(|&(_, len)| len).sum()
    }

    fn placement(&self) -> Placement {
        Placement::Mixed
    }
}

impl<D: CudaPayload> sealed::Sealed for Mixed<D> {}

impl<D: CudaPayload> super::tensor_repr::network_payload_sealed::Sealed for Mixed<D> {}

/// A network keeps a step's destination only for operands on the
/// residencies it was made from, so this compares whole residencies (the
/// shared `Arc` first).
impl<D: CudaPayload> super::tensor_repr::NetworkPayloadStorage<D> for Mixed<D> {
    type BlockResidency = Arc<Residency>;

    fn network_retained_bytes(&self) -> usize {
        let elements = self.host.capacity()
            + self
                .devices
                .iter()
                .map(|part| TensorStorage::len(part.as_ref()))
                .sum::<usize>();
        elements.saturating_mul(std::mem::size_of::<D>())
    }

    fn block_residency(&self) -> Arc<Residency> {
        Arc::clone(&self.residency)
    }

    fn block_residency_bytes(residency: &Arc<Residency>) -> usize {
        residency.charged_retained_bytes()
    }
}

/// Admits every part of `tensors` (a lazy adjoint's parent's) as an
/// engine's of the set.
pub(super) fn admit_tensors<R, D: CudaPayload>(
    engines: &mut Engines<'_>,
    operation: &'static str,
    tensors: &[&TensorMap<R, D, Mixed<D>>],
) -> Result<(), Error> {
    let payloads = tensors
        .iter()
        .map(|tensor| match tensor.storage_body().data.as_ref() {
            TypedData::Dense(mixed) => Ok(mixed),
            TypedData::Diagonal(_) => Err(internal_layout_error("Mixed storage is dense only")),
        })
        .collect::<Result<Vec<_>, Error>>()?;
    elementwise::admit_operands(engines, operation, &payloads)
}

impl<R, D: CudaPayload> TensorMap<R, D, Mixed<D>> {
    /// Where each coupled-sector block lives. A lazy adjoint reports its
    /// parent's blocks, which it reads.
    pub fn residency(&self) -> &Residency {
        match self.storage_body().data.as_ref() {
            TypedData::Dense(mixed) => &mixed.residency,
            TypedData::Diagonal(_) => unreachable!("Mixed storage is dense only"),
        }
    }
}

/// The engine of `ordinal` in the set, which must own `storage` when
/// given: an ordinal without its own engine is refused by that check.
fn owning_engine<'e, D: CudaPayload>(
    engines: &'e mut Engines<'_>,
    ordinal: usize,
    storage: Option<&CudaStorage<D>>,
) -> Result<&'e mut dyn Engine, Error> {
    let engine = engines.cuda(Some(ordinal));
    if let Some(storage) = storage {
        let lease = crate::runtime::cuda_call(&mut *engine)?;
        ensure_cuda_owns(&lease, "place", &[&storage.0])?;
    }
    Ok(engine)
}

/// Places `source` (laid out as `regions`) so block `i` lands on
/// `target`'s device for it, moving only the blocks whose device changes
/// ([`stage::stage`]): one download per source device that blocks leave and
/// one upload per destination device that blocks arrive on. Each part is
/// then assembled on its device: shared with the source when it is a
/// `Mixed` part holding the same blocks at the same offsets (nothing moves
/// or is copied for it), else the blocks that stay copied in place beside
/// the arrived ones, or the upload itself when every block arrives.
fn assemble<D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &Source<'_, D>,
    regions: &[CoupledSectorRegion],
    target: Arc<Residency>,
) -> Result<Mixed<D>, Error> {
    // Admission, before any transfer: every source device part belongs to
    // its engine in the set (the target's ordinals were checked by the
    // caller against the HeteroEngine).
    for &(device, part) in &source.parts {
        if let (Device::Cuda(ordinal), Part::Cuda(storage)) = (device, part) {
            owning_engine(engines, ordinal, Some(storage))?;
        }
    }
    let plan = Plan::new(
        &source.region,
        regions.iter().map(|region| region.range().len()).collect(),
        target.devices().collect(),
    );
    // Same blocks at the same offsets: no block arrives on or leaves this
    // device, so the plan moves nothing for it and the part is shared.
    let unchanged = |device: Device| {
        source
            .mixed
            .filter(|mixed| mixed.residency.starts(device) == target.starts(device))
    };

    // Capacity, before any allocation: every CUDA device a block is read
    // from or placed on, ascending, so the error names the smallest one
    // that cannot hold its share.
    let mut ordinals: SmallVec<[usize; 2]> = source
        .parts
        .iter()
        .map(|&(device, _)| device)
        .chain(target.part_len.iter().map(|&(device, _)| device))
        .filter_map(|device| match device {
            Device::Cuda(ordinal) => Some(ordinal),
            Device::Host => None,
        })
        .collect();
    ordinals.sort_unstable();
    ordinals.dedup();
    for ordinal in ordinals {
        let device = Device::Cuda(ordinal);
        let stored = match source.part(device) {
            Ok(Part::Cuda(storage)) => storage.len(),
            _ => 0,
        };
        let part = if unchanged(device).is_some() {
            0
        } else {
            target.part_len(device)
        };
        let elements = plan.cuda_elements(ordinal, stored, part);
        let engine = owning_engine::<D>(engines, ordinal, None)?;
        let lease = crate::runtime::cuda_call(engine)?;
        admit_device_bytes::<D>(&lease, elements)?;
    }

    let mut staged = stage::stage(engines, source, &plan)?;

    let mut host = Arc::new(Vec::new());
    let mut devices = SmallVec::new();
    for &(device, len) in &target.part_len {
        let at = target.starts(device);
        match (device, unchanged(device)) {
            (Device::Host, Some(mixed)) => {
                host = Arc::clone(&mixed.host);
            }
            (Device::Cuda(ordinal), Some(mixed)) => {
                let part = mixed
                    .devices
                    .iter()
                    .find(|part| part.0.device() == ordinal)
                    .ok_or_else(|| internal_layout_error("a resident ordinal has a part"))?;
                devices.push(Arc::clone(part));
            }
            (Device::Host, None) => {
                host = Arc::new(stage::gather_host(&plan, source, &mut staged, at, len)?);
            }
            (Device::Cuda(ordinal), None) => {
                let engine = owning_engine::<D>(engines, ordinal, None)?;
                let part =
                    stage::gather_cuda(engine, &plan, source, &mut staged, ordinal, at, len)?;
                devices.push(Arc::new(part));
            }
        }
    }
    Ok(Mixed {
        host,
        devices,
        residency: target,
    })
}

/// Rebuilds `tensor` with each stored body's payload replaced by `place`,
/// keeping a lazy adjoint a view of its placed parent.
fn map_payloads<R, D, S, T>(
    tensor: &TensorMap<R, D, S>,
    place: impl FnOnce(&TypedTensorBody<R, D, S>) -> Result<T, Error>,
) -> Result<TensorMap<R, D, T>, Error> {
    let body = |body: &Arc<TypedTensorBody<R, D, S>>| {
        Ok::<_, Error>(Arc::new(TypedTensorBody::dense(
            body.space.clone(),
            place(body)?,
        )))
    };
    let repr = match &tensor.repr {
        TypedTensorRepr::Owned(owned) => TypedTensorRepr::Owned(body(owned)?),
        TypedTensorRepr::Adjoint(view) => TypedTensorRepr::Adjoint(Arc::new(
            TypedAdjointView::new(body(&view.parent)?, view.adjoint.clone()),
        )),
    };
    Ok(TensorMap {
        runtime: tensor.runtime.clone(),
        repr,
    })
}

impl<F: Fn(BlockShape) -> Device> By<'_, F> {
    /// The rule's target residency for a stored body laid out as `space`,
    /// read through a lazy adjoint when `adjoint` (each block transposed).
    fn target<R>(
        &self,
        space: &BoundDynamicFusionMapSpace<R>,
        adjoint: bool,
    ) -> Result<(Arc<[CoupledSectorRegion]>, Residency), Error> {
        let structure = space.space().structure();
        let nout = space.space().nout();
        let regions = sector_regions(structure, nout)?;
        let devices = regions
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let (rows, cols) = if adjoint {
                    (region.cols(), region.rows())
                } else {
                    (region.rows(), region.cols())
                };
                let device = (self.rule)(BlockShape { index, rows, cols });
                match device {
                    Device::Cuda(ordinal) if !self.hx.ordinals.contains(&ordinal) => {
                        Err(Error::InvalidArgument(format!(
                            "placement rule put block {index} on CUDA ordinal {ordinal}, \
                             which the HeteroEngine holds no engine for"
                        )))
                    }
                    device => Ok(device),
                }
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let residency = Residency::new(Arc::clone(structure), nout, &regions, &devices);
        Ok((regions, residency))
    }
}

fn is_adjoint<R, D, S>(tensor: &TensorMap<R, D, S>) -> bool {
    matches!(tensor.repr, TypedTensorRepr::Adjoint(_))
}

fn no_mixed_stack() -> Error {
    Error::UnsupportedOnDevice(
        "a stack has no per-block residency; place it for a CpuEngine or a CudaEngine".into(),
    )
}

/// Every pair of the hetero placement:
///
/// | stored as         | engine        | lands as          | move                                    |
/// |-------------------|---------------|-------------------|-----------------------------------------|
/// | `Vec<D>`          | `By`          | `Mixed<D>`        | one upload per device part; Host blocks copied into the Host part |
/// | `CudaStorage<D>`  | `By`          | `Mixed<D>`        | device copies of the blocks that stay; one download of the blocks that leave |
/// | `Mixed<D>`        | `By`          | `Mixed<D>`        | only blocks whose device changes; a part keeping its blocks and offsets is shared with the source, and the same residency shares the payload |
/// | `Mixed<D>`        | `CpuEngine`   | `Vec<D>`          | one download per device part, assembled in canonical layout |
/// | `Mixed<D>`        | `CudaEngine`  | `CudaStorage<D>`  | one upload of the Host part, device copies of the engine's part; a part on another device is [`Error::PlacementMismatch`] |
///
/// Before any allocation, each CUDA device's peak bytes (a new part with the
/// upload of its arriving blocks, or the gather of its leaving blocks; a
/// shared part costs nothing) must fit what it has available, else
/// [`Error::DeviceMemory`] names the smallest such ordinal; a rule that
/// overfills a device is never adjusted.
/// A compact diagonal is placed dense. A device part must belong to the
/// engine of its ordinal (`PlacementMismatch` otherwise), checked before any
/// transfer; a rule that names an ordinal the [`HeteroEngine`] holds no
/// engine for is [`Error::InvalidArgument`], also before any transfer.
/// Stacks have no per-block residency: placing one for `By` is
/// [`Error::UnsupportedOnDevice`]. A part shared with the source makes the
/// result, like a clone, refused as an `axpby_into` destination
/// ([`Error::DestinationShared`]) while the source lives.
impl<D: CudaPayload, F: Fn(BlockShape) -> Device> PlaceExec<D, By<'_, F>> for Vec<D> {
    type Dest = Mixed<D>;

    fn place_tensor<R>(
        by: &mut By<'_, F>,
        _: ExecToken,
        tensor: &TensorMap<R, D>,
    ) -> Result<TensorMap<R, D, Mixed<D>>, Error> {
        map_payloads(tensor, |body| {
            let (regions, target) = by.target(&body.space, is_adjoint(tensor))?;
            let densified;
            let data: &[D] = match body.data.as_ref() {
                TypedData::Dense(data) => data,
                TypedData::Diagonal(spectrum) => {
                    densified = symtn_matrixalgebra::seam::diagonal_bond_data(
                        body.space.space(),
                        spectrum,
                        &|value| value,
                    )?;
                    &densified
                }
            };
            let source = Source::whole(Device::Host, Part::Host(data), &regions);
            assemble(&mut by.hx.engines(), &source, &regions, Arc::new(target))
        })
    }

    fn place_stack<R>(
        _: &mut By<'_, F>,
        _: ExecToken,
        _: &StackedTensorMap<R, D>,
    ) -> Result<StackedTensorMap<R, D, Mixed<D>>, Error> {
        Err(no_mixed_stack())
    }
}

impl<D: CudaPayload, F: Fn(BlockShape) -> Device> PlaceExec<D, By<'_, F>> for CudaStorage<D> {
    type Dest = Mixed<D>;

    fn place_tensor<R>(
        by: &mut By<'_, F>,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Mixed<D>>, Error> {
        map_payloads(tensor, |body| {
            let TypedData::Dense(storage) = body.data.as_ref() else {
                unreachable!("typed CUDA storage is never compact")
            };
            let (regions, target) = by.target(&body.space, is_adjoint(tensor))?;
            let device = Device::Cuda(storage.0.device());
            let source = Source::whole(device, Part::Cuda(storage), &regions);
            assemble(&mut by.hx.engines(), &source, &regions, Arc::new(target))
        })
    }

    fn place_stack<R>(
        _: &mut By<'_, F>,
        _: ExecToken,
        _: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, Mixed<D>>, Error> {
        Err(no_mixed_stack())
    }
}

impl<D: CudaPayload, F: Fn(BlockShape) -> Device> PlaceExec<D, By<'_, F>> for Mixed<D> {
    type Dest = Self;

    fn place_tensor<R>(
        by: &mut By<'_, F>,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        let body = tensor.storage_body();
        let TypedData::Dense(mixed) = body.data.as_ref() else {
            unreachable!("Mixed storage is dense only")
        };
        let (regions, target) = by.target(&body.space, is_adjoint(tensor))?;
        if *mixed.residency == target {
            for storage in &mixed.devices {
                owning_engine(&mut by.hx.engines(), storage.0.device(), Some(storage))?;
            }
            return Ok(tensor.clone());
        }
        map_payloads(tensor, |_| {
            assemble(
                &mut by.hx.engines(),
                &Source::mixed(mixed),
                &regions,
                Arc::new(target),
            )
        })
    }

    fn place_stack<R>(
        _: &mut By<'_, F>,
        _: ExecToken,
        _: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, Self>, Error> {
        Err(no_mixed_stack())
    }
}

impl<D: CudaPayload> PlaceExec<D, CpuEngine> for Mixed<D> {
    type Dest = Vec<D>;

    fn place_tensor<R>(
        engine: &mut CpuEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D>, Error> {
        admit_host_engine(&mut Engines::single(engine))?;
        map_payloads(tensor, |body| {
            let TypedData::Dense(mixed) = body.data.as_ref() else {
                unreachable!("Mixed storage is dense only")
            };
            let regions = sector_regions(&mixed.residency.structure, mixed.residency.nout)?;
            let downloaded = mixed
                .devices
                .iter()
                .map(|storage| Ok((storage.0.device(), storage.download_by_owner()?)))
                .collect::<Result<Vec<_>, Error>>()?;
            let mut data = Vec::with_capacity(TensorStorage::len(mixed));
            for (region, &(device, offset)) in regions.iter().zip(&*mixed.residency.region) {
                let part: &[D] = match device {
                    Device::Host => &mixed.host,
                    Device::Cuda(ordinal) => downloaded
                        .iter()
                        .find(|(o, _)| *o == ordinal)
                        .map(|(_, data)| data.as_slice())
                        .expect("every resident ordinal has a part"),
                };
                data.extend_from_slice(&part[offset..offset + region.range().len()]);
            }
            Ok(data)
        })
    }

    fn place_stack<R>(
        _: &mut CpuEngine,
        _: ExecToken,
        _: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D>, Error> {
        Err(no_mixed_stack())
    }
}

impl<D: CudaPayload> PlaceExec<D, CudaEngine> for Mixed<D> {
    type Dest = CudaStorage<D>;

    fn place_tensor<R>(
        engine: &mut CudaEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, CudaStorage<D>>, Error> {
        let mut lease = crate::runtime::cuda_call(engine)?;
        map_payloads(tensor, |body| {
            let TypedData::Dense(mixed) = body.data.as_ref() else {
                unreachable!("Mixed storage is dense only")
            };
            let device_parts: Vec<_> = mixed.devices.iter().map(|storage| &storage.0).collect();
            ensure_cuda_owns(&lease, "place", &device_parts)?;
            admit_device_bytes::<D>(&lease, TensorStorage::len(mixed) + mixed.host.len())?;
            let residency = &mixed.residency;
            let regions = sector_regions(&residency.structure, residency.nout)?;
            let (mut host_runs, mut device_runs) = (Vec::new(), Vec::new());
            for (region, &(device, offset)) in regions.iter().zip(&*residency.region) {
                let range = region.range();
                match device {
                    Device::Host => push_run(&mut host_runs, offset, range.start, range.len()),
                    Device::Cuda(_) => push_run(&mut device_runs, offset, range.start, range.len()),
                }
            }
            let mut data = CudaStorage::<D>::zeros(&mut lease, TensorStorage::len(mixed))?;
            if !mixed.host.is_empty() {
                let staged = CudaStorage::upload(&lease, &mixed.host)?;
                copy_runs(&mut lease, &staged, &mut data, &host_runs)?;
            }
            // Every device part is this engine's, so there is at most one.
            if let Some(part) = mixed.devices.first() {
                copy_runs(&mut lease, part, &mut data, &device_runs)?;
            }
            Ok(data)
        })
    }

    fn place_stack<R>(
        _: &mut CudaEngine,
        _: ExecToken,
        _: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, CudaStorage<D>>, Error> {
        Err(no_mixed_stack())
    }
}

#[cfg(test)]
mod tests;
