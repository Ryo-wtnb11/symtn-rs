//! One CPU engine and CUDA engines as one execution context, and tensors
//! whose coupled-sector blocks live on more than one device.
//!
//! Placement is the only entry that decides where a block lives:
//! [`HeteroEngine::by`] places each block by an explicit rule into [`Mixed`]
//! storage, and placing a [`Mixed`] tensor for a [`CpuEngine`] or a
//! [`CudaEngine`] gathers it into one storage again.
//!
//! An operation on [`Mixed`] tensors runs each part where it lives, through
//! one orchestrator: every part is admitted before any works, the Host part
//! runs on the calling thread and each device part on a scoped thread of its
//! engine, and a part's CUDA transfer counters reach the caller's thread.
//! The elementwise family (`scale`, `axpby`, `axpby_into`, `zeros_like`,
//! `inner`, `norm`), `twist`, `materialize`, and `qr_compact`,
//! `svd_compact` and `eigh_full` (on the current split) exist, each body running on a part through its
//! [`symtn_core::PartRegions`]; any other operation has
//! no family trait impl for [`Mixed`], so calling it is a compile error,
//! never a fallback.
//! As on CUDA, they exist for the admission modes with device kernels.

use smallvec::SmallVec;
use symtn_core::{BlockStructure, CoupledSectorRegion, Device};
use symtn_dense::{cuda_copy_strided_into, CudaRegion};

use super::storage::sealed;
use super::*;

mod elementwise;
mod factor;
mod materialize;
mod orchestrate;
mod twist;
pub(crate) use orchestrate::StageEngines;
use orchestrate::{run_stage, Fault};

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

    /// The device of every block, in block order.
    pub fn devices(&self) -> impl ExactSizeIterator<Item = Device> + '_ {
        self.region.iter().map(|&(device, _)| device)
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
/// device's blocks into one buffer on that device. Built only by placing
/// for [`HeteroEngine::by`].
///
/// The elementwise family, `twist`, `materialize` and the factorizations
/// with a device route run on it; an
/// operation outside them does not compile:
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
/// }
/// ```
///
/// ```compile_fail
/// use symtn::sector::U1FusionRule;
/// use symtn::typed::{HeteroEngine, Mixed, TensorMap};
///
/// fn no_mixed_permute(hx: &mut HeteroEngine, t: &TensorMap<U1FusionRule, f64, Mixed<f64>>) {
///     let _ = t.permute(hx, &[1], &[0]);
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
    host: Vec<D>,
    /// One per resident CUDA ordinal, ascending.
    devices: SmallVec<[CudaStorage<D>; 1]>,
    residency: Arc<Residency>,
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

/// One stored part of a payload being placed.
#[derive(Clone, Copy)]
enum Part<'a, D: CudaPayload> {
    Host(&'a [D]),
    Cuda(&'a CudaStorage<D>),
}

/// A payload being placed: its parts and, per block, the part and offset.
struct Source<'a, D: CudaPayload> {
    parts: SmallVec<[(Device, Part<'a, D>); 2]>,
    region: std::borrow::Cow<'a, [(Device, usize)]>,
}

impl<'a, D: CudaPayload> Source<'a, D> {
    /// A payload held whole in one part, in canonical layout.
    fn whole(device: Device, part: Part<'a, D>, regions: &[CoupledSectorRegion]) -> Self {
        Self {
            parts: smallvec::smallvec![(device, part)],
            region: regions
                .iter()
                .map(|region| (device, region.range().start))
                .collect(),
        }
    }

    fn mixed(mixed: &'a Mixed<D>) -> Self {
        let mut parts: SmallVec<[(Device, Part<'a, D>); 2]> =
            smallvec::smallvec![(Device::Host, Part::Host(&mixed.host))];
        parts.extend(
            mixed
                .devices
                .iter()
                .map(|storage| (Device::Cuda(storage.0.device()), Part::Cuda(storage))),
        );
        Self {
            parts,
            region: std::borrow::Cow::Borrowed(&mixed.residency.region),
        }
    }

    fn part(&self, device: Device) -> Part<'a, D> {
        self.parts
            .iter()
            .find(|(d, _)| *d == device)
            .map(|&(_, part)| part)
            .expect("every block's device has a part")
    }
}

/// `(source offset, destination offset, len)` moves, adjacent ones merged.
fn push_run(runs: &mut Vec<(usize, usize, usize)>, src: usize, dst: usize, len: usize) {
    if len == 0 {
        return;
    }
    if let Some(last) = runs.last_mut() {
        if last.0 + last.2 == src && last.1 + last.2 == dst {
            last.2 += len;
            return;
        }
    }
    runs.push((src, dst, len));
}

/// One device-to-device copy per run.
fn copy_runs<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    src: &CudaStorage<D>,
    dst: &mut CudaStorage<D>,
    runs: &[(usize, usize, usize)],
) -> Result<(), Error> {
    for &(from, to, len) in runs {
        let src_region = CudaRegion::new(vec![len], vec![1], from).map_err(dense_err)?;
        let dst_region = CudaRegion::new(vec![len], vec![1], to).map_err(dense_err)?;
        cuda_copy_strided_into::<D>(cuda, &src.0, &src_region, &mut dst.0, &dst_region)
            .map_err(dense_err)?;
    }
    Ok(())
}

/// `src`'s elements at `runs` (destination offsets packing them), as one
/// Host buffer: the part itself when the runs take all of it in order, else
/// one device gather first. One download either way.
fn download_runs<D: CudaPayload>(
    engine: &mut dyn Engine,
    src: &CudaStorage<D>,
    runs: &[(usize, usize, usize)],
    len: usize,
) -> Result<Vec<D>, Error> {
    if runs == [(0, 0, src.len())] {
        return Ok(src.download_by_owner()?);
    }
    let mut lease = crate::runtime::cuda_call(engine)?;
    let mut packed = CudaStorage::<D>::zeros(&mut lease, len)?;
    copy_runs(&mut lease, src, &mut packed, runs)?;
    drop(lease);
    Ok(packed.download_by_owner()?)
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
/// `devices[i]`, moving only the blocks whose device changes: one download
/// per source device that blocks leave, one upload per destination device
/// that blocks arrive on, and device copies for blocks that stay.
fn assemble<D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &Source<'_, D>,
    regions: &[CoupledSectorRegion],
    target: Arc<Residency>,
) -> Result<Mixed<D>, Error> {
    // Admission, before any transfer: every source device part belongs to
    // its engine in the set (the target's ordinals were checked by the
    // caller: a rule's against the HeteroEngine, a staging target's as an
    // admitted operand's).
    for &(device, part) in &source.parts {
        if let (Device::Cuda(ordinal), Part::Cuda(storage)) = (device, part) {
            owning_engine(engines, ordinal, Some(storage))?;
        }
    }

    // Every block leaving a device, packed per source device and downloaded
    // once.
    let mut leaving = Vec::new();
    for &(device, part) in &source.parts {
        let Part::Cuda(storage) = part else { continue };
        let Device::Cuda(ordinal) = device else {
            continue;
        };
        let mut runs = Vec::new();
        let mut offsets = vec![usize::MAX; regions.len()];
        let mut len = 0;
        for (index, (region, &(from, offset))) in regions.iter().zip(&*source.region).enumerate() {
            if from == device && target.region[index].0 != device {
                let n = region.range().len();
                push_run(&mut runs, offset, len, n);
                offsets[index] = len;
                len += n;
            }
        }
        if len > 0 {
            let engine = owning_engine::<D>(engines, ordinal, None)?;
            let data = download_runs(engine, storage, &runs, len)?;
            leaving.push((device, offsets, data));
        }
    }
    let host_copy = |index: usize, region: &CoupledSectorRegion| -> &[D] {
        let (from, offset) = source.region[index];
        let n = region.range().len();
        match source.part(from) {
            Part::Host(data) => &data[offset..offset + n],
            Part::Cuda(_) => {
                let (_, offsets, data) = leaving
                    .iter()
                    .find(|(device, _, _)| *device == from)
                    .expect("a leaving block was downloaded");
                &data[offsets[index]..offsets[index] + n]
            }
        }
    };

    let mut host = Vec::with_capacity(target.part_len(Device::Host));
    let mut devices = SmallVec::new();
    for &(device, len) in &target.part_len {
        match device {
            Device::Host => {
                for (index, region) in regions.iter().enumerate() {
                    if target.region[index].0 == Device::Host {
                        host.extend_from_slice(host_copy(index, region));
                    }
                }
            }
            Device::Cuda(ordinal) => {
                // Blocks arriving from elsewhere, packed in block order; and
                // blocks staying on this device.
                let mut arriving = Vec::new();
                let mut arriving_runs = Vec::new();
                let mut staying_runs = Vec::new();
                for (index, region) in regions.iter().enumerate() {
                    let (to_device, to) = target.region[index];
                    if to_device != device {
                        continue;
                    }
                    let (from, from_offset) = source.region[index];
                    let n = region.range().len();
                    if from == device {
                        push_run(&mut staying_runs, from_offset, to, n);
                    } else {
                        push_run(&mut arriving_runs, arriving.len(), to, n);
                        arriving.extend_from_slice(host_copy(index, region));
                    }
                }
                let engine = owning_engine::<D>(engines, ordinal, None)?;
                let mut lease = crate::runtime::cuda_call(engine)?;
                let part = if staying_runs.is_empty() {
                    // Every block arrives: the packed buffer is the part.
                    CudaStorage::upload_owned(&lease, arriving)?
                } else {
                    let mut part = CudaStorage::<D>::zeros(&mut lease, len)?;
                    if !arriving.is_empty() {
                        let staged = CudaStorage::upload_owned(&lease, arriving)?;
                        copy_runs(&mut lease, &staged, &mut part, &arriving_runs)?;
                    }
                    let Part::Cuda(stay) = source.part(device) else {
                        unreachable!("a staying block's part is on its device")
                    };
                    copy_runs(&mut lease, stay, &mut part, &staying_runs)?;
                    part
                };
                devices.push(part);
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
/// | `Mixed<D>`        | `By`          | `Mixed<D>`        | only blocks whose device changes; the same residency shares the payload |
/// | `Mixed<D>`        | `CpuEngine`   | `Vec<D>`          | one download per device part, assembled in canonical layout |
/// | `Mixed<D>`        | `CudaEngine`  | `CudaStorage<D>`  | one upload of the Host part, device copies of the engine's part; a part on another device is [`Error::PlacementMismatch`] |
///
/// A compact diagonal is placed dense. A device part must belong to the
/// engine of its ordinal (`PlacementMismatch` otherwise), checked before any
/// transfer; a rule that names an ordinal the [`HeteroEngine`] holds no
/// engine for is [`Error::InvalidArgument`], also before any transfer.
/// Stacks have no per-block residency: placing one for `By` is
/// [`Error::UnsupportedOnDevice`].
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
