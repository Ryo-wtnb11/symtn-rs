//! Moving a payload's blocks to the devices a target residency reads them
//! on.
//!
//! A block that stays on its device is read in place. The blocks that leave
//! one CUDA device are packed there and downloaded once; the blocks that
//! arrive on one CUDA device are packed on the Host and uploaded once. A
//! staging therefore transfers exactly the bytes of the blocks whose device
//! changes, and allocates only the buffers that hold them.

use symtn_dense::{cuda_copy_strided_into, CudaRegion};

use super::*;

/// One stored part of a payload being read.
#[derive(Clone, Copy)]
pub(super) enum Part<'a, D: CudaPayload> {
    Host(&'a [D]),
    Cuda(&'a CudaStorage<D>),
}

/// A payload being read: its parts and, per stored block, the part and
/// offset.
pub(super) struct Source<'a, D: CudaPayload> {
    pub(super) parts: SmallVec<[(Device, Part<'a, D>); 2]>,
    pub(super) region: std::borrow::Cow<'a, [(Device, usize)]>,
    /// The payload when it is a `Mixed` one, whose parts a placement may
    /// share.
    pub(super) mixed: Option<&'a Mixed<D>>,
}

impl<'a, D: CudaPayload> Source<'a, D> {
    /// A payload held whole in one part, in canonical layout.
    pub(super) fn whole(
        device: Device,
        part: Part<'a, D>,
        regions: &[CoupledSectorRegion],
    ) -> Self {
        Self {
            parts: smallvec::smallvec![(device, part)],
            region: regions
                .iter()
                .map(|region| (device, region.range().start))
                .collect(),
            mixed: None,
        }
    }

    pub(super) fn mixed(mixed: &'a Mixed<D>) -> Self {
        let mut parts: SmallVec<[(Device, Part<'a, D>); 2]> =
            smallvec::smallvec![(Device::Host, Part::Host(mixed.host.as_slice()))];
        parts.extend(
            mixed
                .devices
                .iter()
                .map(|storage| (Device::Cuda(storage.0.device()), Part::Cuda(storage))),
        );
        Self {
            parts,
            region: std::borrow::Cow::Borrowed(&mixed.residency.region),
            mixed: Some(mixed),
        }
    }

    pub(super) fn part(&self, device: Device) -> Result<Part<'a, D>, Error> {
        self.parts
            .iter()
            .find(|(d, _)| *d == device)
            .map(|&(_, part)| part)
            .ok_or_else(|| internal_layout_error("every stored block's device has a part"))
    }
}

/// `(source offset, destination offset, len)` moves, adjacent ones merged.
pub(super) fn push_run(runs: &mut Vec<(usize, usize, usize)>, src: usize, dst: usize, len: usize) {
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

/// Which buffer a target part reads a block from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Piece {
    /// The stored part on the target's own device.
    Resident,
    /// The Host download of the blocks leaving this CUDA ordinal.
    Download(usize),
    /// The upload of the blocks arriving on the target's CUDA device.
    Upload,
}

/// Per CUDA ordinal blocks leave: the `(source offset, packed offset, len)`
/// runs that pack them, and the packed length.
type Leaving = SmallVec<[(usize, Vec<(usize, usize, usize)>, usize); 1]>;

/// The buffers a part reads, each with its offset per stored block.
pub(super) type Pieces = SmallVec<[(Piece, Box<[Option<usize>]>); 2]>;

/// Where every stored block of a payload is read for a target residency,
/// and what moves: a pure function of the two residencies.
#[derive(Debug)]
pub(super) struct Plan {
    /// Per stored block: its device and offset in its stored part.
    from: Box<[(Device, usize)]>,
    /// Per stored block: its length.
    len: Box<[usize]>,
    /// Per stored block: the device it is read on.
    to: Box<[Device]>,
    /// Per stored block leaving a CUDA device: its offset in that device's
    /// download.
    down: Box<[Option<usize>]>,
    /// Per stored block arriving on a CUDA device: its offset in that
    /// device's upload.
    up: Box<[Option<usize>]>,
    /// Per CUDA ordinal blocks leave, ascending: the `(source offset, packed
    /// offset, len)` runs that pack them, and the packed length.
    leaving: Leaving,
    /// Per CUDA ordinal blocks arrive on, ascending: the packed length.
    arriving: SmallVec<[(usize, usize); 1]>,
}

impl Plan {
    /// Stored block `i` (`from[i]`, `len[i]` elements) read on `to[i]`.
    pub(super) fn new(from: &[(Device, usize)], len: Box<[usize]>, to: Box<[Device]>) -> Self {
        let blocks = from.len();
        let mut down = vec![None; blocks].into_boxed_slice();
        let mut up = vec![None; blocks].into_boxed_slice();
        let mut leaving = Leaving::new();
        let mut arriving: SmallVec<[(usize, usize); 1]> = SmallVec::new();
        for index in 0..blocks {
            let ((source, offset), target, n) = (from[index], to[index], len[index]);
            if source == target {
                continue;
            }
            if let Device::Cuda(ordinal) = source {
                let slot = match leaving.binary_search_by_key(&ordinal, |entry| entry.0) {
                    Ok(slot) => slot,
                    Err(slot) => {
                        leaving.insert(slot, (ordinal, Vec::new(), 0));
                        slot
                    }
                };
                let (_, runs, packed) = &mut leaving[slot];
                push_run(runs, offset, *packed, n);
                down[index] = Some(*packed);
                *packed += n;
            }
            if let Device::Cuda(ordinal) = target {
                let slot = match arriving.binary_search_by_key(&ordinal, |entry| entry.0) {
                    Ok(slot) => slot,
                    Err(slot) => {
                        arriving.insert(slot, (ordinal, 0));
                        slot
                    }
                };
                up[index] = Some(arriving[slot].1);
                arriving[slot].1 += n;
            }
        }
        Self {
            from: from.into(),
            len,
            to,
            down,
            up,
            leaving,
            arriving,
        }
    }

    /// Elements downloaded and uploaded: those of the blocks that leave a
    /// CUDA device, and of those that arrive on one.
    #[cfg(test)]
    pub(super) fn moved(&self) -> (usize, usize) {
        (
            self.leaving.iter().map(|entry| entry.2).sum(),
            self.arriving.iter().map(|entry| entry.1).sum(),
        )
    }

    /// The buffers a part on `device` reads, each with, per stored block,
    /// its offset there (`None` for a block read elsewhere or not on
    /// `device`): the resident part first, then downloads by ordinal, then
    /// the upload.
    pub(super) fn pieces(&self, device: Device) -> Pieces {
        let mut pieces = Pieces::new();
        let blocks = self.from.len();
        for index in (0..blocks).filter(|&index| self.to[index] == device) {
            let (source, offset) = self.from[index];
            let (piece, at) = if source == device {
                (Piece::Resident, Some(offset))
            } else {
                match (device, source) {
                    (Device::Host, Device::Cuda(ordinal)) => {
                        (Piece::Download(ordinal), self.down[index])
                    }
                    _ => (Piece::Upload, self.up[index]),
                }
            };
            let slot = match pieces.iter().position(|(p, _)| *p == piece) {
                Some(slot) => slot,
                None => {
                    pieces.push((piece, vec![None; blocks].into_boxed_slice()));
                    pieces.len() - 1
                }
            };
            pieces[slot].1[index] = at;
        }
        pieces.sort_by_key(|(piece, _)| match *piece {
            Piece::Resident => (0, 0),
            Piece::Download(ordinal) => (1, ordinal),
            Piece::Upload => (2, 0),
        });
        pieces
    }

    /// Stored block `index`'s length.
    pub(super) fn len(&self, index: usize) -> usize {
        self.len[index]
    }

    /// Peak elements a placement by this plan holds on CUDA `ordinal` at
    /// once: the gather packing the blocks that leave it (none when they are
    /// its whole stored part of `stored` elements), released inside the
    /// download before any upload; then the upload of the blocks arriving on
    /// it beside the new `part` the part is assembled in, when it keeps a
    /// stored block (else the upload is the part). A part shared with the
    /// source is passed as `part = 0`.
    pub(super) fn cuda_elements(&self, ordinal: usize, stored: usize, part: usize) -> usize {
        let device = Device::Cuda(ordinal);
        let gather = self
            .leaving
            .iter()
            .find(|entry| entry.0 == ordinal)
            .filter(|(_, runs, _)| runs.as_slice() != [(0, 0, stored)])
            .map_or(0, |entry| entry.2);
        let arriving = self
            .arriving
            .iter()
            .find(|entry| entry.0 == ordinal)
            .map_or(0, |entry| entry.1);
        let keeps = (0..self.from.len())
            .any(|index| self.from[index].0 == device && self.to[index] == device);
        gather.max(arriving + if keeps { part } else { 0 })
    }
}

/// The moved blocks of one staging: per CUDA ordinal blocks leave, their
/// download, and per CUDA ordinal blocks arrive on, their upload.
pub(super) struct Staged<D: CudaPayload> {
    downloads: SmallVec<[(usize, Vec<D>); 1]>,
    uploads: SmallVec<[(usize, Option<CudaStorage<D>>); 1]>,
}

impl<D: CudaPayload> Staged<D> {
    /// The download of the blocks leaving `ordinal`.
    fn download(&self, ordinal: usize) -> Result<&[D], Error> {
        self.downloads
            .iter()
            .find(|(o, _)| *o == ordinal)
            .map(|(_, data)| data.as_slice())
            .ok_or_else(|| internal_layout_error("a leaving block was downloaded"))
    }

    /// The upload of the blocks arriving on `ordinal`.
    fn upload(&self, ordinal: usize) -> Result<&CudaStorage<D>, Error> {
        self.uploads
            .iter()
            .find(|(o, _)| *o == ordinal)
            .and_then(|(_, data)| data.as_ref())
            .ok_or_else(|| internal_layout_error("an arriving block was uploaded"))
    }

    /// The download of the blocks leaving `ordinal`, moved out.
    fn take_download(&mut self, ordinal: usize) -> Result<Vec<D>, Error> {
        self.downloads
            .iter_mut()
            .find(|(o, _)| *o == ordinal)
            .map(|(_, data)| std::mem::take(data))
            .ok_or_else(|| internal_layout_error("a leaving block was downloaded"))
    }

    /// The upload of the blocks arriving on `ordinal`, moved out.
    pub(super) fn take_upload(&mut self, ordinal: usize) -> Result<CudaStorage<D>, Error> {
        self.uploads
            .iter_mut()
            .find(|(o, _)| *o == ordinal)
            .and_then(|(_, data)| data.take())
            .ok_or_else(|| internal_layout_error("an arriving block was uploaded"))
    }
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

/// Moves the blocks of `source` that `plan` moves: one download per CUDA
/// ordinal blocks leave, then one upload per CUDA ordinal blocks arrive on.
/// The caller admitted every part of `source` and every target ordinal.
pub(super) fn stage<D: CudaPayload>(
    engines: &mut Engines<'_>,
    source: &Source<'_, D>,
    plan: &Plan,
) -> Result<Staged<D>, Error> {
    let mut downloads = SmallVec::new();
    for (ordinal, runs, len) in &plan.leaving {
        let Part::Cuda(storage) = source.part(Device::Cuda(*ordinal))? else {
            return Err(internal_layout_error(
                "a CUDA block's part is on its device",
            ));
        };
        let engine = engines.cuda(Some(*ordinal));
        downloads.push((*ordinal, download_runs(engine, storage, runs, *len)?));
    }
    let mut staged = Staged {
        downloads,
        uploads: SmallVec::new(),
    };
    for &(ordinal, len) in &plan.arriving {
        let mut packed = Vec::with_capacity(len);
        for index in 0..plan.from.len() {
            if plan.to[index] != Device::Cuda(ordinal) || plan.up[index].is_none() {
                continue;
            }
            let (from, offset) = plan.from[index];
            let n = plan.len[index];
            let data = match from {
                Device::Host => match source.part(Device::Host)? {
                    Part::Host(data) => &data[offset..offset + n],
                    Part::Cuda(_) => {
                        return Err(internal_layout_error("a Host part is on the Host"))
                    }
                },
                Device::Cuda(from) => {
                    let at = plan.down[index]
                        .ok_or_else(|| internal_layout_error("a leaving block was packed"))?;
                    &staged.download(from)?[at..at + n]
                }
            };
            packed.extend_from_slice(data);
        }
        let lease = crate::runtime::cuda_call(engines.cuda(Some(ordinal)))?;
        let upload = CudaStorage::upload_owned(&lease, packed)?;
        drop(lease);
        staged.uploads.push((ordinal, Some(upload)));
    }
    Ok(staged)
}

/// A part's reads of one payload: the buffers, and per block the part
/// holds (in block order), where it is read.
pub(super) struct Read<'a, B: ?Sized> {
    pub(super) pieces: SmallVec<[&'a B; 2]>,
    /// Per piece: which buffer it is.
    pub(super) kinds: SmallVec<[Piece; 2]>,
    /// Per piece, per stored block: its offset there.
    pub(super) starts: SmallVec<[Box<[Option<usize>]>; 2]>,
    /// `(stored block, piece, offset in piece, offset in the part, len)`.
    pub(super) blocks: Vec<BlockRead>,
}

/// Where one block of a part is read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BlockRead {
    pub(super) block: usize,
    pub(super) piece: usize,
    pub(super) from: usize,
    pub(super) at: usize,
    pub(super) len: usize,
}

impl<B: ?Sized> Read<'_, B> {
    /// `(piece, offset in piece, offset in the part, len)` runs, adjacent
    /// ones of one piece merged.
    pub(super) fn runs(&self) -> Vec<(usize, usize, usize, usize)> {
        let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for block in &self.blocks {
            if block.len == 0 {
                continue;
            }
            if let Some(last) = runs.last_mut() {
                if last.0 == block.piece
                    && last.1 + last.3 == block.from
                    && last.2 + last.3 == block.at
                {
                    last.3 += block.len;
                    continue;
                }
            }
            runs.push((block.piece, block.from, block.at, block.len));
        }
        runs
    }
}

impl<'a, D> Read<'a, [D]> {
    /// The whole part's operand as one slice, when one piece holds it in
    /// the part's own order.
    pub(super) fn whole(&self, len: usize) -> Option<&'a [D]> {
        match self.runs().as_slice() {
            [] if len == 0 => Some(&[]),
            &[(piece, from, 0, n)] if n == len => Some(&self.pieces[piece][from..from + n]),
            _ => None,
        }
    }
}

/// `plan`'s pieces on `device` resolved to buffers, with each block's
/// offset in the part on `device` from `at` (per stored block).
fn read<'a, B: ?Sized>(
    plan: &Plan,
    device: Device,
    at: &[Option<usize>],
    mut buffer: impl FnMut(Piece) -> Result<&'a B, Error>,
) -> Result<Read<'a, B>, Error> {
    let mut pieces = SmallVec::new();
    let mut kinds = SmallVec::new();
    let mut starts: SmallVec<[Box<[Option<usize>]>; 2]> = SmallVec::new();
    for (piece, offsets) in plan.pieces(device) {
        pieces.push(buffer(piece)?);
        kinds.push(piece);
        starts.push(offsets);
    }
    let mut blocks = Vec::new();
    for (index, at) in at.iter().enumerate() {
        let Some(at) = *at else { continue };
        let (piece, from) = starts
            .iter()
            .enumerate()
            .find_map(|(piece, offsets)| offsets[index].map(|from| (piece, from)))
            .ok_or_else(|| internal_layout_error("every block of a part is read"))?;
        blocks.push(BlockRead {
            block: index,
            piece,
            from,
            at,
            len: plan.len(index),
        });
    }
    Ok(Read {
        pieces,
        kinds,
        starts,
        blocks,
    })
}

/// The Host part's reads of `source` staged by `plan`, its blocks at `at`.
pub(super) fn host_read<'a, 's: 'a, D: CudaPayload>(
    plan: &Plan,
    source: &Source<'s, D>,
    staged: &'a Staged<D>,
    at: &[Option<usize>],
) -> Result<Read<'a, [D]>, Error> {
    read(plan, Device::Host, at, |piece| match piece {
        Piece::Resident => match source.part(Device::Host)? {
            Part::Host(data) => Ok(data),
            Part::Cuda(_) => Err(internal_layout_error("a Host part is on the Host")),
        },
        Piece::Download(ordinal) => staged.download(ordinal),
        Piece::Upload => Err(internal_layout_error("the Host reads no upload")),
    })
}

/// The part on CUDA `ordinal`'s reads of `source` staged by `plan`, its
/// blocks at `at`.
pub(super) fn cuda_read<'a, 's: 'a, D: CudaPayload>(
    plan: &Plan,
    source: &Source<'s, D>,
    staged: &'a Staged<D>,
    ordinal: usize,
    at: &[Option<usize>],
) -> Result<Read<'a, CudaStorage<D>>, Error> {
    read(plan, Device::Cuda(ordinal), at, |piece| match piece {
        Piece::Resident => match source.part(Device::Cuda(ordinal))? {
            Part::Cuda(storage) => Ok(storage),
            Part::Host(_) => Err(internal_layout_error("a CUDA part is on its device")),
        },
        Piece::Upload => staged.upload(ordinal),
        Piece::Download(_) => Err(internal_layout_error("a device reads no download")),
    })
}

/// The Host part read by `at` (per stored block, its offset in the part
/// of `len` elements) as one buffer: a download that is the whole part in
/// order is moved out, otherwise every run is copied in.
pub(super) fn gather_host<D: CudaPayload>(
    plan: &Plan,
    source: &Source<'_, D>,
    staged: &mut Staged<D>,
    at: &[Option<usize>],
    len: usize,
) -> Result<Vec<D>, Error> {
    let read = host_read(plan, source, staged, at)?;
    let runs = read.runs();
    // The runs reference one download that they cover whole and in order,
    // whatever else is resident on the Host.
    if let [(piece, 0, 0, n)] = runs.as_slice() {
        if let Piece::Download(ordinal) = read.kinds[*piece] {
            if *n == len && read.pieces[*piece].len() == len {
                drop(read);
                return staged.take_download(ordinal);
            }
        }
    }
    let mut data = Vec::with_capacity(len);
    for (piece, from, _, n) in runs {
        data.extend_from_slice(&read.pieces[piece][from..from + n]);
    }
    Ok(data)
}

/// The part on CUDA `ordinal` read by `at` as one buffer: an upload that
/// is the whole part in order is moved out, otherwise a zeroed buffer of
/// `len` takes every run by a device copy.
pub(super) fn gather_cuda<D: CudaPayload>(
    engine: &mut dyn Engine,
    plan: &Plan,
    source: &Source<'_, D>,
    staged: &mut Staged<D>,
    ordinal: usize,
    at: &[Option<usize>],
    len: usize,
) -> Result<CudaStorage<D>, Error> {
    let read = cuda_read(plan, source, staged, ordinal, at)?;
    let runs = read.runs();
    // The runs reference the upload alone, cover it whole and in order,
    // whatever else is resident on the device.
    let arrives_whole = matches!(runs.as_slice(), [(piece, 0, 0, n)]
        if read.kinds[*piece] == Piece::Upload && *n == len && read.pieces[*piece].len() == len);
    if arrives_whole {
        drop(read);
        return staged.take_upload(ordinal);
    }
    let mut lease = crate::runtime::cuda_call(engine)?;
    let mut part = CudaStorage::<D>::zeros(&mut lease, len)?;
    for (piece, buffer) in read.pieces.iter().enumerate() {
        let piece_runs: Vec<_> = runs
            .iter()
            .filter(|run| run.0 == piece)
            .map(|&(_, from, at, n)| (from, at, n))
            .collect();
        copy_runs(&mut lease, buffer, &mut part, &piece_runs)?;
    }
    Ok(part)
}

/// One device-to-device copy per run.
pub(super) fn copy_runs<D: CudaPayload>(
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

#[cfg(test)]
mod tests {
    use super::*;

    const H: Device = Device::Host;
    const G: Device = Device::Cuda(0);

    /// Blocks of 9, 1, 4 and 2 elements.
    fn lens() -> Box<[usize]> {
        Box::new([9, 1, 4, 2])
    }

    #[test]
    fn a_plan_moves_only_the_blocks_whose_device_changes() {
        // Stored [H, G, H, G] (Host part 9 + 4, device part 1 + 2), read on
        // [G, G, H, H]: block 0 arrives on the device, block 3 leaves it;
        // blocks 1 and 2 stay.
        let from = [(H, 0), (G, 0), (H, 9), (G, 1)];
        let plan = Plan::new(&from, lens(), Box::new([G, G, H, H]));
        assert_eq!(plan.moved(), (2, 9));
        // The device part (block 0 at 0, block 1 at 9) reads block 1 in
        // place and block 0 from the upload.
        let device = plan.pieces(G);
        assert_eq!(device.len(), 2);
        assert_eq!(device[0].0, Piece::Resident);
        assert_eq!(&*device[0].1, [None, Some(0), None, None]);
        assert_eq!(device[1].0, Piece::Upload);
        assert_eq!(&*device[1].1, [Some(0), None, None, None]);
        let host = plan.pieces(H);
        assert_eq!(host[0].0, Piece::Resident);
        assert_eq!(&*host[0].1, [None, None, Some(9), None]);
        assert_eq!(host[1].0, Piece::Download(0));
        assert_eq!(&*host[1].1, [None, None, None, Some(0)]);
    }

    #[test]
    fn a_plan_on_its_own_residency_moves_nothing_and_reads_in_place() {
        let from = [(H, 0), (G, 0), (H, 9), (G, 1)];
        let plan = Plan::new(&from, lens(), Box::new([H, G, H, G]));
        assert_eq!(plan.moved(), (0, 0));
        for device in [H, G] {
            let pieces = plan.pieces(device);
            assert_eq!(pieces.len(), 1);
            assert_eq!(pieces[0].0, Piece::Resident);
        }
    }

    /// Stored `[H, G, G, G]`, read on `[G, G, H, G]`: device 0 gathers the
    /// leaving block 2 (4 elements) out of its stored part of 1 + 4 + 2 = 7
    /// and frees it, then holds the upload of block 0 (9) beside its new
    /// part of blocks 0, 1 and 3 (9 + 1 + 2): a peak of max(4, 9 + 12).
    #[test]
    fn cuda_elements_sum() {
        let from = [(H, 0), (G, 0), (G, 1), (G, 5)];
        let plan = Plan::new(&from, lens(), Box::new([G, G, H, G]));
        assert_eq!(plan.cuda_elements(0, 7, 9 + 1 + 2), 9 + (9 + 1 + 2));
        // Every stored block leaving as the whole part: no gather, no part.
        let plan = Plan::new(&from, lens(), Box::new([H, H, H, H]));
        assert_eq!(plan.cuda_elements(0, 7, 0), 0);
    }

    #[test]
    fn a_block_between_two_devices_is_downloaded_then_uploaded() {
        let g1 = Device::Cuda(1);
        let from = [(G, 0), (G, 9), (H, 0), (g1, 0)];
        let plan = Plan::new(&from, lens(), Box::new([g1, G, H, H]));
        // Block 0 leaves device 0 for device 1, block 3 leaves device 1 for
        // the Host: downloads 9 + 2, upload 9.
        assert_eq!(plan.moved(), (11, 9));
        let pieces = plan.pieces(g1);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].0, Piece::Upload);
    }

    /// A device view of one staged Host block reads only the upload, whole
    /// and in order, even though another source block stays resident on
    /// the device: the view is the upload itself.
    #[test]
    fn a_staged_view_reads_only_its_upload() {
        let from = [(H, 0), (G, 0), (H, 4)];
        let plan = Plan::new(&from, Box::new([4, 9, 4]), Box::new([H, G, G]));
        assert_eq!(plan.moved(), (0, 4));
        let buffer = [0.0f64; 9];
        let at = [None, None, Some(0)];
        let view: Read<'_, [f64]> = read(&plan, G, &at, |_| Ok(&buffer[..])).unwrap();
        assert_eq!(view.kinds.as_slice(), [Piece::Resident, Piece::Upload]);
        assert_eq!(view.runs(), [(1, 0, 0, 4)]);
    }

    /// The runs a part reads merge adjacent blocks of one piece only.
    #[test]
    fn a_read_merges_adjacent_blocks_of_one_piece() {
        let data = [0.0f64; 16];
        let read: Read<'_, [f64]> = Read {
            pieces: smallvec::smallvec![&data[..], &data[..]],
            kinds: smallvec::smallvec![Piece::Resident, Piece::Upload],
            starts: SmallVec::new(),
            blocks: vec![
                BlockRead {
                    block: 0,
                    piece: 0,
                    from: 0,
                    at: 0,
                    len: 9,
                },
                BlockRead {
                    block: 1,
                    piece: 0,
                    from: 9,
                    at: 9,
                    len: 1,
                },
                BlockRead {
                    block: 2,
                    piece: 1,
                    from: 0,
                    at: 10,
                    len: 4,
                },
            ],
        };
        assert_eq!(read.runs(), [(0, 0, 0, 10), (1, 0, 10, 4)]);
        assert!(read.whole(14).is_none());
    }
}
