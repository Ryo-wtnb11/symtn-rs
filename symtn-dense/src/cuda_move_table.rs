//! Host encoding of the descriptor table the CUDA move kernel
//! (`cuda_adapter/move_kernel.cu`) replays: per wave of structurally
//! independent strided moves, zero fills and in-place recouplings, one launch
//! of the recouple entry for its Recouple items and one of the move entry for
//! the rest, each skipped when it has no work.
//!
//! Pure metadata: no device and no tenferro type appears here, so the
//! encoding and its bounds run in a CPU-only build, as `cuda_region` does for
//! the region primitive.
//!
//! Layout, in `i64` words:
//!
//! ```text
//! header  [8]   n_items, n_segments, items_off, prefix_off, geom_off, segs_off, tprefix_off, 0
//! items   [8·I] w0 kind | rank << 8 | flags << 24 | src_count << 32
//!               w1 n, w2 dst offset, w3 src offset, w4 geometry offset (in geom),
//!               w5 coefficient index | -1, w6 θ in the payload's real lane (bits),
//!               w7 source-list offset (in geom) of a Recouple item, else 0
//! prefix  [I+1] exclusive prefix of n over the items
//! geom    [...] dims[r], dst_strides[r], src_strides[r] per item; a Recouple
//!               item stores dims[r], dst_strides[r], and each source list
//!               used, once: offset_j, strides_j[r] per source tree j
//! segs    [S]   item_begin | item_end << 32: one transposed item, a run of
//!               linear items packed into 1024-element tiles, or a run of
//!               Recouple items packed into 256-element tiles (one element
//!               per thread)
//! tprefix [S+1] exclusive prefix of the segments' tile counts
//! ```
//!
//! A launch's block finds its segment by a binary search of `tprefix` and its
//! tile within it arithmetically, so the table is `O(items)` words whatever
//! the payload size. Every position is an element offset from an operand
//! base the launch passes, so the table holds no device address and is valid
//! for any operands that satisfy its [`CudaMoveBounds`].

use crate::cuda_table_words as table_words;

/// What one item reads and writes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaMoveKind {
    /// Source → destination: `y = α′·c·[conj] x`, written under the launch's
    /// `β` mode.
    Move = 0,
    /// Destination only: `β·dst` (zeros under overwrite), no source read.
    Zero = 1,
    /// Source → workspace source: `[conj] x`, unscaled and overwriting, as
    /// the Host packs a recoupling column.
    Pack = 2,
    /// Workspace destination → destination: `α′·x` under the `β` mode, as the
    /// Host scatters a recoupled column.
    Scatter = 3,
    /// One destination tree of a recoupling block, recoupled in place:
    /// `y = α′·Σ_j U[i, j]·[conj] x_j` with `j` in source-list order, written
    /// under the `β` mode. `coefficient` is the start of row `i` of `U` in the
    /// coefficient payload, read as a full payload scalar (the Host's
    /// `coefficient_as_data`); the source trees are the item's
    /// [`CudaRecoupleSources`], each addressed with its own strides over the
    /// item's `dims`. `src_strides` and `src_offset` are unused.
    Recouple = 4,
}

/// The source trees one or more Recouple items read, all over the same
/// `dims`: tree `j` starts at `offsets[j]` and has strides
/// `strides[j·r .. (j + 1)·r]`, `r` the items' rank.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaRecoupleSources {
    pub offsets: Vec<usize>,
    pub strides: Vec<usize>,
}

/// The largest rank of a Recouple item: the kernel keeps one decoded index
/// per axis in registers while it reads every source tree.
pub const RECOUPLE_MAX_RANK: usize = 16;

/// One strided move or zero fill. `dims`, `dst_strides` and `src_strides`
/// have equal length; a [`CudaMoveKind::Zero`] item ignores the source side.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaMoveItem {
    pub kind: CudaMoveKind,
    pub dims: Vec<usize>,
    pub dst_strides: Vec<usize>,
    pub src_strides: Vec<usize>,
    pub dst_offset: usize,
    pub src_offset: usize,
    /// Index of the structural coefficient in the coefficient payload (read
    /// in its real lane); `None` for a unit coefficient, which copies bits.
    pub coefficient: Option<usize>,
    /// θ in the payload's real lane, as its bit pattern (`f32` bits in the low
    /// 32 bits for a single-precision payload): the caller scale of this item
    /// becomes `α·θ`.
    pub theta_bits: Option<u64>,
    /// Conjugate the source read.
    pub conjugate: bool,
    /// The index of a Recouple item's source trees in the table's source
    /// lists; `None` for every other kind.
    pub sources: Option<usize>,
}

/// The element extents a launch's operands must cover: one past the largest
/// position any item reads or writes in each operand.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CudaMoveBounds {
    pub source: usize,
    pub destination: usize,
    pub workspace_source: usize,
    pub workspace_destination: usize,
    pub coefficients: usize,
}

/// Why a move list has no table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaMoveTableError {
    /// Two pack items write overlapping workspace ranges.
    OverlappingDestinations,
    /// An item's destination geometry is not proven injective.
    NotInjective,
    /// An item's rank, or the item or tile count, exceeds the encoding.
    TooLarge,
    /// A position or element count overflows.
    Overflow,
    /// An item's geometry ranks disagree, a Recouple item names no source
    /// list, an empty one, or one of another rank, or the workspace side of a
    /// Pack or Scatter item spans more than the item's elements.
    Malformed,
}

/// The encoded table of one or two waves, and what a launch checks its
/// operands against.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaMoveTableHost {
    words: Vec<i64>,
    /// Per wave, the launch of each kernel entry: `[RECOUPLE_ENTRY]` and
    /// `[MOVE_ENTRY]`.
    launches: [[CudaMoveWave; 2]; 2],
    bounds: CudaMoveBounds,
    /// A paired table's second-transform bounds; zero for a single table.
    second_bounds: CudaMoveBounds,
}

/// The kernel entry of a wave's Recouple items, and of every other kind.
///
/// Why two entries: the recouple loop needs registers for a decoded index
/// and a running sum that every thread of a launch reserves, so a shared
/// entry lowers the occupancy of plain moves, the bandwidth-bound common
/// case, for work they never do.
pub(crate) const RECOUPLE_ENTRY: usize = 0;
pub(crate) const MOVE_ENTRY: usize = 1;

/// The segments and tiles of one launch: `segments` segments from `first`,
/// and `tiles`, the launch's grid size.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CudaMoveWave {
    pub(crate) first: u32,
    pub(crate) segments: u32,
    pub(crate) tiles: u32,
}

pub(crate) const HEADER_WORDS: usize = 8;
pub(crate) const ITEM_WORDS: usize = 8;
/// Linear elements per tile: 256 threads × 4.
pub(crate) const TILE: usize = 1024;
/// Elements per tile of a run of Recouple items: one per thread. Each
/// element already reads every source tree of its block in sequence, so a
/// thread that also walked four elements would quadruple the serial chain
/// a small block's launch waits on, with nothing to overlap it.
pub(crate) const RECOUPLE_TILE: usize = 256;
pub(crate) const FLAG_COEF_UNIT: i64 = 1;
pub(crate) const FLAG_HAS_THETA: i64 = 2;
pub(crate) const FLAG_TRANSPOSE: i64 = 4;
pub(crate) const FLAG_CONJ: i64 = 8;
pub(crate) const FLAG_SECOND: i64 = 16;
/// Side of a transposed tile; the kernel's shared tile is `[32][33]`. An
/// item is transposed only when both fast axes span a whole side, so its
/// tiles hold at least a quarter of their 1024 slots each (`tiles ≤
/// 4·⌈n/1024⌉`); a narrower axis runs linear, `⌈n/1024⌉` tiles at most.
const TRANSPOSE_SIDE: usize = 32;

impl CudaMoveTableHost {
    /// Encodes `waves`, launched in order; Recouple items read the source
    /// lists of `sources` they index.
    ///
    /// Empty items are dropped. Every item's destination geometry is proven
    /// injective (the cumulative-span rule of `CudaRegion`), pack items'
    /// workspace columns are proven disjoint, the workspace column of a pack
    /// or scatter is proven compact (a launch over several members places
    /// them by the column's length), and the bounds of every read
    /// and write are recorded for the launch to check.
    ///
    /// The caller owes one fact this does not re-derive: the destination
    /// write sets of distinct items are disjoint. A tree-transform structure
    /// proves exactly that when it is compiled (aliased destination layouts
    /// and duplicate block owners are rejected there), and canonical layouts
    /// interleave tree blocks by column, so a range test here would reject
    /// them and an element test would cost `O(E log E)` per structure. Two
    /// items writing one element would be a data race in the kernel —
    /// undefined behaviour under the CUDA memory model, not a benign
    /// unspecified value — so a caller must never pass such a list; the
    /// tree-transform executor passes only lists its structure proved
    /// disjoint.
    ///
    /// An item whose destination-fastest and source-fastest axes differ, both
    /// spanning a whole 32-element tile side, is reordered so the
    /// source-fastest axis is second and marked for the kernel's
    /// shared-memory transpose. The reordering permutes `dims` and both
    /// stride lists together, so it is the same element map.
    pub fn build(
        waves: [&[CudaMoveItem]; 2],
        sources: &[CudaRecoupleSources],
    ) -> Result<Self, CudaMoveTableError> {
        Self::build_tagged(waves, sources, &|_| false)
    }

    /// One wave-0 table for two independent transforms, so one launch of each
    /// kernel entry runs both: `first` reads the launch's source and
    /// coefficients and writes its destination, `second` the second
    /// operand set (`CudaMoveSecond` on the device). Each transform
    /// is `(items, source lists)` as [`Self::build`] takes them; the second's
    /// source-list indices are its own. Packs and scatters (a buffered
    /// recoupling's workspace traffic) are refused as
    /// [`CudaMoveTableError::Malformed`]: the two transforms would share one
    /// workspace. Bounds are recorded per transform.
    ///
    /// The caller owes [`Self::build`]'s disjointness within each transform.
    /// Across the two there is nothing to owe, because they write two buffers.
    pub fn build_pair(
        first: (&[CudaMoveItem], &[CudaRecoupleSources]),
        second: (&[CudaMoveItem], &[CudaRecoupleSources]),
    ) -> Result<Self, CudaMoveTableError> {
        let workspace = |items: &[CudaMoveItem]| {
            items
                .iter()
                .any(|item| matches!(item.kind, CudaMoveKind::Pack | CudaMoveKind::Scatter))
        };
        if workspace(first.0) || workspace(second.0) {
            return Err(CudaMoveTableError::Malformed);
        }
        let offset = first.1.len();
        let mut sources = first.1.to_vec();
        sources.extend_from_slice(second.1);
        let mut items = first.0.to_vec();
        items.extend(second.0.iter().map(|item| CudaMoveItem {
            sources: item.sources.map(|index| index + offset),
            ..item.clone()
        }));
        let split = first.0.len();
        Self::build_tagged([&items, &[]], &sources, &|index| index >= split)
    }

    /// [`Self::build`] with each wave-0 input item's transform (`second`, by
    /// its index in `waves[0]`).
    fn build_tagged(
        waves: [&[CudaMoveItem]; 2],
        sources: &[CudaRecoupleSources],
        second: &dyn Fn(usize) -> bool,
    ) -> Result<Self, CudaMoveTableError> {
        let mut items: Vec<(CudaMoveItem, bool)> = Vec::new();
        // Per wave, where its Recouple items (placed first) end and where
        // the wave ends: the two entries' launches take contiguous segments.
        let mut wave_mids = [0usize; 2];
        let mut wave_ends = [0usize; 2];
        let mut others: Vec<(CudaMoveItem, bool)> = Vec::new();
        for (wave, list) in waves.iter().enumerate() {
            for (index, item) in list.iter().enumerate() {
                let tag = wave == 0 && second(index);
                let rank = item.dims.len();
                let malformed = rank != item.dst_strides.len()
                    || match (item.kind, item.sources) {
                        (CudaMoveKind::Recouple, Some(list)) => {
                            sources.get(list).is_none_or(|list| {
                                list.offsets.is_empty()
                                    || list.strides.len() != list.offsets.len() * rank
                            })
                        }
                        (CudaMoveKind::Recouple, None) => true,
                        (_, list) => list.is_some() || rank != item.src_strides.len(),
                    };
                if malformed {
                    return Err(CudaMoveTableError::Malformed);
                }
                if item.kind == CudaMoveKind::Recouple
                    && (rank > RECOUPLE_MAX_RANK
                        || item.coefficient.is_none()
                        || item.sources.is_some_and(|list| {
                            i32::try_from(sources[list].offsets.len()).is_err()
                        }))
                {
                    return Err(CudaMoveTableError::TooLarge);
                }
                if item.dims.contains(&0) {
                    continue;
                }
                if item.kind == CudaMoveKind::Recouple {
                    items.push((oriented(item), tag));
                } else {
                    others.push((oriented(item), tag));
                }
            }
            wave_mids[wave] = items.len();
            items.append(&mut others);
            wave_ends[wave] = items.len();
        }
        let n_items = items.len();
        if u32::try_from(n_items).is_err() {
            return Err(CudaMoveTableError::TooLarge);
        }

        let mut pair_bounds = [CudaMoveBounds::default(); 2];
        // (first, last) of every pack column.
        let mut packs: Vec<(usize, usize)> = Vec::new();
        let mut prefix = Vec::with_capacity(n_items + 1);
        prefix.push(0i64);
        let mut item_words = Vec::with_capacity(n_items * ITEM_WORDS);
        let mut geom: Vec<i64> = Vec::new();
        // Where each source list starts in `geom`, written by its first item.
        let mut lists: Vec<Option<i64>> = vec![None; sources.len()];
        for (item, tag) in &items {
            let bounds = &mut pair_bounds[usize::from(*tag)];
            let rank = item.dims.len();
            if rank > 255 {
                return Err(CudaMoveTableError::TooLarge);
            }
            if !proven_injective(&item.dims, &item.dst_strides) {
                return Err(CudaMoveTableError::NotInjective);
            }
            let n = element_count(&item.dims)?;
            let dst_last = last_position(item.dst_offset, &item.dims, &item.dst_strides)?;
            let dst_end = dst_last
                .checked_add(1)
                .ok_or(CudaMoveTableError::Overflow)?;
            let reads = item.kind != CudaMoveKind::Zero;
            let recouple = item.kind == CudaMoveKind::Recouple;
            let list = item.sources.map(|index| &sources[index]);
            let src_end = match list {
                Some(list) => {
                    list.offsets
                        .iter()
                        .enumerate()
                        .try_fold(0usize, |end, (j, &offset)| {
                            let strides = &list.strides[j * rank..(j + 1) * rank];
                            last_position(offset, &item.dims, strides)?
                                .checked_add(1)
                                .map(|last| end.max(last))
                                .ok_or(CudaMoveTableError::Overflow)
                        })?
                }
                None if reads => last_position(item.src_offset, &item.dims, &item.src_strides)?
                    .checked_add(1)
                    .ok_or(CudaMoveTableError::Overflow)?,
                None => 0,
            };
            let column = match item.kind {
                CudaMoveKind::Pack => dst_end - item.dst_offset,
                CudaMoveKind::Scatter => src_end - item.src_offset,
                _ => 0,
            };
            if column > n {
                return Err(CudaMoveTableError::Malformed);
            }
            let src_count = list.map_or(i64::from(reads), |list| list.offsets.len() as i64);
            if item.kind == CudaMoveKind::Pack {
                bounds.workspace_source = bounds.workspace_source.max(dst_end);
                packs.push((item.dst_offset, dst_last));
            } else {
                bounds.destination = bounds.destination.max(dst_end);
            }
            match item.kind {
                CudaMoveKind::Move | CudaMoveKind::Pack | CudaMoveKind::Recouple => {
                    bounds.source = bounds.source.max(src_end);
                }
                CudaMoveKind::Scatter => {
                    bounds.workspace_destination = bounds.workspace_destination.max(src_end);
                }
                CudaMoveKind::Zero => {}
            }
            if let Some(index) = item.coefficient {
                let read = if recouple { src_count as usize } else { 1 };
                let end = index
                    .checked_add(read)
                    .ok_or(CudaMoveTableError::Overflow)?;
                bounds.coefficients = bounds.coefficients.max(end);
            }
            // A Recouple item's coefficient is its row of U; its sum is
            // scaled as a scatter scales a recoupled column.
            let flags = if item.coefficient.is_none() || recouple {
                FLAG_COEF_UNIT
            } else {
                0
            } | if item.theta_bits.is_some() {
                FLAG_HAS_THETA
            } else {
                0
            } | if transposable(item) {
                FLAG_TRANSPOSE
            } else {
                0
            } | if item.conjugate { FLAG_CONJ } else { 0 }
                | if *tag { FLAG_SECOND } else { 0 };
            let list_offset = match item.sources {
                Some(index) => match lists[index] {
                    Some(offset) => offset,
                    None => {
                        let offset = word(geom.len())?;
                        let list = &sources[index];
                        for (j, &start) in list.offsets.iter().enumerate() {
                            geom.push(word(start)?);
                            for &stride in &list.strides[j * rank..(j + 1) * rank] {
                                geom.push(word(stride)?);
                            }
                        }
                        lists[index] = Some(offset);
                        offset
                    }
                },
                None => 0,
            };
            item_words.extend_from_slice(&[
                item.kind as i64 | (rank as i64) << 8 | flags << 24 | src_count << 32,
                word(n)?,
                word(item.dst_offset)?,
                word(if reads && !recouple {
                    item.src_offset
                } else {
                    0
                })?,
                word(geom.len())?,
                match item.coefficient {
                    Some(index) => word(index)?,
                    None => -1,
                },
                item.theta_bits.map_or(0, |bits| bits as i64),
                list_offset,
            ]);
            let geometry: &[&Vec<usize>] = if recouple {
                &[&item.dims, &item.dst_strides]
            } else {
                &[&item.dims, &item.dst_strides, &item.src_strides]
            };
            for values in geometry {
                for &value in values.iter() {
                    geom.push(word(value)?);
                }
            }
            let next = prefix[prefix.len() - 1]
                .checked_add(word(n)?)
                .ok_or(CudaMoveTableError::Overflow)?;
            prefix.push(next);
        }
        // Pack columns are contiguous runs of the recoupling workspace, so a
        // sort of their ranges is the whole proof.
        packs.sort_unstable();
        if packs.windows(2).any(|pair| pair[0].1 >= pair[1].0) {
            return Err(CudaMoveTableError::OverlappingDestinations);
        }

        let mut segments: Vec<i64> = Vec::new();
        let mut tprefix: Vec<i64> = vec![0];
        let mut launches = [[CudaMoveWave::default(); 2]; 2];
        let items: Vec<CudaMoveItem> = items.into_iter().map(|(item, _)| item).collect();
        let mut begin = 0usize;
        for wave in 0..2 {
            let ranges = [
                (RECOUPLE_ENTRY, begin, wave_mids[wave]),
                (MOVE_ENTRY, wave_mids[wave], wave_ends[wave]),
            ];
            for (entry, start, end) in ranges {
                let first = segments.len();
                let tiles_before = tprefix[tprefix.len() - 1];
                segment_range(&items, &prefix, start, end, &mut segments, &mut tprefix)?;
                let tiles = tprefix[tprefix.len() - 1] - tiles_before;
                // One launch, whose grid x-dimension is at most 2^31 - 1.
                launches[wave][entry] = CudaMoveWave {
                    first: u32::try_from(first).map_err(|_| CudaMoveTableError::TooLarge)?,
                    segments: u32::try_from(segments.len() - first)
                        .map_err(|_| CudaMoveTableError::TooLarge)?,
                    tiles: i32::try_from(tiles)
                        .ok()
                        .and_then(|tiles| u32::try_from(tiles).ok())
                        .ok_or(CudaMoveTableError::TooLarge)?,
                };
            }
            begin = wave_ends[wave];
        }

        let items_off = HEADER_WORDS;
        let prefix_off = items_off + item_words.len();
        let geom_off = prefix_off + prefix.len();
        let segs_off = geom_off + geom.len();
        let tprefix_off = segs_off + segments.len();
        let mut words = Vec::with_capacity(tprefix_off + tprefix.len());
        words.extend_from_slice(&[
            word(n_items)?,
            word(segments.len())?,
            word(items_off)?,
            word(prefix_off)?,
            word(geom_off)?,
            word(segs_off)?,
            word(tprefix_off)?,
            0,
        ]);
        words.extend(item_words);
        words.extend(prefix);
        words.extend(geom);
        words.extend(segments);
        words.extend(tprefix);
        Ok(Self {
            words,
            launches,
            bounds: pair_bounds[0],
            second_bounds: pair_bounds[1],
        })
    }

    /// The encoded words.
    pub fn words(&self) -> &[i64] {
        &self.words
    }

    /// The launches of wave `0` or `1`, indexed by [`RECOUPLE_ENTRY`] and
    /// [`MOVE_ENTRY`]; read by the CUDA launch alone.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn launches(&self, wave: usize) -> [CudaMoveWave; 2] {
        self.launches.get(wave).copied().unwrap_or_default()
    }

    pub fn bounds(&self) -> CudaMoveBounds {
        self.bounds
    }

    /// A paired table's second-transform bounds (zero for a single table).
    pub fn second_bounds(&self) -> CudaMoveBounds {
        self.second_bounds
    }

    /// Whether no wave launches anything.
    pub fn is_empty(&self) -> bool {
        self.launches
            .iter()
            .flatten()
            .all(|launch| launch.tiles == 0)
    }
}

/// Whether distinct index tuples of `dims` map to distinct positions under
/// `strides`: in ascending stride order over the axes of extent > 1, each
/// stride exceeds the total span of the faster axes. This is the rule the
/// host proves block layouts with (`symtn-core`
/// `block_layout_is_proven_injective`), and `CudaRegion`'s destination check.
pub(crate) fn proven_injective(dims: &[usize], strides: &[usize]) -> bool {
    let mut axes: Vec<(usize, usize)> = dims
        .iter()
        .zip(strides)
        .filter(|(dim, _)| **dim > 1)
        .map(|(dim, stride)| (*dim, *stride))
        .collect();
    axes.sort_unstable_by_key(|(_, stride)| *stride);
    let mut lower_span = 0usize;
    for (dim, stride) in axes {
        if stride == 0 || stride <= lower_span {
            return false;
        }
        match (dim - 1)
            .checked_mul(stride)
            .and_then(|span| lower_span.checked_add(span))
        {
            Some(span) => lower_span = span,
            None => return false,
        }
    }
    true
}

fn word(value: usize) -> Result<i64, CudaMoveTableError> {
    table_words::word(value).ok_or(CudaMoveTableError::Overflow)
}

fn element_count(dims: &[usize]) -> Result<usize, CudaMoveTableError> {
    table_words::element_count(dims).ok_or(CudaMoveTableError::Overflow)
}

fn last_position(
    offset: usize,
    dims: &[usize],
    strides: &[usize],
) -> Result<usize, CudaMoveTableError> {
    table_words::last_position(offset, dims, strides).ok_or(CudaMoveTableError::Overflow)
}

/// The source-fastest axis of a transposable item, if it is not already axis 1.
fn source_fast_axis(item: &CudaMoveItem) -> Option<usize> {
    if matches!(item.kind, CudaMoveKind::Zero | CudaMoveKind::Recouple)
        || item.dims.len() < 2
        || item.dst_strides[0] != 1
    {
        return None;
    }
    let axis = (1..item.dims.len()).find(|&axis| item.src_strides[axis] == 1)?;
    (item.src_strides[0] != 1
        && item.dims[0] >= TRANSPOSE_SIDE
        && item.dims[axis] >= TRANSPOSE_SIDE)
        .then_some(axis)
}

fn transposable(item: &CudaMoveItem) -> bool {
    source_fast_axis(item) == Some(1)
}

/// `item` with its source-fastest axis moved to position 1 when it is
/// transposable.
fn oriented(item: &CudaMoveItem) -> CudaMoveItem {
    let mut item = item.clone();
    if let Some(axis) = source_fast_axis(&item) {
        item.dims.swap(1, axis);
        item.dst_strides.swap(1, axis);
        item.src_strides.swap(1, axis);
    }
    item
}

/// Segments of items `[begin, end)` and their tile counts: one segment per
/// transposed item (one tile per 32×32 sub-tile), one per run of
/// consecutive linear items (one tile per 1024 elements of the run), and one
/// per run of consecutive Recouple items (one tile per 256 elements).
fn segment_range(
    items: &[CudaMoveItem],
    prefix: &[i64],
    begin: usize,
    end: usize,
    segments: &mut Vec<i64>,
    tprefix: &mut Vec<i64>,
) -> Result<(), CudaMoveTableError> {
    let side = TRANSPOSE_SIDE;
    let tile = word(TILE)?;
    let recouple_tile = word(RECOUPLE_TILE)?;
    let mut push = |first: usize, past: usize, tiles: i64| -> Result<(), CudaMoveTableError> {
        segments.push(word(first)? | word(past)? << 32);
        let total = tprefix[tprefix.len() - 1]
            .checked_add(tiles)
            .ok_or(CudaMoveTableError::Overflow)?;
        tprefix.push(total);
        Ok(())
    };
    let mut index = begin;
    while index < end {
        if transposable(&items[index]) {
            let dims = &items[index].dims;
            let tiles = dims[0]
                .div_ceil(side)
                .checked_mul(dims[1].div_ceil(side))
                .and_then(|tiles| tiles.checked_mul(table_words::element_count(&dims[2..])?))
                .ok_or(CudaMoveTableError::Overflow)?;
            push(index, index + 1, word(tiles)?)?;
            index += 1;
            continue;
        }
        let run = index;
        let recouple = items[run].kind == CudaMoveKind::Recouple;
        while index < end
            && !transposable(&items[index])
            && (items[index].kind == CudaMoveKind::Recouple) == recouple
        {
            index += 1;
        }
        let elements = prefix[index] - prefix[run];
        let tile = if recouple { recouple_tile } else { tile };
        push(run, index, (elements + tile - 1) / tile)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
