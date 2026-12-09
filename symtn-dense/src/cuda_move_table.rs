//! Host encoding of the descriptor table the CUDA move kernel
//! (`cuda_adapter/move_kernel.cu`) replays: one launch per wave of
//! structurally independent strided moves and zero fills.
//!
//! Pure metadata: no device and no tenferro type appears here, so the
//! encoding, its bounds and its disjointness proof run in a CPU-only build,
//! as `cuda_region` does for the region primitive.
//!
//! Layout, in `i64` words:
//!
//! ```text
//! header [8]   n_items, n_tiles, items_off, prefix_off, geom_off, tiles_off, 0, 0
//! items  [8·I] w0 kind | rank << 8 | flags << 24 | src_count << 32
//!              w1 n, w2 dst offset, w3 src offset, w4 geometry offset (in geom),
//!              w5 coefficient index | -1, w6 θ in the payload's real lane (bits), w7 0
//! prefix [I+1] exclusive prefix of n over the items
//! geom   [...] dims[r], dst_strides[r], src_strides[r] per item
//! tiles  [2·T] item_begin | item_end << 32, first element (transposed: tile ordinal)
//! ```
//!
//! Every position is an element offset from an operand base the launch
//! passes, so the table holds no device address and is valid for any
//! operands that satisfy its [`CudaMoveBounds`].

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
}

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
    /// Two items write overlapping element ranges of one operand.
    OverlappingDestinations,
    /// An item's rank, or the item or tile count, exceeds the encoding.
    TooLarge,
    /// A position or element count overflows.
    Overflow,
    /// An item's geometry ranks disagree, or an item is empty.
    Malformed,
}

/// The encoded table of one or two waves, and what a launch checks its
/// operands against.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaMoveTableHost {
    words: Vec<i64>,
    /// `(first tile, tile count)` of each wave.
    waves: [(u32, u32); 2],
    bounds: CudaMoveBounds,
}

pub(crate) const HEADER_WORDS: usize = 8;
pub(crate) const ITEM_WORDS: usize = 8;
/// Linear elements per tile: 256 threads × 4.
pub(crate) const TILE: usize = 1024;
pub(crate) const FLAG_COEF_UNIT: i64 = 1;
pub(crate) const FLAG_HAS_THETA: i64 = 2;
pub(crate) const FLAG_TRANSPOSE: i64 = 4;
pub(crate) const FLAG_CONJ: i64 = 8;
/// Side of a transposed tile; the kernel's shared tile is `[32][33]`.
const TRANSPOSE_SIDE: usize = 32;
/// Bytes of one DRAM sector: below one sector per row a warp touches whole
/// sectors on both sides anyway, so transposing buys nothing.
const SECTOR_BYTES: usize = 32;

impl CudaMoveTableHost {
    /// Encodes `waves` (launched in order) for a payload of `element_bytes`
    /// bytes per element.
    ///
    /// Empty items are dropped. No element of an operand is written by two
    /// items (proven here, so the kernel needs no atomics and no order
    /// between items; an item's own injectivity is its caller's region
    /// check), and the bounds of every read and write are recorded for the
    /// launch to check.
    ///
    /// An item whose destination-fastest and source-fastest axes differ, both
    /// spanning at least one 32-byte sector, is reordered so the
    /// source-fastest axis is second and marked for the kernel's
    /// shared-memory transpose. The reordering permutes `dims` and both
    /// stride lists together, so it is the same element map.
    pub fn build(
        waves: [&[CudaMoveItem]; 2],
        element_bytes: usize,
    ) -> Result<Self, CudaMoveTableError> {
        let sector = (SECTOR_BYTES / element_bytes.max(1)).max(1);
        let mut items: Vec<CudaMoveItem> = Vec::new();
        let mut wave_ends = [0usize; 2];
        for (wave, list) in waves.iter().enumerate() {
            for item in list.iter() {
                if item.dims.len() != item.dst_strides.len()
                    || item.dims.len() != item.src_strides.len()
                {
                    return Err(CudaMoveTableError::Malformed);
                }
                if item.dims.contains(&0) {
                    continue;
                }
                items.push(oriented(item, sector));
            }
            wave_ends[wave] = items.len();
        }
        let n_items = items.len();
        if u32::try_from(n_items).is_err() {
            return Err(CudaMoveTableError::TooLarge);
        }

        let mut bounds = CudaMoveBounds::default();
        // (operand, first, last, item) of every write: 0 = destination, 1 =
        // workspace source.
        let mut writes: Vec<(u8, usize, usize, usize)> = Vec::with_capacity(n_items);
        let mut prefix = Vec::with_capacity(n_items + 1);
        prefix.push(0i64);
        let mut item_words = Vec::with_capacity(n_items * ITEM_WORDS);
        let mut geom: Vec<i64> = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let rank = item.dims.len();
            if rank > 255 {
                return Err(CudaMoveTableError::TooLarge);
            }
            let n = element_count(&item.dims)?;
            let dst_last = last_position(item.dst_offset, &item.dims, &item.dst_strides)?;
            let dst_end = dst_last
                .checked_add(1)
                .ok_or(CudaMoveTableError::Overflow)?;
            let reads = item.kind != CudaMoveKind::Zero;
            let src_end = if reads {
                last_position(item.src_offset, &item.dims, &item.src_strides)?
                    .checked_add(1)
                    .ok_or(CudaMoveTableError::Overflow)?
            } else {
                0
            };
            let (write_operand, write_bound) = match item.kind {
                CudaMoveKind::Pack => (1, &mut bounds.workspace_source),
                _ => (0, &mut bounds.destination),
            };
            *write_bound = (*write_bound).max(dst_end);
            writes.push((write_operand, item.dst_offset, dst_last, index));
            match item.kind {
                CudaMoveKind::Move | CudaMoveKind::Pack => {
                    bounds.source = bounds.source.max(src_end);
                }
                CudaMoveKind::Scatter => {
                    bounds.workspace_destination = bounds.workspace_destination.max(src_end);
                }
                CudaMoveKind::Zero => {}
            }
            if let Some(index) = item.coefficient {
                let end = index.checked_add(1).ok_or(CudaMoveTableError::Overflow)?;
                bounds.coefficients = bounds.coefficients.max(end);
            }
            let flags = if item.coefficient.is_none() {
                FLAG_COEF_UNIT
            } else {
                0
            } | if item.theta_bits.is_some() {
                FLAG_HAS_THETA
            } else {
                0
            } | if transposable(item, sector) {
                FLAG_TRANSPOSE
            } else {
                0
            } | if item.conjugate { FLAG_CONJ } else { 0 };
            let src_count = i64::from(reads);
            item_words.extend_from_slice(&[
                item.kind as i64 | (rank as i64) << 8 | flags << 24 | src_count << 32,
                word(n)?,
                word(item.dst_offset)?,
                word(if reads { item.src_offset } else { 0 })?,
                word(geom.len())?,
                match item.coefficient {
                    Some(index) => word(index)?,
                    None => -1,
                },
                item.theta_bits.map_or(0, |bits| bits as i64),
                0,
            ]);
            for values in [&item.dims, &item.dst_strides, &item.src_strides] {
                for &value in values.iter() {
                    geom.push(word(value)?);
                }
            }
            let next = prefix[prefix.len() - 1]
                .checked_add(word(n)?)
                .ok_or(CudaMoveTableError::Overflow)?;
            prefix.push(next);
        }
        disjoint_writes(&items, &mut writes)?;

        let mut tiles: Vec<i64> = Vec::new();
        let mut waves_out = [(0u32, 0u32); 2];
        let mut begin = 0usize;
        for (wave, &end) in wave_ends.iter().enumerate() {
            let first = tiles.len() / 2;
            tile_range(&items, &prefix, begin, end, sector, &mut tiles)?;
            let count = tiles.len() / 2 - first;
            // A wave is one launch, whose grid x-dimension is at most 2^31 - 1.
            if i32::try_from(count).is_err() {
                return Err(CudaMoveTableError::TooLarge);
            }
            waves_out[wave] = (
                u32::try_from(first).map_err(|_| CudaMoveTableError::TooLarge)?,
                u32::try_from(count).map_err(|_| CudaMoveTableError::TooLarge)?,
            );
            begin = end;
        }

        let items_off = HEADER_WORDS;
        let prefix_off = items_off + item_words.len();
        let geom_off = prefix_off + prefix.len();
        let tiles_off = geom_off + geom.len();
        let mut words = Vec::with_capacity(tiles_off + tiles.len());
        words.extend_from_slice(&[
            word(n_items)?,
            word(tiles.len() / 2)?,
            word(items_off)?,
            word(prefix_off)?,
            word(geom_off)?,
            word(tiles_off)?,
            0,
            0,
        ]);
        words.extend(item_words);
        words.extend(prefix);
        words.extend(geom);
        words.extend(tiles);
        Ok(Self {
            words,
            waves: waves_out,
            bounds,
        })
    }

    /// The encoded words.
    pub fn words(&self) -> &[i64] {
        &self.words
    }

    /// `(first tile, tile count)` of wave `0` or `1`.
    pub fn wave(&self, wave: usize) -> (u32, u32) {
        self.waves.get(wave).copied().unwrap_or((0, 0))
    }

    pub fn bounds(&self) -> CudaMoveBounds {
        self.bounds
    }

    /// Whether no wave launches anything.
    pub fn is_empty(&self) -> bool {
        self.waves.iter().all(|&(_, count)| count == 0)
    }
}

/// Proves no element is written by two items. Items whose `[first, last]`
/// ranges are disjoint need nothing more — every block of a canonical layout
/// is such a range, so this is one sort. A cluster of items whose ranges
/// overlap (interleaved strided blocks) is checked element by element.
fn disjoint_writes(
    items: &[CudaMoveItem],
    writes: &mut [(u8, usize, usize, usize)],
) -> Result<(), CudaMoveTableError> {
    writes.sort_unstable();
    let mut start = 0;
    while start < writes.len() {
        let (operand, _, mut end, _) = writes[start];
        let mut past = start + 1;
        while past < writes.len() && writes[past].0 == operand && writes[past].1 <= end {
            end = end.max(writes[past].2);
            past += 1;
        }
        if past - start > 1 {
            let mut positions = Vec::new();
            for &(_, _, _, index) in &writes[start..past] {
                let item = &items[index];
                let rank = item.dims.len();
                let mut at = vec![0usize; rank];
                for _ in 0..element_count(&item.dims)? {
                    positions.push(
                        item.dst_offset
                            + (0..rank)
                                .map(|axis| at[axis] * item.dst_strides[axis])
                                .sum::<usize>(),
                    );
                    for axis in 0..rank {
                        at[axis] += 1;
                        if at[axis] < item.dims[axis] {
                            break;
                        }
                        at[axis] = 0;
                    }
                }
            }
            positions.sort_unstable();
            if positions.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(CudaMoveTableError::OverlappingDestinations);
            }
        }
        start = past;
    }
    Ok(())
}

fn word(value: usize) -> Result<i64, CudaMoveTableError> {
    i64::try_from(value).map_err(|_| CudaMoveTableError::Overflow)
}

fn element_count(dims: &[usize]) -> Result<usize, CudaMoveTableError> {
    dims.iter().try_fold(1usize, |count, &dim| {
        count.checked_mul(dim).ok_or(CudaMoveTableError::Overflow)
    })
}

fn last_position(
    offset: usize,
    dims: &[usize],
    strides: &[usize],
) -> Result<usize, CudaMoveTableError> {
    dims.iter()
        .zip(strides)
        .try_fold(offset, |position, (&dim, &stride)| {
            (dim - 1)
                .checked_mul(stride)
                .and_then(|step| position.checked_add(step))
                .ok_or(CudaMoveTableError::Overflow)
        })
}

/// The source-fastest axis of a transposable item, if it is not already axis 1.
fn source_fast_axis(item: &CudaMoveItem, sector: usize) -> Option<usize> {
    if item.kind == CudaMoveKind::Zero || item.dims.len() < 2 || item.dst_strides[0] != 1 {
        return None;
    }
    let axis = (1..item.dims.len()).find(|&axis| item.src_strides[axis] == 1)?;
    (item.src_strides[0] != 1 && item.dims[0] >= sector && item.dims[axis] >= sector)
        .then_some(axis)
}

fn transposable(item: &CudaMoveItem, sector: usize) -> bool {
    source_fast_axis(item, sector) == Some(1)
}

/// `item` with its source-fastest axis moved to position 1 when it is
/// transposable.
fn oriented(item: &CudaMoveItem, sector: usize) -> CudaMoveItem {
    let mut item = item.clone();
    if let Some(axis) = source_fast_axis(&item, sector) {
        item.dims.swap(1, axis);
        item.dst_strides.swap(1, axis);
        item.src_strides.swap(1, axis);
    }
    item
}

/// Tiles of items `[begin, end)`: one per 32×32 sub-tile of a transposed
/// item, and linear runs of up to [`TILE`] elements packing consecutive
/// non-transposed items.
fn tile_range(
    items: &[CudaMoveItem],
    prefix: &[i64],
    begin: usize,
    end: usize,
    sector: usize,
    tiles: &mut Vec<i64>,
) -> Result<(), CudaMoveTableError> {
    let side = TRANSPOSE_SIDE;
    let tile = word(TILE)?;
    let mut index = begin;
    while index < end {
        if transposable(&items[index], sector) {
            let dims = &items[index].dims;
            let count =
                dims[0].div_ceil(side) * dims[1].div_ceil(side) * element_count(&dims[2..])?;
            let pair = word(index)? | word(index + 1)? << 32;
            for ordinal in 0..count {
                tiles.extend_from_slice(&[pair, word(ordinal)?]);
            }
            index += 1;
            continue;
        }
        let run = index;
        while index < end && !transposable(&items[index], sector) {
            index += 1;
        }
        let mut first = run;
        let mut element = prefix[run];
        while element < prefix[index] {
            while prefix[first + 1] <= element {
                first += 1;
            }
            let last = (element + tile).min(prefix[index]) - 1;
            let mut past = first + 1;
            while prefix[past] <= last {
                past += 1;
            }
            tiles.extend_from_slice(&[word(first)? | word(past)? << 32, element - prefix[first]]);
            element += tile;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
