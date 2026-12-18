//! Which addresses of a canonical destination each replay lane owns.
//!
//! In a canonical coupled-sector region a destination block of row tree `f1`
//! and column tree `t` starts at `region + row_offset(f1) + R·col_offset(t)`
//! and steps by `R` (the region's rows) per column, so the columns of one
//! column tree form one contiguous slab across all its row trees. A lane that
//! owns a column range of that slab owns one contiguous interval, whatever
//! row tree a block belongs to, and that interval is its rows' range of every
//! block of the column tree. A one-column tree has no column to cut, so its
//! blocks are cut by rows instead: each block is one contiguous run.
//!
//! Why the fused column index and not the outermost leg: the outermost domain
//! leg is often a small bond (an MPO bond has a few states per sector), which
//! would leave most lanes idle; its index is the most significant digit of
//! the column index, so cutting the column index is cutting that leg first
//! and moving inward only as far as needed.

// The lane replay reads the cut; until it does, only the tests do.
#![allow(dead_code)]

use super::*;
use symtn_core::BlockKey;

/// `count` consecutive strips of `unit` elements from `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LanePiece {
    pub start: usize,
    pub unit: usize,
    pub count: usize,
}

impl LanePiece {
    /// The strips lane `lane` of `lanes` owns: `⌊lane·count/lanes⌋..⌊(lane+1)·count/lanes⌋`.
    #[inline]
    pub fn strips(&self, lane: usize, lanes: usize) -> Range<usize> {
        let at = |lane: usize| (self.count as u128 * lane as u128 / lanes as u128) as usize;
        at(lane)..at(lane + 1)
    }

    pub fn len(&self) -> usize {
        self.unit * self.count
    }
}

/// The lane cut of a canonical FusionTree-keyed destination: pieces tiling
/// `0..required_len` in address order, and the piece of every destination
/// layout entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TreeTransformLaneGeometry {
    pieces: Vec<LanePiece>,
    /// Per layout entry, its piece; `u32::MAX` for a source entry or an
    /// empty destination.
    entry_piece: Vec<u32>,
    /// The largest piece count: more lanes than this never get work.
    lane_cap: usize,
}

impl TreeTransformLaneGeometry {
    /// The cut of `dst_structure` for the destination entries of `blocks`
    /// and `inactive`, or `None` when the destination is not canonical
    /// (not FusionTree-keyed, not coupled-sector contiguous) or a
    /// destination role does not keep the raw axis order. O(B log B) for B
    /// destination blocks.
    pub(super) fn compile(
        dst_structure: &BlockStructure,
        blocks: &[TreeTransformBlock],
        inactive: &[usize],
        layouts: &TreeTransformLayoutTable,
    ) -> Result<Option<Self>, OperationError> {
        if dst_structure.block_count() == 0 {
            return Ok(None);
        }
        let BlockKey::FusionTree(key) = dst_structure.block(0)?.key() else {
            return Ok(None);
        };
        let nout = key.codomain_tree().uncoupled().len();
        let Some(regions) = dst_structure.coupled_sector_regions(nout)? else {
            return Ok(None);
        };
        // At most one piece per destination block: the charge's bound.
        let mut pieces = Vec::with_capacity(dst_structure.block_count());
        for region in regions.iter() {
            let (start, rows) = (region.range().start, region.rows());
            for column in region.col_trees() {
                let (slab, cols) = (start + rows * column.offset(), column.extent()?);
                if cols >= 2 {
                    pieces.push(LanePiece {
                        start: slab,
                        unit: rows,
                        count: cols,
                    });
                } else if cols == 1 {
                    for row in region.row_trees() {
                        pieces.push(LanePiece {
                            start: slab + row.offset(),
                            unit: 1,
                            count: row.extent()?,
                        });
                    }
                }
            }
        }
        pieces.retain(|piece| piece.len() != 0);
        pieces.sort_unstable_by_key(|piece| piece.start);
        let mut next = 0;
        for piece in &pieces {
            if piece.start != next {
                return Ok(None);
            }
            next += piece.len();
        }
        if next != dst_structure.required_len() || u32::try_from(pieces.len()).is_err() {
            return Ok(None);
        }

        let mut entry_piece = vec![u32::MAX; layouts.entries.len()];
        let destinations = blocks
            .iter()
            .flat_map(|block| match *block {
                TreeTransformBlock::Single { dst_layout, .. } => dst_layout..dst_layout + 1,
                TreeTransformBlock::Multi {
                    dst_layout_start,
                    dst_count,
                    ..
                } => dst_layout_start..dst_layout_start + dst_count,
            })
            .map(|entry| (entry, false))
            .chain(inactive.iter().map(|&entry| (entry, true)));
        for (entry, inactive) in destinations {
            let layout = layouts.entry(entry);
            if layout.element_count == 0 {
                continue;
            }
            let offset =
                usize::try_from(layout.offset).map_err(|_| OperationError::ElementCountOverflow)?;
            let index = pieces.partition_point(|piece| piece.start <= offset) - 1;
            let strides = if inactive {
                layouts.inactive_role(entry)?.1
            } else {
                layouts.role(entry)?.dst_strides()
            };
            // A lane's rows of an entry are `E / count` times its strips only
            // when the entry spans its whole piece and its role keeps the raw
            // axis order. `coupled_sector_strides` already proved both for a
            // canonical region; this re-checks them on the compiled roles.
            if !layout.element_count.is_multiple_of(pieces[index].count)
                || strides.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Ok(None);
            }
            entry_piece[entry] = index as u32;
        }
        let lane_cap = pieces.iter().map(|piece| piece.count).max().unwrap_or(1);
        Ok(Some(Self {
            pieces,
            entry_piece,
            lane_cap,
        }))
    }

    pub(crate) fn pieces(&self) -> &[LanePiece] {
        &self.pieces
    }

    /// The piece of destination entry `entry`, `None` for an empty one.
    #[inline]
    pub(crate) fn piece_of(&self, entry: usize) -> Option<usize> {
        self.entry_piece
            .get(entry)
            .filter(|&&piece| piece != u32::MAX)
            .map(|&piece| piece as usize)
    }

    pub(crate) fn lane_cap(&self) -> usize {
        self.lane_cap
    }

    /// The retained bytes of a cut of `blocks` destination blocks and
    /// `entries` layout entries, at most: one piece per block, one index
    /// per entry.
    pub(crate) fn bytes_bound(blocks: usize, entries: usize) -> usize {
        blocks
            .saturating_mul(core::mem::size_of::<LanePiece>())
            .saturating_add(entries.saturating_mul(core::mem::size_of::<u32>()))
    }
}

#[cfg(test)]
mod tests;
