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
//! Pieces of one strip count form a class and are cut alike, so every
//! destination of a recoupling group (one shape, hence one class) gives a
//! lane one common row range. The lanes split the classes' strip sequence
//! into equal parts ([`TreeTransformLaneGeometry::bounds`]): most items are
//! written whole by one lane.
//!
//! Why the fused column index and not the outermost leg: the outermost domain
//! leg is often a small bond (an MPO bond has a few states per sector), which
//! would leave most lanes idle; its index is the most significant digit of
//! the column index, so cutting the column index is cutting that leg first
//! and moving inward only as far as needed.

use super::*;
use symtn_core::BlockKey;

/// `count` consecutive strips of `unit` elements from `start`, of the class
/// of pieces with that `count`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LanePiece {
    pub start: usize,
    pub unit: usize,
    pub count: usize,
    pub class: u32,
}

impl LanePiece {
    pub fn len(&self) -> usize {
        self.unit * self.count
    }
}

/// The pieces of one strip count, and the direct items (Singles and
/// inactive fills) they hold: every piece of a class is cut alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaneClass {
    count: usize,
    direct_entries: usize,
    direct_elements: usize,
}

/// Where a lane's part of the class sequence starts: strip `strip` of class
/// `class` (`class` = the class count for the end of the sequence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneBound {
    pub class: usize,
    pub strip: usize,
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
    classes: Vec<LaneClass>,
    /// The lanes that can get direct work: the strips of every class
    /// holding a direct item.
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
                        class: 0,
                    });
                } else if cols == 1 {
                    for row in region.row_trees() {
                        pieces.push(LanePiece {
                            start: slab + row.offset(),
                            unit: 1,
                            count: row.extent()?,
                            class: 0,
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
        // At most one class per piece: the charge's bound.
        let mut classes = Vec::<LaneClass>::with_capacity(pieces.len());
        for piece in &mut pieces {
            piece.class = match classes.iter().position(|class| class.count == piece.count) {
                Some(class) => class,
                None => {
                    classes.push(LaneClass {
                        count: piece.count,
                        direct_entries: 0,
                        direct_elements: 0,
                    });
                    classes.len() - 1
                }
            } as u32;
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
        let single = |entry: usize| {
            blocks.iter().any(
                |block| matches!(*block, TreeTransformBlock::Single { dst_layout, .. } if dst_layout == entry),
            )
        };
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
            if inactive || single(entry) {
                let class = &mut classes[pieces[index].class as usize];
                class.direct_entries += 1;
                class.direct_elements += layout.element_count;
            }
        }
        let lane_cap = classes
            .iter()
            .filter(|class| class.direct_entries != 0)
            .fold(0usize, |cap, class| cap.saturating_add(class.count))
            .max(1);
        Ok(Some(Self {
            pieces,
            entry_piece,
            classes,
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

    /// The lanes' parts at `lanes` lanes, into `bounds` (`lanes + 1`
    /// entries): lane `j` writes, of the classes in index order taken as one
    /// sequence of strips, the part from `bounds[j]` to `bounds[j + 1]`.
    ///
    /// Each bound is the strip boundary nearest to an equal split of the
    /// direct elements (a class's strips weigh alike), so a lane's load is
    /// its fair part within half a strip; a class lying between two bounds
    /// is written whole by one lane, and only a class a bound falls in is
    /// split, across consecutive lanes.
    ///
    /// Why not every piece across every lane: each lane then visits every
    /// item, which multiplies the items' fixed cost by the lane count
    /// (measured about 30-40 ns per extra lane and item on the heff U(1)
    /// transform, at any size), so many small items ran slower split than
    /// whole. Why by class and not by piece: every destination of a
    /// recoupling group has one shape, hence one class, so a lane's rows of
    /// the group's destinations stay one common range.
    pub(crate) fn bounds(&self, lanes: usize, bounds: &mut Vec<LaneBound>) {
        let total = self
            .classes
            .iter()
            .map(|class| class.direct_elements as u128)
            .sum::<u128>();
        bounds.clear();
        bounds.push(LaneBound::default());
        let (mut class, mut before) = (0, 0u128);
        for lane in 1..lanes {
            let target = total * lane as u128 / lanes as u128;
            while class < self.classes.len()
                && before + self.classes[class].direct_elements as u128 <= target
            {
                before += self.classes[class].direct_elements as u128;
                class += 1;
            }
            let bound = match self.classes.get(class) {
                Some(found) if found.direct_elements != 0 => {
                    let (count, elements) = (found.count as u128, found.direct_elements as u128);
                    // The nearest strip boundary to the target.
                    let strip =
                        ((2 * (target - before) * count + elements) / (2 * elements)) as usize;
                    LaneBound { class, strip }
                }
                _ => LaneBound { class, strip: 0 },
            };
            bounds.push(bound);
        }
        bounds.push(LaneBound {
            class: self.classes.len(),
            strip: 0,
        });
    }

    /// The strips of `piece` that lane `lane` writes under `bounds`
    /// ([`Self::bounds`]).
    #[inline]
    pub(crate) fn strips(piece: &LanePiece, lane: usize, bounds: &[LaneBound]) -> Range<usize> {
        let (class, count) = (piece.class as usize, piece.count);
        let at = |bound: LaneBound| match bound.class.cmp(&class) {
            core::cmp::Ordering::Less => 0,
            core::cmp::Ordering::Equal => bound.strip.min(count),
            core::cmp::Ordering::Greater => count,
        };
        let (start, end) = (at(bounds[lane]), at(bounds[lane + 1]));
        start..end.max(start)
    }

    /// The slowest lane's time at `lanes` lanes when the direct items cost
    /// `setup` (fixed per item) and `work` (the rest) in all: a lane pays
    /// the fixed cost of every item of each class it writes a part of, and
    /// that part of the class's work. O(classes + lanes); allocates its
    /// bounds.
    pub(crate) fn slowest_lane(&self, lanes: usize, setup: f64, work: f64) -> f64 {
        let mut bounds = Vec::new();
        self.bounds(lanes, &mut bounds);
        let sum = |field: fn(&LaneClass) -> usize| {
            self.classes.iter().map(field).sum::<usize>().max(1) as f64
        };
        let (entries, elements) = (
            sum(|class| class.direct_entries),
            sum(|class| class.direct_elements),
        );
        (0..lanes)
            .map(|lane| {
                let (lo, hi) = (bounds[lane], bounds[lane + 1]);
                (lo.class..=hi.class.min(self.classes.len().saturating_sub(1)))
                    .map(|index| {
                        let class = &self.classes[index];
                        let piece = LanePiece {
                            start: 0,
                            unit: 0,
                            count: class.count,
                            class: index as u32,
                        };
                        let strips = Self::strips(&piece, lane, &bounds).len();
                        if strips == 0 {
                            return 0.0;
                        }
                        setup * class.direct_entries as f64 / entries
                            + work * class.direct_elements as f64 / elements * strips as f64
                                / class.count as f64
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }

    /// The retained bytes of a cut of `blocks` destination blocks and
    /// `entries` layout entries, at most: one piece and one class per
    /// block, one index per entry.
    pub(crate) fn bytes_bound(blocks: usize, entries: usize) -> usize {
        blocks
            .saturating_mul(core::mem::size_of::<LanePiece>() + core::mem::size_of::<LaneClass>())
            .saturating_add(entries.saturating_mul(core::mem::size_of::<u32>()))
    }
}

#[cfg(test)]
mod tests;
