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
//! lane one common row range, and the lane runs the group's pack, product
//! and scatter for those rows alone. The lanes split the classes' strip
//! sequence into equal parts ([`TreeTransformLaneGeometry::bounds`]): most
//! items and groups are written whole by one lane.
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
/// inactive fills) and recoupling groups they hold: every piece of a class
/// is cut alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaneClass {
    count: usize,
    /// Direct items and groups' pack and scatter roles: each pays one fixed
    /// cost per lane that writes a part of the class.
    items: usize,
    /// Elements the direct items and the groups' roles move.
    elements: usize,
    /// Multiply-adds of the groups' products (`rows · k · n` each).
    products: usize,
}

/// The unit costs a lane plan balances: one item's fixed cost, one moved
/// element's and one product multiply-add's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LaneCosts {
    pub item: f64,
    pub element: f64,
    pub product: f64,
}

impl LaneCosts {
    /// Elements alone: a forced, unpriced width.
    pub const ELEMENTS: Self = Self {
        item: 0.0,
        element: 1.0,
        product: 0.0,
    };

    fn fixed(&self, class: &LaneClass) -> f64 {
        self.item * class.items as f64
    }

    fn weight(&self, class: &LaneClass) -> f64 {
        self.fixed(class)
            + self.element * class.elements as f64
            + self.product * class.products as f64
    }
}

/// Where a lane's part of the class sequence starts: strip `strip` of class
/// `class` (`class` = the class count for the end of the sequence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneBound {
    pub class: usize,
    pub strip: usize,
}

/// The lanes' parts at one lane count, decided once with the width
/// ([`TreeTransformLaneGeometry::plan`]): the bounds, and every nonempty
/// `(table slot, length)` part of a piece in address order, slot
/// `lane · pieces + piece`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LanePlan {
    pub bounds: Vec<LaneBound>,
    pub parts: Vec<(usize, usize)>,
}

impl LanePlan {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.bounds.capacity() * core::mem::size_of::<LaneBound>()
            + self.parts.capacity() * core::mem::size_of::<(usize, usize)>()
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
    classes: Vec<LaneClass>,
    /// The direct items (Singles and inactive fills) of each class, in
    /// address order: class `c`'s are `class_items[class_starts[c]..class_starts[c + 1]]`.
    class_items: Vec<TreeTransformDirectItem>,
    class_starts: Vec<u32>,
    /// The recoupling groups (recoupling plan job indices) of each class,
    /// in address order, as `class_items`.
    class_groups: Vec<u32>,
    group_starts: Vec<u32>,
    /// The lanes that can get work: the strips of every class holding a
    /// direct item or a group.
    lane_cap: usize,
}

impl TreeTransformLaneGeometry {
    /// The cut of `dst_structure` for the destination entries of `blocks`
    /// and `inactive`, with the groups of `plan`, or `None` when the
    /// destination is not canonical (not FusionTree-keyed, not
    /// coupled-sector contiguous) or a destination role does not keep the
    /// raw axis order. O(B log B) for B destination blocks.
    pub(super) fn compile(
        dst_structure: &BlockStructure,
        blocks: &[TreeTransformBlock],
        inactive: &[usize],
        layouts: &TreeTransformLayoutTable,
        plan: &TreeTransformRecouplingPlan,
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
                        items: 0,
                        elements: 0,
                        products: 0,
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
        let mut singles = vec![u32::MAX; layouts.entries.len()];
        for (index, block) in blocks.iter().enumerate() {
            if let TreeTransformBlock::Single { dst_layout, .. } = *block {
                singles[dst_layout] =
                    u32::try_from(index).map_err(|_| OperationError::ElementCountOverflow)?;
            }
        }
        // (class, address, item) of every direct item.
        let mut direct = Vec::new();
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
            // axis order. `coupled_sector_regions` guarantees both for a
            // canonical region, and that guarantee is what the cut rests on;
            // this guard only re-checks two of its consequences on the
            // compiled roles (a whole number of rows per strip, ascending
            // strides) and would not by itself detect every reordering.
            if !layout.element_count.is_multiple_of(pieces[index].count)
                || strides.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Ok(None);
            }
            entry_piece[entry] = index as u32;
            let item = if inactive {
                TreeTransformDirectItem::Inactive { layout: entry }
            } else if singles[entry] != u32::MAX {
                TreeTransformDirectItem::Single {
                    block: singles[entry],
                }
            } else {
                continue;
            };
            let class = pieces[index].class;
            let counted = &mut classes[class as usize];
            counted.items += 1;
            counted.elements += layout.element_count;
            direct.push((class, offset, item));
        }
        direct.sort_unstable_by_key(|&(class, offset, _)| (class, offset));
        // (class, address, plan job) of every group with rows. Its
        // destinations share one shape, hence one strip count, so one class:
        // a lane's rows of the group are one common range of every role.
        let mut groups = Vec::with_capacity(plan.jobs.len());
        for (job, &block) in plan.block_indices.iter().enumerate() {
            let TreeTransformBlock::Multi {
                dst_layout_start,
                dst_count,
                src_count,
                element_count,
                ..
            } = blocks[block]
            else {
                return Ok(None);
            };
            if element_count == 0 {
                continue;
            }
            let class_of = |entry: usize| {
                let piece = entry_piece[entry];
                (piece != u32::MAX).then(|| pieces[piece as usize].class)
            };
            let Some(class) = class_of(dst_layout_start) else {
                return Ok(None);
            };
            if (dst_layout_start..dst_layout_start + dst_count)
                .any(|entry| class_of(entry) != Some(class))
            {
                return Ok(None);
            }
            let counted = &mut classes[class as usize];
            let roles = src_count + dst_count;
            counted.items += roles;
            counted.elements += element_count.saturating_mul(roles);
            counted.products += element_count
                .saturating_mul(src_count)
                .saturating_mul(dst_count);
            let job = u32::try_from(job).map_err(|_| OperationError::ElementCountOverflow)?;
            groups.push((class, layouts.entry(dst_layout_start).offset, job));
        }
        groups.sort_unstable_by_key(|&(class, offset, _)| (class, offset));
        let starts = |keys: &mut dyn Iterator<Item = u32>| {
            let keys = keys.collect::<Vec<_>>();
            let mut starts = Vec::with_capacity(classes.len() + 1);
            let mut next = 0;
            for class in 0..classes.len() as u32 {
                starts.push(next as u32);
                while next < keys.len() && keys[next] == class {
                    next += 1;
                }
            }
            starts.push(next as u32);
            starts
        };
        let class_starts = starts(&mut direct.iter().map(|&(class, _, _)| class));
        let group_starts = starts(&mut groups.iter().map(|&(class, _, _)| class));
        let class_items = direct.into_iter().map(|(_, _, item)| item).collect();
        let class_groups = groups.into_iter().map(|(_, _, job)| job).collect();
        let lane_cap = classes
            .iter()
            .filter(|class| class.items != 0)
            .fold(0usize, |cap, class| cap.saturating_add(class.count))
            .max(1);
        Ok(Some(Self {
            pieces,
            entry_piece,
            classes,
            class_items,
            class_starts,
            class_groups,
            group_starts,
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

    /// The direct items of the classes lane `lane` writes a part of under
    /// `bounds`, class by class in address order.
    #[inline]
    pub(crate) fn lane_items(
        &self,
        lane: usize,
        bounds: &[LaneBound],
    ) -> &[TreeTransformDirectItem] {
        let classes = self.lane_classes(lane, bounds);
        &self.class_items
            [self.class_starts[classes.start] as usize..self.class_starts[classes.end] as usize]
    }

    /// The recoupling groups (plan job indices) of the classes lane `lane`
    /// writes a part of under `bounds`, class by class in address order.
    #[inline]
    pub(crate) fn lane_groups(&self, lane: usize, bounds: &[LaneBound]) -> &[u32] {
        let classes = self.lane_classes(lane, bounds);
        &self.class_groups
            [self.group_starts[classes.start] as usize..self.group_starts[classes.end] as usize]
    }

    /// The classes from the first lane `lane` writes a part of to the last.
    #[inline]
    fn lane_classes(&self, lane: usize, bounds: &[LaneBound]) -> Range<usize> {
        let last = self.classes.len();
        let (lo, hi) = (bounds[lane], bounds[lane + 1]);
        let first = lo.class.min(last);
        let end = if hi.strip == 0 {
            hi.class
        } else {
            hi.class + 1
        }
        .min(last);
        first..end.max(first)
    }

    /// The plan at `lanes` lanes under the unit costs `costs`: its
    /// [`Self::bounds`] and parts. O(lanes + classes + lanes · pieces).
    pub(crate) fn plan(&self, lanes: usize, costs: LaneCosts, plan: &mut LanePlan) {
        self.bounds(lanes, costs, &mut plan.bounds);
        plan.parts.clear();
        for (index, piece) in self.pieces.iter().enumerate() {
            for lane in 0..lanes {
                let len = piece.unit * Self::strips(piece, lane, &plan.bounds).len();
                if len != 0 {
                    plan.parts.push((lane * self.pieces.len() + index, len));
                }
            }
        }
    }

    /// The lanes' parts at `lanes` lanes, into `bounds` (`lanes + 1`
    /// entries): lane `j` writes, of the classes in index order taken as one
    /// sequence of strips, the part from `bounds[j]` to `bounds[j + 1]`.
    ///
    /// A class weighs its items' cost under `costs` (a fixed cost per
    /// direct item and group role, plus its moved elements and its groups'
    /// multiply-adds), spread evenly over its strips; a group's rows divide
    /// like a direct item's, so its work splits with its strips. Each bound
    /// is the strip boundary nearest to an equal split of the weight, unless
    /// the nearer edge of its class is closer than the class's fixed cost:
    /// splitting the class there would make a second lane repay every item's
    /// fixed cost, which costs more than the imbalance of moving the bound to
    /// the edge. So a lane's load is its equal part within one strip or one
    /// class's fixed cost, a class lying between two bounds is written whole
    /// by one lane, and only a class a bound falls in is split, across
    /// consecutive lanes.
    ///
    /// Why not every piece across every lane: each lane then visits every
    /// item, which multiplies the items' fixed cost by the lane count
    /// (measured about 30-40 ns per extra lane and item on the heff U(1)
    /// transform, at any size), so many small items ran slower split than
    /// whole. Why by class and not by piece: every destination of a
    /// recoupling group has one shape, hence one class, so a lane's rows of
    /// the group's destinations stay one common range.
    pub(crate) fn bounds(&self, lanes: usize, costs: LaneCosts, bounds: &mut Vec<LaneBound>) {
        let fixed = |class: &LaneClass| costs.fixed(class);
        let weight = |class: &LaneClass| costs.weight(class);
        let total = self.classes.iter().map(weight).sum::<f64>();
        bounds.clear();
        bounds.push(LaneBound::default());
        let (mut class, mut before) = (0, 0.0f64);
        for lane in 1..lanes {
            let target = total * lane as f64 / lanes as f64;
            while class < self.classes.len() && before + weight(&self.classes[class]) <= target {
                before += weight(&self.classes[class]);
                class += 1;
            }
            let bound = match self.classes.get(class) {
                Some(found) if weight(found) > 0.0 => {
                    let (into, rest) = (target - before, before + weight(found) - target);
                    if into.min(rest) <= fixed(found) {
                        // Splitting here costs more than the imbalance of
                        // moving the bound to the nearer class edge.
                        LaneBound {
                            class: if into <= rest { class } else { class + 1 },
                            strip: 0,
                        }
                    } else {
                        let strip = (into / weight(found) * found.count as f64).round() as usize;
                        LaneBound {
                            class,
                            strip: strip.min(found.count),
                        }
                    }
                }
                _ => LaneBound { class, strip: 0 },
            };
            let previous = bounds[bounds.len() - 1];
            bounds.push(
                if (bound.class, bound.strip) < (previous.class, previous.strip) {
                    previous
                } else {
                    bound
                },
            );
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

    /// The slowest lane's time at `lanes` lanes under `costs`: a lane pays
    /// the fixed cost of every item of each class it writes a part of, and
    /// that part of the class's work. O(classes + lanes); allocates its
    /// bounds.
    pub(crate) fn slowest_lane(&self, lanes: usize, costs: LaneCosts) -> f64 {
        let mut bounds = Vec::new();
        self.bounds(lanes, costs, &mut bounds);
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
                        costs.fixed(class)
                            + (costs.weight(class) - costs.fixed(class)) * strips as f64
                                / class.count as f64
                    })
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }

    /// The unit costs when all items cost `setup` fixed and `work` per
    /// moved element in all, and one multiply-add costs `product`.
    pub(crate) fn unit_costs(&self, setup: f64, work: f64, product: f64) -> LaneCosts {
        let sum = |field: fn(&LaneClass) -> usize| {
            self.classes.iter().map(field).sum::<usize>().max(1) as f64
        };
        LaneCosts {
            item: setup / sum(|class| class.items),
            element: work / sum(|class| class.elements),
            product,
        }
    }

    /// The retained bytes of a cut of `blocks` destination blocks and
    /// `entries` layout entries, at most: one piece, one class, two class
    /// starts and one direct item or group per block, two more class
    /// starts, one index per entry.
    pub(crate) fn bytes_bound(blocks: usize, entries: usize) -> usize {
        blocks
            .saturating_mul(
                core::mem::size_of::<LanePiece>()
                    + core::mem::size_of::<LaneClass>()
                    + 3 * core::mem::size_of::<u32>()
                    + core::mem::size_of::<TreeTransformDirectItem>(),
            )
            .saturating_add(entries.saturating_mul(core::mem::size_of::<u32>()))
            // The two class-start lists' ends.
            .saturating_add(2 * core::mem::size_of::<u32>())
    }
}

#[cfg(test)]
mod tests;
