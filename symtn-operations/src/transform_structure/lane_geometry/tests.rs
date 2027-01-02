use super::*;
use crate::TreeTransformStructure;
use symtn_core::{FusionProductSpace, FusionTreeHomSpace, SectorLeg, U1Irrep, U1};

/// A U(1) leg of charges `charges`, each of degeneracy `dim`.
fn leg(charges: core::ops::RangeInclusive<i32>, dim: usize) -> SectorLeg {
    SectorLeg::new(charges.map(|q| (U1Irrep::new(q).unwrap(), dim)), false)
}

/// A U(1) leg of `(charge, degeneracy)` pairs.
fn leg_of(pairs: &[(i32, usize)]) -> SectorLeg {
    SectorLeg::new(
        pairs
            .iter()
            .map(|&(q, dim)| (U1Irrep::new(q).unwrap(), dim)),
        false,
    )
}

/// Recoupling groups of up to three blocks of one shape of `structure`, a
/// block left alone as a Single.
fn grouped_specs(structure: &BlockStructure) -> Vec<crate::TreeTransformBlockSpec<f64>> {
    let mut shapes = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
    for block in 0..structure.block_count() {
        shapes
            .entry(structure.block(block).unwrap().shape().to_vec())
            .or_default()
            .push(block);
    }
    shapes
        .values()
        .flat_map(|blocks| blocks.chunks(3))
        .map(|group| match group {
            [block] => crate::TreeTransformBlockSpec::single(*block, *block, 1.0),
            _ => {
                let k = group.len();
                let c = (0..k * k).map(|at| 1.0 + at as f64 / 4.0).collect();
                crate::TreeTransformBlockSpec::multi(group.to_vec(), group.to_vec(), c)
            }
        })
        .collect()
}

/// The canonical U(1) structures of the cut's three shapes, and the
/// transform of each onto itself in which every third block is inactive and
/// the others are Singles:
/// - several row trees per coupled matrix, columns of two legs;
/// - an empty domain: every column tree has one column (row cuts);
/// - a domain whose outer leg has degeneracy one per charge;
/// - one heavy column tree beside light ones (degeneracies 12 against 1);
///
/// and a restricted part (`without_middle_sector`) of the first shape
/// whose blocks of one shape form recoupling groups of up to three, some of
/// them straddling a held and the dropped coupled sector.
fn fixtures() -> Vec<(Arc<BlockStructure>, TreeTransformStructure<f64>)> {
    let mut fixtures = [
        (
            vec![leg(0..=1, 2), leg(0..=1, 3)],
            vec![leg(0..=2, 2), leg(0..=1, 3)],
        ),
        (vec![leg(0..=1, 2), leg(-1..=1, 3), leg(0..=1, 1)], vec![]),
        (
            vec![leg(0..=2, 3), leg(0..=1, 2)],
            vec![leg(0..=2, 2), leg(0..=2, 1)],
        ),
        (
            vec![leg(0..=1, 2), leg(0..=1, 2)],
            vec![
                leg_of(&[(0, 12), (1, 1), (2, 1)]),
                leg_of(&[(0, 2), (1, 1)]),
            ],
        ),
    ]
    .into_iter()
    .map(|(codomain, domain)| {
        let structure = FusionTreeHomSpace::new(
            FusionProductSpace::new(codomain),
            FusionProductSpace::new(domain),
        )
        .coupled_subblock_structure_from_leg_degeneracies(&U1)
        .unwrap();
        let specs = (0..structure.block_count())
            .filter(|block| block % 3 != 2)
            .map(|block| crate::TreeTransformBlockSpec::single(block, block, 1.0))
            .collect::<Vec<_>>();
        let transform =
            TreeTransformStructure::compile_structures(&structure, &structure, &specs).unwrap();
        (structure, transform)
    })
    .collect::<Vec<_>>();
    let structure = &fixtures[0].0;
    let specs = grouped_specs(structure);
    let grouped = TreeTransformStructure::compile_structures(structure, structure, &specs).unwrap();
    let part = crate::transform_structure::without_middle_sector(&grouped, 2);
    assert!(
        part.blocks().iter().any(|block| matches!(
            *block,
            TreeTransformBlock::Multi { dst_count, src_count, .. } if dst_count < src_count
        )),
        "a group straddles a held and the dropped sector"
    );
    fixtures.push((Arc::clone(part.dst_structure()), part));
    fixtures
}

/// The destination layout entries of `transform`: its Singles' and its
/// inactive ones.
fn destination_entries(transform: &TreeTransformStructure<f64>) -> Vec<usize> {
    transform
        .blocks()
        .iter()
        .filter_map(|block| match *block {
            TreeTransformBlock::Single { dst_layout, .. } => Some(dst_layout),
            TreeTransformBlock::Multi { .. } => None,
        })
        .chain(transform.inactive_destination_layouts().iter().copied())
        .collect()
}

const LANES: [usize; 6] = [1, 2, 3, 4, 8, 64];

/// What: every destination lies in the piece that holds its first element,
/// pieces of one strip count are one class, numbered by first address, and a
/// class lists its items and its groups by address and sums their load. The
/// last transform has groups, Singles and inactive blocks in several classes.
#[test]
fn classes_hold_the_items_of_their_pieces() {
    // Columns of two and of three strips; seven blocks of the second shape.
    let structure = FusionTreeHomSpace::new(
        FusionProductSpace::new([leg(0..=2, 1), leg(0..=2, 1)]),
        FusionProductSpace::new([leg_of(&[(0, 2), (1, 3)]), leg(0..=2, 1)]),
    )
    .coupled_subblock_structure_from_leg_degeneracies(&U1)
    .unwrap();
    // One group's blocks inactive, the others planned against address order.
    let mut specs = grouped_specs(&structure);
    specs.remove(0);
    specs.reverse();
    let mixed = TreeTransformStructure::compile_structures(&structure, &structure, &specs).unwrap();
    let schedule = mixed.parallel_schedule();
    assert!(!schedule.singles.is_empty() && !schedule.inactive.is_empty());
    let address = |&block: &usize| match mixed.blocks()[block] {
        TreeTransformBlock::Multi {
            dst_layout_start, ..
        } => mixed.layouts().entry(dst_layout_start).offset,
        TreeTransformBlock::Single { .. } => unreachable!("a planned Single"),
    };
    let planned = mixed.recoupling_plan().block_indices();
    assert!(!planned.iter().map(address).is_sorted());
    assert!(mixed.lane_geometry().unwrap().unwrap().classes.len() > 1);
    let transforms = fixtures().into_iter().map(|(_, transform)| transform);
    for transform in transforms.chain([mixed]) {
        let geometry = transform.lane_geometry().unwrap().unwrap();
        let layouts = transform.layouts();
        let pieces = geometry.pieces();
        let mut counts = Vec::new();
        for piece in pieces {
            if !counts.contains(&piece.count) {
                counts.push(piece.count);
            }
            assert_eq!(counts[piece.class as usize], piece.count);
        }
        let piece_at = |entry: usize| {
            let offset = layouts.entry(entry).offset as usize;
            (pieces.iter())
                .position(|piece| (piece.start..piece.start + piece.len()).contains(&offset))
        };
        // (address, class, work, load) of everything with elements.
        let (mut items, mut groups) = (Vec::new(), Vec::new());
        let mut direct = |entry: usize, item| {
            let layout = layouts.entry(entry);
            if layout.element_count != 0 {
                let piece = piece_at(entry);
                assert_eq!(geometry.piece_of(entry), piece);
                let class = pieces[piece.unwrap()].class;
                items.push((layout.offset, class, item, [1, layout.element_count, 0]));
            }
        };
        for &layout in transform.inactive_destination_layouts() {
            direct(layout, TreeTransformDirectItem::Inactive { layout });
        }
        for (block, compiled) in (0..).zip(transform.blocks()) {
            match *compiled {
                TreeTransformBlock::Single { dst_layout, .. } => {
                    direct(dst_layout, TreeTransformDirectItem::Single { block });
                }
                TreeTransformBlock::Multi {
                    element_count: 0, ..
                } => {}
                TreeTransformBlock::Multi {
                    dst_layout_start: first,
                    dst_count: n,
                    src_count: k,
                    element_count: m,
                    ..
                } => {
                    for entry in first..first + n {
                        assert_eq!(geometry.piece_of(entry), piece_at(entry));
                    }
                    let class = pieces[piece_at(first).unwrap()].class;
                    let job = (transform.recoupling_plan().block_indices().iter())
                        .position(|&index| index == block as usize)
                        .unwrap();
                    let load = [k + n, m * (k + n), m * k * n];
                    groups.push((layouts.entry(first).offset, class, job as u32, load));
                }
            }
        }
        items.sort_by_key(|item| item.0);
        groups.sort_by_key(|group| group.0);
        for (class, held) in geometry.classes.iter().enumerate() {
            let of = |starts: &[u32]| starts[class] as usize..starts[class + 1] as usize;
            let own = |&&(_, of, ..): &&(isize, u32, _, _)| of as usize == class;
            let listed = items.iter().filter(own).map(|item| item.2);
            assert!(listed.eq(geometry.class_items[of(&geometry.class_starts)]
                .iter()
                .copied()));
            let own = |&&(_, of, ..): &&(isize, u32, u32, _)| of as usize == class;
            let listed = groups.iter().filter(own).map(|group| group.2);
            assert!(listed.eq(geometry.class_groups[of(&geometry.group_starts)]
                .iter()
                .copied()));
            let loads = (items.iter().map(|item| (item.1, item.3)))
                .chain(groups.iter().map(|group| (group.1, group.3)));
            let mut sum = [0; 3];
            for (_, load) in loads.filter(|&(of, _)| of as usize == class) {
                for (sum, load) in sum.iter_mut().zip(load) {
                    *sum += load;
                }
            }
            assert_eq!([held.items, held.elements, held.products], sum);
            assert_eq!(held.count, counts[class]);
        }
        assert_eq!(geometry.classes.len(), counts.len());
    }
}

/// What: direct items listed out of address order give no cut.
#[test]
fn unordered_schedule_has_no_cut() {
    let (structure, transform) = fixtures().remove(0);
    let compile = |schedule: &TreeTransformParallelSchedule| {
        let (blocks, layouts) = (transform.blocks(), transform.layouts());
        let plan = transform.recoupling_plan();
        TreeTransformLaneGeometry::compile(&structure, blocks, schedule, layouts, plan).unwrap()
    };
    let mut schedule = transform.parallel_schedule().clone();
    assert!(compile(&schedule).is_some());
    schedule.singles.reverse();
    assert!(compile(&schedule).is_none());
}

/// What: for every lane count, the lanes' shares of the pieces are disjoint
/// and together cover the destination, also when lanes outnumber a piece's
/// strips.
#[test]
fn lane_shares_tile_the_destination() {
    for (structure, transform) in fixtures() {
        let geometry = transform
            .lane_geometry()
            .unwrap()
            .expect("a canonical destination");
        for lanes in LANES {
            let mut bounds = Vec::new();
            geometry.bounds(lanes, LaneCosts::ELEMENTS, &mut bounds);
            let bounds = &bounds;
            let mut shares = geometry
                .pieces()
                .iter()
                .flat_map(|piece| {
                    (0..lanes).map(move |lane| {
                        let strips = TreeTransformLaneGeometry::strips(piece, lane, bounds);
                        piece.start + piece.unit * strips.start
                            ..piece.start + piece.unit * strips.end
                    })
                })
                .filter(|share| !share.is_empty())
                .collect::<Vec<_>>();
            shares.sort_by_key(|share| (share.start, share.end));
            let mut next = 0;
            for share in shares {
                assert_eq!(share.start, next, "{lanes} lanes");
                next = share.end;
            }
            assert_eq!(next, structure.required_len(), "{lanes} lanes");
        }
    }
}

/// What: the index rows a lane writes of every destination block (its
/// share's strips times the block's rows per strip) address, by the block's
/// raw shape and strides, only elements inside that lane's share, and the
/// lanes' rows partition the block.
#[test]
fn block_rows_lie_in_their_lane_share() {
    for (structure, transform) in fixtures() {
        let geometry = transform.lane_geometry().unwrap().unwrap();
        for entry in destination_entries(&transform) {
            let offset = transform.layouts().entry(entry).offset as usize;
            let block = (0..structure.block_count())
                .map(|index| structure.block(index).unwrap())
                .find(|block| block.offset() == offset && block.element_count().unwrap() != 0);
            let Some(block) = block else {
                continue;
            };
            let address = |mut row: usize| {
                let mut at = block.offset();
                for (&extent, &stride) in block.shape().iter().zip(block.strides()) {
                    at += (row % extent) * stride;
                    row /= extent;
                }
                at
            };
            let piece = geometry.pieces()[geometry.piece_of(entry).unwrap()];
            let elements = block.element_count().unwrap();
            let per_strip = elements / piece.count;
            for lanes in LANES {
                let mut bounds = Vec::new();
                geometry.bounds(lanes, LaneCosts::ELEMENTS, &mut bounds);
                let mut owned = (0..lanes)
                    .map(|lane| {
                        (
                            TreeTransformLaneGeometry::strips(&piece, lane, &bounds),
                            lane,
                        )
                    })
                    .filter(|(strips, _)| !strips.is_empty())
                    .collect::<Vec<_>>();
                owned.sort_by_key(|(strips, _)| strips.start);
                let mut covered = 0;
                for (strips, lane) in owned {
                    let share = piece.start + piece.unit * strips.start
                        ..piece.start + piece.unit * strips.end;
                    let rows = per_strip * strips.start..per_strip * strips.end;
                    assert_eq!(rows.start, covered);
                    covered = rows.end;
                    for row in rows {
                        assert!(share.contains(&address(row)), "{lanes} lanes, lane {lane}");
                    }
                }
                assert_eq!(covered, elements);
            }
        }
    }
}

/// What: at every lane count, every piece's strips are written by exactly
/// one lane each; every piece of one class gets the same strips on the same
/// lanes; and no lane's direct elements exceed an equal part by more than
/// one strip of a class. The fixtures hold, at four lanes, a class split
/// over several lanes and a class written whole by one lane in one call.
#[test]
fn class_shares_cover_each_piece_once() {
    let mut mixed = false;
    for (_, transform) in fixtures() {
        let geometry = transform.lane_geometry().unwrap().unwrap();
        // Direct elements per strip of each class, and in all.
        let mut strip_weight = std::collections::HashMap::<u32, usize>::new();
        let mut total = 0;
        for entry in destination_entries(&transform) {
            let Some(piece) = geometry.piece_of(entry) else {
                continue;
            };
            let piece = geometry.pieces()[piece];
            let elements = transform.layouts().entry(entry).element_count;
            *strip_weight.entry(piece.class).or_default() += elements / piece.count;
            total += elements;
        }
        let heaviest_strip = strip_weight.values().copied().max().unwrap_or(0);
        for lanes in LANES {
            let mut bounds = Vec::new();
            geometry.bounds(lanes, LaneCosts::ELEMENTS, &mut bounds);
            let mut by_class = std::collections::HashMap::new();
            let mut loads = vec![0; lanes];
            for piece in geometry.pieces() {
                let strips = (0..lanes)
                    .map(|lane| TreeTransformLaneGeometry::strips(piece, lane, &bounds))
                    .collect::<Vec<_>>();
                let mut covered = vec![0u8; piece.count];
                for range in &strips {
                    for strip in range.clone() {
                        covered[strip] += 1;
                    }
                }
                assert!(covered.iter().all(|&n| n == 1), "{lanes} lanes");
                let first = by_class
                    .entry(piece.class)
                    .or_insert_with(|| strips.clone());
                assert_eq!(*first, strips, "{lanes} lanes, class {}", piece.class);
            }
            for (&class, strips) in &by_class {
                let weight = strip_weight.get(&class).copied().unwrap_or(0);
                for (lane, range) in strips.iter().enumerate() {
                    loads[lane] += weight * range.len();
                }
                if lanes == 4 {
                    let owners = strips.iter().filter(|range| !range.is_empty()).count();
                    mixed |= owners > 1
                        && by_class.values().any(|other| {
                            other.iter().filter(|range| !range.is_empty()).count() == 1
                        });
                }
            }
            for load in loads {
                assert!(load <= total / lanes + heaviest_strip, "{lanes} lanes");
            }
        }
    }
    assert!(mixed, "one call slices a class and keeps another whole");
}

/// What: when an item's fixed cost outweighs any class's share of the work,
/// every bound falls on a class edge, so no class is split.
#[test]
fn costly_items_keep_classes_whole() {
    for (structure, transform) in fixtures() {
        let geometry = transform.lane_geometry().unwrap().unwrap();
        let per_item = structure.required_len() as f64;
        for lanes in LANES {
            let mut bounds = Vec::new();
            geometry.bounds(
                lanes,
                LaneCosts {
                    item: per_item,
                    ..LaneCosts::ELEMENTS
                },
                &mut bounds,
            );
            assert!(bounds.iter().all(|bound| bound.strip == 0), "{lanes} lanes");
        }
    }
}

/// What: a destination that is not FusionTree-keyed has no lane cut, so it
/// replays at one lane.
#[test]
fn ordinal_destination_has_no_lane_cut() {
    let structure = BlockStructure::packed_column_major(2, [vec![2, 3], vec![3, 2]]).unwrap();
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[crate::TreeTransformBlockSpec::single(0, 0, 1.0)],
    )
    .unwrap();
    assert!(transform.lane_geometry().unwrap().is_none());
}

/// What: building a core's cut on first use leaves it equal to an identical
/// core whose cut was never built.
#[test]
fn built_cut_keeps_replay_equality() {
    let (_, built) = fixtures().remove(0);
    let (_, fresh) = fixtures().remove(0);
    assert!(built.lane_geometry().unwrap().is_some());
    assert_eq!(built, fresh);
}
