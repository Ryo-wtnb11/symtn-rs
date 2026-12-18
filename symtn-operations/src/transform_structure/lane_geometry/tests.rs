use super::*;
use crate::TreeTransformStructure;
use symtn_core::{FusionProductSpace, FusionTreeHomSpace, SectorLeg, U1FusionRule, U1Irrep};

/// A U(1) leg of charges `charges`, each of degeneracy `dim`.
fn leg(charges: core::ops::RangeInclusive<i32>, dim: usize) -> SectorLeg {
    SectorLeg::new(charges.map(|q| (U1Irrep::new(q).unwrap(), dim)), false)
}

/// The canonical U(1) structures of the cut's three shapes, and the
/// transform of each onto itself in which every third block is inactive and
/// the others are Singles:
/// - several row trees per coupled matrix, columns of two legs;
/// - an empty domain: every column tree has one column (row cuts);
/// - a domain whose outer leg has degeneracy one per charge.
fn fixtures() -> Vec<(Arc<BlockStructure>, TreeTransformStructure<f64>)> {
    [
        (
            vec![leg(0..=1, 2), leg(0..=1, 3)],
            vec![leg(0..=2, 2), leg(0..=1, 3)],
        ),
        (vec![leg(0..=1, 2), leg(-1..=1, 3), leg(0..=1, 1)], vec![]),
        (
            vec![leg(0..=2, 3), leg(0..=1, 2)],
            vec![leg(0..=2, 2), leg(0..=2, 1)],
        ),
    ]
    .into_iter()
    .map(|(codomain, domain)| {
        let structure = FusionTreeHomSpace::new(
            FusionProductSpace::new(codomain),
            FusionProductSpace::new(domain),
        )
        .coupled_subblock_structure_from_leg_degeneracies(&U1FusionRule)
        .unwrap();
        let specs = (0..structure.block_count())
            .filter(|block| block % 3 != 2)
            .map(|block| crate::TreeTransformBlockSpec::single(block, block, 1.0))
            .collect::<Vec<_>>();
        let transform =
            TreeTransformStructure::compile_structures(&structure, &structure, &specs).unwrap();
        (structure, transform)
    })
    .collect()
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
            let mut shares = geometry
                .pieces()
                .iter()
                .flat_map(|piece| {
                    (0..lanes).map(move |lane| {
                        let strips = piece.strips(lane, lanes);
                        piece.start + piece.unit * strips.start
                            ..piece.start + piece.unit * strips.end
                    })
                })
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
                let mut covered = 0;
                for lane in 0..lanes {
                    let strips = piece.strips(lane, lanes);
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

/// What: a destination that is not FusionTree-keyed has no lane cut, so its
/// replay stays on the hull-run split.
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
