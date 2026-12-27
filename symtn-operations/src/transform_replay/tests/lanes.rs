//! The lane-sliced replay of canonical destinations: every element written
//! exactly once at every lane count, the Singles split over every lane,
//! Singles and inactive blocks bit for bit the one-lane replay's, recoupling
//! groups equal to the per-block oracle within rounding, across symmetries,
//! ranks, an empty domain, a dimension-one outer leg and a restricted part,
//! and a warm lane
//! replay that allocates nothing on any thread.

use super::recording::*;
use super::*;
use crate::transform_structure::{LaneCosts, TreeTransformLaneGeometry};
use num_complex::Complex64;
use symtn_core::{
    FermionParityFusionRule, FermionParityIrrep, FusionProductSpace, FusionTreeHomSpace,
    MultiplicityFreeFusionRule, ProductFusionRule, SectorId, SectorLeg, U1FusionRule, U1Irrep,
};
use tenferro_cpu::CpuBatchStrategy;

const LANES: [usize; 5] = [1, 2, 3, 4, 8];

/// One canonical destination, a column-major source whose blocks hold the
/// destination axes permuted ([`rotated`], [`reversed`]) or, for a restricted
/// part, the canonical source of the parent destination's own structure, and
/// two transforms. In `real` and `conjugated` block `b` is a Single of
/// coefficient `0.75 + b / 8` unless `b % 4 == 3`, which is inactive. In
/// `grouped` the active blocks of one shape form recoupling groups of up to
/// three (a lone one stays a Single), so groups span coupled sectors.
pub(super) struct Case {
    name: &'static str,
    nout: usize,
    pub(super) dst: Arc<BlockStructure>,
    pub(super) src: Arc<BlockStructure>,
    real: TreeTransformStructure<f64>,
    conjugated: TreeTransformStructure<f64>,
    pub(super) grouped: [TreeTransformStructure<f64>; 2],
}

fn coefficient(block: usize) -> f64 {
    0.75 + block as f64 / 8.0
}

fn case<R: MultiplicityFreeFusionRule>(
    name: &'static str,
    rule: &R,
    codomain: Vec<SectorLeg>,
    domain: Vec<SectorLeg>,
) -> Case {
    let (nout, nin) = (codomain.len(), domain.len());
    let dst = FusionTreeHomSpace::new(
        FusionProductSpace::new(codomain),
        FusionProductSpace::new(domain),
    )
    .coupled_subblock_structure_from_leg_degeneracies(rule)
    .unwrap();
    case_of(name, nout, dst, rotated(nout + nin))
}

/// [`case`] on the source `dst` itself, each transform restricted to every
/// coupled sector but the middle one: a restricted part, with a group that
/// straddles a held and the dropped sector.
fn restricted_case<R: MultiplicityFreeFusionRule>(
    name: &'static str,
    rule: &R,
    codomain: Vec<SectorLeg>,
    domain: Vec<SectorLeg>,
) -> Case {
    let nout = codomain.len();
    let dst = FusionTreeHomSpace::new(
        FusionProductSpace::new(codomain),
        FusionProductSpace::new(domain),
    )
    .coupled_subblock_structure_from_leg_degeneracies(rule)
    .unwrap();
    let whole = case_of(name, nout, dst, None);
    let part = |transform| crate::transform_structure::without_middle_sector(transform, nout);
    let real = part(&whole.real);
    let grouped = [part(&whole.grouped[0]), part(&whole.grouped[1])];
    assert!(
        real.lane_geometry().unwrap().is_some(),
        "{name}: a restricted part has a lane cut"
    );
    assert!(
        grouped[0].blocks().iter().any(|block| matches!(
            *block,
            TreeTransformBlock::Multi { dst_count, src_count, .. } if dst_count < src_count
        )),
        "{name}: a group straddles a held and the dropped sector"
    );
    Case {
        name,
        nout,
        dst: Arc::clone(real.dst_structure()),
        src: Arc::clone(real.src_structure()),
        conjugated: part(&whole.conjugated),
        real,
        grouped,
    }
}

/// The source axes `(a + 1) % rank`.
fn rotated(rank: usize) -> Option<Vec<usize>> {
    Some((0..rank).map(|a| (a + 1) % rank).collect())
}

/// The source axes `rank - 1 - a`: no two axes of a block fuse.
fn reversed(rank: usize) -> Option<Vec<usize>> {
    Some((0..rank).rev().collect())
}

/// [`case`] of the destination `dst` of `nout` codomain legs on the source
/// axes `axes` or, without them, on the source `dst` itself.
fn case_of(
    name: &'static str,
    nout: usize,
    dst: Arc<BlockStructure>,
    axes: Option<Vec<usize>>,
) -> Case {
    let rank = dst.rank();
    let permuted = axes.is_some();
    let axes = axes.unwrap_or_else(|| (0..rank).collect());
    let src = if permuted {
        let shapes = (0..dst.block_count()).map(|b| {
            let shape = dst.block(b).unwrap().shape().to_vec();
            let mut rotated = vec![0; rank];
            for (a, &extent) in shape.iter().enumerate() {
                rotated[axes[a]] = extent;
            }
            rotated
        });
        Arc::new(BlockStructure::packed_column_major(rank, shapes).unwrap())
    } else {
        Arc::clone(&dst)
    };
    let active = (0..dst.block_count()).filter(|b| b % 4 != 3);
    let specs = active
        .clone()
        .map(|b| {
            TreeTransformBlockSpec::single(b, b, coefficient(b)).with_source_axes(axes.clone())
        })
        .collect::<Vec<_>>();
    let mut shapes = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
    for b in active {
        shapes
            .entry(dst.block(b).unwrap().shape().to_vec())
            .or_default()
            .push(b);
    }
    let grouped_specs = shapes
        .values()
        .flat_map(|blocks| blocks.chunks(3))
        .map(|group| {
            let k = group.len();
            if k == 1 {
                return TreeTransformBlockSpec::single(group[0], group[0], coefficient(group[0]));
            }
            let c = (0..k * k)
                .map(|at| coefficient(group[0]) + (at / k) as f64 / 3.0 - (at % k) as f64 / 5.0)
                .collect();
            TreeTransformBlockSpec::multi(group.to_vec(), group.to_vec(), c)
        })
        .map(|spec| spec.with_source_axes(axes.clone()))
        .collect::<Vec<_>>();
    let compile = |specs: &[TreeTransformBlockSpec<f64>], conjugate| {
        TreeTransformStructure::compile_structures_with_storage_conjugation(
            &dst, &src, specs, conjugate,
        )
        .unwrap()
    };
    let (real, conjugated) = (compile(&specs, false), compile(&specs, true));
    let grouped = [
        compile(&grouped_specs, false),
        compile(&grouped_specs, true),
    ];
    assert!(
        real.lane_geometry().unwrap().is_some(),
        "{name}: a canonical destination"
    );
    Case {
        name,
        nout,
        dst,
        src,
        real,
        conjugated,
        grouped,
    }
}

/// U(1), SU(2), U(1) × SU(2) and fZ2 ⊠ U(1) destinations of ranks 3 to 6
/// and one of rank 9 ([`rank_nine_case`]): one with an empty domain, one whose
/// outer domain leg has degeneracy one,
/// one whose two `1/2 ⊗ 1/2 ⊗ 1/2 → 1/2` trees form one group of several
/// tiles on this host, with a partial last one, and one of a rule with
/// fusion multiplicity two (`x ⊗ x → x`), whose vertex-labelled trees
/// form the groups; and a restricted part of the rank-3 U(1) one.
pub(super) fn cases() -> Vec<Case> {
    let u1 = |q: i32| SectorId::from(U1Irrep::new(q).unwrap());
    let su2 = SectorId::new;
    let u1_leg = |charges: core::ops::RangeInclusive<i32>, dim: usize| {
        SectorLeg::new(charges.map(|q| (u1(q), dim)), false)
    };
    let su2_leg = |spins: &[(usize, usize)]| {
        SectorLeg::new(spins.iter().map(|&(twice, dim)| (su2(twice), dim)), false)
    };
    let u1su2 = ProductFusionRule::new(U1FusionRule, crate::su2::su2_rule()).unwrap();
    let u1su2_leg = |pairs: &[(i32, usize, usize)], dual: bool| {
        SectorLeg::new(
            pairs
                .iter()
                .map(|&(q, twice, dim)| (u1su2.encode_component_ids(u1(q), su2(twice)), dim)),
            dual,
        )
    };
    let fz2u1 = ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap();
    let fz2u1_leg = |charges: core::ops::RangeInclusive<i32>, dim: usize, dual: bool| {
        SectorLeg::new(
            charges.map(|q| {
                let parity = if q.rem_euclid(2) == 1 {
                    FermionParityIrrep::ODD
                } else {
                    FermionParityIrrep::EVEN
                };
                (fz2u1.encode_component_ids(parity.into(), u1(q)), dim)
            }),
            dual,
        )
    };
    let su2_rule = crate::su2::su2_rule();
    vec![
        case(
            "U(1) rank 3",
            &U1FusionRule,
            vec![u1_leg(-1..=2, 3), u1_leg(0..=1, 1)],
            vec![u1_leg(-1..=3, 2)],
        ),
        case(
            "U(1) rank 5",
            &U1FusionRule,
            vec![u1_leg(-2..=2, 2), u1_leg(-1..=1, 1), u1_leg(-1..=1, 1)],
            vec![u1_leg(-2..=2, 3), u1_leg(-1..=1, 2)],
        ),
        case(
            "U(1) rank 4, one heavy column tree beside light ones",
            &U1FusionRule,
            vec![u1_leg(0..=1, 2), u1_leg(0..=1, 2)],
            vec![
                SectorLeg::new([(u1(0), 12), (u1(1), 1), (u1(2), 1)], false),
                SectorLeg::new([(u1(0), 2), (u1(1), 1)], false),
            ],
        ),
        case(
            "SU(2) rank 4",
            &su2_rule,
            vec![su2_leg(&[(0, 2), (1, 3), (2, 2)]), su2_leg(&[(1, 1)])],
            vec![
                su2_leg(&[(0, 3), (1, 2), (2, 2), (3, 1)]),
                su2_leg(&[(1, 1)]),
            ],
        ),
        case(
            "SU(2) empty domain",
            &su2_rule,
            vec![
                su2_leg(&[(0, 2), (2, 3)]),
                su2_leg(&[(1, 2)]),
                su2_leg(&[(1, 3)]),
            ],
            vec![],
        ),
        case(
            "U(1) x SU(2) rank 5, dimension-one outer leg",
            &u1su2,
            vec![
                u1su2_leg(&[(0, 0, 2), (1, 1, 3), (-1, 1, 2), (0, 2, 2)], false),
                u1su2_leg(&[(1, 1, 1), (-1, 1, 1)], false),
                u1su2_leg(&[(1, 1, 1), (-1, 1, 1)], false),
            ],
            vec![
                u1su2_leg(
                    &[(0, 0, 3), (1, 1, 2), (-1, 1, 2), (0, 2, 1), (2, 0, 2)],
                    false,
                ),
                u1su2_leg(&[(0, 0, 1), (0, 2, 1)], true),
            ],
        ),
        case(
            "SU(2) rank 4, one group of several tiles",
            &su2_rule,
            vec![su2_leg(&[(1, 7)]), su2_leg(&[(1, 11)]), su2_leg(&[(1, 13)])],
            // Enough columns that the group's f64 rows (1001 per column)
            // outgrow one tile of its four columns on this host.
            vec![su2_leg(&[(
                1,
                symtn_dense::LaneGemm::tile_bytes().div_ceil(4 * 8 * 1001) + 1,
            )])],
        ),
        case(
            "fZ2 x U(1) rank 6",
            &fz2u1,
            vec![
                fz2u1_leg(-2..=2, 2, false),
                fz2u1_leg(0..=1, 1, false),
                fz2u1_leg(-1..=1, 1, true),
            ],
            vec![
                fz2u1_leg(0..=1, 1, false),
                fz2u1_leg(-2..=2, 2, false),
                fz2u1_leg(-1..=0, 1, true),
            ],
        ),
        {
            let x = |dim| SectorLeg::new([(SectorId::new(1), dim)], false);
            let dst = FusionTreeHomSpace::new(
                FusionProductSpace::new([x(3), x(2)]),
                FusionProductSpace::new([x(2), x(4)]),
            )
            .coupled_subblock_structure_from_leg_degeneracies_generic(
                &generic_toy_fusion::ToyGenericRule::<0>,
            )
            .unwrap();
            case_of("fusion multiplicity two, rank 4", 2, dst, rotated(4))
        },
        restricted_case(
            "U(1) rank 3, restricted part",
            &U1FusionRule,
            vec![u1_leg(-1..=2, 3), u1_leg(0..=1, 1)],
            vec![u1_leg(-1..=3, 2)],
        ),
        rank_nine_case(),
    ]
}

/// Two U(1) blocks of nine axes of which no two fuse, above the inline fused
/// rank: eight of extent 2 and a last one long enough that the group of both
/// blocks outgrows one f64 tile of its four columns on this host.
fn rank_nine_case() -> Case {
    let leg = |charges: core::ops::RangeInclusive<i32>, dim: usize| {
        let sector = |q| SectorId::from(U1Irrep::new(q).unwrap());
        SectorLeg::new(charges.map(|q| (sector(q), dim)), false)
    };
    let last = symtn_dense::LaneGemm::tile_bytes().div_ceil(4 * 8 * 256) + 1;
    let dst = FusionTreeHomSpace::new(
        FusionProductSpace::new([leg(0..=1, 2), leg(0..=0, 2), leg(0..=0, 2), leg(0..=0, 2)]),
        FusionProductSpace::new([
            leg(0..=1, 2),
            leg(0..=0, 2),
            leg(0..=0, 2),
            leg(0..=0, 2),
            leg(0..=0, last),
        ]),
    )
    .coupled_subblock_structure_from_leg_degeneracies(&U1FusionRule)
    .unwrap();
    case_of("U(1) rank 9, no axes fuse", 4, dst, reversed(9))
}

#[path = "../../../../tests/support/generic_toy_fusion.rs"]
mod generic_toy_fusion;

/// Destination scales on every fifth block.
fn scales(case: &Case) -> Vec<(usize, f64)> {
    let mut scales = (0..case.dst.block_count())
        .filter(|b| b % 5 == 1)
        .map(|b| (case.dst.block(b).unwrap().offset(), 2.0 + b as f64))
        .collect::<Vec<_>>();
    scales.sort_by_key(|&(offset, _)| offset);
    scales
}

fn engine_of(lanes: usize) -> symtn_dense::CpuEngine {
    flat_engine(lanes, 1, CpuBatchStrategy::Outer)
}

/// The overwrite (with destination scales), the `beta = 0.5` accumulation
/// and the owned output of `transform` on `lanes` workers.
fn replays<D>(
    case: &Case,
    transform: &TreeTransformStructure<f64>,
    lanes: usize,
    source: &[D],
    initial: &[D],
    alpha: D,
    beta: D,
) -> [Vec<D>; 3]
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<f64> + ConjugateValue + From<f64>,
{
    let mut engine = engine_of(lanes);
    let mut overwritten = vec![D::from(f64::NAN); initial.len()];
    let mut accumulated = initial.to_vec();
    tree_transform_structure_overwrite_with_structural_recoupling_raw(
        &mut engine,
        &mut StridedHostKernelAdapter::default(),
        &mut DefaultDenseExecutor::new(),
        &mut TreeTransformWorkspace::default(),
        transform,
        &case.dst,
        &case.src,
        &mut overwritten,
        source,
        alpha,
        &scales(case),
    )
    .unwrap();
    tree_transform_structure_with_structural_recoupling_raw(
        &mut engine,
        &mut StridedHostKernelAdapter::default(),
        &mut DefaultDenseExecutor::new(),
        &mut TreeTransformWorkspace::default(),
        transform,
        &case.dst,
        &case.src,
        &mut accumulated,
        source,
        alpha,
        beta,
    )
    .unwrap();
    let owned = try_tree_transform_structure_overwrite_owned_raw(
        &mut engine,
        &mut DefaultDenseExecutor::new(),
        &mut TreeTransformWorkspace::default(),
        transform,
        &case.dst,
        &case.src,
        case.nout,
        source,
        alpha,
        None,
    )
    .unwrap()
    .expect("a canonical destination proves its overwrite");
    [overwritten, accumulated, owned]
}

/// What: at every lane count above one, f64 and storage-conjugated c64
/// replays of Singles and inactive blocks (an overwrite with destination
/// scales, a `beta = 0.5` accumulation, the owned output) are bit for bit the
/// one-lane replay's. The one-lane replay is the inline item loop, whose
/// values the dense-oracle tests of `threaded.rs` hold.
#[test]
fn lane_singles_equal_one_lane_bitwise() {
    for case in cases() {
        let (len, src_len) = (case.dst.required_len(), case.src.required_len());
        let source = (0..src_len)
            .map(|v| v as f64 * 0.37 - 5.0)
            .collect::<Vec<_>>();
        let initial = (0..len).map(|v| 1.0 - v as f64 * 0.11).collect::<Vec<_>>();
        let csource = source
            .iter()
            .map(|&v| Complex64::new(v, 0.25 * v - 1.0))
            .collect::<Vec<_>>();
        let cinitial = initial
            .iter()
            .map(|&v| Complex64::new(v, -v))
            .collect::<Vec<_>>();
        let (alpha, calpha) = (1.25, Complex64::new(1.25, 0.0));
        let real = |lanes| replays(&case, &case.real, lanes, &source, &initial, alpha, 0.5);
        let complex = |lanes| {
            replays(
                &case,
                &case.conjugated,
                lanes,
                &csource,
                &cinitial,
                calpha,
                Complex64::new(0.5, 0.0),
            )
        };
        let (one, cone) = (real(1), complex(1));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let cbits = |values: &[Complex64]| {
            values
                .iter()
                .map(|v| (v.re.to_bits(), v.im.to_bits()))
                .collect::<Vec<_>>()
        };
        for lanes in &LANES[1..] {
            for (mode, (got, want)) in real(*lanes).iter().zip(&one).enumerate() {
                assert_eq!(
                    bits(got),
                    bits(want),
                    "{} f64 mode {mode}, {lanes} lanes",
                    case.name
                );
            }
            for (mode, (got, want)) in complex(*lanes).iter().zip(&cone).enumerate() {
                assert_eq!(
                    cbits(got),
                    cbits(want),
                    "{} c64 mode {mode}, {lanes} lanes",
                    case.name
                );
            }
        }
    }
}

/// What: at every lane count, also where lanes outnumber a slab's columns
/// and on one-column (row-cut) trees, the replay writes every destination
/// element exactly once (Singles, inactive blocks and every group's
/// destinations), and the Singles are written by exactly the
/// lanes their classes' shares name. One fixture splits a class over several
/// lanes and writes another whole on one lane in the same call, and one
/// splits its Singles eight ways.
#[test]
fn lane_replay_writes_each_element_once() {
    let (runs, specs, _, _) = super::threaded::canonical_runs();
    let compiled = specs
        .iter()
        .map(|(dst, src, c)| {
            if dst.len() == 1 {
                TreeTransformBlockSpec::single(dst[0], src[0], c[0])
            } else {
                TreeTransformBlockSpec::multi(dst.clone(), src.clone(), c.clone())
            }
        })
        .collect::<Vec<_>>();
    let runs_transform =
        TreeTransformStructure::compile_structures(&runs, &runs, &compiled).unwrap();
    let cases = cases();
    let fixtures = cases
        .iter()
        .map(|case| (case.name, &case.real, &case.dst, &case.src))
        .chain(
            cases
                .iter()
                .map(|case| (case.name, &case.grouped[0], &case.dst, &case.src)),
        )
        .chain([("canonical runs", &runs_transform, &runs, &runs)]);
    let (mut mixed, mut eight) = (false, false);
    for (name, transform, dst, src) in fixtures {
        let geometry = transform.lane_geometry().unwrap().unwrap();
        let singles = transform
            .blocks()
            .iter()
            .filter_map(|block| match *block {
                TreeTransformBlock::Single { dst_layout, .. } => Some(dst_layout),
                TreeTransformBlock::Multi { .. } => None,
            })
            .collect::<Vec<_>>();
        let single_elements = singles
            .iter()
            .flat_map(|&entry| {
                let layout = transform.layouts().entry(entry);
                let offset = layout.offset as usize;
                let block = (0..dst.block_count())
                    .map(|b| dst.block(b).unwrap())
                    .find(|block| {
                        block.offset() == offset
                            && block.element_count().unwrap() == layout.element_count
                    })
                    .unwrap();
                addresses(block.offset(), block.shape(), block.strides())
            })
            .collect::<Vec<_>>();
        for lanes in LANES {
            let (_, marks) = recorded(&mut engine_of(lanes), transform, dst, src);
            assert!(
                marks.iter().all(|mark| mark.writes == 1),
                "{name}, {lanes} lanes"
            );
            // The forced width: the lanes, at most the cut's lane cap.
            let width = lanes.min(geometry.lane_cap());
            let mut bounds = Vec::new();
            geometry.bounds(width, LaneCosts::ELEMENTS, &mut bounds);
            let expected = (0..width)
                .filter(|&lane| {
                    singles
                        .iter()
                        .filter_map(|&entry| geometry.piece_of(entry))
                        .any(|piece| {
                            let piece = &geometry.pieces()[piece];
                            !TreeTransformLaneGeometry::strips(piece, lane, &bounds).is_empty()
                        })
                })
                .count();
            let mut workers = single_elements
                .iter()
                .filter_map(|&at| marks[at].worker)
                .collect::<Vec<_>>();
            workers.sort_unstable_by_key(|worker| format!("{worker:?}"));
            workers.dedup();
            assert_eq!(
                workers.len(),
                expected,
                "{name}, {lanes} lanes: Singles width"
            );
            // Per class, the lanes writing a part of it.
            let owners = |piece| {
                (0..width)
                    .filter(|&lane| {
                        !TreeTransformLaneGeometry::strips(piece, lane, &bounds).is_empty()
                    })
                    .count()
            };
            mixed |= geometry.pieces().iter().any(|piece| owners(piece) > 1)
                && geometry.pieces().iter().any(|piece| owners(piece) == 1);
            eight |= expected == 8;
        }
    }
    assert!(mixed, "a call slices one class and keeps another whole");
    assert!(eight, "a fixture splits its Singles eight ways");
}

/// `case` with the active blocks of its most common shape as one recoupling
/// group and the others Singles.
fn widest_group(case: &Case) -> TreeTransformStructure<f64> {
    let rank = case.dst.rank();
    let axes = (0..rank).map(|a| (a + 1) % rank).collect::<Vec<_>>();
    let mut shapes = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
    for b in (0..case.dst.block_count()).filter(|b| b % 4 != 3) {
        shapes
            .entry(case.dst.block(b).unwrap().shape().to_vec())
            .or_default()
            .push(b);
    }
    let widest = shapes.values().max_by_key(|blocks| blocks.len()).unwrap();
    let specs = shapes
        .values()
        .flat_map(|blocks| {
            if blocks == widest {
                let k = blocks.len();
                let c = (0..k * k).map(|at| coefficient(at % 7) - (at / k) as f64 / 9.0);
                vec![TreeTransformBlockSpec::multi(
                    blocks.clone(),
                    blocks.clone(),
                    c.collect(),
                )]
            } else {
                blocks
                    .iter()
                    .map(|&b| TreeTransformBlockSpec::single(b, b, coefficient(b)))
                    .collect()
            }
        })
        .map(|spec| spec.with_source_axes(axes.clone()))
        .collect::<Vec<_>>();
    TreeTransformStructure::compile_structures(&case.dst, &case.src, &specs).unwrap()
}

/// What: a warm overwrite through the lane fork (four lanes on a canonical
/// U(1) destination with recoupling groups, one of them of more than eight
/// destinations) allocates nothing on the caller or on the team's members:
/// the per-call piece table, the lanes' tile scratch (with the groups'
/// destination scales) and the tile products are the workspace's.
#[test]
fn warm_lane_replay_allocates_nothing() {
    let case = cases().swap_remove(1);
    let wide = widest_group(&case);
    assert!(wide.recoupling_plan().jobs().iter().any(|job| job.cols > 8));
    for transform in [&case.grouped[0], &wide] {
        assert!(!transform.recoupling_plan().is_empty());
        warm_lane_replay(&case, transform, 4);
    }
}

/// What: a warm replay whose lanes each take part of a Single of nine
/// unfusable axes, above the inline fused rank, allocates nothing.
#[test]
fn warm_lanes_of_a_rank_nine_single_allocate_nothing() {
    let case = rank_nine_case();
    assert_eq!(case.real.layouts().max_fused_rank(), 9);
    warm_lane_replay(&case, &case.real, 4);
}

/// What: a warm replay whose tiles each take part of the pack and scatter
/// roles of a group of nine unfusable axes allocates nothing, on one lane and
/// in a lane fork.
#[test]
fn warm_tiles_of_a_rank_nine_group_allocate_nothing() {
    let case = rank_nine_case();
    let group = &case.grouped[0];
    assert_eq!(group.layouts().max_fused_rank(), 9);
    let job = &group.recoupling_plan().jobs()[0];
    let bytes = job.rows * (job.contracted + job.cols) * core::mem::size_of::<f64>();
    assert!(bytes > symtn_dense::LaneGemm::tile_bytes());
    for lanes in [1, 4] {
        warm_lane_replay(&case, group, lanes);
    }
}

/// Asserts that an overwrite and an accumulation of `transform`, warm on
/// `lanes` lanes, allocate nothing on any thread.
fn warm_lane_replay(case: &Case, transform: &TreeTransformStructure<f64>, lanes: usize) {
    assert!(transform.lane_geometry().unwrap().unwrap().lane_cap() >= lanes);
    let source = (0..case.src.required_len())
        .map(|v| v as f64)
        .collect::<Vec<_>>();
    let mut engine = engine_of(lanes);
    let members = |engine: &mut symtn_dense::CpuEngine, set: fn()| {
        crate::host_pool::region(engine, crate::host_pool::HostPoolSite::Replay, |exec| {
            exec.broadcast(|_| set())
        })
        .unwrap()
        .unwrap()
    };
    for beta in [None, Some(0.5)] {
        let mut dst = vec![1.0; case.dst.required_len()];
        let mut kernels = StridedHostKernelAdapter::default();
        let mut dense = DefaultDenseExecutor::new();
        let mut workspace = TreeTransformWorkspace::default();
        let mut replay = |engine: &mut dyn Engine| {
            match beta {
                None => tree_transform_structure_overwrite_with_structural_recoupling_raw(
                    engine,
                    &mut kernels,
                    &mut dense,
                    &mut workspace,
                    transform,
                    &case.dst,
                    &case.src,
                    &mut dst,
                    &source,
                    1.0,
                    &[],
                ),
                Some(beta) => tree_transform_structure_with_structural_recoupling_raw(
                    engine,
                    &mut kernels,
                    &mut dense,
                    &mut workspace,
                    transform,
                    &case.dst,
                    &case.src,
                    &mut dst,
                    &source,
                    1.0,
                    beta,
                ),
            }
            .unwrap();
        };
        // The engine's movement constants are installed: one call warms it.
        replay(&mut engine);
        members(&mut engine, crate::counting_alloc::join);
        let ((), calls) = crate::counting_alloc::measure_joined(|| replay(&mut engine));
        members(&mut engine, crate::counting_alloc::leave);
        assert_eq!(calls, 0, "{}, {lanes} lanes, beta {beta:?}", case.name);
    }
}

/// What: under a forced `Inner` policy on four workers, a canonical
/// destination's recoupling products run on the caller's whole token, not
/// one slot: `Inner` gives each product the engine's threads.
#[test]
fn inner_policy_offers_products_every_worker() {
    let case = cases().swap_remove(1);
    let transform = &case.grouped[0];
    assert!(!transform.recoupling_plan().is_empty());
    let source = vec![1.0; case.src.required_len()];
    let mut dst = vec![f64::NAN; case.dst.required_len()];
    super::super::lanes::product_budget::take();
    tree_transform_structure_overwrite_with_structural_recoupling_raw(
        &mut flat_engine(4, 1, CpuBatchStrategy::Inner),
        &mut StridedHostKernelAdapter::default(),
        &mut DefaultDenseExecutor::new(),
        &mut TreeTransformWorkspace::default(),
        transform,
        &case.dst,
        &case.src,
        &mut dst,
        &source,
        1.0,
        &[],
    )
    .unwrap();
    assert!(super::super::lanes::product_budget::take() > 1);
}

/// The per-block oracle's overwrite (`beta = None`) or accumulation of
/// `transform`: per block, a strided pack, scalar recoupling and a scatter.
fn oracle<D>(
    case: &Case,
    transform: &TreeTransformStructure<f64>,
    source: &[D],
    initial: &[D],
    alpha: D,
    beta: Option<D>,
) -> Vec<D>
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<f64> + ConjugateValue + From<f64>,
{
    let mut out = initial.to_vec();
    let (exec, kernels, workspace) = (
        crate::host_pool::Exec::serial(),
        &mut StridedHostKernelAdapter::default(),
        &mut TreeTransformWorkspace::default(),
    );
    match beta {
        Some(beta) => tree_transform_structure_with_strided_kernel_raw(
            exec, kernels, workspace, transform, &case.dst, &case.src, &mut out, source, alpha,
            beta,
        ),
        None => tree_transform_structure_overwrite_with_strided_kernel_raw(
            exec, kernels, workspace, transform, &case.dst, &case.src, &mut out, source, alpha,
        ),
    }
    .unwrap();
    out
}

/// `values` with every scaled block of `case` (see [`scales`]) times its
/// scale.
fn scaled<D: Copy + core::ops::Mul<Output = D> + From<f64>>(
    case: &Case,
    mut values: Vec<D>,
) -> Vec<D> {
    for (offset, scale) in scales(case) {
        let block = (0..case.dst.block_count())
            .map(|b| case.dst.block(b).unwrap())
            .find(|block| block.offset() == offset)
            .unwrap();
        for at in addresses(offset, block.shape(), block.strides()) {
            values[at] = values[at] * D::from(scale);
        }
    }
    values
}

/// What: at every lane count, f64 and storage-conjugated c64 replays with
/// recoupling groups (an overwrite with destination scales, a `beta = 0.5`
/// accumulation, the owned output) equal the per-block oracle within dtype
/// rounding, across U(1), SU(2), U(1) x SU(2) and fZ2 x U(1) destinations of
/// ranks 3 to 9 (the empty-domain one has no two blocks of one shape, so
/// only Singles). One fixture's group spans several tiles, ends in a partial
/// one, and is split over several lanes.
#[test]
fn lane_groups_match_the_block_oracle() {
    let close = |got: &[f64], want: &[f64]| {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs().max(1.0))
    };
    let cclose = |got: &[Complex64], want: &[Complex64]| {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(a, b)| (a - b).norm() <= 1e-12 * b.norm().max(1.0))
    };
    let mut tiled = false;
    for case in cases() {
        let [real, complex] = &case.grouped;
        // A group of more rows than one f64 tile of its `k + n` columns.
        tiled |= real.recoupling_plan().jobs().iter().any(|job| {
            job.rows * (job.contracted + job.cols) * core::mem::size_of::<f64>()
                > symtn_dense::LaneGemm::tile_bytes()
        });
        let (len, src_len) = (case.dst.required_len(), case.src.required_len());
        let source = (0..src_len)
            .map(|v| v as f64 * 0.37 - 5.0)
            .collect::<Vec<_>>();
        let initial = (0..len).map(|v| 1.0 - v as f64 * 0.11).collect::<Vec<_>>();
        let csource = source
            .iter()
            .map(|&v| Complex64::new(v, 0.25 * v - 1.0))
            .collect::<Vec<_>>();
        let cinitial = initial
            .iter()
            .map(|&v| Complex64::new(v, -v))
            .collect::<Vec<_>>();
        let (alpha, calpha, chalf) = (1.25, Complex64::new(1.25, 0.0), Complex64::new(0.5, 0.0));
        let want = oracle(&case, real, &source, &initial, alpha, None);
        let want = [
            scaled(&case, want.clone()),
            oracle(&case, real, &source, &initial, alpha, Some(0.5)),
            want,
        ];
        let cwant = oracle(&case, complex, &csource, &cinitial, calpha, None);
        let cwant = [
            scaled(&case, cwant.clone()),
            oracle(&case, complex, &csource, &cinitial, calpha, Some(chalf)),
            cwant,
        ];
        for lanes in LANES {
            let got = replays(&case, real, lanes, &source, &initial, alpha, 0.5);
            for (mode, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    close(got, want),
                    "{} f64 mode {mode}, {lanes} lanes",
                    case.name
                );
            }
            let got = replays(&case, complex, lanes, &csource, &cinitial, calpha, chalf);
            for (mode, (got, want)) in got.iter().zip(&cwant).enumerate() {
                assert!(
                    cclose(got, want),
                    "{} c64 mode {mode}, {lanes} lanes",
                    case.name
                );
            }
        }
    }
    assert!(tiled, "a group spans several tiles");
}
