//! The lane-sliced direct replay of canonical destinations: every element
//! written exactly once at every lane count, the Singles split over every
//! lane, Singles and inactive blocks bit for bit the one-lane replay's,
//! across symmetries, ranks, an empty domain and a dimension-one outer leg,
//! and a warm lane replay that allocates nothing on the caller.

use super::recording::*;
use super::*;
use crate::transform_structure::TreeTransformLaneGeometry;
use num_complex::Complex64;
use symtn_core::{
    FermionParityFusionRule, FermionParityIrrep, FusionProductSpace, FusionTreeHomSpace,
    MultiplicityFreeFusionRule, ProductFusionRule, SectorId, SectorLeg, U1FusionRule, U1Irrep,
};
use tenferro_cpu::CpuBatchStrategy;

const LANES: [usize; 5] = [1, 2, 3, 4, 8];

/// One canonical destination, a column-major source whose blocks hold the
/// destination axes rotated by one (`source_axes[a] = (a + 1) % rank`), and
/// the transform: block `b` a Single of coefficient `0.75 + b / 8` unless
/// `b % 4 == 3`, which is inactive.
struct Case {
    name: &'static str,
    nout: usize,
    dst: Arc<BlockStructure>,
    src: Arc<BlockStructure>,
    real: TreeTransformStructure<f64>,
    conjugated: TreeTransformStructure<f64>,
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
    let nout = codomain.len();
    let dst = FusionTreeHomSpace::new(
        FusionProductSpace::new(codomain),
        FusionProductSpace::new(domain),
    )
    .coupled_subblock_structure_from_leg_degeneracies(rule)
    .unwrap();
    let rank = dst.rank();
    let axes = (0..rank).map(|a| (a + 1) % rank).collect::<Vec<_>>();
    let shapes = (0..dst.block_count()).map(|b| {
        let shape = dst.block(b).unwrap().shape().to_vec();
        let mut rotated = vec![0; rank];
        for (a, &extent) in shape.iter().enumerate() {
            rotated[axes[a]] = extent;
        }
        rotated
    });
    let src = Arc::new(BlockStructure::packed_column_major(rank, shapes).unwrap());
    let specs = (0..dst.block_count())
        .filter(|b| b % 4 != 3)
        .map(|b| {
            TreeTransformBlockSpec::single(b, b, coefficient(b)).with_source_axes(axes.clone())
        })
        .collect::<Vec<_>>();
    let compile = |conjugate| {
        TreeTransformStructure::compile_structures_with_storage_conjugation(
            &dst, &src, &specs, conjugate,
        )
        .unwrap()
    };
    let (real, conjugated) = (compile(false), compile(true));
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
    }
}

/// U(1), SU(2), U(1) × SU(2) and fZ2 ⊠ U(1) destinations of ranks 3 to 6:
/// one with an empty domain, one whose outer domain leg has degeneracy one.
fn cases() -> Vec<Case> {
    let u1 = |q: i32| SectorId::from(U1Irrep::new(q).unwrap());
    let su2 = SectorId::new;
    let u1_leg = |charges: core::ops::RangeInclusive<i32>, dim: usize| {
        SectorLeg::new(charges.map(|q| (u1(q), dim)), false)
    };
    let su2_leg = |spins: &[(usize, usize)]| {
        SectorLeg::new(spins.iter().map(|&(twice, dim)| (su2(twice), dim)), false)
    };
    let u1su2 = ProductFusionRule::<U1FusionRule, _>::try_new(U1FusionRule, crate::su2::su2_rule())
        .unwrap();
    let u1su2_leg = |pairs: &[(i32, usize, usize)], dual: bool| {
        SectorLeg::new(
            pairs
                .iter()
                .map(|&(q, twice, dim)| (u1su2.encode_component_ids(u1(q), su2(twice)), dim)),
            dual,
        )
    };
    let fz2u1 = ProductFusionRule::<FermionParityFusionRule, U1FusionRule>::try_new(
        FermionParityFusionRule::new(),
        U1FusionRule,
    )
    .unwrap();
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
    ]
}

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
/// element exactly once (Singles, inactive blocks and, on the canonical
/// runs fixture, Multi scatters), and the Singles are written by exactly the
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
            geometry.bounds(width, 0.0, 1.0, &mut bounds);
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

/// What: a warm overwrite through the lane fork (four lanes on a canonical
/// U(1) destination) allocates nothing on the caller: the per-call piece
/// table reuses the workspace's allocation.
#[test]
fn warm_lane_replay_allocates_nothing() {
    let case = cases().swap_remove(1);
    let lanes = 4;
    assert!(case.real.lane_geometry().unwrap().unwrap().lane_cap() >= lanes);
    let source = (0..case.src.required_len())
        .map(|v| v as f64)
        .collect::<Vec<_>>();
    let mut dst = vec![f64::NAN; case.dst.required_len()];
    let mut kernels = StridedHostKernelAdapter::default();
    let mut dense = DefaultDenseExecutor::new();
    let mut workspace = TreeTransformWorkspace::default();
    let mut engine = engine_of(lanes);
    let mut replay = |engine: &mut dyn Engine| {
        tree_transform_structure_overwrite_with_structural_recoupling_raw(
            engine,
            &mut kernels,
            &mut dense,
            &mut workspace,
            &case.real,
            &case.dst,
            &case.src,
            &mut dst,
            &source,
            1.0,
            &[],
        )
        .unwrap();
    };
    // The engine's movement constants are installed: one call warms it.
    replay(&mut engine);
    let ((), allocations) = crate::counting_alloc::measure(|| replay(&mut engine));
    assert_eq!(allocations.calls, 0);
}
