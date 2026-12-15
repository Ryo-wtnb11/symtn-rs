//! A core plan restricted to the two parts of a compacted payload: each
//! part's replay, reassembled, equals the per-sector contraction written
//! out here, and a part refuses an operand side that lacks a region it
//! reads.
//!
//! Fixture: Z4, one codomain and one domain leg per tensor, so each coupled
//! sector is one matrix: destination sectors 0..3 of shapes 1x2, 2x1, 3x2,
//! 2x3; the contracted leg lacks sector 3, whose destination is inactive.
//! Group 0 holds destination sectors {0, 3}, group 1 {1, 2}.

use num_complex::Complex64;
use symtn_core::{CoupledSectorRegion, FusionProductSpace, FusionTreeHomSpace, SectorLeg};
use symtn_core::{ZNFusionRule, ZNIrrep};

use super::*;
use crate::ConjugateValue;

const ROWS: [usize; 4] = [1, 2, 3, 2];
const CONTRACTED: [usize; 3] = [2, 3, 1];
const COLS: [usize; 4] = [2, 1, 2, 3];
/// Per-sector job coefficients: the two values interleave, so the scaled
/// parent's coefficient grouping leaves its jobs out of destination order.
const KAPPA: [f64; 3] = [2.0, -1.0, 2.0];

fn group_of(sector: usize) -> usize {
    usize::from(sector == 1 || sector == 2)
}

fn sector(index: usize) -> SectorId {
    SectorId::from(ZNIrrep::new(index as i64, 4).unwrap())
}

fn leg(degeneracies: &[usize]) -> SectorLeg {
    SectorLeg::new(
        degeneracies
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d > 0)
            .map(|(index, &d)| (sector(index), d)),
        false,
    )
}

/// `codomain ← domain` with one coupled matrix per shared sector.
fn space(codomain: &[usize], domain: &[usize]) -> Arc<BlockStructure> {
    let shapes = (0..codomain.len().min(domain.len()))
        .filter(|&s| codomain[s] > 0 && domain[s] > 0)
        .map(|s| vec![codomain[s], domain[s]])
        .collect::<Vec<_>>();
    FusionTreeHomSpace::new(
        FusionProductSpace::new([leg(codomain)]),
        FusionProductSpace::new([leg(domain)]),
    )
    .coupled_subblock_structure(&ZNFusionRule::new(4).unwrap(), 1, shapes)
    .unwrap()
}

fn regions(structure: &BlockStructure) -> Arc<[CoupledSectorRegion]> {
    structure.coupled_sector_regions(1).unwrap().unwrap()
}

struct Fixture {
    dst: Arc<BlockStructure>,
    lhs: Arc<BlockStructure>,
    rhs: Arc<BlockStructure>,
    adjoint: bool,
    scaled: bool,
    plan: FusionBlockContractPlan<f64>,
}

/// The canonical plan; `adjoint` stores the lhs as `contracted ← rows` and
/// reads it as its adjoint, `scaled` gives the jobs [`KAPPA`].
fn fixture(adjoint: bool, scaled: bool) -> Fixture {
    let dst = space(&ROWS, &COLS);
    let lhs = if adjoint {
        space(&CONTRACTED, &ROWS)
    } else {
        space(&ROWS, &CONTRACTED)
    };
    let rhs = space(&CONTRACTED, &COLS);
    let op = if adjoint {
        MatrixOp::Adjoint
    } else {
        MatrixOp::Identity
    };
    let plan =
        FusionBlockContractPlan::try_from_canonical_coupled_regions_with_ops_and_alpha_generic(
            &dst,
            1,
            &lhs,
            1,
            &rhs,
            1,
            op,
            MatrixOp::Identity,
            |coupled| {
                let index = (0..3).find(|&s| sector(s) == coupled).unwrap();
                Ok(if scaled { KAPPA[index] } else { 1.0 })
            },
        )
        .unwrap()
        .unwrap();
    Fixture {
        dst,
        lhs,
        rhs,
        adjoint,
        scaled,
        plan,
    }
}

/// A side's region starts and length: compacted over the regions `keep`
/// selects (by region index).
fn side(
    regions: &[CoupledSectorRegion],
    keep: impl Fn(usize) -> bool,
) -> (Vec<Option<usize>>, usize) {
    let mut len = 0;
    let starts = regions
        .iter()
        .enumerate()
        .map(|(index, region)| {
            keep(index).then(|| {
                len += region.range().len();
                len - region.range().len()
            })
        })
        .collect();
    (starts, len)
}

fn gather<D: Copy>(
    data: &[D],
    regions: &[CoupledSectorRegion],
    starts: &[Option<usize>],
    len: usize,
    fill: D,
) -> Vec<D> {
    let mut out = vec![fill; len];
    for (region, start) in regions.iter().zip(starts) {
        if let Some(start) = start {
            out[*start..*start + region.range().len()].copy_from_slice(&data[region.range()]);
        }
    }
    out
}

trait Scalar:
    DenseBlockScalar + RecouplingCoefficientAction<f64> + ConjugateValue + std::fmt::Debug
{
    fn int(re: i32, im: i32) -> Self;
    fn nan() -> Self;
}

impl Scalar for f64 {
    fn int(re: i32, _: i32) -> Self {
        f64::from(re)
    }
    fn nan() -> Self {
        f64::NAN
    }
}

impl Scalar for Complex64 {
    fn int(re: i32, im: i32) -> Self {
        Complex64::new(f64::from(re), f64::from(im))
    }
    fn nan() -> Self {
        Complex64::new(f64::NAN, f64::NAN)
    }
}

fn payload<D: Scalar>(len: usize, salt: i32) -> Vec<D> {
    (0..len as i32)
        .map(|i| D::int((i * 3 + salt) % 5 - 2, (i + salt) % 3 - 1))
        .collect()
}

/// Column-major GEMM with the identity and adjoint operand ops; `beta = 0`
/// never reads the destination.
struct OpGemm;

impl<D: Scalar> Rank2Gemm<D> for OpGemm {
    fn matmul_rank2_batch_axpby_into(
        &mut self,
        _engine: &mut dyn Engine,
        dst: &mut [D],
        lhs: &[D],
        rhs: &[D],
        jobs: &[Rank2GemmBatchJob],
        _runs: &[usize],
        [lhs_op, rhs_op]: [MatrixOp; 2],
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError> {
        for job in jobs {
            let (m, k, n) = (job.rows, job.contracted, job.cols);
            let l = |r: usize, c: usize| match lhs_op {
                MatrixOp::Identity => lhs[job.lhs_offset + r + c * m],
                _ => lhs[job.lhs_offset + c + r * k].maybe_conj(true),
            };
            let r_ = |r: usize, c: usize| match rhs_op {
                MatrixOp::Identity => rhs[job.rhs_offset + r + c * k],
                _ => rhs[job.rhs_offset + c + r * n].maybe_conj(true),
            };
            for col in 0..n {
                for row in 0..m {
                    let sum = (0..k).fold(D::zero(), |acc, x| acc + l(row, x) * r_(x, col));
                    let at = &mut dst[job.dst_offset + row + col * m];
                    *at = if beta == D::zero() {
                        alpha * sum
                    } else {
                        alpha * sum + beta * *at
                    };
                }
            }
        }
        Ok(())
    }
}

/// How a part's destination starts.
#[derive(Clone, Copy, Debug)]
enum Mode {
    Owned,
    Zeroed,
    Axpby,
}

const ALPHA: (i32, i32) = (3, 1);
const BETA: (i32, i32) = (2, -1);

/// The per-sector contraction written out over whole buffers:
/// `dst_c = α·κ_c·op(L_c)·R_c + β·dst_c` on sectors 0..3, `β·dst_c` on the
/// inactive sector 3 (zero for an owned or zeroed destination).
fn oracle<D: Scalar>(fx: &Fixture, mode: Mode, lhs: &[D], rhs: &[D], dst: &[D]) -> Vec<D> {
    let (dst_regions, lhs_regions, rhs_regions) =
        (regions(&fx.dst), regions(&fx.lhs), regions(&fx.rhs));
    let alpha = D::int(ALPHA.0, ALPHA.1);
    let beta = match mode {
        Mode::Axpby => D::int(BETA.0, BETA.1),
        _ => D::zero(),
    };
    let mut out: Vec<D> = dst.iter().map(|&value| beta * value).collect();
    for s in 0..3 {
        let (m, k, n) = (ROWS[s], CONTRACTED[s], COLS[s]);
        let (d0, l0, r0) = (
            dst_regions[s].range().start,
            lhs_regions[s].range().start,
            rhs_regions[s].range().start,
        );
        let kappa = D::int(if fx.scaled { KAPPA[s] as i32 } else { 1 }, 0);
        for col in 0..n {
            for row in 0..m {
                let mut sum = D::zero();
                for x in 0..k {
                    let l = if fx.adjoint {
                        lhs[l0 + x + row * k].maybe_conj(true)
                    } else {
                        lhs[l0 + row + x * m]
                    };
                    sum = sum + l * rhs[r0 + x + col * k];
                }
                let at = d0 + row + col * m;
                out[at] = alpha * kappa * sum + out[at];
            }
        }
    }
    out
}

/// Every group's restriction replayed into its own part and reassembled.
/// `view`: each operand side is exactly the regions the group reads,
/// compacted; otherwise the whole operand buffer, whose other regions are
/// never read.
fn partitioned<D: Scalar>(
    fx: &Fixture,
    mode: Mode,
    view: bool,
    lhs: &[D],
    rhs: &[D],
    dst: &[D],
) -> Vec<D> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let (dst_regions, lhs_regions, rhs_regions) =
        (regions(&fx.dst), regions(&fx.lhs), regions(&fx.rhs));
    let alpha = D::int(ALPHA.0, ALPHA.1);
    let mut out = vec![D::nan(); dst.len()];
    for group in 0..2 {
        let (dst_starts, dst_len) = side(&dst_regions, |s| group_of(s) == group);
        let operand = |regions: &[CoupledSectorRegion], data: &[D]| {
            let (starts, len) = side(regions, |s| !view || group_of(s) == group);
            let buffer = gather(data, regions, &starts, len, D::nan());
            (starts, len, buffer)
        };
        let (lhs_starts, lhs_len, lhs_part) = operand(&lhs_regions, lhs);
        let (rhs_starts, rhs_len, rhs_part) = operand(&rhs_regions, rhs);
        let part = fx
            .plan
            .restrict(
                &fx.plan
                    .job_regions(&dst_regions, &lhs_regions, &rhs_regions)
                    .unwrap(),
                (&dst_regions, &dst_starts, dst_len),
                (&lhs_regions, &lhs_starts, lhs_len),
                (&rhs_regions, &rhs_starts, rhs_len),
            )
            .unwrap();
        let mut kernels = crate::StridedHostKernelAdapter::default();
        let workspace = &mut FusionBlockContractWorkspace::default();
        let structures = (&fx.dst, &fx.lhs, &fx.rhs);
        let written = match mode {
            Mode::Owned => part
                .execute_owned(
                    engine,
                    &mut OpGemm,
                    workspace,
                    structures.0,
                    structures.1,
                    &lhs_part,
                    structures.2,
                    &rhs_part,
                    alpha,
                )
                .unwrap(),
            Mode::Zeroed => {
                let mut buffer = vec![D::zero(); dst_len];
                part.execute_raw_zeroed(
                    engine,
                    &mut kernels,
                    &mut OpGemm,
                    workspace,
                    structures.0,
                    &mut buffer,
                    structures.1,
                    &lhs_part,
                    structures.2,
                    &rhs_part,
                    alpha,
                )
                .unwrap();
                buffer
            }
            Mode::Axpby => {
                let mut buffer = gather(dst, &dst_regions, &dst_starts, dst_len, D::nan());
                part.execute_raw(
                    engine,
                    &mut kernels,
                    &mut OpGemm,
                    workspace,
                    structures.0,
                    &mut buffer,
                    structures.1,
                    &lhs_part,
                    structures.2,
                    &rhs_part,
                    alpha,
                    D::int(BETA.0, BETA.1),
                )
                .unwrap();
                buffer
            }
        };
        for (region, start) in dst_regions.iter().zip(&dst_starts) {
            if let Some(start) = start {
                out[region.range()]
                    .copy_from_slice(&written[*start..*start + region.range().len()]);
            }
        }
    }
    out
}

/// The view-side restrictions of the scaled fixture: offsets, shapes,
/// coefficients and inactive ranges, written out. Group 1 receives its jobs
/// out of destination order from the coefficient-grouped parent.
#[test]
fn part_jobs() {
    let fx = fixture(false, true);
    let (dst_regions, lhs_regions, rhs_regions) =
        (regions(&fx.dst), regions(&fx.lhs), regions(&fx.rhs));
    let job = |dst_offset, lhs_offset, rhs_offset, rows, contracted, cols| Rank2GemmBatchJob {
        dst_offset,
        lhs_offset,
        rhs_offset,
        rows,
        contracted,
        cols,
    };
    let inactive = |offset, len| FusionScaleBlockLayout {
        block: FusionStridedBlockLayout {
            shape: vec![len],
            strides: vec![1],
            offset,
        },
    };
    let expected = [
        (vec![job(0, 0, 0, 1, 2, 2)], vec![2.0], vec![inactive(2, 6)]),
        (
            vec![job(0, 0, 0, 2, 3, 1), job(2, 6, 3, 3, 1, 2)],
            vec![-1.0, 2.0],
            vec![],
        ),
    ];
    for (group, (jobs, alphas, inactive)) in expected.into_iter().enumerate() {
        let keep = |s| group_of(s) == group;
        let (d, dl) = side(&dst_regions, keep);
        let (l, ll) = side(&lhs_regions, keep);
        let (r, rl) = side(&rhs_regions, keep);
        let part = fx
            .plan
            .restrict(
                &fx.plan
                    .job_regions(&dst_regions, &lhs_regions, &rhs_regions)
                    .unwrap(),
                (&dst_regions, &d, dl),
                (&lhs_regions, &l, ll),
                (&rhs_regions, &r, rl),
            )
            .unwrap();
        assert_eq!(part.direct_batch(), jobs, "group {group}");
        assert_eq!(part.direct_batch_alphas(), alphas, "group {group}");
        assert_eq!(
            part.inactive_destination_regions(),
            inactive,
            "group {group}"
        );
    }
}

fn check_partitioned<D: Scalar>() {
    for adjoint in [false, true] {
        for scaled in [false, true] {
            let fx = fixture(adjoint, scaled);
            let lhs = payload::<D>(fx.lhs.required_len().unwrap(), 1);
            let rhs = payload::<D>(fx.rhs.required_len().unwrap(), 2);
            let dst_len = fx.dst.required_len().unwrap();
            for mode in [Mode::Owned, Mode::Zeroed, Mode::Axpby] {
                let dst = match mode {
                    Mode::Axpby => payload::<D>(dst_len, 3),
                    _ => vec![D::zero(); dst_len],
                };
                let expected = oracle(&fx, mode, &lhs, &rhs, &dst);
                for view in [false, true] {
                    let found = partitioned(&fx, mode, view, &lhs, &rhs, &dst);
                    assert_eq!(
                        found, expected,
                        "adjoint {adjoint}, scaled {scaled}, {mode:?}, view {view}"
                    );
                }
            }
        }
    }
}

/// Reassembled parts equal the per-sector oracle over {owned, zeroed,
/// axpby} × {identity, adjoint lhs} × {unit, per-job coefficients} ×
/// {whole operand buffer, compacted view}; real and complex payloads are
/// small integers, so equality is exact.
#[test]
fn partitioned_core() {
    check_partitioned::<f64>();
    check_partitioned::<Complex64>();
}

/// The inactive sector held by group 0, poisoned with NaN: assigned `+0.0`
/// at `β = 0` without being read, `β·dst` at `β ≠ 0`, and `+0.0` in an
/// owned part.
#[test]
fn inactive_part() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let fx = fixture(false, false);
    let (dst_regions, lhs_regions, rhs_regions) =
        (regions(&fx.dst), regions(&fx.lhs), regions(&fx.rhs));
    let keep = |s| group_of(s) == 0;
    let (d, dl) = side(&dst_regions, keep);
    let (l, ll) = side(&lhs_regions, keep);
    let (r, rl) = side(&rhs_regions, keep);
    let part = fx
        .plan
        .restrict(
            &fx.plan
                .job_regions(&dst_regions, &lhs_regions, &rhs_regions)
                .unwrap(),
            (&dst_regions, &d, dl),
            (&lhs_regions, &l, ll),
            (&rhs_regions, &r, rl),
        )
        .unwrap();
    let inactive = d[3].unwrap()..dl;
    let (lhs, rhs) = (vec![1.0; ll], vec![1.0; rl]);
    let mut kernels = crate::StridedHostKernelAdapter::default();
    let workspace = &mut FusionBlockContractWorkspace::default();
    for (beta, held, want) in [(0.0, f64::NAN, 0.0_f64), (2.0, 1.5, 3.0)] {
        let mut buffer = vec![held; dl];
        part.execute_raw(
            engine,
            &mut kernels,
            &mut OpGemm,
            workspace,
            &fx.dst,
            &mut buffer,
            &fx.lhs,
            &lhs,
            &fx.rhs,
            &rhs,
            1.0,
            beta,
        )
        .unwrap();
        assert!(
            buffer[inactive.clone()]
                .iter()
                .all(|v| v.to_bits() == want.to_bits()),
            "beta {beta}"
        );
    }
    let owned = part
        .execute_owned(
            engine,
            &mut OpGemm,
            workspace,
            &fx.dst,
            &fx.lhs,
            &lhs,
            &fx.rhs,
            &rhs,
            1.0,
        )
        .unwrap();
    assert!(owned[inactive].iter().all(|v| v.to_bits() == 0));
}

/// A kept job whose lhs region its side does not hold is `Internal`.
#[test]
fn foreign_operand() {
    let fx = fixture(false, false);
    let (dst_regions, lhs_regions, rhs_regions) =
        (regions(&fx.dst), regions(&fx.lhs), regions(&fx.rhs));
    let (d, dl) = side(&dst_regions, |s| group_of(s) == 1);
    let (l, ll) = side(&lhs_regions, |s| s == 1);
    let (r, rl) = side(&rhs_regions, |s| group_of(s) == 1);
    let error = fx
        .plan
        .restrict(
            &fx.plan
                .job_regions(&dst_regions, &lhs_regions, &rhs_regions)
                .unwrap(),
            (&dst_regions, &d, dl),
            (&lhs_regions, &l, ll),
            (&rhs_regions, &r, rl),
        )
        .unwrap_err();
    assert!(
        matches!(error, OperationError::Internal { .. }),
        "{error:?}"
    );
}

/// A destination side whose region table is not the plan's (here the
/// rhs's, from another structure) is `Internal`: a job range is not one of
/// its regions.
#[test]
fn not_a_region() {
    let fx = fixture(false, false);
    let (lhs_regions, rhs_regions) = (regions(&fx.lhs), regions(&fx.rhs));
    let error = fx
        .plan
        .job_regions(&rhs_regions, &lhs_regions, &rhs_regions)
        .unwrap_err();
    assert!(
        matches!(error, OperationError::Internal { .. }),
        "{error:?}"
    );
}
