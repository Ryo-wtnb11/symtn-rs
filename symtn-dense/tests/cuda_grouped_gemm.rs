//! The grouped GEMM launch ([`cuda_grouped_gemm_launch`]) over every admitted
//! payload, against a double-precision Host product of the widened fixture:
//! ragged jobs (edge tiles, sums over several shared-memory panels, `k = 0`,
//! empty outputs), every operand op the core step uses, per-job coefficients,
//! `beta` 0 / 1 / complex, members, and the edge rules (`beta = 0` reads no
//! destination, `alpha = 0` reads no operand). A replay is bit-identical, and
//! every rejected launch leaves the destination untouched and launches
//! nothing.
//!
//! Run with `cargo test -p symtn-dense --no-default-features --features \
//! cuda,cpu-faer --test integration cuda_grouped_gemm:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use num_complex::{Complex32, Complex64};
use symtn_dense::{
    cuda_grouped_gemm_launch, cuda_transfer_stats, CudaDenseContext, CudaDenseStorage, CudaGemmJob,
    CudaGemmMembers, CudaGemmOperands, CudaGemmTable, CudaGemmTableHost, CudaRegionBeta,
    CudaScalar, DenseError, DenseGemmBatchJob, MatrixOp,
};

use crate::numerics::{self, Numeric};

trait Payload: CudaScalar + Numeric {
    fn narrow(value: Complex64) -> Self;
    /// The coefficient's bits in this payload's real lane.
    fn lane_bits(value: f64) -> u64;
}

impl Payload for f32 {
    fn narrow(value: Complex64) -> Self {
        value.re as f32
    }
    fn lane_bits(value: f64) -> u64 {
        u64::from((value as f32).to_bits())
    }
}

impl Payload for f64 {
    fn narrow(value: Complex64) -> Self {
        value.re
    }
    fn lane_bits(value: f64) -> u64 {
        value.to_bits()
    }
}

impl Payload for Complex32 {
    fn narrow(value: Complex64) -> Self {
        Complex32::new(value.re as f32, value.im as f32)
    }
    fn lane_bits(value: f64) -> u64 {
        u64::from((value as f32).to_bits())
    }
}

impl Payload for Complex64 {
    fn narrow(value: Complex64) -> Self {
        value
    }
    fn lane_bits(value: f64) -> u64 {
        value.to_bits()
    }
}

fn engine() -> symtn_dense::CudaEngine {
    symtn_dense::CudaEngine::open(symtn_dense::CudaDeviceId::from_ordinal(0)).unwrap()
}

/// `(m, k, n, coefficient)` of the fixture's jobs: one-element, edge tiles in
/// either direction, a sum over three 16-wide panels, an empty sum, empty
/// outputs, and non-unit coefficients (a fermionic sign and a scale).
const SHAPES: [(usize, usize, usize, f64); 9] = [
    (1, 1, 1, 1.0),
    (6, 6, 6, -1.0),
    (33, 17, 5, 1.0),
    (5, 40, 33, 0.5),
    (64, 33, 64, 1.0),
    (3, 0, 4, 1.0),
    (0, 5, 3, 1.0),
    (7, 2, 0, 1.0),
    (40, 1, 70, -1.0),
];

/// The fixture's jobs at disjoint packed offsets, with the per-member
/// lengths of the three operands.
fn fixture<D: Payload>() -> (Vec<CudaGemmJob>, [usize; 3]) {
    let mut offsets = [0usize; 3];
    let mut jobs = Vec::new();
    for &(rows, contracted, cols, coefficient) in &SHAPES {
        jobs.push(CudaGemmJob {
            job: DenseGemmBatchJob {
                lhs_offset: offsets[0],
                rhs_offset: offsets[1],
                dst_offset: offsets[2],
                rows,
                contracted,
                cols,
            },
            coefficient_bits: (coefficient != 1.0).then(|| D::lane_bits(coefficient)),
        });
        offsets[0] += rows * contracted + 1;
        offsets[1] += contracted * cols + 2;
        offsets[2] += rows * cols;
    }
    (jobs, offsets)
}

/// Deterministic dyadic-free values with both lanes populated.
fn values<D: Payload>(len: usize, salt: f64) -> Vec<D> {
    (0..len)
        .map(|i| {
            let x = i as f64 + salt;
            D::narrow(Complex64::new((0.37 * x).sin(), (0.71 * x).cos()))
        })
        .collect()
}

/// The double-precision oracle of one launch, on the widened payloads.
#[allow(clippy::too_many_arguments)]
fn oracle<D: Payload>(
    jobs: &[CudaGemmJob],
    ops: [MatrixOp; 2],
    members: usize,
    strides: [usize; 3],
    [lhs, rhs, dst]: [&[D]; 3],
    alpha: D,
    beta: D,
) -> Vec<Complex64> {
    let mut out: Vec<Complex64> = dst.iter().map(|v| v.wide()).collect();
    let (alpha, beta) = (alpha.wide(), beta.wide());
    let read =
        |data: &[D], op: MatrixOp, base: usize, rows: usize, cols: usize, i: usize, j: usize| {
            let value: Complex64 = match op {
                MatrixOp::Identity => data[base + i + j * rows],
                _ => data[base + j + i * cols],
            }
            .wide();
            if op == MatrixOp::Adjoint {
                value.conj()
            } else {
                value
            }
        };
    for member in 0..members {
        for CudaGemmJob {
            job,
            coefficient_bits,
        } in jobs
        {
            let (m, k, n) = (job.rows, job.contracted, job.cols);
            let coefficient = coefficient_bits.map_or(1.0, |bits| {
                if D::EPS > f64::EPSILON {
                    f64::from(f32::from_bits(bits as u32))
                } else {
                    f64::from_bits(bits)
                }
            });
            for j in 0..n {
                for i in 0..m {
                    let product: Complex64 = (0..k)
                        .map(|p| {
                            read(
                                lhs,
                                ops[0],
                                job.lhs_offset + member * strides[0],
                                m,
                                k,
                                i,
                                p,
                            ) * read(
                                rhs,
                                ops[1],
                                job.rhs_offset + member * strides[1],
                                k,
                                n,
                                p,
                                j,
                            )
                        })
                        .sum();
                    let at = job.dst_offset + member * strides[2] + i + j * m;
                    let old = if beta == Complex64::new(0.0, 0.0) {
                        Complex64::new(0.0, 0.0)
                    } else {
                        beta * out[at]
                    };
                    out[at] = alpha * coefficient * product + old;
                }
            }
        }
    }
    out
}

fn region_beta<D: CudaScalar>(beta: D) -> CudaRegionBeta<D> {
    if beta == D::ZERO {
        CudaRegionBeta::Overwrite
    } else if beta == D::ONE {
        CudaRegionBeta::Accumulate
    } else {
        CudaRegionBeta::Scale(beta)
    }
}

/// One launch of the fixture; returns the destination it wrote.
#[allow(clippy::too_many_arguments)]
fn launch<D: Payload>(
    ctx: &mut CudaDenseContext,
    table: &CudaGemmTable,
    members: usize,
    strides: [usize; 3],
    [lhs, rhs, dst]: [&[D]; 3],
    alpha: D,
    beta: D,
) -> Vec<D> {
    let lhs = CudaDenseStorage::upload(ctx, lhs).unwrap();
    let rhs = CudaDenseStorage::upload(ctx, rhs).unwrap();
    let mut out = CudaDenseStorage::upload(ctx, dst).unwrap();
    let before = cuda_transfer_stats().grouped_gemm_launches;
    cuda_grouped_gemm_launch::<D>(
        ctx,
        table,
        CudaGemmOperands {
            lhs: &lhs,
            rhs: &rhs,
            dst: &mut out,
            members: (members > 1).then_some(CudaGemmMembers {
                count: members,
                strides,
            }),
        },
        alpha,
        region_beta(beta),
    )
    .unwrap();
    assert_eq!(cuda_transfer_stats().grouped_gemm_launches - before, 1);
    out.download(ctx).unwrap()
}

fn matches_the_oracle<D: Payload>(ctx: &mut CudaDenseContext) {
    let (jobs, lens) = fixture::<D>();
    let terms = 40 + 1;
    let complex_beta = D::narrow(Complex64::new(0.3, -0.7));
    let complex_alpha = D::narrow(Complex64::new(-1.25, 0.5));
    for ops in [
        [MatrixOp::Identity, MatrixOp::Identity],
        [MatrixOp::Adjoint, MatrixOp::Identity],
        [MatrixOp::Identity, MatrixOp::Adjoint],
        [MatrixOp::Adjoint, MatrixOp::Adjoint],
    ] {
        let host = CudaGemmTableHost::build(ops, D::IS_COMPLEX, &jobs).unwrap();
        let table = CudaGemmTable::upload(ctx, &host).unwrap().unwrap();
        for (members, alpha, beta) in [
            (1, D::ONE, D::ZERO),
            (1, complex_alpha, D::ONE),
            (3, complex_alpha, complex_beta),
            (3, D::ONE, D::ZERO),
        ] {
            let strides = [lens[0] + 3, lens[1] + 5, lens[2] + 7];
            let len = |operand: usize| strides[operand] * members;
            let lhs = values::<D>(len(0), 1.0);
            let rhs = values::<D>(len(1), 2.0);
            // `beta = 0` must not read the destination: NaN everywhere.
            let dst = if beta == D::ZERO {
                vec![D::narrow(Complex64::new(f64::NAN, f64::NAN)); len(2)]
            } else {
                values::<D>(len(2), 3.0)
            };
            let got = launch(
                ctx,
                &table,
                members,
                strides,
                [&lhs, &rhs, &dst],
                alpha,
                beta,
            );
            let want = oracle(
                &jobs,
                ops,
                members,
                strides,
                [&lhs, &rhs, &dst],
                alpha,
                beta,
            );
            let written = written_positions(&jobs, members, strides);
            let scale = written
                .iter()
                .map(|&at| want[at].norm())
                .fold(0.0, f64::max);
            let bound = numerics::tolerance::<D>(terms, scale);
            for (at, (&got, &want_value)) in got.iter().zip(&want).enumerate() {
                let what = format!("{ops:?} B={members} alpha={alpha:?} beta={beta:?} [{at}]");
                if written.contains(&at) {
                    let error = (got.wide() - want_value).norm();
                    assert!(
                        error <= bound,
                        "{what}: {got:?} vs {want_value} ({error:e})"
                    );
                } else {
                    assert_eq!(
                        numerics::nan_folded_bits(got.wide().re),
                        numerics::nan_folded_bits(dst[at].wide().re),
                        "{what}: a position no job writes is untouched"
                    );
                }
            }
        }
    }
}

fn written_positions(
    jobs: &[CudaGemmJob],
    members: usize,
    strides: [usize; 3],
) -> std::collections::BTreeSet<usize> {
    let mut written = std::collections::BTreeSet::new();
    for member in 0..members {
        for CudaGemmJob { job, .. } in jobs {
            for e in 0..job.rows * job.cols {
                written.insert(job.dst_offset + member * strides[2] + e);
            }
        }
    }
    written
}

#[test]
#[ignore = "requires a real CUDA device"]
fn the_grouped_launch_matches_the_host_product_in_every_dtype_op_and_beta() {
    let mut engine = engine();
    let ctx = &mut CudaDenseContext::new(&mut engine).unwrap();
    matches_the_oracle::<f32>(ctx);
    matches_the_oracle::<f64>(ctx);
    matches_the_oracle::<Complex32>(ctx);
    matches_the_oracle::<Complex64>(ctx);
}

fn alpha_zero_reads_no_operand<D: Payload>(ctx: &mut CudaDenseContext) {
    let (jobs, lens) = fixture::<D>();
    let host = CudaGemmTableHost::build([MatrixOp::Identity; 2], D::IS_COMPLEX, &jobs).unwrap();
    let table = CudaGemmTable::upload(ctx, &host).unwrap().unwrap();
    let poison = D::narrow(Complex64::new(f64::INFINITY, f64::NAN));
    let lhs = vec![poison; lens[0]];
    let rhs = vec![poison; lens[1]];
    let dst = values::<D>(lens[2], 4.0);
    let two = D::narrow(Complex64::new(2.0, 0.0));
    for (beta, expected) in [(D::ZERO, 0.0), (two, 2.0)] {
        let got = launch(ctx, &table, 1, [0; 3], [&lhs, &rhs, &dst], D::ZERO, beta);
        for at in written_positions(&jobs, 1, [0; 3]) {
            let want = dst[at].wide() * expected;
            assert_eq!(
                got[at].wide(),
                want,
                "alpha = 0 writes beta·C exactly and reads no operand, at {at}"
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn alpha_zero_writes_beta_times_the_destination_without_reading_the_operands() {
    let mut engine = engine();
    let ctx = &mut CudaDenseContext::new(&mut engine).unwrap();
    alpha_zero_reads_no_operand::<f32>(ctx);
    alpha_zero_reads_no_operand::<f64>(ctx);
    alpha_zero_reads_no_operand::<Complex32>(ctx);
    alpha_zero_reads_no_operand::<Complex64>(ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_replay_of_one_table_is_bit_identical() {
    let mut engine = engine();
    let ctx = &mut CudaDenseContext::new(&mut engine).unwrap();
    let (jobs, lens) = fixture::<Complex64>();
    let ops = [MatrixOp::Adjoint, MatrixOp::Identity];
    let host = CudaGemmTableHost::build(ops, true, &jobs).unwrap();
    let table = CudaGemmTable::upload(ctx, &host).unwrap().unwrap();
    let strides = [lens[0], lens[1], lens[2]];
    let lhs = values::<Complex64>(3 * strides[0], 5.0);
    let rhs = values::<Complex64>(3 * strides[1], 6.0);
    let dst = values::<Complex64>(3 * strides[2], 7.0);
    let alpha = Complex64::new(0.75, -0.25);
    let beta = Complex64::new(-0.5, 0.125);
    let first = launch(ctx, &table, 3, strides, [&lhs, &rhs, &dst], alpha, beta);
    let second = launch(ctx, &table, 3, strides, [&lhs, &rhs, &dst], alpha, beta);
    let bits = |values: &[Complex64]| -> Vec<[u64; 2]> {
        values
            .iter()
            .map(|v| [v.re.to_bits(), v.im.to_bits()])
            .collect()
    };
    assert_eq!(bits(&first), bits(&second));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_rejected_launch_submits_nothing_and_leaves_the_destination() {
    let mut other = engine();
    let mut engine = engine();
    let ctx = &mut CudaDenseContext::new(&mut engine).unwrap();
    let (jobs, lens) = fixture::<f64>();
    let host = CudaGemmTableHost::build([MatrixOp::Identity; 2], false, &jobs).unwrap();
    let table = CudaGemmTable::upload(ctx, &host).unwrap().unwrap();
    let bounds = host.bounds();
    let lhs = CudaDenseStorage::upload(ctx, &values::<f64>(lens[0], 1.0)).unwrap();
    let short = CudaDenseStorage::upload(ctx, &values::<f64>(bounds.rhs - 1, 2.0)).unwrap();
    let rhs = CudaDenseStorage::upload(ctx, &values::<f64>(lens[1], 2.0)).unwrap();
    let initial = values::<f64>(2 * lens[2], 3.0);
    let mut dst = CudaDenseStorage::upload(ctx, &initial).unwrap();
    let foreign = {
        let other_ctx = CudaDenseContext::new(&mut other).unwrap();
        CudaDenseStorage::upload(&other_ctx, &values::<f64>(lens[0], 1.0)).unwrap()
    };
    let before = cuda_transfer_stats().grouped_gemm_launches;
    let mut attempt =
        |lhs: &CudaDenseStorage, rhs: &CudaDenseStorage, members: Option<CudaGemmMembers>| {
            cuda_grouped_gemm_launch::<f64>(
                ctx,
                &table,
                CudaGemmOperands {
                    lhs,
                    rhs,
                    dst: &mut dst,
                    members,
                },
                1.0,
                CudaRegionBeta::Overwrite,
            )
            .unwrap_err()
        };
    assert!(matches!(
        attempt(&lhs, &short, None),
        DenseError::OutOfBounds
    ));
    // Two members whose destinations overlap.
    let overlapping = Some(CudaGemmMembers {
        count: 2,
        strides: [0, 0, bounds.dst - 1],
    });
    assert!(matches!(
        attempt(&lhs, &rhs, overlapping),
        DenseError::OutOfBounds
    ));
    assert!(matches!(
        attempt(&foreign, &rhs, None),
        DenseError::Backend { .. }
    ));
    assert_eq!(cuda_transfer_stats().grouped_gemm_launches, before);
    assert_eq!(dst.download::<f64>(ctx).unwrap(), initial);
}
