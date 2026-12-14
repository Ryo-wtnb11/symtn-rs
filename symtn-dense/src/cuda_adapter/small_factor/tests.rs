//! The small QR kernel against the QR contract, on ragged tables in every
//! payload dtype: `Q·R = A`, `QᴴQ = I`, `R` upper trapezoidal with a real
//! non-negative diagonal (for a full-rank block these fix the factors
//! uniquely, so they are the Host's positive-diagonal QR), hand-computed
//! columns, graded columns, the device's shared-memory limit, and bitwise
//! replay.

use num_complex::{Complex32, Complex64};

use super::*;
use crate::cuda_small_factor_table::CudaSmallFactorJob;
use crate::factor_gauge::GaugeScalar;

trait Lane: CudaScalar + GaugeScalar + std::fmt::Debug {}
impl Lane for f32 {}
impl Lane for f64 {}
impl Lane for Complex32 {}
impl Lane for Complex64 {}

fn epsilon<D: Lane>() -> f64 {
    if std::mem::size_of::<<D as TenferroScalar>::Real>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

fn engine() -> tenferro_gpu::cuda::CudaEngine {
    tenferro_gpu::cuda::CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0)).unwrap()
}

/// A deterministic entry in [-1, 1) (imaginary part too when complex).
fn entry(seed: &mut u64) -> Complex64 {
    let mut next = || {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    Complex64::new(next(), next())
}

/// One block of a test table: its column-major entries and shape.
struct Block {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

fn random(rows: usize, cols: usize, scale: f64, seed: u64) -> Block {
    let mut seed = seed;
    let data = (0..rows * cols).map(|_| entry(&mut seed) * scale).collect();
    Block { rows, cols, data }
}

/// The QR factors of `blocks` from one launch, packed back to back: `(Q, R)`
/// per block, widened.
type Factors = Vec<(Vec<Complex64>, Vec<Complex64>)>;

/// Solves `blocks` in one launch with the jobs listed in `job_order` (every
/// block once), and checks its counts: one launch, the table's one upload,
/// no download and no solver call.
fn solve<D: Lane>(ctx: &mut CudaDenseContext, blocks: &[Block], job_order: &[usize]) -> Factors {
    let (mut src, mut q_len, mut r_len) = (Vec::new(), 0, 0);
    let mut jobs = Vec::new();
    for block in blocks {
        let k = block.rows.min(block.cols);
        jobs.push(CudaSmallFactorJob {
            src_offset: src.len(),
            rows: block.rows,
            cols: block.cols,
            left_offset: q_len,
            right_offset: r_len,
            diagonal_offset: 0,
        });
        src.extend(block.data.iter().map(|&value| D::narrow(value)));
        q_len += block.rows * k;
        r_len += k * block.cols;
    }
    let listed: Vec<_> = job_order.iter().map(|&job| jobs[job]).collect();
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let host = CudaSmallFactorTableHost::build(
        CudaSmallFactorOp::Qr,
        &listed,
        std::mem::size_of::<D>(),
        std::mem::size_of::<<D as TenferroScalar>::Real>(),
        limit,
    )
    .unwrap();
    let source = CudaDenseStorage::upload::<D>(ctx, &src).unwrap();
    let mut q = CudaDenseStorage::zeros::<D>(ctx, q_len).unwrap();
    let mut r = CudaDenseStorage::zeros::<D>(ctx, r_len).unwrap();

    let before = cuda_transfer_stats();
    let table = CudaSmallFactorTable::upload(ctx, &host).unwrap().unwrap();
    cuda_small_qr_launch::<D>(ctx, &table, &source, &mut q, &mut r).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(
        (
            after.small_factor_launches - before.small_factor_launches,
            after.h2d_calls - before.h2d_calls,
            after.d2h_calls - before.d2h_calls,
            after.solver_calls - before.solver_calls,
        ),
        (1, 1, 0, 0)
    );

    let (q, r) = (q.download::<D>(ctx).unwrap(), r.download::<D>(ctx).unwrap());
    jobs.iter()
        .map(|job| {
            let k = job.rows.min(job.cols);
            let widen = |values: &[D]| values.iter().map(|value| value.widen()).collect();
            (
                widen(&q[job.left_offset..][..job.rows * k]),
                widen(&r[job.right_offset..][..k * job.cols]),
            )
        })
        .collect()
}

/// `Q·R = A` to `1e3·ε·‖A‖`, `QᴴQ = I` to `1e3·ε`, `R` upper trapezoidal
/// with a real non-negative diagonal; `A` is the block as the device saw it
/// (narrowed to `D`).
fn assert_qr<D: Lane>(block: &Block, (q, r): &(Vec<Complex64>, Vec<Complex64>)) {
    let (m, n) = (block.rows, block.cols);
    let k = m.min(n);
    let what = format!("{:?} {m}x{n}", D::DTYPE);
    let a: Vec<Complex64> = block.data.iter().map(|&x| D::narrow(x).widen()).collect();
    // ‖A‖_F, scaled so entries near 1e±300 do not overflow it.
    let largest = a.iter().map(|x| x.norm()).fold(0.0, f64::max);
    let norm = largest
        * a.iter()
            .map(|x| (x / largest.max(f64::MIN_POSITIVE)).norm_sqr())
            .sum::<f64>()
            .sqrt();
    let tol = 1e3 * epsilon::<D>();
    for col in 0..n {
        for row in 0..m {
            let product: Complex64 = (0..k).map(|l| q[row + m * l] * r[l + k * col]).sum();
            assert!(
                (product - a[row + m * col]).norm() <= tol * norm.max(f64::MIN_POSITIVE),
                "{what}: (QR - A)[{row},{col}] = {}",
                (product - a[row + m * col]).norm()
            );
        }
    }
    for i in 0..k {
        for j in 0..k {
            let gram: Complex64 = (0..m)
                .map(|row| q[row + m * i].conj() * q[row + m * j])
                .sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (gram - expected).norm() <= tol,
                "{what}: (QᴴQ - I)[{i},{j}] = {gram}"
            );
        }
    }
    for col in 0..n {
        for row in col + 1..k {
            assert_eq!(
                r[row + k * col],
                Complex64::new(0.0, 0.0),
                "{what}: R below the diagonal"
            );
        }
        if col < k {
            let diagonal = r[col + k * col];
            assert!(
                diagonal.im == 0.0 && diagonal.re >= 0.0,
                "{what}: R[{col},{col}] = {diagonal}"
            );
        }
    }
}

fn hand_computed<D: Lane>(ctx: &mut CudaDenseContext) {
    let real = |values: &[f64]| values.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    let blocks = [
        Block {
            rows: 2,
            cols: 1,
            data: real(&[3.0, 4.0]),
        },
        Block {
            rows: 2,
            cols: 1,
            data: real(&[-3.0, 4.0]),
        },
    ];
    let factors = solve::<D>(ctx, &blocks, &[0, 1]);
    let tol = 1e1 * epsilon::<D>();
    for ((q, r), expected_q) in factors.iter().zip([[0.6, 0.8], [-0.6, 0.8]]) {
        assert!(
            (r[0] - 5.0).norm() <= 5.0 * tol,
            "{:?}: R = {r:?}",
            D::DTYPE
        );
        for (value, expected) in q.iter().zip(expected_q) {
            assert!(
                (value - expected).norm() <= tol,
                "{:?}: Q = {q:?}",
                D::DTYPE
            );
        }
    }
}

/// Tall, square and wide blocks, the extreme shapes, rank-deficient blocks
/// (duplicated and zero columns, a zero block), blocks whose entries need
/// the power-of-two prescaling, and one at the device's shared-memory limit,
/// all in one ragged launch.
fn every_shape<D: Lane>(ctx: &mut CudaDenseContext) {
    let (tiny, huge) = if epsilon::<D>() > 1e-10 {
        (1e-30, 1e30)
    } else {
        (1e-300, 1e300)
    };
    let mut blocks = vec![
        random(7, 3, 1.0, 1),
        random(5, 5, 1.0, 2),
        random(3, 8, 1.0, 3),
        random(1, 1, 1.0, 4),
        random(1, 6, 1.0, 5),
        random(9, 1, 1.0, 6),
        random(300, 2, 1.0, 7),
        random(6, 4, tiny, 8),
        random(4, 6, huge, 9),
        Block {
            rows: 3,
            cols: 4,
            data: vec![Complex64::new(0.0, 0.0); 12],
        },
    ];
    // Columns 1 and 3 repeat column 0, column 2 is zero.
    let mut deficient = random(6, 5, 1.0, 10);
    for row in 0..6 {
        deficient.data[row + 6 * 2] = Complex64::new(0.0, 0.0);
        deficient.data[row + 6] = deficient.data[row];
        deficient.data[row + 6 * 3] = deficient.data[row];
    }
    blocks.push(deficient);
    // Graded columns: entries whose squares underflow next to an O(1) entry
    // of another column, which the block-wide scale leaves as they are; the
    // complex ones put a tiny imaginary part on the diagonal entry.
    let c = Complex64::new;
    let (g, gi, gt) = if epsilon::<D>() > 1e-10 {
        (1e-21, 1e-23, 1e-30)
    } else {
        (1e-161, 1e-170, 1e-200)
    };
    blocks.push(Block {
        rows: 2,
        cols: 2,
        data: vec![c(0.0, 0.0), c(g, 0.0), c(1.0, 0.0), c(0.0, 0.0)],
    });
    blocks.push(Block {
        rows: 2,
        cols: 2,
        data: vec![c(0.0, gi), c(gt, 0.0), c(1.0, 0.0), c(0.0, 0.0)],
    });
    let mut graded = random(5, 4, 1.0, 12);
    for row in 0..5 {
        graded.data[row] *= g;
        graded.data[row + 5 * 2] *= gt;
    }
    blocks.push(graded);
    // The largest square block the device's limit admits.
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let side = (1..)
        .take_while(|&n| {
            CudaSmallFactorOp::Qr
                .footprint(
                    n,
                    n,
                    std::mem::size_of::<D>(),
                    std::mem::size_of::<<D as TenferroScalar>::Real>(),
                )
                .is_some_and(|bytes| bytes <= limit)
        })
        .last()
        .unwrap();
    blocks.push(random(side, side, 1.0, 11));
    let order: Vec<usize> = (0..blocks.len()).collect();
    for (block, factors) in blocks.iter().zip(solve::<D>(ctx, &blocks, &order)) {
        assert_qr::<D>(block, &factors);
    }
}

/// The same table twice, and the same jobs listed in reverse, give the same
/// bits. The blocks come in pairs of equal footprint (4×6 and 6×4, 3×8 and
/// 8×3), which the launch order keeps in listed order, so the reversed list
/// runs each job of a pair on the other's CTA.
fn replays_bitwise<D: Lane>(ctx: &mut CudaDenseContext) {
    let blocks: Vec<Block> = [(4, 6), (6, 4), (3, 8), (8, 3)]
        .iter()
        .enumerate()
        .map(|(seed, &(m, n))| random(m, n, 1.0, 20 + seed as u64))
        .collect();
    let bits = |factors: Factors| -> Vec<Vec<u64>> {
        factors
            .into_iter()
            .map(|(q, r)| {
                q.iter()
                    .chain(&r)
                    .flat_map(|x| [x.re.to_bits(), x.im.to_bits()])
                    .collect()
            })
            .collect()
    };
    let first = bits(solve::<D>(ctx, &blocks, &[0, 1, 2, 3]));
    assert_eq!(
        bits(solve::<D>(ctx, &blocks, &[0, 1, 2, 3])),
        first,
        "{:?}",
        D::DTYPE
    );
    assert_eq!(
        bits(solve::<D>(ctx, &blocks, &[3, 2, 1, 0])),
        first,
        "{:?}",
        D::DTYPE
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn hand_computed_columns_take_a_positive_diagonal() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    hand_computed::<f32>(&mut ctx);
    hand_computed::<f64>(&mut ctx);
    hand_computed::<Complex32>(&mut ctx);
    hand_computed::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_payload_and_shape_meets_the_qr_contract() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    every_shape::<f32>(&mut ctx);
    every_shape::<f64>(&mut ctx);
    every_shape::<Complex32>(&mut ctx);
    every_shape::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_replay_and_a_permuted_launch_order_are_bitwise_equal() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    replays_bitwise::<f64>(&mut ctx);
    replays_bitwise::<Complex32>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn operands_shorter_than_the_table_are_refused_before_the_launch() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    let job = CudaSmallFactorJob {
        src_offset: 0,
        rows: 3,
        cols: 2,
        left_offset: 0,
        right_offset: 0,
        diagonal_offset: 0,
    };
    let host =
        CudaSmallFactorTableHost::build(CudaSmallFactorOp::Qr, &[job], 8, 8, 1 << 16).unwrap();
    let table = CudaSmallFactorTable::upload(&ctx, &host).unwrap().unwrap();
    let source = CudaDenseStorage::upload::<f64>(&ctx, &[1.0; 6]).unwrap();
    let mut q = CudaDenseStorage::zeros::<f64>(&mut ctx, 5).unwrap();
    let mut r = CudaDenseStorage::zeros::<f64>(&mut ctx, 4).unwrap();
    let before = cuda_transfer_stats().small_factor_launches;
    assert!(matches!(
        cuda_small_qr_launch::<f64>(&mut ctx, &table, &source, &mut q, &mut r),
        Err(DenseError::OutOfBounds)
    ));
    assert_eq!(cuda_transfer_stats().small_factor_launches, before);
}

/// The device's machine-profile entry replaces the built-in prices of the
/// payload it holds; the others keep the built-in ones.
#[test]
#[ignore = "requires a real CUDA device"]
fn profile_entry_prices_split() {
    let mut engine = engine();
    let fitted = CudaSmallFactorCosts {
        launch_ns: 1.5,
        ctas_per_sm: 7,
        ..CudaSmallFactorCosts::SM80_SVD[1]
    };
    let key = device_key(&mut CudaDenseContext::new(&mut engine).unwrap()).unwrap();
    let mut profile = machine_profile::MachineProfile::default();
    profile.insert(machine_profile::Entry {
        table: machine_profile::SMALL_FACTOR_TABLES[2].to_string(),
        model: machine_profile::SMALL_FACTOR_MODELS[2],
        key: key
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
        values: vec![(
            "f64".to_string(),
            machine_profile::small_factor_value(&fitted),
        )],
    });
    machine_profile::set_machine_profile(&mut engine, Some(profile));
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    assert_eq!(
        cuda_small_factor_costs::<f64>(&mut ctx, CudaSmallFactorOp::Svd),
        fitted
    );
    assert_eq!(
        cuda_small_factor_costs::<f32>(&mut ctx, CudaSmallFactorOp::Svd),
        CudaSmallFactorCosts::SM80_SVD[0]
    );
}
