//! The small EIGH kernel against the Hermitian eigendecomposition contract,
//! on ragged tables in every payload dtype: hand-computed eigenpairs, the
//! reconstruction bound of its stopping rule, orthonormality, ascending
//! eigenvalues, the values form's bits, the Host gauge on every eigenvector, the device's
//! shared-memory limit, bitwise replay under a permuted launch order, and
//! the sweep cap's status.

use num_complex::{Complex32, Complex64};

use super::*;
use crate::cuda_small_factor_table::{CudaSmallFactorJob, STATUS_CONVERGED, STATUS_SWEEP_CAP};
use crate::factor_gauge::first_largest;

use super::tests::{epsilon, phase, values_only, Lane};
use crate::tests::cuda_engine as engine;

/// One `n×n` block, column-major; only its lower triangle is read.
#[derive(Clone)]
struct Block {
    n: usize,
    data: Vec<Complex64>,
}

/// The block the kernel decomposes: the lower triangle mirrored, the
/// diagonal real, narrowed to `D`.
fn hermitian<D: Lane>(block: &Block) -> Vec<Complex64> {
    let n = block.n;
    let at = |i: usize, j: usize| D::narrow(block.data[i + n * j]).widen();
    let mut a = vec![Complex64::new(0.0, 0.0); n * n];
    for j in 0..n {
        for i in j..n {
            let x = at(i, j);
            a[i + n * j] = if i == j { Complex64::new(x.re, 0.0) } else { x };
            a[j + n * i] = a[i + n * j].conj();
        }
    }
    a
}

/// A deterministic Hermitian block with entries in [-scale, scale).
fn random(n: usize, scale: f64, seed: u64) -> Block {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let data = (0..n * n)
        .map(|_| Complex64::new(next(), next()) * scale)
        .collect();
    Block { n, data }
}

/// `diag(values)` rotated by a product of Givens rotations over `D`: a
/// Hermitian block with the given spectrum.
fn with_spectrum<D: Lane>(values: &[f64]) -> Block {
    let n = values.len();
    let mut a: Vec<Complex64> = (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            Complex64::new(if i == j { values[i] } else { 0.0 }, 0.0)
        })
        .collect();
    for (p, q) in (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))) {
        let angle = 0.3 + 0.1 * (p + 2 * q) as f64;
        let (c, s) = (
            angle.cos(),
            Complex64::from_polar(angle.sin(), phase::<D>() * q as f64),
        );
        // A ← G A Gᴴ with G the rotation in the (p, q) plane.
        for j in 0..n {
            let (x, y) = (a[p + n * j], a[q + n * j]);
            a[p + n * j] = x * c - s.conj() * y;
            a[q + n * j] = s * x + y * c;
        }
        for i in 0..n {
            let (x, y) = (a[i + n * p], a[i + n * q]);
            a[i + n * p] = x * c - s * y;
            a[i + n * q] = s.conj() * x + y * c;
        }
    }
    Block { n, data: a }
}

/// Per block, the eigenvectors `V` and the eigenvalues from the diagonal of
/// `d`, widened; and the status words.
type Solved = (Vec<(Vec<Complex64>, Vec<f64>)>, Vec<i64>);

/// Solves `blocks` in one launch, the jobs listed in `job_order`, with an
/// optional sweep cap; checks the counts: one launch, the table's one
/// upload, the statuses' one download, no solver call.
fn solve<D: Lane>(
    ctx: &mut CudaDenseContext,
    blocks: &[Block],
    job_order: &[usize],
    max_sweeps: Option<u8>,
) -> Solved {
    let (mut src, mut len) = (Vec::new(), 0);
    let mut jobs = Vec::new();
    for block in blocks {
        jobs.push(CudaSmallFactorJob {
            src_offset: src.len(),
            rows: block.n,
            cols: block.n,
            left_offset: len,
            right_offset: 0,
            diagonal_offset: len,
        });
        src.extend(block.data.iter().map(|&value| D::narrow(value)));
        len += block.n * block.n;
    }
    let listed: Vec<_> = job_order.iter().map(|&job| jobs[job]).collect();
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let mut host = CudaSmallFactorTableHost::build(
        CudaSmallFactorOp::Eigh(CudaEighForm::Full),
        &listed,
        std::mem::size_of::<D>(),
        std::mem::size_of::<<D as TenferroScalar>::Real>(),
        limit,
    )
    .unwrap();
    if let Some(sweeps) = max_sweeps {
        host.set_max_sweeps(sweeps);
    }
    let source = CudaDenseStorage::upload::<D>(ctx, &src).unwrap();
    let mut v = CudaDenseStorage::zeros::<D>(ctx, len).unwrap();
    let mut d = CudaDenseStorage::zeros::<<D as TenferroScalar>::Real>(ctx, len).unwrap();

    let before = cuda_transfer_stats();
    let table = CudaSmallFactorTable::upload(ctx, &host).unwrap().unwrap();
    cuda_small_eigh_launch::<D>(ctx, &table, &source, Some(&mut v), &mut d).unwrap();
    let listed_statuses = cuda_small_factor_statuses(ctx, &table).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(
        (
            after.small_factor_launches - before.small_factor_launches,
            after.h2d_calls - before.h2d_calls,
            after.d2h_calls - before.d2h_calls,
            after.solver_calls - before.solver_calls,
        ),
        (1, 1, 1, 0)
    );
    // Statuses in block order.
    let mut statuses = vec![0; blocks.len()];
    for (&block, &status) in job_order.iter().zip(&listed_statuses) {
        statuses[block] = status;
    }
    let v = v.download::<D>(ctx).unwrap();
    let d = d.download::<<D as TenferroScalar>::Real>(ctx).unwrap();
    let solved = jobs
        .iter()
        .map(|job| {
            let n = job.rows;
            let vectors = v[job.left_offset..][..n * n]
                .iter()
                .map(|x| x.widen())
                .collect();
            let values = (0..n)
                .map(|j| d[job.diagonal_offset + j * (n + 1)].into())
                .collect();
            (vectors, values)
        })
        .collect();
    (solved, statuses)
}

/// Per block, its eigenvalues and status from the values form.
fn values<D: Lane>(
    ctx: &mut CudaDenseContext,
    blocks: &[Block],
    max_sweeps: Option<u8>,
) -> Vec<(Vec<f64>, i64)> {
    let shapes: Vec<_> = blocks.iter().map(|block| [block.n; 2]).collect();
    let entries = blocks.iter().flat_map(|block| &block.data);
    let src: Vec<_> = entries.map(|&value| D::narrow(value)).collect();
    let op = CudaSmallFactorOp::Eigh(CudaEighForm::Values);
    values_only::<D>(ctx, op, &shapes, &src, max_sweeps)
}

/// The contract on one block: `‖A − VΛVᴴ‖_F ≤ c·ε·(√n + 1)·‖A‖_F` (the
/// stopping rule leaves `‖off‖_F ≤ ε·‖A‖_F`; rounding adds `O(√n·ε)`), `‖VᴴV − I‖ ≤ c·ε·√n`, eigenvalues ascending by
/// total order, and every column's first-largest pivot real non-negative to
/// rounding, as the Host gauge leaves it (`c = 1e3`).
fn assert_eigh<D: Lane>(block: &Block, (v, values): &(Vec<Complex64>, Vec<f64>)) {
    let n = block.n;
    let what = format!("{:?} n = {n}", D::DTYPE);
    let a = hermitian::<D>(block);
    let largest = a.iter().map(|x| x.norm()).fold(0.0, f64::max);
    let unit = largest.max(f64::MIN_POSITIVE);
    let norm = largest * a.iter().map(|x| (x / unit).norm_sqr()).sum::<f64>().sqrt();
    let c = 1e3 * epsilon::<D>();
    let mut residual = 0.0f64;
    for j in 0..n {
        for i in 0..n {
            let rebuilt: Complex64 = (0..n)
                .map(|k| v[i + n * k] * values[k] * v[j + n * k].conj())
                .sum();
            residual += ((rebuilt - a[i + n * j]) / unit).norm_sqr();
        }
    }
    let residual = residual.sqrt() * unit;
    assert!(
        residual <= c * ((n as f64).sqrt() + 1.0) * norm.max(f64::MIN_POSITIVE),
        "{what}: ‖A − VΛVᴴ‖ = {residual:e}, ‖A‖ = {norm:e}"
    );
    for i in 0..n {
        for j in 0..n {
            let gram: Complex64 = (0..n).map(|r| v[r + n * i].conj() * v[r + n * j]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (gram - expected).norm() <= c * (n as f64).sqrt(),
                "{what}: (VᴴV − I)[{i},{j}] = {gram}"
            );
        }
    }
    assert!(
        values
            .windows(2)
            .all(|pair| pair[0].total_cmp(&pair[1]).is_le()),
        "{what}: {values:?} not ascending"
    );
    // The Host gauge multiplies the column by conj(phase) in the payload's
    // arithmetic, so its pivot is real to rounding, not exactly
    // (`fg:gauge_left_column`); the kernel applies the same rule.
    for j in 0..n {
        let column = &v[n * j..][..n];
        if let Some(row) = first_largest(column) {
            let pivot = column[row];
            assert!(
                pivot.im.abs() <= 4.0 * epsilon::<D>() * pivot.norm() && pivot.re >= 0.0,
                "{what}: column {j} pivot {pivot}"
            );
        }
    }
}

fn hand_computed<D: Lane>(ctx: &mut CudaDenseContext) {
    let c = Complex64::new;
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let blocks = [
        Block {
            n: 2,
            data: vec![c(2.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(2.0, 0.0)],
        },
        Block {
            n: 2,
            data: vec![c(1.0, 0.0), c(0.0, -1.0), c(0.0, 1.0), c(1.0, 0.0)],
        },
        Block {
            n: 3,
            data: vec![
                c(3.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(1.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(2.0, 0.0),
            ],
        },
        Block {
            n: 1,
            data: vec![c(-2.0, 0.0)],
        },
        Block {
            n: 2,
            data: vec![c(0.0, 0.0); 4],
        },
        Block { n: 0, data: vec![] },
    ];
    let complex = D::IS_COMPLEX;
    let (solved, statuses) = solve::<D>(ctx, &blocks, &[0, 1, 2, 3, 4, 5], None);
    let tol = 1e2 * epsilon::<D>();
    let close = |got: &[Complex64], want: &[Complex64], what: &str| {
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).norm() <= tol,
                "{:?} {what}: {got:?} vs {want:?}",
                D::DTYPE
            );
        }
    };
    let close_values = |got: &[f64], want: &[f64], what: &str| {
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= tol * 4.0,
                "{:?} {what}: {got:?} vs {want:?}",
                D::DTYPE
            );
        }
    };
    // [[2,1],[1,2]]: λ = (1, 3), v₁ = (1, −1)/√2, v₂ = (1, 1)/√2 (first-row
    // pivots on ties).
    close_values(&solved[0].1, &[1.0, 3.0], "[[2,1],[1,2]] λ");
    close(
        &solved[0].0,
        &[c(s, 0.0), c(-s, 0.0), c(s, 0.0), c(s, 0.0)],
        "[[2,1],[1,2]] V",
    );
    // [[1, i], [−i, 1]] (column-major: a₁₀ = −i): λ = (0, 2), v₁ = (1, i)/√2,
    // v₂ = (1, −i)/√2. A real payload reads [[1, 0], [0, 1]].
    if complex {
        close_values(&solved[1].1, &[0.0, 2.0], "[[1,i],[−i,1]] λ");
        close(
            &solved[1].0,
            &[c(s, 0.0), c(0.0, s), c(s, 0.0), c(0.0, -s)],
            "[[1,i],[−i,1]] V",
        );
    }
    // diag(3, 1, 2): λ = (1, 2, 3), V = [e₂ e₃ e₁] exactly, after one check
    // sweep with no rotation.
    assert_eq!(solved[2].1, [1.0, 2.0, 3.0]);
    let (o, z) = (c(1.0, 0.0), c(0.0, 0.0));
    assert_eq!(solved[2].0, [z, o, z, z, z, o, o, z, z]);
    assert_eq!(statuses[2], STATUS_CONVERGED | (1 << 8));
    // [−2]: λ = −2, V = [1]; the zero block: λ = 0, V = I.
    assert_eq!(
        (solved[3].1.as_slice(), solved[3].0.as_slice()),
        (&[-2.0][..], &[o][..])
    );
    assert_eq!(solved[4].1, [0.0, 0.0]);
    assert_eq!(solved[4].0, [o, z, z, o]);
    // An empty block: converged in zero sweeps, nothing written.
    assert_eq!(statuses[5], STATUS_CONVERGED);
    assert!(solved[5].0.is_empty() && solved[5].1.is_empty());
}

/// Random, graded, degenerate, clustered, near-diagonal, scaled, odd and
/// at-the-cap blocks in one ragged launch.
fn every_class<D: Lane>(ctx: &mut CudaDenseContext) {
    let single = epsilon::<D>() > 1e-10;
    let (tiny, huge) = if single {
        (1e-30, 1e30)
    } else {
        (1e-300, 1e300)
    };
    let mut blocks = vec![
        random(1, 1.0, 1),
        random(2, 1.0, 2),
        random(7, 1.0, 3),
        random(16, 1.0, 4),
        random(33, 1.0, 5),
        random(9, tiny, 6),
        random(9, huge, 7),
        // Graded: 1, 1e-3, ..., 1e-15 (1e-6 steps in single precision).
        with_spectrum::<D>(
            &(0..6)
                .map(|i| 10f64.powi(-(if single { 1 } else { 3 }) * i))
                .collect::<Vec<_>>(),
        ),
        // Exactly degenerate: 2 three times beside 5 and −1.
        with_spectrum::<D>(&[2.0, 2.0, 5.0, 2.0, -1.0]),
        // Clustered.
        with_spectrum::<D>(&[1.0, 1.0 + 1e-10, 1.0 + 2e-10, 3.0]),
    ];
    // Near-diagonal: diag(1..=8) + 1e-12 off the diagonal.
    let mut near = random(8, 1e-12, 8);
    for i in 0..8 {
        near.data[i + 8 * i] = Complex64::new((i + 1) as f64, 0.0);
    }
    blocks.push(near);
    // The largest square block the device's limit admits.
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let side = |form| {
        (1..)
            .take_while(|&n| {
                CudaSmallFactorOp::Eigh(form)
                    .footprint(
                        n,
                        n,
                        std::mem::size_of::<D>(),
                        std::mem::size_of::<<D as TenferroScalar>::Real>(),
                        limit,
                    )
                    .is_some()
            })
            .last()
            .unwrap()
    };
    blocks.push(random(side(CudaEighForm::Full), 1.0, 9));
    // The values form alone takes a larger one: eigenvalues 1, 2, …. This
    // protects the kernel's layout: the routing sends no such block to it
    // until the prices are fitted there.
    let largest = side(CudaEighForm::Values);
    let expected: Vec<f64> = (1..=largest).map(|i| i as f64).collect();
    let (solved, status) = values::<D>(ctx, &[with_spectrum::<D>(&expected)], None).remove(0);
    let tolerance = 1e3 * epsilon::<D>() * largest as f64;
    let close = |(a, b): (&f64, &f64)| (a - b).abs() <= tolerance;
    assert_eq!(status & 0xff, STATUS_CONVERGED, "{:?} {largest}", D::DTYPE);
    assert!(solved.iter().zip(&expected).all(close), "{:?}", D::DTYPE);
    let order: Vec<usize> = (0..blocks.len()).collect();
    let (solved, statuses) = solve::<D>(ctx, &blocks, &order, None);
    let values = values::<D>(ctx, &blocks, None);
    for ((block, factors), values) in blocks.iter().zip(&solved).zip(values) {
        let expected = (factors.1.clone(), STATUS_CONVERGED);
        assert_eq!(values, expected, "{:?} n = {}", D::DTYPE, block.n);
    }
    for ((block, factors), status) in blocks.iter().zip(&solved).zip(statuses) {
        assert_eq!(
            status & 0xff,
            STATUS_CONVERGED,
            "{:?} n = {}",
            D::DTYPE,
            block.n
        );
        assert_eigh::<D>(block, factors);
    }
}

/// The same table twice, and the same jobs listed in reverse, give the same
/// bits. Equal-order pairs share a footprint, which the launch order keeps
/// in listed order, so the reversed list runs each on the other's CTA.
fn replays_bitwise<D: Lane>(ctx: &mut CudaDenseContext) {
    let blocks: Vec<Block> = [5, 5, 12, 12]
        .iter()
        .enumerate()
        .map(|(seed, &n)| random(n, 1.0, 20 + seed as u64))
        .collect();
    let bits = |(solved, statuses): Solved| -> (Vec<Vec<u64>>, Vec<i64>) {
        let bits = solved
            .into_iter()
            .map(|(v, values)| {
                v.iter()
                    .flat_map(|x| [x.re.to_bits(), x.im.to_bits()])
                    .chain(values.iter().map(|x| x.to_bits()))
                    .collect()
            })
            .collect();
        (bits, statuses)
    };
    let first = bits(solve::<D>(ctx, &blocks, &[0, 1, 2, 3], None));
    assert_eq!(
        bits(solve::<D>(ctx, &blocks, &[0, 1, 2, 3], None)),
        first,
        "{:?}",
        D::DTYPE
    );
    assert_eq!(
        bits(solve::<D>(ctx, &blocks, &[3, 2, 1, 0], None)),
        first,
        "{:?}",
        D::DTYPE
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn hand_computed_eigenpairs_take_the_host_gauge() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    hand_computed::<f32>(&mut ctx);
    hand_computed::<f64>(&mut ctx);
    hand_computed::<Complex32>(&mut ctx);
    hand_computed::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_payload_and_class_meets_the_eigh_contract() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    every_class::<f32>(&mut ctx);
    every_class::<f64>(&mut ctx);
    every_class::<Complex32>(&mut ctx);
    every_class::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn an_eigh_replay_and_a_permuted_launch_order_are_bitwise_equal() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    replays_bitwise::<f64>(&mut ctx);
    replays_bitwise::<Complex32>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_block_that_needs_more_sweeps_than_the_cap_reports_it() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    // A random 6×6 block rotates in its first sweep; with a cap of 1 the
    // check sweep never runs. The diagonal block converges within 1.
    let blocks = [random(6, 1.0, 30), with_spectrum::<f64>(&[1.0])];
    let (_, statuses) = solve::<f64>(&mut ctx, &blocks, &[0, 1], Some(1));
    assert_eq!(statuses[0] & 0xff, STATUS_SWEEP_CAP);
    assert_eq!(statuses[1] & 0xff, STATUS_CONVERGED);
    let values = values::<f64>(&mut ctx, &blocks, Some(1));
    assert_eq!(
        [values[0].1, values[1].1],
        [STATUS_SWEEP_CAP, STATUS_CONVERGED]
    );
}
