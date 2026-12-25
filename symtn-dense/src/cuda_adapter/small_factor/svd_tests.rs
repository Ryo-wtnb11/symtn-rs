//! The small SVD kernel against the contract of both its forms, on ragged tables
//! in every payload dtype: hand-computed factors, the reconstruction bound,
//! orthonormal `U` and `Vh` at every rank, descending singular values, the
//! Host gauge on every column of `U`, the device's shared-memory limit,
//! bitwise replay under a permuted launch order, and the sweep cap's status.

use num_complex::{Complex32, Complex64};

use super::*;
use crate::cuda_small_factor_table::{CudaSmallFactorJob, STATUS_CONVERGED, STATUS_SWEEP_CAP};
use crate::factor_gauge::first_largest;

use super::tests::{epsilon, phase, values_only, Lane};
use crate::tests::cuda_engine as engine;

const COMPACT: CudaSvdForm = CudaSvdForm::Compact;

/// One `m×n` block, column-major.
#[derive(Clone)]
struct Block {
    m: usize,
    n: usize,
    data: Vec<Complex64>,
}

impl Block {
    fn new(m: usize, n: usize, data: Vec<Complex64>) -> Self {
        assert_eq!(data.len(), m * n);
        Self { m, n, data }
    }
}

/// A deterministic block with entries in [-scale, scale).
fn random(m: usize, n: usize, scale: f64, seed: u64) -> Block {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let data = (0..m * n)
        .map(|_| Complex64::new(next(), next()) * scale)
        .collect();
    Block::new(m, n, data)
}

/// `G_L diag(values) G_R` for products of Givens rotations `G_L` (`m×m`)
/// and `G_R` (`n×n`) over `D`: an `m×n` block with the given singular values.
fn with_singular_values<D: Lane>(m: usize, n: usize, values: &[f64]) -> Block {
    let mut a: Vec<Complex64> = (0..m * n)
        .map(|index| {
            let (i, j) = (index % m, index / m);
            Complex64::new(if i == j { values[i] } else { 0.0 }, 0.0)
        })
        .collect();
    let rotation = |p: usize, q: usize| {
        let angle = 0.3 + 0.1 * (p + 2 * q) as f64;
        (
            angle.cos(),
            Complex64::from_polar(angle.sin(), phase::<D>() * q as f64),
        )
    };
    for (p, q) in (0..m).flat_map(|p| (p + 1..m).map(move |q| (p, q))) {
        let (c, s) = rotation(p, q);
        for j in 0..n {
            let (x, y) = (a[p + m * j], a[q + m * j]);
            a[p + m * j] = x * c - s.conj() * y;
            a[q + m * j] = s * x + y * c;
        }
    }
    for (p, q) in (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))) {
        let (c, s) = rotation(p, q);
        for i in 0..m {
            let (x, y) = (a[i + m * p], a[i + m * q]);
            a[i + m * p] = x * c - s * y;
            a[i + m * q] = s.conj() * x + y * c;
        }
    }
    Block::new(m, n, a)
}

/// A rank-`rank` `m×n` block: the product of `m×rank` and `rank×n` random
/// factors over `D`.
fn low_rank<D: Lane>(m: usize, n: usize, rank: usize, seed: u64) -> Block {
    let (left, right) = (random(m, rank, 1.0, seed), random(rank, n, 1.0, seed + 1));
    let data = (0..m * n)
        .map(|index| {
            let (i, j) = (index % m, index / m);
            (0..rank)
                .map(|t| [left.data[i + m * t], right.data[t + rank * j]])
                .map(|pair| pair.map(|x| D::narrow(x).widen()))
                .map(|[x, y]| x * y)
                .sum()
        })
        .collect();
    Block::new(m, n, data)
}

/// Per block, `U`, the singular values from the diagonal of `s` and `Vh`,
/// widened; and the status words.
type Factors = (Vec<Complex64>, Vec<f64>, Vec<Complex64>);
type Solved = (Vec<Factors>, Vec<i64>);

/// Solves `blocks` in one launch, the jobs listed in `job_order`, with an
/// optional sweep cap; checks the counts: one launch, the table's one
/// upload, the statuses' one download, no solver call.
fn solve<D: Lane>(
    ctx: &mut CudaDenseContext,
    form: CudaSvdForm,
    blocks: &[Block],
    job_order: &[usize],
    max_sweeps: Option<u8>,
) -> Solved {
    let mut src = Vec::new();
    let (mut left, mut right, mut middle) = (0, 0, 0);
    let mut jobs = Vec::new();
    for block in blocks {
        let [u, vh] = form.bonds(block.m, block.n);
        jobs.push(CudaSmallFactorJob {
            src_offset: src.len(),
            rows: block.m,
            cols: block.n,
            left_offset: left,
            right_offset: right,
            diagonal_offset: middle,
        });
        src.extend(block.data.iter().map(|&value| D::narrow(value)));
        left += block.m * u;
        right += vh * block.n;
        middle += u * vh;
    }
    let listed: Vec<_> = job_order.iter().map(|&job| jobs[job]).collect();
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let mut host = CudaSmallFactorTableHost::build(
        CudaSmallFactorOp::Svd(form),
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
    let mut u = CudaDenseStorage::zeros::<D>(ctx, left.max(1)).unwrap();
    let mut vh = CudaDenseStorage::zeros::<D>(ctx, right.max(1)).unwrap();
    let mut s = CudaDenseStorage::zeros::<<D as TenferroScalar>::Real>(ctx, middle.max(1)).unwrap();

    let before = cuda_transfer_stats();
    let table = CudaSmallFactorTable::upload(ctx, &host).unwrap().unwrap();
    cuda_small_svd_launch::<D>(ctx, &table, &source, Some([&mut u, &mut vh]), &mut s).unwrap();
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
    let mut statuses = vec![0; blocks.len()];
    for (&block, &status) in job_order.iter().zip(&listed_statuses) {
        statuses[block] = status;
    }
    let (u, vh, s) = (
        u.download::<D>(ctx).unwrap(),
        vh.download::<D>(ctx).unwrap(),
        s.download::<<D as TenferroScalar>::Real>(ctx).unwrap(),
    );
    let widen = |values: &[D]| values.iter().map(|x| x.widen()).collect::<Vec<_>>();
    let solved = jobs
        .iter()
        .map(|job| {
            let (m, n) = (job.rows, job.cols);
            let [left, right] = form.bonds(m, n);
            (
                widen(&u[job.left_offset..][..m * left]),
                (0..m.min(n))
                    .map(|j| s[job.diagonal_offset + j * (left + 1)].into())
                    .collect(),
                widen(&vh[job.right_offset..][..right * n]),
            )
        })
        .collect();
    (solved, statuses)
}

/// Per block, its singular values and status from the values form.
fn values<D: Lane>(
    ctx: &mut CudaDenseContext,
    blocks: &[Block],
    max_sweeps: Option<u8>,
) -> Vec<(Vec<f64>, i64)> {
    let shapes: Vec<_> = blocks.iter().map(|block| [block.m, block.n]).collect();
    let entries = blocks.iter().flat_map(|block| &block.data);
    let src: Vec<_> = entries.map(|&value| D::narrow(value)).collect();
    let op = CudaSmallFactorOp::Svd(CudaSvdForm::Values);
    values_only::<D>(ctx, op, &shapes, &src, max_sweeps)
}

/// The block the kernel decomposes, narrowed to `D` and widened back.
fn narrowed<D: Lane>(block: &Block) -> Vec<Complex64> {
    block.data.iter().map(|&x| D::narrow(x).widen()).collect()
}

/// `‖X‖_F`, scaled so neither `1e300` nor `1e-300` entries leave the range.
fn frobenius(values: impl Iterator<Item = Complex64> + Clone) -> f64 {
    let largest = values.clone().map(|x| x.norm()).fold(0.0, f64::max);
    if largest == 0.0 {
        return 0.0;
    }
    largest * values.map(|x| (x / largest).norm_sqr()).sum::<f64>().sqrt()
}

/// The contract on one block: `‖A − UΣVh‖_F ≤ c·ε·(√k + 1)·‖A‖_F`,
/// `‖UᴴU − I‖` and `‖VhVhᴴ − I‖` entrywise at most `c·ε·√k`, singular
/// values non-negative and descending by total order, and each of the first
/// `k` columns of `U`'s first-largest pivot real non-negative to rounding, as the Host
/// gauge leaves it (`c = 1e3`).
fn assert_svd<D: Lane>(form: CudaSvdForm, block: &Block, (u, values, vh): &Factors) {
    let (m, n) = (block.m, block.n);
    let k = m.min(n);
    let [left, right] = form.bonds(m, n);
    let what = format!("{:?} {form:?} {m}×{n}", D::DTYPE);
    let a = narrowed::<D>(block);
    let norm = frobenius(a.iter().copied());
    let c = 1e3 * epsilon::<D>();
    let rebuilt = |i: usize, j: usize| -> Complex64 {
        (0..k)
            .map(|r| u[i + m * r] * values[r] * vh[r + right * j])
            .sum()
    };
    let residual = frobenius(
        (0..m * n)
            .map(|index| rebuilt(index % m, index / m) - a[index])
            .collect::<Vec<_>>()
            .into_iter(),
    );
    assert!(
        residual <= c * ((k as f64).sqrt() + 1.0) * norm,
        "{what}: ‖A − UΣVh‖ = {residual:e}, ‖A‖ = {norm:e}"
    );
    let orthonormal = |name: &str, vectors: usize, gram: &dyn Fn(usize, usize) -> Complex64| {
        for i in 0..vectors {
            for j in 0..vectors {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram(i, j) - expected).norm() <= c * (vectors as f64).sqrt(),
                    "{what}: ({name} − I)[{i},{j}] = {}",
                    gram(i, j)
                );
            }
        }
    };
    orthonormal("UᴴU", left, &|i, j| {
        (0..m).map(|r| u[r + m * i].conj() * u[r + m * j]).sum()
    });
    orthonormal("VhVhᴴ", right, &|i, j| {
        (0..n)
            .map(|r| vh[i + right * r] * vh[j + right * r].conj())
            .sum()
    });
    assert!(
        values.iter().all(|&x| x >= 0.0)
            && values
                .windows(2)
                .all(|pair| pair[0].total_cmp(&pair[1]).is_ge()),
        "{what}: {values:?} not descending"
    );
    for j in 0..k {
        let column = &u[m * j..][..m];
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
    let (o, z) = (c(1.0, 0.0), c(0.0, 0.0));
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let single = epsilon::<D>() > 1e-10;
    let tiny = if single { 1e-30 } else { 1e-300 };
    let blocks = [
        // [[1, 1], [0, 0]], column-major.
        Block::new(2, 2, vec![o, z, o, z]),
        // [[1, -1], [-1, 1]].
        Block::new(2, 2, vec![o, -o, -o, o]),
        // diag(3, 1, 2).
        Block::new(3, 3, vec![c(3.0, 0.0), z, z, z, o, z, z, z, c(2.0, 0.0)]),
        // The wide row [1, i].
        Block::new(1, 2, vec![o, c(0.0, 1.0)]),
        Block::new(1, 1, vec![c(-2.0, 0.0)]),
        Block::new(3, 2, vec![z; 6]),
        // diag(1, tiny): the second singular value through its own scale.
        Block::new(2, 2, vec![o, z, z, c(tiny, 0.0)]),
        Block::new(3, 0, vec![]),
        Block::new(0, 2, vec![]),
    ];
    let order: Vec<usize> = (0..blocks.len()).collect();
    let (solved, statuses) = solve::<D>(ctx, COMPACT, &blocks, &order, None);
    let tol = 1e2 * epsilon::<D>();
    let close = |got: &[Complex64], want: &[Complex64], what: &str| {
        assert_eq!(got.len(), want.len());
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
    // [[1, 1], [0, 0]]: σ = (√2, 0), U = I (the null column completes from
    // the second row, which the first column does not weigh), vh₀ = (1, 1)/√2;
    // vh₁ is a zero-σ row, checked by the contract only.
    close_values(&solved[0].1, &[2f64.sqrt(), 0.0], "[[1,1],[0,0]] σ");
    close(&solved[0].0, &[o, z, z, o], "[[1,1],[0,0]] U");
    close(
        &[solved[0].2[0], solved[0].2[2]],
        &[c(r, 0.0), c(r, 0.0)],
        "[[1,1],[0,0]] vh₀",
    );
    assert_svd::<D>(COMPACT, &blocks[0], &solved[0]);
    // [[1, −1], [−1, 1]]: σ = (2, 0), u₀ = (1, −1)/√2 (an exact tie of
    // magnitudes goes to the first row), u₁ = (1, 1)/√2 (equal weights, the
    // first row), vh₀ = u₀ᵀ.
    close_values(&solved[1].1, &[2.0, 0.0], "[[1,−1],[−1,1]] σ");
    close(
        &solved[1].0,
        &[c(r, 0.0), c(-r, 0.0), c(r, 0.0), c(r, 0.0)],
        "[[1,−1],[−1,1]] U",
    );
    close(
        &[solved[1].2[0], solved[1].2[2]],
        &[c(r, 0.0), c(-r, 0.0)],
        "[[1,−1],[−1,1]] vh₀",
    );
    // diag(3, 1, 2): no rotation, one check sweep; σ = (3, 2, 1), U and Vh
    // the permutation [e₁ e₃ e₂], exactly.
    assert_eq!(solved[2].1, [3.0, 2.0, 1.0]);
    let permutation = [o, z, z, z, z, o, z, o, z];
    assert_eq!(solved[2].0, permutation);
    assert_eq!(solved[2].2, permutation);
    assert_eq!(statuses[2], STATUS_CONVERGED | (1 << 8));
    // [1, i] (a real payload reads [1, 0]): σ = √2, U = [1], vh = (1, i)/√2.
    if D::IS_COMPLEX {
        close_values(&solved[3].1, &[2f64.sqrt()], "[1, i] σ");
        close(&solved[3].0, &[o], "[1, i] U");
        close(&solved[3].2, &[c(r, 0.0), c(0.0, r)], "[1, i] vh");
    }
    // [−2]: σ = 2, U = [1], vh = [−1].
    assert_eq!(
        (
            solved[4].1.as_slice(),
            solved[4].0.as_slice(),
            solved[4].2.as_slice()
        ),
        (&[2.0][..], &[o][..], &[-o][..])
    );
    // The zero 3×2 block: σ = 0, U = [e₁ e₂], vh = I.
    assert_eq!(solved[5].1, [0.0, 0.0]);
    assert_eq!(solved[5].0, [o, z, z, z, o, z]);
    assert_eq!(solved[5].2, [o, z, z, o]);
    // diag(1, tiny): σ = (1, tiny) exactly, U = vh = I.
    assert_eq!(solved[6].1, [1.0, D::narrow(c(tiny, 0.0)).widen().re]);
    assert_eq!(solved[6].0, [o, z, z, o]);
    assert_eq!(solved[6].2, [o, z, z, o]);
    // Empty blocks: converged in zero sweeps, nothing written.
    for empty in [7, 8] {
        assert_eq!(statuses[empty], STATUS_CONVERGED);
        assert!(solved[empty].0.is_empty() && solved[empty].1.is_empty());
    }
}

/// Random tall, wide and square, scaled, graded, degenerate, clustered,
/// rank-deficient (tall, square, wide, and zero), nearly parallel, odd, long
/// and at-the-cap blocks in one ragged launch; `assert_svd` pins U's and
/// Vh's orthonormality at every rank.
fn every_class<D: Lane>(ctx: &mut CudaDenseContext) {
    let single = epsilon::<D>() > 1e-10;
    let (tiny, huge) = if single {
        (1e-30, 1e30)
    } else {
        (1e-300, 1e300)
    };
    let graded: Vec<f64> = (0..6)
        .map(|i| 10f64.powi(-(if single { 1 } else { 3 }) * i))
        .collect();
    let mut blocks = vec![
        random(1, 1, 1.0, 1),
        random(1, 5, 1.0, 2),
        random(5, 1, 1.0, 3),
        random(7, 7, 1.0, 4),
        random(16, 5, 1.0, 5),
        random(5, 16, 1.0, 6),
        random(33, 33, 1.0, 7),
        random(9, 6, tiny, 8),
        random(6, 9, huge, 9),
        with_singular_values::<D>(8, 6, &graded),
        with_singular_values::<D>(6, 8, &graded),
        // Exactly degenerate: 2 three times beside 5 and 1.
        with_singular_values::<D>(7, 5, &[2.0, 2.0, 5.0, 2.0, 1.0]),
        // Clustered.
        with_singular_values::<D>(5, 4, &[1.0, 1.0 + 1e-10, 1.0 + 2e-10, 3.0]),
        // Rank-deficient, every completion path: tall with few null columns
        // (one CGS pass), square with one null column among 15 accepted (a
        // random 16-vector's largest entry squared is far below 1/2, so the
        // least-weight row keeps less than half its norm and the second
        // pass runs), wide, and tall with many null columns.
        low_rank::<D>(6, 5, 2, 10),
        low_rank::<D>(16, 16, 15, 40),
        low_rank::<D>(3, 7, 2, 42),
        low_rank::<D>(40, 12, 3, 44),
        Block::new(2, 5, vec![Complex64::new(0.0, 0.0); 10]),
        Block::new(4, 4, vec![Complex64::new(0.0, 0.0); 16]),
        // Duplicated and exactly zero columns.
        {
            let mut block = random(5, 4, 1.0, 12);
            for i in 0..5 {
                block.data[i + 5] = block.data[i];
                block.data[i + 15] = Complex64::new(0.0, 0.0);
            }
            block
        },
        // A zero row.
        {
            let mut block = random(4, 5, 1.0, 13);
            for j in 0..5 {
                block.data[2 + 4 * j] = Complex64::new(0.0, 0.0);
            }
            block
        },
        // A nearly parallel pair: it rotates in more than one sweep.
        {
            let gap = if single { 1e-4 } else { 1e-10 };
            Block::new(
                2,
                2,
                vec![
                    Complex64::new(1.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1.0, 0.0),
                    Complex64::new(gap, 0.0),
                ],
            )
        },
        random(1024, 4, 1.0, 14),
        random(4, 1024, 1.0, 15),
    ];
    // The largest square block the device's limit admits.
    let limit = cuda_small_factor_device(ctx).unwrap().shared_limit;
    let fits = |form, m, n| {
        CudaSmallFactorOp::Svd(form)
            .footprint(
                m,
                n,
                std::mem::size_of::<D>(),
                std::mem::size_of::<<D as TenferroScalar>::Real>(),
            )
            .is_some_and(|bytes| bytes <= limit)
    };
    let side = |form| (1..).take_while(|&n| fits(form, n, n)).last().unwrap();
    // The values form alone takes a larger one: singular values 1, 2, …. This
    // protects the kernel's layout: the routing sends no such block to it
    // until the prices are fitted there.
    let largest = side(CudaSvdForm::Values);
    let expected: Vec<f64> = (1..=largest).rev().map(|i| i as f64).collect();
    let block = with_singular_values::<D>(largest, largest, &expected);
    let (solved, status) = values::<D>(ctx, &[block], None).remove(0);
    let tolerance = 1e3 * epsilon::<D>() * largest as f64;
    let close = |(a, b): (&f64, &f64)| (a - b).abs() <= tolerance;
    assert_eq!(status & 0xff, STATUS_CONVERGED, "{:?} {largest}", D::DTYPE);
    assert!(solved.iter().zip(&expected).all(close), "{:?}", D::DTYPE);
    let side = side(COMPACT);
    blocks.push(random(side, side, 1.0, 16));
    // The largest n×4 block whose square U fits.
    let long = (4..)
        .take_while(|&m| fits(CudaSvdForm::Full, m, 4))
        .last()
        .unwrap();
    blocks.push(random(long, 4, 1.0, 17));
    for form in [COMPACT, CudaSvdForm::Full] {
        blocks.retain(|block| fits(form, block.m, block.n));
        let order: Vec<usize> = (0..blocks.len()).collect();
        let (solved, statuses) = solve::<D>(ctx, form, &blocks, &order, None);
        for (block, (factors, values)) in blocks
            .iter()
            .zip(solved.iter().zip(values::<D>(ctx, &blocks, None)))
        {
            let expected = (factors.1.clone(), STATUS_CONVERGED);
            assert_eq!(values, expected, "{:?} {}×{}", D::DTYPE, block.m, block.n);
        }
        for ((block, factors), status) in blocks.iter().zip(&solved).zip(statuses) {
            assert_eq!(
                status & 0xff,
                STATUS_CONVERGED,
                "{:?} {form:?} {}×{}",
                D::DTYPE,
                block.m,
                block.n
            );
            assert_svd::<D>(form, block, factors);
        }
    }
}

/// The same table twice, and the same jobs listed in reverse, give the same
/// bits. Equal-shape pairs share a footprint, which the launch order keeps
/// in listed order, so the reversed list runs each on the other's CTA.
fn replays_bitwise<D: Lane>(ctx: &mut CudaDenseContext) {
    let blocks = [
        random(5, 3, 1.0, 20),
        random(5, 3, 1.0, 21),
        random(9, 12, 1.0, 22),
        random(9, 12, 1.0, 23),
    ];
    let bits = |(solved, statuses): Solved| -> (Vec<Vec<u64>>, Vec<i64>) {
        let bits = solved
            .into_iter()
            .map(|(u, values, vh)| {
                u.iter()
                    .chain(&vh)
                    .flat_map(|x| [x.re.to_bits(), x.im.to_bits()])
                    .chain(values.iter().map(|x| x.to_bits()))
                    .collect()
            })
            .collect();
        (bits, statuses)
    };
    let first = bits(solve::<D>(ctx, COMPACT, &blocks, &[0, 1, 2, 3], None));
    assert_eq!(
        bits(solve::<D>(ctx, COMPACT, &blocks, &[0, 1, 2, 3], None)),
        first,
        "{:?}",
        D::DTYPE
    );
    assert_eq!(
        bits(solve::<D>(ctx, COMPACT, &blocks, &[3, 2, 1, 0], None)),
        first,
        "{:?}",
        D::DTYPE
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn hand_computed_svds_take_the_host_gauge() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    hand_computed::<f32>(&mut ctx);
    hand_computed::<f64>(&mut ctx);
    hand_computed::<Complex32>(&mut ctx);
    hand_computed::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_payload_and_class_meets_the_svd_contract() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    every_class::<f32>(&mut ctx);
    every_class::<f64>(&mut ctx);
    every_class::<Complex32>(&mut ctx);
    every_class::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn an_svd_replay_and_a_permuted_launch_order_are_bitwise_equal() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    replays_bitwise::<f64>(&mut ctx);
    replays_bitwise::<Complex32>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn an_svd_that_needs_more_sweeps_than_the_cap_reports_it() {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    // A random 6×4 block rotates in its first sweep; with a cap of 1 the
    // check sweep never runs. Orthogonal columns converge within 1. The
    // nearly parallel pair needs more than one sweep with the default cap.
    let near = Block::new(
        2,
        2,
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1e-10, 0.0),
        ],
    );
    let blocks = [
        random(6, 4, 1.0, 30),
        Block::new(2, 1, vec![Complex64::new(1.0, 0.0); 2]),
    ];
    let (_, statuses) = solve::<f64>(&mut ctx, COMPACT, &blocks, &[0, 1], Some(1));
    assert_eq!(statuses[0] & 0xff, STATUS_SWEEP_CAP);
    assert_eq!(statuses[1] & 0xff, STATUS_CONVERGED);
    let values = values::<f64>(&mut ctx, &blocks, Some(1));
    assert_eq!(
        [values[0].1, values[1].1],
        [STATUS_SWEEP_CAP, STATUS_CONVERGED]
    );
    let (solved, statuses) =
        solve::<f64>(&mut ctx, COMPACT, std::slice::from_ref(&near), &[0], None);
    assert_eq!(statuses[0] & 0xff, STATUS_CONVERGED);
    assert!(statuses[0] >> 8 > 2, "sweeps {}", statuses[0] >> 8);
    assert_svd::<f64>(COMPACT, &near, &solved[0]);
}
