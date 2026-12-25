//! The general eigendecomposition against its contract, computed here on the
//! Host: `A v = v d`, unit 2-norm, the largest-entry gauge and the columns in
//! the order the caller asked for; and the check, fed with pairs that are
//! wrong by construction.

use num_complex::{Complex32, Complex64};

use super::super::small_factor::tests::{entry, epsilon, Lane};
use super::*;
use crate::tests::cuda_engine;

fn job(src_offset: usize, rows: usize, cols: usize) -> CudaSmallFactorJob {
    CudaSmallFactorJob {
        src_offset,
        rows,
        cols,
        left_offset: src_offset,
        right_offset: 0,
        diagonal_offset: src_offset,
    }
}

#[test]
fn a_conjugate_pair_shares_two_real_columns() {
    let c = Complex64::new;
    let values = [c(3.0, 0.0), c(1.0, 2.0), c(1.0, -2.0), c(1.0, 0.0)];
    let expected = vec![
        (0, None),
        (1, Some((2, 1.0))),
        (1, Some((2, -1.0))),
        (3, None),
    ];
    assert_eq!(real_pairs(&values), Some(expected));
    for broken in [&values[..2], &[c(1.0, 2.0), c(1.0, 2.0)]] {
        assert_eq!(real_pairs(broken), None, "{broken:?}");
    }
}

#[test]
fn a_solver_status_names_the_block_that_did_not_converge() {
    let blocks = [job(0, 2, 2), job(4, 1, 1)];
    let (jobs, _) = eig_jobs(&blocks, 2, 5).unwrap();
    assert_eq!(require_solved(&jobs, &[0; 4]), Ok(()));
    let failed = require_solved(&jobs, &[0, 0, 0, 1]).unwrap_err();
    assert_eq!(failed.block, Some(1));
    assert!(matches!(failed.error, DenseError::NumericalFailure { .. }));
    let refused = require_solved(&jobs, &[0, -4, 0, 0]).unwrap_err();
    assert!(matches!(refused.error, DenseError::Backend { .. }));
}

#[test]
fn a_block_the_solver_cannot_take_is_refused() {
    let refused = |block, len| eig_jobs(&[block], 1, len).err();
    assert_eq!(refused(job(0, 2, 3), 6), Some(DenseError::OutOfBounds));
    assert_eq!(refused(job(1, 2, 2), 4), Some(DenseError::OutOfBounds));
    // The largest order whose square is below 2^31, and the next.
    let largest = job(0, 46340, 46340);
    assert!(eig_jobs(&[largest], 1, usize::MAX).is_ok());
    let large = job(0, 46341, 46341);
    assert!(matches!(
        refused(large, usize::MAX),
        Some(DenseError::Unsupported { .. })
    ));
}

fn upload<D: Lane>(ctx: &CudaDenseContext, data: &[Complex64]) -> CudaDenseStorage {
    let data: Vec<D> = data.iter().map(|&x| D::narrow(x)).collect();
    CudaDenseStorage::upload::<D>(ctx, &data).unwrap()
}

/// Square blocks of orders 1, 5 and 300 in each of `members` members, one
/// after the other. The largest has more rows than a thread block has threads.
fn stack(members: usize) -> (Vec<CudaSmallFactorJob>, usize, Vec<Complex64>) {
    let mut len = 0;
    let blocks = [1, 5, 300].map(|n| {
        len += n * n;
        job(len - n * n, n, n)
    });
    let mut seed = 41;
    let data = (0..len * members).map(|_| entry(&mut seed)).collect();
    (blocks.to_vec(), len, data)
}

fn eigenvectors<D, E>(ctx: &mut CudaDenseContext)
where
    D: Lane,
    E: Lane + CudaScalar<Real = <D as TenferroScalar>::Real>,
{
    for members in [2, 3] {
        let (blocks, len, data) = stack(members);
        let source = upload::<D>(ctx, &data);
        let before = cuda_transfer_stats();
        let solution = cuda_eig_solve::<D>(ctx, &blocks, members, (&source, len), true).unwrap();
        // Each matrix's columns in the reverse of the solver's order.
        let order: Vec<usize> = blocks
            .iter()
            .flat_map(|block| (0..members).flat_map(|_| (0..block.cols).rev()))
            .collect();
        let mut d = CudaDenseStorage::zeros::<E>(ctx, len * members).unwrap();
        let mut v = CudaDenseStorage::zeros::<E>(ctx, len * members).unwrap();
        cuda_eig_vectors::<D, E>(
            ctx,
            &blocks,
            members,
            (&source, len),
            &solution,
            &order,
            (&mut d, len),
            (&mut v, len),
        )
        .unwrap();
        let after = cuda_transfer_stats();
        assert_eq!(
            [
                after.solver_calls - before.solver_calls,
                after.gauge_ops - before.gauge_ops,
                after.h2d_calls - before.h2d_calls,
                after.d2h_calls - before.d2h_calls,
            ],
            [3 * members as u64, 1, 1, 3],
            "{members} members"
        );
        let widen = |data: Vec<E>| data.into_iter().map(E::widen).collect::<Vec<_>>();
        let d = widen(d.download::<E>(ctx).unwrap());
        let v = widen(v.download::<E>(ctx).unwrap());
        let mut values = solution.values.iter().copied();
        for block in &blocks {
            let n = block.cols;
            for member in 0..members {
                let own = block.src_offset + member * len..;
                let a: Vec<Complex64> = data[own.clone()][..n * n]
                    .iter()
                    .map(|&x| D::narrow(x).widen())
                    .collect();
                let mut solved: Vec<_> = values.by_ref().take(n).collect();
                solved.reverse();
                let what = format!("order {n}, member {member}");
                check::<D>(
                    &what,
                    &a,
                    &solved,
                    &d[own.clone()][..n * n],
                    &v[own][..n * n],
                );
            }
        }
    }
}

/// The eigendecomposition `d`, `v` of the column-major `a`, with the
/// eigenvalues `values`.
fn check<D: Lane>(
    what: &str,
    a: &[Complex64],
    values: &[Complex64],
    d: &[Complex64],
    v: &[Complex64],
) {
    let n = values.len();
    let eps = epsilon::<D>();
    let frobenius = a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
    for (column, vector) in v.chunks_exact(n).enumerate() {
        for row in 0..n {
            let expected = if row == column {
                values[column]
            } else {
                Complex64::ZERO
            };
            assert_eq!(d[row + n * column], expected, "{what}: d[{row}, {column}]");
        }
        let residual: f64 = (0..n)
            .map(|row| {
                let product: Complex64 = (0..n).map(|k| a[row + n * k] * vector[k]).sum();
                (product - values[column] * vector[row]).norm_sqr()
            })
            .sum();
        let bound = 32.0 * n as f64 * eps * frobenius;
        assert!(
            residual.sqrt() <= bound,
            "{what}: column {column}: {residual:e}"
        );
        let norm = vector.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() <= 64.0 * eps, "{what}: norm {norm}");
        let largest = vector.iter().map(|x| x.norm()).fold(0.0, f64::max);
        // Entries whose moduli differ by rounding alone are all candidates.
        let gauged = vector
            .iter()
            .any(|x| x.norm() >= largest * (1.0 - 8.0 * eps) && x.im == 0.0 && x.re > 0.0);
        assert!(gauged, "{what}: column {column} has no real positive pivot");
    }
}

/// Replaces the first solver vector of `solution`.
fn replace_first_vector<D: Lane>(
    ctx: &mut CudaDenseContext,
    solution: &CudaEigSolution<D>,
    vector: &[Complex64],
) {
    let vector = (upload::<D>(ctx, vector), vector.len());
    let solved = solution.vectors.as_ref().unwrap();
    in_session(ctx, OP, |session| {
        let from = Span::<D>::read(session, &vector.0, vector.1)?;
        span::copy(session, Span::tensor(session, solved, vector.1)?, from)
    })
    .unwrap();
}

/// `[[2, 1], [0, 3]]`, eigenvalues 2 with `(1, 0)` and 3 with `(1, 1)`, beside
/// a block `[5]`.
fn wrong_pairs<D, E>(ctx: &mut CudaDenseContext)
where
    D: Lane,
    E: Lane + CudaScalar<Real = <D as TenferroScalar>::Real>,
{
    let c = |x: f64| Complex64::new(x, 0.0);
    let blocks = [job(0, 1, 1), job(1, 2, 2)];
    let source = upload::<D>(ctx, &[5.0, 2.0, 0.0, 1.0, 3.0].map(c));
    let other = upload::<D>(ctx, &[5.0, 2.0, 1.0, 0.0, 3.0].map(c));
    let mut solution = cuda_eig_solve::<D>(ctx, &blocks, 1, (&source, 5), true).unwrap();
    let vectors = |ctx: &mut CudaDenseContext, source, solution: &_| {
        let mut d = CudaDenseStorage::zeros::<E>(ctx, 5).unwrap();
        let mut v = CudaDenseStorage::zeros::<E>(ctx, 5).unwrap();
        let from = (source, 5);
        let (to, on) = ((&mut v, 5), (&mut d, 5));
        cuda_eig_vectors::<D, E>(ctx, &blocks, 1, from, solution, &[0, 0, 1], on, to)
    };
    let refused = |result: Result<(), CudaEigFault>, block, what: &str| {
        let fault = result.expect_err(what);
        assert_eq!(fault.block, Some(block), "{what}");
        assert!(
            matches!(fault.error, DenseError::NumericalFailure { .. }),
            "{what}"
        );
    };
    vectors(ctx, &source, &solution).unwrap();
    // The vectors of a matrix are not those of its transpose.
    refused(
        vectors(ctx, &other, &solution),
        1,
        "vectors of another block",
    );
    // A value off by `x` leaves its unit vector a residual of `x`. Accepted is
    // eight times the residual of a stable solver, four times `n eps |A|_F`.
    // The provider orders the values as it likes, so each is moved from where it is.
    for (block, at, n, frobenius) in [(0, 0, 1.0, 5.0), (1, 2, 2.0, 14f64.sqrt())] {
        let largest = 8.0 * (4.0 * n * epsilon::<D>() * frobenius);
        let solved = solution.values[at];
        solution.values[at] = solved + 0.9 * largest;
        vectors(ctx, &source, &solution).unwrap();
        solution.values[at] = solved + 1.1 * largest;
        refused(vectors(ctx, &source, &solution), block, "a wrong value");
        solution.values[at] = solved;
    }
    for wrong in [f64::NAN, f64::INFINITY, 0.0] {
        replace_first_vector(ctx, &solution, &[c(wrong)]);
        refused(
            vectors(ctx, &source, &solution),
            0,
            &format!("a vector ({wrong})"),
        );
    }
    replace_first_vector(ctx, &solution, &[c(-4.0)]);
    vectors(ctx, &source, &solution).unwrap();
}

fn for_each_payload(check: [fn(&mut CudaDenseContext); 4]) {
    let mut engine = cuda_engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    for check in check {
        check(&mut ctx);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn eigenvectors_solve_every_block_of_every_member_in_the_hosts_form() {
    for_each_payload([
        eigenvectors::<f32, Complex32>,
        eigenvectors::<f64, Complex64>,
        eigenvectors::<Complex32, Complex32>,
        eigenvectors::<Complex64, Complex64>,
    ]);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_pair_that_does_not_solve_its_block_is_refused() {
    for_each_payload([
        wrong_pairs::<f32, Complex32>,
        wrong_pairs::<f64, Complex64>,
        wrong_pairs::<Complex32, Complex32>,
        wrong_pairs::<Complex64, Complex64>,
    ]);
}
