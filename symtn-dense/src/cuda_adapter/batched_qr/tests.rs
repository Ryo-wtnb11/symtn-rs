//! The batched QR against the QR contract the small kernel meets
//! (`small_factor/tests.rs`), against a hand calculation of one reflector, and
//! on ill-conditioned blocks against cuSOLVER's `orgqr`.

use num_complex::{Complex32, Complex64};

use super::super::small_factor::tests::{
    assert_qr, entry, epsilon, random, Block, Factors, Lane, Packed,
};
use super::*;
use crate::tests::cuda_engine as engine;

const FULL: CudaQrForm = CudaQrForm {
    columns: CudaQrColumns::Full,
    transposed: false,
};

fn block(rows: usize, cols: usize, data: &[Complex64]) -> Block {
    let data = data.to_vec();
    Block { rows, cols, data }
}

/// The factors of the blocks of every member, one stack, and the number of
/// device calls of each kind.
fn solve<D: Lane>(
    ctx: &mut CudaDenseContext,
    form: CudaQrForm,
    members: &[Vec<Block>],
) -> (Vec<Factors>, [u64; 7]) {
    let budget = ctx.available_bytes().unwrap() / size_of::<D>();
    solve_within::<D>(ctx, form, members, budget)
}

fn solve_within<D: Lane>(
    ctx: &mut CudaDenseContext,
    form: CudaQrForm,
    members: &[Vec<Block>],
    budget: usize,
) -> (Vec<Factors>, [u64; 7]) {
    let packed: Vec<_> = members
        .iter()
        .map(|blocks| Packed::<D>::new(form, blocks))
        .collect();
    let (count, first) = (members.len(), &packed[0]);
    let src: Vec<D> = packed.iter().flat_map(|p| p.src.clone()).collect();
    let source = CudaDenseStorage::upload::<D>(ctx, &src).unwrap();
    let mut q = CudaDenseStorage::zeros::<D>(ctx, first.q_len * count).unwrap();
    let mut r = CudaDenseStorage::zeros::<D>(ctx, first.r_len * count).unwrap();
    let before = cuda_transfer_stats();
    batched_qr_within::<D>(
        ctx,
        form,
        &first.jobs,
        count,
        (&source, first.src.len()),
        (&mut q, first.q_len),
        (form.columns != CudaQrColumns::Null).then_some((&mut r, first.r_len)),
        budget,
    )
    .unwrap();
    let after = cuda_transfer_stats();
    let counts = [
        after.h2d_calls - before.h2d_calls,
        after.d2h_calls - before.d2h_calls,
        after.device_allocs - before.device_allocs,
        after.solver_calls - before.solver_calls,
        after.gemm_calls - before.gemm_calls,
        after.gauge_ops - before.gauge_ops,
        after.copy_calls - before.copy_calls,
    ];
    assert!(source.download::<D>(ctx).unwrap() == src, "the source");
    let (q, r) = (q.download::<D>(ctx).unwrap(), r.download::<D>(ctx).unwrap());
    let factors = (0..count)
        .map(|b| first.factors(&q[b * first.q_len..], &r[b * first.r_len..]))
        .collect();
    (factors, counts)
}

fn for_each_payload(check: [fn(&mut CudaDenseContext); 4]) {
    let mut engine = engine();
    let mut ctx = CudaDenseContext::new(&mut engine).unwrap();
    for check in check {
        check(&mut ctx);
    }
}

/// `[3i, 4]ᵀ` has `β = -5`, `τ = (β - 3i)/β = 1 + 0.6i` and
/// `v = [1, 4/(3i - β)]ᵀ = [1, (10 - 6i)/17]ᵀ`; the columns of `Q` are those of
/// `I - τ v vᴴ`, the first times the phase `-1` of `β`. `τ` in place of its
/// conjugate changes both. `[3, 4]ᵀ` has `τ = 1.6` and `v = [1, 0.5]ᵀ`.
fn one_reflector<D: Lane>(ctx: &mut CudaDenseContext) {
    let c = Complex64::new;
    let (data, expected) = if D::IS_COMPLEX {
        let second = [c(-6.4, -12.0) / 17.0, c(9.0, -4.8) / 17.0];
        (
            [c(0.0, 3.0), c(4.0, 0.0)],
            [c(0.0, 0.6), c(0.8, 0.0), second[0], second[1]],
        )
    } else {
        let real = |x| c(x, 0.0);
        ([real(3.0), real(4.0)], [0.6, 0.8, -0.8, 0.6].map(real))
    };
    let members = [vec![block(2, 1, &data)]];
    let (factors, _) = solve::<D>(ctx, FULL, &members);
    let (q, r) = &factors[0][0];
    let near = |actual: &[Complex64], expected: &[Complex64]| {
        let pairs = actual.iter().zip(expected);
        let error = pairs.map(|(a, b)| (a - b).norm()).fold(0.0, f64::max);
        assert!(error <= 50.0 * epsilon::<D>(), "{:?}: {actual:?}", D::DTYPE);
    };
    near(q, &expected);
    near(r, &[c(5.0, 0.0), c(0.0, 0.0)]);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn the_reflectors_are_those_of_a_hand_calculation() {
    for_each_payload([
        one_reflector::<f32>,
        one_reflector::<f64>,
        one_reflector::<Complex32>,
        one_reflector::<Complex64>,
    ]);
}

/// More rows than columns and the reverse, one row or column, no column or
/// row, columns that need no reflector (`τ = 0`), dependent and zero ones,
/// entries whose squares leave the range, and subnormal ones.
fn blocks_of<D: Lane>(member: u64) -> Vec<Block> {
    let (subnormal, tiny, huge) = match epsilon::<D>() > 1e-10 {
        true => (1e-40, 1e-30, 1e30),
        false => (1e-310, 1e-300, 1e300),
    };
    let (zero, one) = (Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0));
    let seed = 100 * member;
    // Columns 1 and 3 repeat column 0, column 2 is zero.
    let mut deficient = random(6, 5, 1.0, seed + 1);
    for row in 0..6 {
        deficient.data[row + 6 * 2] = zero;
        deficient.data[row + 6] = deficient.data[row];
        deficient.data[row + 6 * 3] = deficient.data[row];
    }
    // The largest entries of the columns differ by more than a square root of
    // the range.
    let mut graded = random(5, 4, 1.0, seed + 2);
    for value in &mut graded.data[..5] {
        *value *= tiny;
    }
    vec![
        random(7, 3, 1.0, seed + 3),
        random(5, 5, 1.0, seed + 4),
        random(3, 8, 1.0, seed + 5),
        random(7, 3, 1.0, seed + 6),
        random(1, 6, 1.0, seed + 7),
        random(9, 1, 1.0, seed + 8),
        random(40, 33, 1.0, seed + 9),
        random(300, 2, 1.0, seed + 10),
        random(6, 4, tiny, seed + 11),
        random(4, 6, huge, seed + 12),
        block(4, 0, &[]),
        block(0, 4, &[]),
        block(3, 4, &[zero; 12]),
        // Upper triangular already.
        block(3, 2, &[one, zero, zero, -one, one, zero]),
        // The first reflector, along (2, 1, 0, 0), leaves nothing under the
        // diagonal of the second column: `τ = 0` between two that are not.
        block(
            4,
            3,
            &[3, 4, 0, 0, 1, 2, 0, 0, 1, 2, 3, 4].map(|x| f64::from(x).into()),
        ),
        random(5, 3, subnormal, seed + 13),
        deficient,
        graded,
    ]
}

fn contract<D: Lane>(ctx: &mut CudaDenseContext) {
    for columns in [
        CudaQrColumns::Compact,
        CudaQrColumns::Full,
        CudaQrColumns::Null,
    ] {
        for transposed in [false, true] {
            let form = CudaQrForm {
                columns,
                transposed,
            };
            let counts = [2, 3].map(|count| {
                let members: Vec<_> = (0..count).map(blocks_of::<D>).collect();
                let (factors, counts) = solve::<D>(ctx, form, &members);
                for (blocks, factors) in members.iter().zip(&factors) {
                    for (block, factors) in blocks.iter().zip(factors) {
                        assert_qr::<D>(form, block, factors);
                    }
                }
                counts
            });
            assert_eq!(counts[0], counts[1], "{form:?}: submissions");
            // One upload, and the scratch.
            assert_eq!(counts[0][..3], [1, 0, 2], "{form:?}");
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_payload_and_shape_meets_the_qr_contract() {
    for_each_payload([
        contract::<f32>,
        contract::<f64>,
        contract::<Complex32>,
        contract::<Complex64>,
    ]);
}

/// Two blocks of one shape in five members within the scratch of four jobs,
/// then of none: three passes, one across blocks and members, then one per job.
fn passes<D: Lane>(ctx: &mut CudaDenseContext) {
    let form = CudaQrForm {
        columns: CudaQrColumns::Full,
        transposed: true,
    };
    let members: Vec<_> = (0..5)
        .map(|b| vec![random(6, 4, 1.0, b + 1), random(6, 4, 1.0, b + 11)])
        .collect();
    // mn + k + n + k² + kc of one job.
    let own = 24 + 4 + 4 + 16 + 24;
    for (budget, passes) in [(5 * own - 1, 3), (0, 10)] {
        let (factors, counts) = solve_within::<D>(ctx, form, &members, budget);
        for (blocks, factors) in members.iter().zip(&factors) {
            for (block, factors) in blocks.iter().zip(factors) {
                assert_qr::<D>(form, block, factors);
            }
        }
        assert_eq!(counts, [1, 0, 2, 2 * passes, 2 * passes, 3 * passes, 0]);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_stack_beyond_the_scratch_budget_runs_in_passes() {
    for_each_payload([
        passes::<f32>,
        passes::<f64>,
        passes::<Complex32>,
        passes::<Complex64>,
    ]);
}

/// The largest entry of `QᴴQ - I`.
fn orthogonality(m: usize, q: &[Complex64]) -> f64 {
    let columns: Vec<_> = q.chunks_exact(m).collect();
    let mut error = 0.0f64;
    for (i, a) in columns.iter().enumerate() {
        for (j, b) in columns.iter().enumerate() {
            let dot: Complex64 = a.iter().zip(*b).map(|(a, b)| a.conj() * b).sum();
            error = error.max((dot - if i == j { 1.0 } else { 0.0 }).norm());
        }
    }
    error
}

/// Columns that agree but for the last digits, condition about `1/ε`: `Q` is as
/// unitary as `orgqr`'s, up to a modest factor.
fn ill_conditioned<D: Lane>(ctx: &mut CudaDenseContext) {
    let (m, n) = (48, 32);
    let mut seed = 7;
    let base: Vec<_> = (0..m).map(|_| entry(&mut seed)).collect();
    let data: Vec<_> = (0..m * n)
        .map(|at| base[at % m] + entry(&mut seed) * 4.0 * epsilon::<D>())
        .collect();
    let blocks = vec![block(m, n, &data)];
    let packed = Packed::<D>::new(FULL, &blocks);
    let source = CudaDenseStorage::upload::<D>(ctx, &packed.src).unwrap();
    let (orgqr, _) = cuda_qr_region::<D>(ctx, &source, 0, m, n, FULL).unwrap();
    let orgqr: Vec<_> = orgqr.download::<D>(ctx).unwrap();
    let orgqr: Vec<_> = orgqr.iter().map(|x| x.widen()).collect();

    let members = [blocks];
    let (factors, _) = solve::<D>(ctx, FULL, &members);
    assert_qr::<D>(FULL, &members[0][0], &factors[0][0]);
    let (own, reference) = (orthogonality(m, &factors[0][0].0), orthogonality(m, &orgqr));
    assert!(
        own <= 10.0 * (reference + epsilon::<D>()),
        "{:?}: {own:e} against {reference:e}",
        D::DTYPE
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn q_of_an_ill_conditioned_block_is_as_unitary_as_that_of_orgqr() {
    for_each_payload([
        ill_conditioned::<f32>,
        ill_conditioned::<f64>,
        ill_conditioned::<Complex32>,
        ill_conditioned::<Complex64>,
    ]);
}

fn job(rows: usize, cols: usize, [src, left, right]: [usize; 3]) -> CudaSmallFactorJob {
    CudaSmallFactorJob {
        src_offset: src,
        rows,
        cols,
        left_offset: left,
        right_offset: right,
        diagonal_offset: 0,
    }
}

#[test]
fn blocks_of_one_shape_share_the_calls_and_the_scratch() {
    // Full factors of 3x2, 2x4 and 3x2 blocks.
    let blocks = [
        job(3, 2, [0, 0, 0]),
        job(2, 4, [6, 9, 6]),
        job(3, 2, [14, 13, 14]),
    ];
    for members in [1, 5] {
        let plan = QrPlan::new(FULL, &blocks, members, [20, 22, 20]).unwrap();
        let shapes: Vec<Vec<_>> = plan.shapes().map(<[_]>::to_vec).collect();
        assert_eq!(shapes, [vec![blocks[1]], vec![blocks[0], blocks[2]]]);
        // mn + k + n + k² + kc, for one block and for two.
        let own = [8 + 2 + 4 + 4 + 4, 2 * (6 + 2 + 2 + 4 + 6)];
        for (alike, own) in shapes.iter().zip(own) {
            let passes = plan.passes(alike, usize::MAX).unwrap();
            assert_eq!(
                (passes.ranges().len(), passes.scratch_len()),
                (1, members * own)
            );
        }
    }
    // A wide block has no null basis.
    let null = CudaQrForm {
        columns: CudaQrColumns::Null,
        transposed: true,
    };
    let bases = [
        job(3, 2, [0, 0, 0]),
        job(2, 4, [6, 3, 0]),
        job(3, 2, [14, 3, 0]),
    ];
    let plan = QrPlan::new(null, &bases, 2, [20, 6, 0]).unwrap();
    assert_eq!(plan.blocks, [bases[0], bases[2]]);
    let none = QrPlan::new(FULL, &blocks, 0, [20, 22, 20]).unwrap();
    assert_eq!(none.shapes().count(), 0);
}

#[test]
fn the_passes_cover_every_job_once_within_the_budget() {
    let blocks = [job(3, 2, [0, 0, 0]), job(3, 2, [8, 11, 7])];
    let plan = QrPlan::new(FULL, &blocks, 5, [20, 22, 20]).unwrap();
    let left: Vec<_> = plan
        .offsets(&plan.blocks, 22, |block| block.left_offset)
        .collect();
    assert_eq!(left, [0, 22, 44, 66, 88, 11, 33, 55, 77, 99]);

    // mn + k + n + k² + kc.
    let own = 6 + 2 + 2 + 4 + 6;
    let of_budget = |budget| {
        let passes = plan.passes(&plan.blocks, budget).unwrap();
        (passes.ranges().collect::<Vec<_>>(), passes.scratch_len())
    };
    let one_by_one: Vec<_> = (0..10).map(|job| (job, 1)).collect();
    assert_eq!(of_budget(10 * own), (vec![(0, 10)], 10 * own));
    assert_eq!(
        of_budget(5 * own - 1),
        (vec![(0, 4), (4, 4), (8, 2)], 4 * own)
    );
    // One job runs whatever the budget.
    assert_eq!(of_budget(own - 1), (one_by_one, own));

    // The inverse triangle starts after mn + k + n elements.
    let passes = plan.passes(&plan.blocks, 4 * own).unwrap();
    let inverse: Vec<_> = passes.scratch_offsets(3).collect();
    let turn = [10, own + 10, 2 * own + 10, 3 * own + 10];
    assert_eq!(inverse, [&turn[..], &turn, &turn[..2]].concat());

    // Blocks without columns need no scratch, so no second pass.
    let empty = [job(4, 0, [0, 0, 0])];
    let plan = QrPlan::new(FULL, &empty, 5, [0, 16, 0]).unwrap();
    let passes = plan.passes(&empty, 0).unwrap();
    assert_eq!((passes.ranges().len(), passes.scratch_len()), (1, 0));
}

#[test]
fn a_plan_refuses_what_the_calls_cannot_take() {
    let refused = |blocks: &[_], members, strides| {
        QrPlan::new(CudaQrForm::COMPACT, blocks, members, strides).unwrap_err()
    };
    let one = job(3, 2, [0, 0, 0]);
    for strides in [[5, 6, 4], [6, 5, 4], [6, 6, 3]] {
        assert_eq!(refused(&[one], 2, strides), DenseError::OutOfBounds);
    }
    for over in [job(3, 2, [6, 5, 4]), job(3, 2, [6, 6, 3])] {
        let strides = [20, 20, 20];
        assert_eq!(refused(&[one, over], 1, strides), DenseError::OutOfBounds);
    }
    let error = refused(&[one], 1 << 30, [6, 6, 4]);
    assert!(
        matches!(error, DenseError::Unsupported { op: OP, .. }),
        "{error:?}"
    );
}
