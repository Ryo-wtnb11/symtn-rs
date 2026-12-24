//! `DenseExecutor::triangular_solve_batch_into`, `x · op(a) = b` with `a`
//! upper triangular: the length refusal, the default executor's values
//! against hand solutions for `op(a) = aᴴ` and `op(a) = a`, the
//! lowest-indexed error, and the trait default.

use super::*;

/// Purpose: a length mismatch of `b`, then of `x`, is `ShapeMismatch` with
/// op `triangular_solve_batch_into` and the expected length `a.len()`,
/// before any destination is written.
#[test]
fn triangular_length_mismatch_refused() {
    let blocks = [[1.0_f64], [2.0], [3.0]];
    let mut outs = [[7.0_f64]; 3];
    let a: Vec<_> = blocks
        .iter()
        .map(|block| DenseRead::F64(DenseView::new(block, &[1, 1], &[1, 1], 0).unwrap()))
        .collect();
    let mut executor = DefaultDenseExecutor::new();
    let engine = &mut CpuEngine::serial();
    let mut x: Vec<_> = outs
        .iter_mut()
        .map(|out| DenseWrite::F64(DenseViewMut::new(out, &[1, 1], &[1, 1], 0).unwrap()))
        .collect();
    let short_b =
        executor.triangular_solve_batch_into(engine, MatrixOp::Adjoint, &a, &a[..2], &mut x);
    let short_x =
        executor.triangular_solve_batch_into(engine, MatrixOp::Adjoint, &a, &a, &mut x[..1]);
    drop(x);
    for (result, actual) in [(short_b, 2), (short_x, 1)] {
        assert_eq!(
            result,
            Err(DenseError::ShapeMismatch {
                op: "triangular_solve_batch_into",
                expected: vec![3],
                actual: vec![actual],
            })
        );
    }
    assert_eq!(outs, [[7.0]; 3]);
}

/// Purpose: each system is `x · aᴴ = b` with only `a`'s upper triangle
/// read (the strictly lower entry holds `99`): a real `1 × 2` system,
/// `a = [2 1; 0 4]`, `x = [1 2]`, `b = x aᵀ = [4 8]`; and a complex `2 × 2`
/// one, `a = [2 1+i; 0 3]`, `x = [1 i; 2 −1]`,
/// `b = x aᴴ = [3+i 3i; 3+i −3]`, all column-major.
#[test]
fn triangular_solve_matches_hand_solutions() {
    let c = Complex64::new;
    let real_a = [2.0_f64, 99.0, 1.0, 4.0];
    let real_b = [4.0_f64, 8.0];
    let complex_a = [c(2.0, 0.0), c(99.0, 0.0), c(1.0, 1.0), c(3.0, 0.0)];
    let complex_b = [c(3.0, 1.0), c(3.0, 1.0), c(0.0, 3.0), c(-3.0, 0.0)];
    let (mut real_x, mut complex_x) = ([0.0_f64; 2], [c(0.0, 0.0); 4]);
    let mut executor = DefaultDenseExecutor::new();
    let engine = &mut CpuEngine::serial();
    executor
        .triangular_solve_batch_into(
            engine,
            MatrixOp::Adjoint,
            &[
                DenseRead::F64(DenseView::new(&real_a, &[2, 2], &[1, 2], 0).unwrap()),
                DenseRead::C64(DenseView::new(&complex_a, &[2, 2], &[1, 2], 0).unwrap()),
            ],
            &[
                DenseRead::F64(DenseView::new(&real_b, &[1, 2], &[1, 1], 0).unwrap()),
                DenseRead::C64(DenseView::new(&complex_b, &[2, 2], &[1, 2], 0).unwrap()),
            ],
            &mut [
                DenseWrite::F64(DenseViewMut::new(&mut real_x, &[1, 2], &[1, 1], 0).unwrap()),
                DenseWrite::C64(DenseViewMut::new(&mut complex_x, &[2, 2], &[1, 2], 0).unwrap()),
            ],
        )
        .unwrap();
    for (got, expected) in real_x.iter().zip([1.0, 2.0]) {
        assert!((got - expected).abs() < 1e-14, "{real_x:?}");
    }
    for (got, expected) in
        complex_x
            .iter()
            .zip([c(1.0, 0.0), c(2.0, 0.0), c(0.0, 1.0), c(-1.0, 0.0)])
    {
        assert!((got - expected).norm() < 1e-14, "{complex_x:?}");
    }
}

/// Purpose: with `op(a) = a` each system is `x · a = b`, again reading
/// only `a`'s upper triangle: the complex `a = [2 1+i; 0 3]` (strictly
/// lower entry `99`), `x = [1 i; 2 −1]`, `b = x a = [2 1+4i; 4 −1+2i]`.
#[test]
fn triangular_solve_identity_matches_hand_solution() {
    let c = Complex64::new;
    let a = [c(2.0, 0.0), c(99.0, 0.0), c(1.0, 1.0), c(3.0, 0.0)];
    let b = [c(2.0, 0.0), c(4.0, 0.0), c(1.0, 4.0), c(-1.0, 2.0)];
    let mut x = [c(0.0, 0.0); 4];
    DefaultDenseExecutor::new()
        .triangular_solve_batch_into(
            &mut CpuEngine::serial(),
            MatrixOp::Identity,
            &[DenseRead::C64(
                DenseView::new(&a, &[2, 2], &[1, 2], 0).unwrap(),
            )],
            &[DenseRead::C64(
                DenseView::new(&b, &[2, 2], &[1, 2], 0).unwrap(),
            )],
            &mut [DenseWrite::C64(
                DenseViewMut::new(&mut x, &[2, 2], &[1, 2], 0).unwrap(),
            )],
        )
        .unwrap();
    for (got, expected) in x
        .iter()
        .zip([c(1.0, 0.0), c(2.0, 0.0), c(0.0, 1.0), c(-1.0, 0.0)])
    {
        assert!((got - expected).norm() < 1e-14, "{x:?}");
    }
}

/// Purpose: the error is the lowest-indexed failing system's: both
/// destinations have the wrong shape (`[1, 3]`, then `[1, 4]`), and the
/// reported refusal, under this entry's op name, is system 0's.
#[test]
fn triangular_lowest_index_error_reported() {
    let a = [1.0_f64, 0.0, 0.0, 1.0];
    let b = [1.0_f64, 1.0];
    let (mut x0, mut x1) = ([0.0_f64; 3], [0.0_f64; 4]);
    let mut executor = DefaultDenseExecutor::new();
    let engine = &mut CpuEngine::serial();
    let read = |data| DenseRead::F64(DenseView::new(data, &[2, 2], &[1, 2], 0).unwrap());
    let rhs = || DenseRead::F64(DenseView::new(&b, &[1, 2], &[1, 1], 0).unwrap());
    let result = executor.triangular_solve_batch_into(
        engine,
        MatrixOp::Adjoint,
        &[read(&a), read(&a)],
        &[rhs(), rhs()],
        &mut [
            DenseWrite::F64(DenseViewMut::new(&mut x0, &[1, 3], &[1, 1], 0).unwrap()),
            DenseWrite::F64(DenseViewMut::new(&mut x1, &[1, 4], &[1, 1], 0).unwrap()),
        ],
    );
    assert!(
        matches!(
            &result,
            Err(DenseError::Backend { op: "triangular_solve_batch_into", message, .. })
                if message.contains("[1, 3]")
        ),
        "{result:?}"
    );
}

/// An executor with only the required entries.
struct Bare;

impl DenseExecutor for Bare {
    fn dot_general_into(
        &mut self,
        _: &mut dyn Engine,
        _: DenseWrite<'_>,
        _: DenseRead<'_>,
        _: DenseRead<'_>,
        _: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        unreachable!("not called")
    }

    fn matmul_batch_axpby_into(
        &mut self,
        _: &mut dyn Engine,
        _: DenseWrite<'_>,
        _: DenseRead<'_>,
        _: DenseRead<'_>,
        _: &[DenseGemmBatchJob],
        _: &[usize],
        _: usize,
        _: [usize; 3],
        _: [MatrixOp; 2],
        _: DenseScalar,
        _: DenseScalar,
    ) -> Result<(), DenseError> {
        unreachable!("not called")
    }
}

/// Purpose: an executor that does not provide triangular solves reports
/// `Unsupported` under the entry's op name, writing nothing.
#[test]
fn triangular_default_unsupported() {
    let a = [1.0_f64];
    let mut x = [7.0_f64];
    let result = Bare.triangular_solve_batch_into(
        &mut CpuEngine::serial(),
        MatrixOp::Adjoint,
        &[DenseRead::F64(
            DenseView::new(&a, &[1, 1], &[1, 1], 0).unwrap(),
        )],
        &[DenseRead::F64(
            DenseView::new(&a, &[1, 1], &[1, 1], 0).unwrap(),
        )],
        &mut [DenseWrite::F64(
            DenseViewMut::new(&mut x, &[1, 1], &[1, 1], 0).unwrap(),
        )],
    );
    assert!(
        matches!(
            result,
            Err(DenseError::Unsupported {
                op: "triangular_solve_batch_into",
                ..
            })
        ),
        "{result:?}"
    );
    assert_eq!(x, [7.0]);
}
