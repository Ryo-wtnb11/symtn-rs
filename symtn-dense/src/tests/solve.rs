//! [`DenseFactorization::Solve`]: the laws of its solutions on lanes, a
//! singular divisor as its own job's outcome, and the refusal of a divisor
//! that does not fit.

use super::block_svd::{engine, numerics};
use super::*;
use crate::{FactorDest, FactorFailure, FactorPlacement};
use tcontract_exec::{BatchPolicy, BatchStrategy};

/// A scalar of the native fixtures.
trait S: Copy + std::fmt::Debug + PartialEq + 'static {
    fn from_c(value: Complex64) -> Self;
    fn to_c(self) -> Complex64;
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_>;
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
}

impl S for f64 {
    fn from_c(value: Complex64) -> Self {
        value.re
    }
    fn to_c(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
        DenseRead::F64(view)
    }
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
        DenseWrite::F64(view)
    }
}

impl S for Complex64 {
    fn from_c(value: Complex64) -> Self {
        value
    }
    fn to_c(self) -> Complex64 {
        self
    }
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
        DenseRead::C64(view)
    }
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
        DenseWrite::C64(view)
    }
}

const SENTINEL: f64 = 9.0;

/// One system's storage: `a` (`n x n`) at column stride `n + 2`, row
/// stride 2 and offset 1; `b` (`n x k`) row-major with row stride `k + 1`
/// and offset 2; `x` compact `[1, n]` at offset 3 between sentinels.
struct System<T> {
    n: usize,
    k: usize,
    a: Vec<T>,
    b: Vec<T>,
    x: Vec<T>,
    shapes: ([usize; 2], [usize; 2]),
    strides: ([usize; 2], [usize; 2], [usize; 2]),
}

impl<T: S> System<T> {
    /// A diagonally dominant non-Hermitian `a` (well conditioned), or
    /// with `singular` the `[[1, 2], [2, 4]]` pattern in its leading
    /// corner, which partial pivoting leaves with an exactly zero pivot.
    fn new(n: usize, k: usize, seed: usize, singular: bool) -> Self {
        let value = |i: usize, j: usize, salt: usize| {
            let t = (i * 7 + j * 3 + seed * 5 + salt) as f64;
            Complex64::new((t * 0.37).sin(), (t * 0.11).cos() * 0.5)
        };
        let a_strides = [2, 2 * n + 2];
        let mut a = vec![T::from_c(Complex64::new(SENTINEL, 0.0)); 1 + a_strides[1] * n];
        for j in 0..n {
            for i in 0..n {
                let mut entry = value(i, j, 0);
                if i == j {
                    entry += Complex64::new(n as f64 + 2.0, 0.0);
                }
                if singular {
                    entry = Complex64::new(
                        if i + j == 0 {
                            1.0
                        } else if i + j == 1 {
                            2.0
                        } else if i == 1 && j == 1 {
                            4.0
                        } else {
                            0.0
                        },
                        0.0,
                    );
                }
                a[1 + i * a_strides[0] + j * a_strides[1]] = T::from_c(entry);
            }
        }
        let b_strides = [k + 1, 1];
        let mut b = vec![T::from_c(Complex64::new(SENTINEL, 0.0)); 2 + b_strides[0] * n];
        for i in 0..n {
            for j in 0..k {
                b[2 + i * b_strides[0] + j] = T::from_c(value(i, j, 11));
            }
        }
        Self {
            n,
            k,
            a,
            b,
            x: vec![T::from_c(Complex64::new(SENTINEL, 0.0)); 3 + n * k + 2],
            shapes: ([n, n], [n, k]),
            strides: (a_strides, b_strides, [1, n]),
        }
    }

    /// Asserts `A X = B` entrywise, `A X` recomputed from the original
    /// strided storage, under the workspace rule: `n` terms reach each
    /// entry, and partial-pivot LU's backward error
    /// (`|A X - B| <= gamma_n g |A| |X|`, growth `g <= 2` for these
    /// diagonally dominant `A`) scales the bound by `2 n max|A| max|X|`.
    /// A nonfinite entry of `X` fails it.
    fn assert_solves(&self, what: &str) {
        let a =
            |i: usize, j: usize| self.a[1 + i * self.strides.0[0] + j * self.strides.0[1]].to_c();
        let x = |i: usize, j: usize| self.x[3 + i + j * self.n].to_c();
        // The bound scales with `max|X|`, so a nonfinite entry is refused
        // before it can widen the tolerance.
        for e in 0..self.n * self.k {
            let value = x(e % self.n, e / self.n);
            assert!(value.is_finite(), "{what}: X entry {e} is {value}");
        }
        let (mut ax, mut want) = (Vec::new(), Vec::new());
        for j in 0..self.k {
            for i in 0..self.n {
                ax.push((0..self.n).map(|p| a(i, p) * x(p, j)).sum::<Complex64>());
                want.push(self.b[2 + i * self.strides.1[0] + j].to_c());
            }
        }
        let largest = |values: &mut dyn Iterator<Item = Complex64>| {
            values.map(|value| value.norm()).fold(1.0, f64::max)
        };
        let a_max = largest(&mut (0..self.n * self.n).map(|e| a(e % self.n, e / self.n)));
        let x_max = largest(&mut (0..self.n * self.k).map(|e| x(e % self.n, e / self.n)));
        let conditioning = 2.0 * self.n as f64 * a_max * x_max;
        numerics::assert_slices_close_scaled(what, &ax, &want, self.n, conditioning);
    }

    /// Whether every element outside `x`'s view still holds the sentinel.
    fn sentinels_hold(&self) -> bool {
        let inside = 3..3 + self.n * self.k;
        self.x.iter().enumerate().all(|(index, value)| {
            inside.contains(&index) || *value == T::from_c(Complex64::new(SENTINEL, 0.0))
        })
    }

    /// Its right-hand side, and its solution with its divisor.
    fn views(&mut self) -> (DenseRead<'_>, FactorDest<'_>) {
        let a = DenseView::new(&self.a, &self.shapes.0, &self.strides.0, 1).unwrap();
        let b = DenseView::new(&self.b, &self.shapes.1, &self.strides.1, 2).unwrap();
        let x = DenseViewMut::new(&mut self.x, &self.shapes.1, &self.strides.2, 3).unwrap();
        let dest = FactorDest::new([Some(T::write(x)), None, None], FactorPlacement::AsComputed);
        (T::read(b), dest.with_divisor(T::read(a)))
    }
}

fn lanes() -> CpuEngine {
    engine(4, BatchPolicy::new(BatchStrategy::Outer))
}

/// The outcome of every system of one batch, in order.
fn solve<T: S>(
    engine: &mut CpuEngine,
    systems: &mut [System<T>],
) -> Result<Vec<Result<(), FactorFailure>>, DenseError> {
    let (inputs, mut dests): (Vec<_>, Vec<_>) = systems.iter_mut().map(System::views).unzip();
    let mut outcomes = Vec::new();
    DefaultDenseExecutor::new().factorize_batch_into(
        engine,
        DenseFactorization::Solve,
        &inputs,
        &mut dests,
        &mut |_, _, outcome| {
            outcomes.push(outcome);
            Ok(())
        },
    )?;
    Ok(outcomes)
}

/// Purpose: the lanes read `A` and `B` through their own strides and offsets
/// and write `X` at its own offset, so each system of unequal orders and
/// right-hand-side widths satisfies `A X = B`; and a singular divisor is the
/// provider's numerical failure of its own system, the ones around it still
/// being solved.
fn lanes_solve_every_system<T: S>() {
    let mut systems: Vec<System<T>> = [(4, 3, false), (1, 1, false), (3, 2, true), (2, 5, false)]
        .into_iter()
        .enumerate()
        .map(|(seed, (n, k, singular))| System::new(n, k, seed, singular))
        .collect();
    let outcomes = solve(&mut lanes(), &mut systems).unwrap();
    for (index, (system, outcome)) in systems.iter().zip(&outcomes).enumerate() {
        assert!(system.sentinels_hold(), "system {index}: sentinels");
        if index != 2 {
            assert_eq!(*outcome, Ok(()), "system {index}");
            system.assert_solves(&format!("system {index}"));
        }
    }
    assert!(
        matches!(
            &outcomes[2],
            Err(FactorFailure::Solver(DenseError::NumericalFailure { op: "solve_into", message, .. }))
                if message.contains("singular")
        ),
        "{:?}",
        outcomes[2]
    );
}

#[test]
fn native_lanes_solve_every_system() {
    lanes_solve_every_system::<f64>();
    lanes_solve_every_system::<Complex64>();
}

/// Purpose: an input with a batch axis is solved item by item against the
/// divisor's item, also where the lanes cut the axis: `diag(i + 1, 2) x =
/// (i + 1, 4)` has the solution `(1, 2)` for every item `i`.
#[test]
fn every_item_is_solved_against_its_own_divisor() {
    const ITEMS: usize = 9;
    let a: Vec<f64> = (0..ITEMS)
        .flat_map(|i| [i as f64 + 1.0, 0.0, 0.0, 2.0])
        .collect();
    let b: Vec<f64> = (0..ITEMS).flat_map(|i| [i as f64 + 1.0, 4.0]).collect();
    let mut x = vec![0.0; 2 * ITEMS];
    let (square, wide) = ([2, 2, ITEMS], [2, 1, ITEMS]);
    let dest = FactorDest::new(
        [
            Some(DenseWrite::F64(
                DenseViewMut::new(&mut x, &wide, &[1, 2, 2], 0).unwrap(),
            )),
            None,
            None,
        ],
        FactorPlacement::AsComputed,
    )
    .with_divisor(DenseRead::F64(
        DenseView::new(&a, &square, &[1, 2, 4], 0).unwrap(),
    ));
    DefaultDenseExecutor::new()
        .factorize_batch_into(
            &mut lanes(),
            DenseFactorization::Solve,
            &[DenseRead::F64(
                DenseView::new(&b, &wide, &[1, 2, 2], 0).unwrap(),
            )],
            &mut [dest],
            &mut |_, _, outcome| outcome.map_err(FactorFailure::into_error),
        )
        .unwrap();
    assert_eq!(x, [1.0, 2.0].repeat(ITEMS));
}

/// Purpose: a solve without a divisor, another operation with one, and a
/// divisor of another dtype or shape are refused before any solve.
#[test]
fn divisors_that_do_not_fit_are_refused() {
    let (real, complex) = ([2.0_f64; 4], [Complex64::new(2.0, 0.0); 4]);
    let square = DenseRead::F64(DenseView::new(&real, &[2, 2], &[1, 2], 0).unwrap());
    let small = DenseRead::F64(DenseView::new(&real, &[1, 1], &[1, 1], 0).unwrap());
    let other = DenseRead::C64(DenseView::new(&complex, &[2, 2], &[1, 2], 0).unwrap());
    type Check = fn(&DenseError) -> bool;
    let unsupported: Check = |error| matches!(error, DenseError::Unsupported { .. });
    let cases: [(DenseFactorization, Option<DenseRead<'_>>, Check); 4] = [
        (DenseFactorization::Solve, None, unsupported),
        (DenseFactorization::Inv, Some(square), unsupported),
        (DenseFactorization::Solve, Some(other), |error| {
            matches!(error, DenseError::DTypeMismatch { .. })
        }),
        (DenseFactorization::Solve, Some(small), |error| {
            matches!(error, DenseError::ShapeMismatch { .. })
        }),
    ];
    for (op, divisor, expected) in cases {
        let mut x = [SENTINEL; 4];
        let view = DenseViewMut::new(&mut x, &[2, 2], &[1, 2], 0).unwrap();
        let mut dest = FactorDest::new(
            [Some(DenseWrite::F64(view)), None, None],
            FactorPlacement::AsComputed,
        );
        if let Some(divisor) = divisor {
            dest = dest.with_divisor(divisor);
        }
        let error = DefaultDenseExecutor::new()
            .factorize_batch_into(
                &mut CpuEngine::serial(),
                op,
                &[square],
                &mut [dest],
                &mut |_, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(expected(&error), "{op:?}: {error:?}");
        assert_eq!(x, [SENTINEL; 4], "{op:?}");
    }
}
