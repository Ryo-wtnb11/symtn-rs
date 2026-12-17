//! Tracked `qr_compact` and `lq_compact`: MatrixAlgebraKit's pullbacks on
//! every coupled sector, against central differences of losses of the
//! untracked factorization, the exact gradient of `Re inner(C, Q R)`, and
//! the gauge refusal of a rank-deficient block.
//!
//! symtn's compact QR (LQ) has a real non-negative diagonal of `R` (`L`),
//! MatrixAlgebraKit's `positive = true`, so the factors are unique for a
//! full-rank block and every loss of them is differentiable there.

use super::eigh::{roles, with_diagonal, STRICT};
use super::*;

struct Fixture<R: TypedSectorAdmission, D> {
    a: TensorMap<R, D>,
    delta: TensorMap<R, D>,
    /// A constant on `A`'s space.
    c: TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
}

/// The two factors, `[q, r]` or `[l, q]`.
type Factors<T> = [T; 2];

fn untracked<R, D>(
    engine: &mut CpuEngine,
    a: &TensorMap<R, D>,
    lq: bool,
) -> Factors<TensorMap<R, D>>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let (rows, cols) = roles(a);
    if lq {
        let Lq { l, q } = a.lq_compact(engine, &rows, &cols).unwrap();
        [l, q]
    } else {
        let Qr { q, r } = a.qr_compact(engine, &rows, &cols).unwrap();
        [q, r]
    }
}

/// `codomain` copies of `leg` ← `domain` copies: a random full-rank `A`,
/// or with `values`, `A = U Σ Vᴴ` with that spectrum on the factors of a
/// random tensor.
fn fixture<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    (codomain, domain): (usize, usize),
    dim: fn(&R::Sector) -> f64,
    values: Option<&dyn Fn(usize) -> Vec<f64>>,
) -> Fixture<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let runtime = Runtime::new();
    let mut rand = |seed| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; codomain],
            vec![leg; domain],
            seed,
        )
        .unwrap()
    };
    let (mut a, delta, c) = (rand(1), rand(3), rand(2));
    let delta = delta.scale(engine, D::from_real(0.1)).unwrap();
    if let Some(values) = values {
        let (rows, cols) = roles(&a);
        let Svd { u, s, vh } = a.svd_compact(engine, &rows, &cols).unwrap();
        let sigma = with_diagonal(&s.materialize(engine).unwrap(), values);
        a = u
            .compose(engine, &sigma)
            .unwrap()
            .compose(engine, &vh)
            .unwrap();
    }
    Fixture { a, delta, c, dim }
}

type TrackedLoss<'a, R, D> =
    &'a dyn Fn(&mut AdSession<'_>, &Factors<TensorMap<R, D, Tracked>>) -> AdScalar;
type Loss<'a, R, D> = &'a dyn Fn(&mut CpuEngine, &Factors<TensorMap<R, D>>) -> Complex64;

/// A fixed dense tensor on `t`'s space, `sin(0.7 k) + i cos(1.3 k)` at
/// payload index `k` (its real part for a real payload).
fn c_on<R, D: TensorScalar>(t: &TensorMap<R, D>) -> TensorMap<R, D> {
    let data = (0..t.dense_data().unwrap().len())
        .map(|k| {
            let k = k as f64;
            <D as FactorScalar>::from_complex64(Complex64::new((0.7 * k).sin(), (1.3 * k).cos()))
        })
        .collect();
    t.with_data(data)
}

/// The first column (row) of the left (right) factor of every sector: the
/// part of a rank-deficient factorization that does not depend on the gauge.
fn leading<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Factors<TensorMap<R, D, S>>,
    lq: bool,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: RestrictExec<R, D>,
{
    let [left, right] = f;
    let (factor, axis) = if lq {
        (right, 0)
    } else {
        (left, left.codomain_rank())
    };
    let bond = if lq {
        right.codomain()[0].clone()
    } else {
        left.domain()[0].clone()
    };
    let first = LegSelection::try_new(
        &bond,
        bond.sectors()
            .unwrap()
            .into_iter()
            .map(|sector| (sector, 0..1)),
    )
    .unwrap();
    factor.restrict_leg(&mut *cx, &[(axis, &first)]).unwrap()
}

impl<R, D> Fixture<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    fn grad(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        lq: bool,
        tracked: TrackedLoss<'_, R, D>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        AdRuntime::new().unwrap().session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let a = s.variable(&self.a)?;
            let (rows, cols) = roles(&a);
            let f = if lq {
                let Lq { l, q } = a.lq_compact(s, &rows, &cols).unwrap();
                [l, q]
            } else {
                let Qr { q, r } = a.qr_compact(s, &rows, &cols).unwrap();
                [q, r]
            };
            let loss = tracked(s, &f);
            let grad = s.grad(&loss, &a)?;
            Ok((grad, s.cautions()))
        })
    }

    /// `(L(A + hδ) − L(A − hδ)) / 2h`, extrapolated from `h` and `h/2`.
    fn central(&self, engine: &mut CpuEngine, lq: bool, loss: Loss<'_, R, D>) -> f64 {
        let mut at = |step: f64| {
            let mut value = |step: f64| {
                let a = self
                    .a
                    .axpby(engine, D::from_real(1.0), &self.delta, D::from_real(step))
                    .unwrap();
                let f = untracked(engine, &a, lq);
                loss(engine, &f).re
            };
            (value(step) - value(-step)) / (2.0 * step)
        };
        let (full, half) = (at(STEP), at(STEP / 2.0));
        (4.0 * half - full) / 3.0
    }

    fn check_loss(
        &self,
        engine: &mut CpuEngine,
        lq: bool,
        tracked: TrackedLoss<'_, R, D>,
        loss: Loss<'_, R, D>,
    ) -> TensorMap<R, D> {
        let (grad, cautions) = self.grad(engine, STRICT, lq, tracked).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.central(engine, lq, loss);
        let got = tk_inner(&grad, &self.delta, &self.dim).re;
        let terms = self.a.dense_data().unwrap().len();
        assert_close_scaled("grad", got, expected, terms, 2.0 / STEP);
        grad
    }

    /// `Re inner(C, left · right) = Re inner(C, A)` has the exact gradient
    /// `C`; `Re inner(C_k, factor_k)` of each factor alone passes central
    /// differences (for the triangular factor, `C_k` is dense, so its
    /// entries off the triangle must not reach the gradient). Returns the
    /// gradient of the right-factor loss.
    fn check(&self, engine: &mut CpuEngine, lq: bool) -> TensorMap<R, D> {
        let (grad, cautions) = self
            .grad(engine, STRICT, lq, &|s, [left, right]| {
                let c = s.constant(&self.c).unwrap();
                let y = left.compose(s, right).unwrap();
                c.inner(s, &y).unwrap()
            })
            .unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.c.dense_data().unwrap();
        assert_slices_close_scaled(
            "grad",
            grad.dense_data().unwrap(),
            expected,
            expected.len(),
            8.0,
        );
        let f = untracked(engine, &self.a, lq);
        let constants = [c_on(&f[0]), c_on(&f[1])];
        let mut last = None;
        for (index, constant) in constants.iter().enumerate() {
            last = Some(self.check_loss(
                engine,
                lq,
                &|s, f| {
                    let c = s.constant(constant).unwrap();
                    c.inner(s, &f[index]).unwrap()
                },
                &|e, f| constant.inner(e, &f[index]).unwrap().widen_complex(),
            ));
        }
        last.unwrap()
    }
}

/// Tall blocks (`V ⊗ V ← V`: `Q` has a complement, `L` a lower block
/// `L₂₁`) and wide ones (`V ← V ⊗ V`: `R` has a right block `R₁₂`, `Q` a
/// complement).
#[test]
fn qr_lq_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    for shape in [(2, 1), (1, 2)] {
        for lq in [false, true] {
            fixture::<_, f64>(engine, &u1_leg(), shape, |_| 1.0, None).check(engine, lq);
            fixture::<_, Complex64>(engine, &u1_leg(), shape, |_| 1.0, None).check(engine, lq);
        }
    }
}

#[test]
fn qr_lq_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    for shape in [(2, 1), (1, 2)] {
        for lq in [false, true] {
            fixture::<_, f64>(engine, &su2_leg(), shape, su2_dim, None).check(engine, lq);
            fixture::<_, Complex64>(engine, &su2_leg(), shape, su2_dim, None).check(engine, lq);
        }
    }
}

#[test]
fn qr_lq_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    for lq in [false, true] {
        fixture::<_, f64>(engine, &fermion_leg(), (2, 1), |_| 1.0, None).check(engine, lq);
        fixture::<_, Complex64>(engine, &fermion_leg(), (2, 1), |_| 1.0, None).check(engine, lq);
    }
}

#[cfg(feature = "cgc-gen")]
#[test]
fn qr_lq_derivatives_su3() {
    let engine = &mut CpuEngine::serial();
    let (leg, dim) = su3_leg();
    for lq in [false, true] {
        fixture::<_, f64>(engine, &leg, (1, 1), dim, None).check(engine, lq);
        fixture::<_, Complex64>(engine, &leg, (1, 1), dim, None).check(engine, lq);
    }
}

/// Negative control: the flat-metric gradient of `Re inner(C_R, R)` fails
/// the TensorKit-metric oracle on SU(2).
#[test]
fn flat_metric_qr_fails_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = fixture::<_, f64>(engine, &su2_leg(), (2, 1), su2_dim, None);
    let flat = flat_metric(&fixture.check(engine, false), su2_dim);
    let constant = c_on(&untracked(engine, &fixture.a, false)[1]);
    let expected = fixture.central(engine, false, &|e, f| {
        constant.inner(e, &f[1]).unwrap().widen_complex()
    });
    let got = tk_inner(&flat, &fixture.delta, &su2_dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the flat-metric gradient {got} passed the oracle {expected}"
    );
}

/// The tracked factors are the untracked ones bit for bit, and forward mode
/// is refused.
#[test]
fn tracked_qr_lq_run_the_untracked_kernels() {
    let engine = &mut CpuEngine::serial();
    let fixture = fixture::<_, Complex64>(engine, &su2_leg(), (1, 2), su2_dim, None);
    for (lq, operation) in [
        (false, "qr_compact in forward mode"),
        (true, "lq_compact in forward mode"),
    ] {
        let expected = untracked(engine, &fixture.a, lq);
        let (left, right, forward) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                s.set_factorization_tol(STRICT)?;
                let a = s.variable(&fixture.a)?;
                let (rows, cols) = roles(&a);
                let [left, right] = if lq {
                    let Lq { l, q } = a.lq_compact(s, &rows, &cols).unwrap();
                    [l, q]
                } else {
                    let Qr { q, r } = a.qr_compact(s, &rows, &cols).unwrap();
                    [q, r]
                };
                let forward = s.jvp(&left, &a, &fixture.delta).unwrap_err();
                Ok::<_, Error>((s.value(&left)?, s.value(&right)?, forward))
            })
            .unwrap();
        assert_eq!(
            left.dense_data().unwrap(),
            expected[0].dense_data().unwrap()
        );
        assert_eq!(
            right.dense_data().unwrap(),
            expected[1].dense_data().unwrap()
        );
        assert_eq!(forward, Error::UnsupportedAutodiff { operation });
    }
}

/// Every sector of order at least 2 loses its smallest singular value, so
/// its last pivot `R_kk` (`L_kk`) is rounding noise and the rank is `k − 1`.
fn deficient(k: usize) -> Vec<f64> {
    (0..k)
        .map(|i| {
            if k > 1 && i == k - 1 {
                0.0
            } else {
                0.5 + 0.75 * (k - 1 - i) as f64
            }
        })
        .collect()
}

/// A rank-deficient block: the leading column of `Q` (row of `Q` for LQ),
/// a smooth function of `A` there, passes central differences under
/// `Strict`; `Re inner(C, Q R)` puts cotangent on the trailing triangle
/// past the rank, which MatrixAlgebraKit counts as gauge-dependent
/// (`src/pullbacks/qr.jl:34-44`, `lq.jl:35-45`): `Strict` refuses it and
/// `Broadened` records a caution for it, with no gap.
#[test]
fn rank_deficient_qr_lq_su2() {
    let engine = &mut CpuEngine::serial();
    for (shape, lq) in [((2, 1), false), ((1, 2), true)] {
        let fixture = fixture::<_, Complex64>(engine, &su2_leg(), shape, su2_dim, Some(&deficient));
        let f = untracked(engine, &fixture.a, lq);
        let constant = c_on(&leading(engine, &f, lq));
        fixture.check_loss(
            engine,
            lq,
            &|s, f| {
                let c = s.constant(&constant).unwrap();
                let y = leading(s, f, lq);
                c.inner(s, &y).unwrap()
            },
            &|e, f| {
                let y = leading(e, f, lq);
                constant.inner(e, &y).unwrap().widen_complex()
            },
        );
        let product =
            |s: &mut AdSession<'_>, [left, right]: &Factors<TensorMap<_, Complex64, Tracked>>| {
                let c = s.constant(&fixture.c).unwrap();
                let y = left.compose(s, right).unwrap();
                c.inner(s, &y).unwrap()
            };
        let operation = if lq { "lq_compact" } else { "qr_compact" };
        let refused = fixture.grad(engine, STRICT, lq, &product).unwrap_err();
        assert!(
            matches!(refused, Error::GaugeDependentCotangent { operation: o, .. } if o == operation),
            "{refused:?}"
        );
        let broadened = FactorizationAdTol {
            policy: DegeneracyPolicy::Broadened { epsilon: 1e-6 },
            ..STRICT
        };
        let (_, cautions) = fixture.grad(engine, broadened, lq, &product).unwrap();
        assert!(!cautions.is_empty());
        for caution in &cautions {
            assert_eq!(caution.operation, operation);
            assert!(
                caution.smallest_gap.is_infinite() && caution.gauge_residual > STRICT.gauge_atol
            );
        }
    }
}
