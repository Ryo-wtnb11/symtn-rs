//! Tracked `scale` and `inner` against independent oracles: central finite
//! differences of untracked evaluations, read through TensorKit's
//! dimension-weighted inner product written out here from the blocks and
//! hand-coded quantum dimensions (U(1): 1; SU(2): 2j + 1; Fibonacci: 1 and
//! the golden ratio). The perturbations are random tensors on the input's
//! spaces, so they stay in the symmetric (reduced-block) space.

use std::sync::Arc;

use num_complex::Complex64;

use super::*;
use crate::su2::{su2_irrep, su2_rule};
use crate::tables::{fib_object, table_fibonacci, TableObject};
use crate::test_numerics::numerics::{assert_close_scaled, assert_slices_close_scaled, Numeric};

/// The finite-difference step; the central difference of these quadratic
/// losses is exact, so only rounding, amplified by `1 / STEP`, remains.
const STEP: f64 = 1e-3;

/// `Σ_c dim(c) · Σ_ij conj(a_c[i,j]) b_c[i,j]`, TensorKit's `inner`.
fn tk_inner<R, D>(
    a: &TensorMap<R, D>,
    b: &TensorMap<R, D>,
    dim: &dyn Fn(&R::Sector) -> f64,
) -> Complex64
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let mut total = Complex64::new(0.0, 0.0);
    for ((sector, x), (_, y)) in a.blocks().unwrap().zip(b.blocks().unwrap()) {
        let mut block = Complex64::new(0.0, 0.0);
        for row in 0..x.rows() {
            for col in 0..x.cols() {
                let (x, y) = (x.get(row, col).unwrap(), y.get(row, col).unwrap());
                block += x.widen_complex().conj() * y.widen_complex();
            }
        }
        total += block * dim(&sector);
    }
    total
}

/// One fixture: the input, an output cotangent, a perturbation, the factor
/// and the dimension of each sector. `phases` are the perturbation
/// directions: `1`, and `i` for a complex payload.
struct Case<R: TypedSectorAdmission, D> {
    x: TensorMap<R, D>,
    cotangent: TensorMap<R, D>,
    delta: TensorMap<R, D>,
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
}

fn case<R, D>(
    engine: &mut CpuEngine,
    leg: GradedSpace<R>,
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
) -> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let runtime = Runtime::new();
    let rand = |engine: &mut CpuEngine, seed| {
        TensorMap::<R, D>::rand_with_seed(engine, &runtime, [&leg, &leg], [&leg], seed).unwrap()
    };
    Case {
        x: rand(engine, 1),
        cotangent: rand(engine, 2),
        delta: rand(engine, 3),
        alpha,
        phases,
        dim,
    }
}

impl<R, D> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric,
{
    /// `x + step · phase · delta`.
    fn moved(&self, engine: &mut CpuEngine, step: f64, phase: D) -> TensorMap<R, D> {
        self.x
            .axpby(
                engine,
                D::from_real(1.0),
                &self.delta,
                phase * D::from_real(step),
            )
            .unwrap()
    }

    /// `(f(x + h·phase·δ) - f(x - h·phase·δ)) / 2h`.
    fn central(
        &self,
        engine: &mut CpuEngine,
        phase: D,
        f: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> f64,
    ) -> f64 {
        let plus = self.moved(engine, STEP, phase);
        let minus = self.moved(engine, -STEP, phase);
        (f(engine, &plus) - f(engine, &minus)) / (2.0 * STEP)
    }

    /// [`Self::central`] extrapolated from steps `h` and `h/2`, exact up to
    /// rounding for a loss of degree at most four in the step.
    fn central_quartic(
        &self,
        engine: &mut CpuEngine,
        phase: D,
        f: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> f64,
    ) -> f64 {
        let at = |engine: &mut CpuEngine, step: f64| {
            let plus = self.moved(engine, step, phase);
            let minus = self.moved(engine, -step, phase);
            (f(engine, &plus) - f(engine, &minus)) / (2.0 * step)
        };
        let (full, half) = (at(engine, STEP), at(engine, STEP / 2.0));
        (4.0 * half - full) / 3.0
    }

    /// [`Self::central`] of a complex function.
    fn central_complex(
        &self,
        engine: &mut CpuEngine,
        phase: D,
        f: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> Complex64,
    ) -> Complex64 {
        let plus = self.moved(engine, STEP, phase);
        let minus = self.moved(engine, -STEP, phase);
        (f(engine, &plus) - f(engine, &minus)) / (2.0 * STEP)
    }

    /// The VJP and JVP of tracked `scale` match central differences of the
    /// untracked one: `Re inner(vjp, δ) = d Re inner(c, αx)` and
    /// `jvp(δ) = d(αx)`.
    fn check_scale(&self, engine: &mut CpuEngine) {
        let ad = AdRuntime::new().unwrap();
        let alpha = self.alpha;
        let (vjp, jvps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let y = x.scale(s, alpha).unwrap();
                let vjp = s.vjp(&y, &x, &self.cotangent).unwrap();
                let jvps = self
                    .phases
                    .iter()
                    .map(|&phase| {
                        let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                        s.jvp(&y, &x, &tangent).unwrap()
                    })
                    .collect::<Vec<_>>();
                Ok::<_, Error>((vjp, jvps))
            })
            .unwrap();
        for (&phase, jvp) in self.phases.iter().zip(&jvps) {
            let loss = |engine: &mut CpuEngine, x: &TensorMap<R, D>| {
                tk_inner(&self.cotangent, &x.scale(engine, alpha).unwrap(), &self.dim).re
            };
            let tangent = self.delta.scale(engine, phase).unwrap();
            let expected = self.central(engine, phase, loss);
            let got = tk_inner(&vjp, &tangent, &self.dim).re;
            assert_close_scaled(
                "vjp",
                got,
                expected,
                self.x.dense_data().unwrap().len(),
                1.0 / STEP,
            );

            let plus = self
                .moved(engine, STEP, phase)
                .scale(engine, alpha)
                .unwrap();
            let minus = self
                .moved(engine, -STEP, phase)
                .scale(engine, alpha)
                .unwrap();
            let difference = plus
                .axpby(
                    engine,
                    D::from_real(0.5 / STEP),
                    &minus,
                    D::from_real(-0.5 / STEP),
                )
                .unwrap();
            assert_slices_close_scaled(
                "jvp",
                jvp.dense_data().unwrap(),
                difference.dense_data().unwrap(),
                1,
                1.0 / STEP,
            );
        }
    }

    /// The gradient of `inner(αx, αx)` (TensorKit `norm(αx)^2`) satisfies
    /// `Re inner(grad, δ) = d norm(αx)^2` in TensorKit's metric, and its
    /// JVP is the same derivative. A gradient in the flat payload metric
    /// would be off by `dim(c)` per sector.
    fn check_norm2(&self, engine: &mut CpuEngine) {
        let ad = AdRuntime::new().unwrap();
        let alpha = self.alpha;
        let (grad, jvps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let y = x.scale(s, alpha).unwrap();
                let loss = y.inner(s, &y).unwrap();
                let grad = s.grad(&loss, &x).unwrap();
                let jvps = self
                    .phases
                    .iter()
                    .map(|&phase| {
                        let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                        let tangent = host_tensor(tangent.dense_data().unwrap()).unwrap();
                        let value = s
                            .runtime
                            .eager
                            .with_eager_session(&mut *s.engine, |session| {
                                let tangent = session.constant_from(tangent)?;
                                session.jvp(&loss.value, payload(&x).unwrap(), &tangent)
                            })
                            .unwrap();
                        value.value().unwrap().as_slice::<D>().unwrap()[0]
                    })
                    .collect::<Vec<_>>();
                Ok::<_, Error>((grad, jvps))
            })
            .unwrap();
        for (&phase, &jvp) in self.phases.iter().zip(&jvps) {
            let loss = |engine: &mut CpuEngine, x: &TensorMap<R, D>| {
                let y = x.scale(engine, alpha).unwrap();
                tk_inner(&y, &y, &self.dim).re
            };
            let expected = self.central(engine, phase, loss);
            let tangent = self.delta.scale(engine, phase).unwrap();
            let terms = self.x.dense_data().unwrap().len();
            let got = tk_inner(&grad, &tangent, &self.dim).re;
            assert_close_scaled("grad", got, expected, terms, 1.0 / STEP);
            assert_close_scaled("jvp", jvp.widen_complex().re, expected, terms, 1.0 / STEP);
        }
    }

    /// A payload scaled by a tracked scalar: `y = α(x)·x` with
    /// `α(x) = inner(c, x)` and the loss `inner(y, y)`, so the gradient
    /// reaches `x` through the payload and through `α`. The transpose toward
    /// `α` is the weighted inner product; a flat one misses `dim(c)` and
    /// fails on SU(2) and Fibonacci.
    fn check_scale_by_tracked(&self, engine: &mut CpuEngine) {
        let ad = AdRuntime::new().unwrap();
        let grad = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let c = s.constant(&self.cotangent).unwrap();
                let alpha = c.inner(s, &x).unwrap();
                let op = ScaleByOp(Weighted::of(x.logical_space()).unwrap());
                let value = record(
                    &mut s.engines(),
                    Arc::new(op),
                    &[payload(&x)?, &alpha.value],
                )?;
                let y = x.published(x.logical_space().clone(), Tracked { value });
                let loss = y.inner(s, &y).unwrap();
                Ok::<_, Error>(s.grad(&loss, &x).unwrap())
            })
            .unwrap();
        for &phase in &self.phases {
            let loss = |engine: &mut CpuEngine, x: &TensorMap<R, D>| {
                let alpha = D::from_complex64(tk_inner(&self.cotangent, x, &self.dim));
                let y = x.scale(engine, alpha).unwrap();
                tk_inner(&y, &y, &self.dim).re
            };
            let expected = self.central_quartic(engine, phase, loss);
            let tangent = self.delta.scale(engine, phase).unwrap();
            let got = tk_inner(&grad, &tangent, &self.dim).re;
            let terms = self.x.dense_data().unwrap().len();
            assert_close_scaled("grad", got, expected, terms, 2.0 / STEP);
        }
    }
}

impl<R> Case<R, Complex64>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorConstructionDispatch<R, Complex64>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>,
{
    /// `inner` is conjugate-linear in its first slot and linear in its
    /// second. With a constant `c` (the fixture's cotangent), the complex JVPs
    /// of `inner(αx, c)` and `inner(c, αx)` match finite differences in both
    /// parts, and their VJPs for a non-real scalar seed `s` satisfy
    /// `Re inner(vjp, δ) = Re(conj(s) · d inner)`.
    fn check_inner_slots(&self, engine: &mut CpuEngine) {
        let seed = Complex64::new(0.4, -1.1);
        let ad = AdRuntime::new().unwrap();
        let alpha = self.alpha;
        let (jvps, vjps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let c = s.constant(&self.cotangent).unwrap();
                let y = x.scale(s, alpha).unwrap();
                let losses = [y.inner(s, &c).unwrap(), c.inner(s, &y).unwrap()];
                let (mut jvps, mut vjps) = (Vec::new(), Vec::new());
                for loss in &losses {
                    for &phase in &self.phases {
                        let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                        let tangent = host_tensor(tangent.dense_data().unwrap()).unwrap();
                        let value = s
                            .runtime
                            .eager
                            .with_eager_session(&mut *s.engine, |session| {
                                let tangent = session.constant_from(tangent)?;
                                session.jvp(&loss.value, payload(&x).unwrap(), &tangent)
                            })
                            .unwrap();
                        jvps.push(value.value().unwrap().as_slice::<Complex64>().unwrap()[0]);
                    }
                    let cotangent = Tensor::from_vec_col_major(Vec::new(), vec![seed]).unwrap();
                    let value = s
                        .runtime
                        .eager
                        .with_eager_session(&mut *s.engine, |session| {
                            let cotangent = session.constant_from(cotangent)?;
                            session.vjp(&loss.value, payload(&x).unwrap(), &cotangent)
                        })
                        .unwrap();
                    vjps.push(untracked(&x, &value).unwrap());
                }
                Ok::<_, Error>((jvps, vjps))
            })
            .unwrap();
        let terms = self.x.dense_data().unwrap().len();
        for (slot, vjp) in vjps.iter().enumerate() {
            for (index, &phase) in self.phases.iter().enumerate() {
                let loss = |engine: &mut CpuEngine, x: &TensorMap<R, Complex64>| {
                    let y = x.scale(engine, alpha).unwrap();
                    if slot == 0 {
                        tk_inner(&y, &self.cotangent, &self.dim)
                    } else {
                        tk_inner(&self.cotangent, &y, &self.dim)
                    }
                };
                let expected = self.central_complex(engine, phase, loss);
                let jvp = jvps[slot * self.phases.len() + index];
                assert_close_scaled("jvp", jvp, expected, terms, 1.0 / STEP);
                let tangent = self.delta.scale(engine, phase).unwrap();
                let got = tk_inner(vjp, &tangent, &self.dim).re;
                let want = (seed.conj() * expected).re;
                assert_close_scaled("vjp", got, want, terms, 1.0 / STEP);
            }
        }
    }
}

fn u1_leg() -> GradedSpace<crate::sector::U1FusionRule> {
    use crate::sector::{U1FusionRule, U1Irrep};
    GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(-1, 2), (0, 3), (1, 2)].map(|(charge, n)| (U1Irrep::new(charge).unwrap(), n)),
    )
    .unwrap()
}

/// Twice-spin 0, 1, 2; the domain is this one leg, so the coupled sectors
/// are spin 0, 1/2 and 1 with `dim(c)` 1, 2 and 3.
fn su2_leg() -> GradedSpace<crate::su2::Su2Rule> {
    GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(0, 2), (1, 2), (2, 1)].map(|(doubled, n)| (su2_irrep(doubled), n)),
    )
    .unwrap()
}

fn su2_dim(sector: &crate::sector::LieIrrep) -> f64 {
    sector.dynkin().next().unwrap() as f64 + 1.0
}

fn fib_leg() -> GradedSpace<crate::tables::TableCategoryRule> {
    GradedSpace::try_new(
        Arc::new(table_fibonacci()),
        [(fib_object(1), 2), (fib_object(2), 3)],
    )
    .unwrap()
}

/// `dim(τ)` is the golden ratio.
fn fib_dim(sector: &TableObject) -> f64 {
    if *sector == fib_object(2) {
        (1.0 + 5.0_f64.sqrt()) / 2.0
    } else {
        1.0
    }
}

// Fibonacci's F-symbols are complex, so its payloads are complex only.
const REAL_ALPHA: f64 = 1.7;
const COMPLEX_ALPHA: Complex64 = Complex64::new(1.3, -0.6);

fn complex_phases() -> Vec<Complex64> {
    vec![Complex64::new(1.0, 0.0), Complex64::i()]
}

#[test]
fn scale_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_scale(engine);
    case(engine, u1_leg(), COMPLEX_ALPHA, complex_phases(), |_| 1.0).check_scale(engine);
}

#[test]
fn scale_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_scale(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_scale(engine);
}

#[test]
fn scale_derivatives_fibonacci() {
    let engine = &mut CpuEngine::serial();
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_scale(engine);
}

#[test]
fn norm2_gradient_u1() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_norm2(engine);
    case(engine, u1_leg(), COMPLEX_ALPHA, complex_phases(), |_| 1.0).check_norm2(engine);
}

#[test]
fn norm2_gradient_su2() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_norm2(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_norm2(engine);
}

#[test]
fn norm2_gradient_fibonacci() {
    let engine = &mut CpuEngine::serial();
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_norm2(engine);
}

/// An operation without a derivative rule refuses a tracked tensor by name
/// rather than computing on it untracked.
#[test]
fn tracked_axpby_unsupported() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let error = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x).unwrap();
            Ok::<_, Error>(x.axpby(s, 1.0, &x, 1.0).unwrap_err())
        })
        .unwrap();
    assert_eq!(error, Error::UnsupportedAutodiff { operation: "axpby" });
}

#[test]
fn scale_by_tracked_scalar_su2() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_scale_by_tracked(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim)
        .check_scale_by_tracked(engine);
}

#[test]
fn scale_by_tracked_scalar_fibonacci() {
    let engine = &mut CpuEngine::serial();
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim)
        .check_scale_by_tracked(engine);
}

#[test]
fn inner_slots_su2() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_inner_slots(engine);
}

#[test]
fn inner_slots_fibonacci() {
    let engine = &mut CpuEngine::serial();
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_inner_slots(engine);
}

/// `value` returns the tracked payload unchanged, and a tracked `scale`
/// computes bit for bit what the untracked one does (one kernel).
#[test]
fn value_matches_untracked() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    let scaled = fixture.x.scale(engine, COMPLEX_ALPHA).unwrap();
    let ad = AdRuntime::new().unwrap();
    let (leaf, result) = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x).unwrap();
            let y = x.scale(s, COMPLEX_ALPHA).unwrap();
            Ok::<_, Error>((s.value(&x).unwrap(), s.value(&y).unwrap()))
        })
        .unwrap();
    assert_eq!(leaf.dense_data().unwrap(), fixture.x.dense_data().unwrap());
    assert_eq!(result.dense_data().unwrap(), scaled.dense_data().unwrap());
}

/// A constant carries no gradient: differentiating with respect to it is
/// refused, not answered with zeros.
#[test]
fn constant_has_no_gradient() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let error = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x).unwrap();
            let c = s.constant(&fixture.cotangent).unwrap();
            let loss = x.inner(s, &c).unwrap();
            Ok::<_, Error>(s.grad(&loss, &c).unwrap_err())
        })
        .unwrap();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

/// A runtime serves one engine id: an engine under another id is refused
/// rather than replacing the modules the first one uses.
#[test]
fn second_engine_id_refused() {
    let ad = AdRuntime::new().unwrap();
    ad.session(&mut CpuEngine::serial(), |_| Ok::<_, Error>(()))
        .unwrap();
    let id = EngineId::new("symtn.test-cpu.v1").unwrap();
    let other = &mut CpuEngine::serial().with_runtime_engine_id(id);
    let error = ad.session(other, |_| Ok::<_, Error>(())).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}
