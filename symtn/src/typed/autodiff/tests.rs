//! Tracked operations against independent oracles: central finite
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
    case_on(engine, &leg, (2, 1), alpha, phases, dim)
}

/// [`case`] on `legs.0` copies of `leg` in the codomain and `legs.1` in the
/// domain.
fn case_on<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    legs: (usize, usize),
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
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; legs.0],
            vec![leg; legs.1],
            seed,
        )
        .unwrap()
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

/// [`case`] on rank-0 tensors. A rank-0 tensor has no leg to name its
/// provider, so each is the trace of a random `V ← V`.
fn rank0_case<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
) -> Case<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    let mut case = case_on(engine, leg, (1, 1), alpha, phases, dim);
    for t in [&mut case.x, &mut case.cotangent, &mut case.delta] {
        *t = t.trace_pairs(engine, &[(0, 1)]).unwrap();
    }
    case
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
                let op = ScaleByOp(Weighted::of(x.logical_space(), false).unwrap());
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

    /// [`Self::central`] of a complex function, extrapolated from steps `h`
    /// and `h/2` so the truncation error of a non-quadratic loss drops to
    /// `O(h⁴)`.
    fn central_extrapolated(
        &self,
        engine: &mut CpuEngine,
        phase: D,
        f: &dyn Fn(&mut CpuEngine, &TensorMap<R, D>) -> Complex64,
    ) -> Complex64 {
        let at = |engine: &mut CpuEngine, step: f64| {
            let plus = self.moved(engine, step, phase);
            let minus = self.moved(engine, -step, phase);
            (f(engine, &plus) - f(engine, &minus)) / (2.0 * step)
        };
        let (full, half) = (at(engine, STEP), at(engine, STEP / 2.0));
        (half * 4.0 - full) / 3.0
    }

    /// The VJP and JVP of a tensor-valued tracked op against central
    /// differences of its untracked twin `reference`, extrapolated from
    /// steps `h` and `h/2` so a nonlinear op is checked too: `Re inner(vjp,
    /// δ) = d Re inner(c, f(x))` with `c` on the output space, and `jvp(δ) =
    /// df(x)`.
    fn check_map(
        &self,
        engine: &mut CpuEngine,
        cotangent: &TensorMap<R, D>,
        tracked: impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> TensorMap<R, D, Tracked>,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
    ) {
        let ad = AdRuntime::new().unwrap();
        let (vjp, jvps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let y = tracked(s, &x);
                let vjp = s.vjp(&y, &x, cotangent).unwrap();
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
        let terms = self.x.dense_data().unwrap().len();
        for (&phase, jvp) in self.phases.iter().zip(&jvps) {
            let loss = |engine: &mut CpuEngine, x: &TensorMap<R, D>| {
                tk_inner(cotangent, &reference(engine, x), &self.dim)
            };
            let expected = self.central_extrapolated(engine, phase, &loss).re;
            let tangent = self.delta.scale(engine, phase).unwrap();
            let got = tk_inner(&vjp, &tangent, &self.dim).re;
            assert_close_scaled("vjp", got, expected, terms, 2.0 / STEP);

            let at = |engine: &mut CpuEngine, step: f64| {
                let plus = self.moved(engine, step, phase);
                let plus = reference(engine, &plus);
                let minus = self.moved(engine, -step, phase);
                let minus = reference(engine, &minus);
                let half = 0.5 / step;
                plus.axpby(engine, D::from_real(half), &minus, D::from_real(-half))
                    .unwrap()
            };
            let (full, half) = (at(engine, STEP), at(engine, STEP / 2.0));
            let difference = half
                .axpby(
                    engine,
                    D::from_real(4.0 / 3.0),
                    &full,
                    D::from_real(-1.0 / 3.0),
                )
                .unwrap();
            assert_slices_close_scaled(
                "jvp",
                jvp.dense_data().unwrap(),
                difference.dense_data().unwrap(),
                1,
                2.0 / STEP,
            );
        }
    }

    /// The gradient, JVP and (for a complex result) non-real-seed VJP of a
    /// scalar-valued tracked op against central differences of its
    /// untracked twin `reference`: `Re inner(grad, δ) = d Re f`, `jvp(δ) = df`, and
    /// `Re inner(vjp, δ) = Re(conj(seed)·df)`.
    fn check_scalar(
        &self,
        engine: &mut CpuEngine,
        tracked: impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> Complex64,
    ) -> TensorMap<R, D> {
        let seed = Complex64::new(0.4, -1.1);
        let ad = AdRuntime::new().unwrap();
        let (grad, jvps, vjp) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let loss = tracked(s, &x);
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
                        read_scalar(&value)
                    })
                    .collect::<Vec<_>>();
                let vjp = (loss.value.dtype() == DType::C64).then(|| {
                    let cotangent = Tensor::from_vec_col_major(Vec::new(), vec![seed]).unwrap();
                    let value = s
                        .runtime
                        .eager
                        .with_eager_session(&mut *s.engine, |session| {
                            let cotangent = session.constant_from(cotangent)?;
                            session.vjp(&loss.value, payload(&x).unwrap(), &cotangent)
                        })
                        .unwrap();
                    untracked(&x, &value).unwrap()
                });
                Ok::<_, Error>((grad, jvps, vjp))
            })
            .unwrap();
        let terms = self.x.dense_data().unwrap().len();
        for (&phase, &jvp) in self.phases.iter().zip(&jvps) {
            let expected = self.central_extrapolated(engine, phase, &reference);
            let tangent = self.delta.scale(engine, phase).unwrap();
            let got = tk_inner(&grad, &tangent, &self.dim).re;
            assert_close_scaled("grad", got, expected.re, terms, 2.0 / STEP);
            assert_close_scaled("jvp", jvp, expected, terms, 2.0 / STEP);
            if let Some(vjp) = &vjp {
                let got = tk_inner(vjp, &tangent, &self.dim).re;
                let want = (seed.conj() * expected).re;
                assert_close_scaled("vjp", got, want, terms, 2.0 / STEP);
            }
        }
        grad
    }

    /// `axpby` in each slot, the other operand a constant `c`.
    fn check_axpby(&self, engine: &mut CpuEngine) {
        let (alpha, beta) = (self.alpha, self.alpha * self.alpha + D::from_real(0.5));
        let c = &self.cotangent;
        self.check_map(
            engine,
            c,
            |s, x| {
                let c = s.constant(c).unwrap();
                x.axpby(s, alpha, &c, beta).unwrap()
            },
            |e, x| x.axpby(e, alpha, c, beta).unwrap(),
        );
        self.check_map(
            engine,
            c,
            |s, x| {
                let c = s.constant(c).unwrap();
                c.axpby(s, alpha, x, beta).unwrap()
            },
            |e, x| c.axpby(e, alpha, x, beta).unwrap(),
        );
    }

    /// `adjoint` onto the swapped space; its output cotangent lives there.
    fn check_adjoint(&self, engine: &mut CpuEngine) {
        let cotangent = self
            .cotangent
            .adjoint(engine)
            .unwrap()
            .materialize(engine)
            .unwrap();
        self.check_map(
            engine,
            &cotangent,
            |s, x| x.adjoint(s).unwrap(),
            |e, x| x.adjoint(e).unwrap().materialize(e).unwrap(),
        );
    }

    fn check_norm(&self, engine: &mut CpuEngine) -> TensorMap<R, D> {
        self.check_scalar(
            engine,
            |s, x| x.norm(s, 2.0).unwrap(),
            |e, x| Complex64::new(x.norm(e, 2.0).unwrap(), 0.0),
        )
    }

    /// `tr` of an endomorphism.
    fn check_tr(&self, engine: &mut CpuEngine) {
        self.check_scalar(
            engine,
            |s, x| x.tr(s).unwrap(),
            |e, x| x.tr(e).unwrap().widen_complex(),
        );
    }

    /// `scalar` of a rank-0 tensor.
    fn check_scalar_value(&self, engine: &mut CpuEngine) {
        self.check_scalar(
            engine,
            |s, x| x.scalar(s).unwrap(),
            |e, x| x.scalar(e).unwrap().widen_complex(),
        );
    }

    /// A composed loss, `norm(alpha·x† + beta·c†)`: adjoint, axpby and norm
    /// chained through their rules.
    fn check_composed_norm(&self, engine: &mut CpuEngine) {
        let alpha = self.alpha;
        let c = self
            .cotangent
            .adjoint(engine)
            .unwrap()
            .materialize(engine)
            .unwrap();
        self.check_scalar(
            engine,
            |s, x| {
                let c = s.constant(&c).unwrap();
                let a = x.adjoint(s).unwrap();
                a.axpby(s, alpha, &c, D::from_real(-0.7))
                    .unwrap()
                    .norm(s, 2.0)
                    .unwrap()
            },
            |e, x| {
                let a = x.adjoint(e).unwrap().materialize(e).unwrap();
                let y = a.axpby(e, alpha, &c, D::from_real(-0.7)).unwrap();
                Complex64::new(y.norm(e, 2.0).unwrap(), 0.0)
            },
        );
    }

    /// Tracked `normalize` against central differences of the untracked
    /// one, and its VJP of a cotangent `c` against TensorKit's
    /// `(c − Re inner(x̂, c)·x̂) / n`, `n = norm(x)` and `x̂ = x / n` written out
    /// from the weighted inner product: the gradient of `Re inner(c,
    /// normalize(x))`, orthogonal to `x`. Returns that VJP.
    fn check_normalize(&self, engine: &mut CpuEngine) -> TensorMap<R, D> {
        let c = &self.cotangent;
        self.check_map(
            engine,
            c,
            |s, x| x.normalize(s, 2.0).unwrap(),
            |e, x| x.normalize(e, 2.0).unwrap(),
        );
        let ad = AdRuntime::new().unwrap();
        let vjp = ad
            .session(engine, |s| {
                let x = s.variable(&self.x)?;
                let y = x.normalize(s, 2.0).unwrap();
                s.vjp(&y, &x, c)
            })
            .unwrap();
        let n = tk_inner(&self.x, &self.x, &self.dim).re.sqrt();
        let unit = self.x.scale(engine, D::from_real(1.0 / n)).unwrap();
        let along = tk_inner(&unit, c, &self.dim).re;
        let expected = c
            .axpby(
                engine,
                D::from_real(1.0 / n),
                &unit,
                D::from_real(-along / n),
            )
            .unwrap();
        let terms = self.x.dense_data().unwrap().len();
        assert_slices_close_scaled(
            "projected",
            vjp.dense_data().unwrap(),
            expected.dense_data().unwrap(),
            terms,
            1.0,
        );
        let size = tk_inner(&vjp, &vjp, &self.dim).re.sqrt() * n;
        let orthogonal = tk_inner(&vjp, &self.x, &self.dim).re;
        assert_close_scaled("orthogonal", orthogonal, 0.0, terms, size);
        vjp
    }

    /// Losses composed with `AdScalar` arithmetic, against central
    /// differences: `inner(c, x) / norm(x)` (a payload-dtype scalar over the
    /// `f64` norm) and `-(3 r - inner(x, x) r)` with `r = 1 / (norm(x) +
    /// 0.5)`, which reach `add`, `sub`, `mul`, `div`, `neg` and `recip` with
    /// tracked and plain operands.
    fn check_scalar_arithmetic(&self, engine: &mut CpuEngine) {
        let c = &self.cotangent;
        self.check_scalar(
            engine,
            |s, x| {
                let c = s.constant(c).unwrap();
                let n = x.norm(s, 2.0).unwrap();
                c.inner(s, x).unwrap().div(s, &n).unwrap()
            },
            |e, x| tk_inner(c, x, &self.dim) / x.norm(e, 2.0).unwrap(),
        );
        self.check_scalar(
            engine,
            |s, x| {
                let n = x.norm(s, 2.0).unwrap();
                let squared = x.inner(s, x).unwrap();
                let shifted = n.add(s, 0.5).unwrap().recip(s).unwrap();
                let product = squared.mul(s, &shifted).unwrap();
                shifted
                    .mul(s, 3.0)
                    .unwrap()
                    .sub(s, &product)
                    .unwrap()
                    .neg(s)
                    .unwrap()
            },
            |e, x| {
                let n = x.norm(e, 2.0).unwrap();
                let squared = tk_inner(x, x, &self.dim);
                let shifted = 1.0 / (n + 0.5);
                -(Complex64::new(3.0 * shifted, 0.0) - squared * shifted)
            },
        );
    }

    /// A composed loss on an endomorphism, `tr(alpha·x† + beta·x)`.
    fn check_composed_tr(&self, engine: &mut CpuEngine) {
        let alpha = self.alpha;
        self.check_scalar(
            engine,
            |s, x| {
                let a = x.adjoint(s).unwrap();
                a.axpby(s, alpha, x, D::from_real(0.3))
                    .unwrap()
                    .tr(s)
                    .unwrap()
            },
            |e, x| {
                let a = x.adjoint(e).unwrap().materialize(e).unwrap();
                let y = a.axpby(e, alpha, x, D::from_real(0.3)).unwrap();
                y.tr(e).unwrap().widen_complex()
            },
        );
    }
}

/// The value of a rank-0 eager result, widened.
fn read_scalar(value: &EagerTensor) -> Complex64 {
    let guard = value.value().unwrap();
    match value.dtype() {
        DType::F64 => Complex64::new(guard.as_slice::<f64>().unwrap()[0], 0.0),
        DType::C64 => guard.as_slice::<Complex64>().unwrap()[0],
        other => panic!("unexpected scalar dtype {other:?}"),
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
/// rather than computing on it untracked: `norm` with `p != 2` (TensorKit's
/// rule is `p = 2` only) and `axpby_into`, whose in-place destination an
/// eager value cannot honour.
#[test]
fn tracked_unsupported_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let (norm, into) = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x).unwrap();
            let mut y = s.variable(&fixture.cotangent).unwrap();
            let norm = x.norm(s, f64::INFINITY).unwrap_err();
            let into = x.axpby_into(s, Dest::scaled(&mut y, 1.0, 1.0)).unwrap_err();
            Ok::<_, Error>((norm, into))
        })
        .unwrap();
    assert_eq!(
        norm,
        Error::UnsupportedAutodiff {
            operation: "norm with p != 2"
        }
    );
    assert_eq!(
        into,
        Error::UnsupportedAutodiff {
            operation: "axpby_into"
        }
    );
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

/// `value` returns the tracked payload unchanged, and tracked `scale`,
/// `adjoint` and `norm` compute bit for bit what the untracked ones do (one
/// kernel each).
#[test]
fn value_matches_untracked() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    let scaled = fixture.x.scale(engine, COMPLEX_ALPHA).unwrap();
    let adjoint = fixture
        .x
        .adjoint(engine)
        .unwrap()
        .materialize(engine)
        .unwrap();
    let norm = fixture.x.norm(engine, 2.0).unwrap();
    let ad = AdRuntime::new().unwrap();
    let (leaf, result, tracked_adjoint, tracked_norm) = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x).unwrap();
            let y = x.scale(s, COMPLEX_ALPHA).unwrap();
            let a = x.adjoint(s).unwrap();
            let n = read_scalar(&x.norm(s, 2.0).unwrap().value).re;
            Ok::<_, Error>((s.value(&x)?, s.value(&y)?, s.value(&a)?, n))
        })
        .unwrap();
    assert_eq!(leaf.dense_data().unwrap(), fixture.x.dense_data().unwrap());
    assert_eq!(result.dense_data().unwrap(), scaled.dense_data().unwrap());
    assert_eq!(
        tracked_adjoint.dense_data().unwrap(),
        adjoint.dense_data().unwrap()
    );
    assert_eq!(tracked_norm.to_bits(), norm.to_bits());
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

#[test]
fn axpby_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_axpby(engine);
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_axpby(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_axpby(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_axpby(engine);
}

#[test]
fn adjoint_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_adjoint(engine);
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_adjoint(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_adjoint(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_adjoint(engine);
}

#[test]
fn norm_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_norm(engine);
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_norm(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_norm(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_norm(engine);
}

/// At `x = 0` the norm's gradient is zero, not NaN: TensorKit divides by
/// `hypot(norm, eps)`.
#[test]
fn norm_gradient_at_zero() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let zero = fixture.x.scale(engine, 0.0).unwrap();
    let ad = AdRuntime::new().unwrap();
    let grad = ad
        .session(engine, |s| {
            let x = s.variable(&zero).unwrap();
            let loss = x.norm(s, 2.0).unwrap();
            s.grad(&loss, &x)
        })
        .unwrap();
    assert!(grad.dense_data().unwrap().iter().all(|&value| value == 0.0));
}

/// The tracked gradient of `norm(x)` against TensorKit's
/// `x / hypot(norm(x), eps)`, `eps` the payload's machine epsilon; returns
/// the gradient.
fn check_norm_gradient<R, D>(engine: &mut CpuEngine, x: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric,
{
    let ad = AdRuntime::new().unwrap();
    let grad = ad
        .session(engine, |s| {
            let x = s.variable(x).unwrap();
            let loss = x.norm(s, 2.0).unwrap();
            s.grad(&loss, &x)
        })
        .unwrap();
    let h = x.norm(engine, 2.0).unwrap().hypot(D::EPS);
    let expected = x.scale(engine, D::from_real(1.0 / h)).unwrap();
    let data = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), data, data.len(), 1.0);
    grad
}

/// The norm's gradient is scale-invariant far above `sqrt(f64::MAX)`, where
/// `sqrt(n² + eps²)` would overflow, and is `x / eps` far below `eps`.
#[test]
fn norm_gradient_extreme_scales_su2() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).x;
    let unit = check_norm_gradient(engine, &x);
    let large = x.scale(engine, 1e160).unwrap();
    let large = check_norm_gradient(engine, &large);
    let data = unit.dense_data().unwrap();
    assert_slices_close_scaled("scale", large.dense_data().unwrap(), data, data.len(), 1.0);
    let small = x.scale(engine, 1e-170).unwrap();
    check_norm_gradient(engine, &small);
}

/// Single precision: the `f32` epsilon and the conversions between the
/// payload dtype and the `f64` norm.
#[test]
fn norm_gradient_single_precision_su2() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg(), 1.7_f32, vec![1.0], su2_dim).x;
    check_norm_gradient(engine, &x);
    let z = case(
        engine,
        su2_leg(),
        Complex32::new(1.3, -0.6),
        vec![],
        su2_dim,
    )
    .x;
    check_norm_gradient(engine, &z);
}

/// A unique-fusion norm whose squared sum leaves the `f64` range takes the
/// rescaling pass, which reads `dim(c)`: the tracked norm still equals the
/// untracked one bit for bit.
#[test]
fn norm_value_out_of_range_u1() {
    let engine = &mut CpuEngine::serial();
    let x = case_on(engine, &u1_leg(), (1, 1), REAL_ALPHA, vec![1.0], |_| 1.0).x;
    for scale in [1e-170, 1e170] {
        let x = x.scale(engine, scale).unwrap();
        let untracked = x.norm(engine, 2.0).unwrap();
        let ad = AdRuntime::new().unwrap();
        let tracked = ad
            .session(engine, |s| {
                let x = s.variable(&x).unwrap();
                Ok::<_, Error>(read_scalar(&x.norm(s, 2.0)?.value).re)
            })
            .unwrap();
        assert_eq!(tracked.to_bits(), untracked.to_bits(), "scale {scale:e}");
    }
}

/// `tr` on `V ⊗ V ← V ⊗ V`, where several fusion trees share a coupled
/// sector, so the identity it transposes to has off-diagonal tree blocks.
#[test]
fn tr_derivatives() {
    let engine = &mut CpuEngine::serial();
    let endo = (2, 2);
    case_on(engine, &u1_leg(), endo, REAL_ALPHA, vec![1.0], |_| 1.0).check_tr(engine);
    case_on(engine, &su2_leg(), endo, REAL_ALPHA, vec![1.0], su2_dim).check_tr(engine);
    case_on(
        engine,
        &su2_leg(),
        endo,
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_tr(engine);
    case_on(
        engine,
        &fib_leg(),
        endo,
        COMPLEX_ALPHA,
        complex_phases(),
        fib_dim,
    )
    .check_tr(engine);
}

#[test]
fn scalar_derivatives() {
    let engine = &mut CpuEngine::serial();
    rank0_case(engine, &u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0).check_scalar_value(engine);
    rank0_case(engine, &su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim)
        .check_scalar_value(engine);
}

#[test]
fn composed_norm_gradient() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_composed_norm(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_composed_norm(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_composed_norm(engine);
}

#[test]
fn composed_tr_gradient() {
    let engine = &mut CpuEngine::serial();
    let endo = (2, 2);
    case_on(
        engine,
        &su2_leg(),
        endo,
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_composed_tr(engine);
    case_on(
        engine,
        &fib_leg(),
        endo,
        COMPLEX_ALPHA,
        complex_phases(),
        fib_dim,
    )
    .check_composed_tr(engine);
}

/// `W·g` with `W = diag(dim(c))`: the gradient a rule set written in the
/// flat payload metric would return in place of the TensorKit one `g`.
fn flat_metric<R, D>(g: &TensorMap<R, D>, dim: fn(&R::Sector) -> f64) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let space = g.logical_space();
    let mut data = g.dense_data().unwrap().to_vec();
    let regions =
        crate::typed::numeric::sector_regions(space.space().structure(), space.space().nout())
            .unwrap();
    for region in regions.iter() {
        let sector = space.provider().try_decode_label(region.coupled()).unwrap();
        for value in &mut data[region.range()] {
            *value = *value * D::from_real(dim(&sector));
        }
    }
    g.with_data(data)
}

/// Negative control: the flat-metric gradient of `norm(x)` fails the
/// TensorKit-metric oracle on SU(2), where `dim(c)` reaches 3, though the
/// same check passes for the TensorKit gradient (`norm_derivatives`).
#[test]
fn flat_metric_gradient_fails_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let grad = fixture.check_norm(engine);
    let flat = flat_metric(&grad, su2_dim);
    let loss = |engine: &mut CpuEngine, x: &TensorMap<_, f64>| {
        Complex64::new(x.norm(engine, 2.0).unwrap(), 0.0)
    };
    let expected = fixture.central_extrapolated(engine, 1.0, &loss).re;
    let got = tk_inner(&flat, &fixture.delta, &su2_dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the flat-metric gradient {got} passed the oracle {expected}"
    );
}

#[test]
fn normalize_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_normalize(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim).check_normalize(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_normalize(engine);
}

/// Tracked `normalize` refuses a zero tensor as the untracked one does,
/// and computes bit for bit what the untracked one does in single
/// precision too (the reciprocal is rounded once, to the payload dtype).
#[test]
fn tracked_normalize_matches_untracked() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg(), 1.7_f32, vec![1.0], su2_dim).x;
    let zero = x.scale(engine, 0.0).unwrap();
    let untracked = x.normalize(engine, 2.0).unwrap();
    let ad = AdRuntime::new().unwrap();
    let (tracked, refused) = ad
        .session(engine, |s| {
            let x = s.variable(&x)?;
            let zero = s.variable(&zero)?;
            let refused = zero.normalize(s, 2.0).unwrap_err();
            let y = x.normalize(s, 2.0)?;
            Ok::<_, Error>((s.value(&y)?, refused))
        })
        .unwrap();
    assert_eq!(
        tracked.dense_data().unwrap(),
        untracked.dense_data().unwrap()
    );
    assert!(
        matches!(&refused, Error::InvalidArgument(reason) if reason.contains("norm is zero")),
        "{refused:?}"
    );
}

#[test]
fn scalar_arithmetic_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim).check_scalar_arithmetic(engine);
    case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim)
        .check_scalar_arithmetic(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim)
        .check_scalar_arithmetic(engine);
}

/// Single-precision arithmetic: `2 / (inner(x, x) + 0.5)` with `f32`
/// literals stays in the payload's precision (`f32`, `Complex32`), and its
/// gradient is TensorKit's `-4x / (inner(x, x) + 0.5)²`, written out here.
fn check_single_precision_arithmetic<R, D>(
    engine: &mut CpuEngine,
    x: &TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
) where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric,
{
    let ad = AdRuntime::new().unwrap();
    let (dtype, grad) = ad
        .session(engine, |s| {
            let x = s.variable(x)?;
            let loss = x
                .inner(s, &x)
                .unwrap()
                .add(s, 0.5_f32)?
                .recip(s)?
                .mul(s, 2.0_f32)?;
            Ok::<_, Error>((loss.value.dtype(), s.grad(&loss, &x)?))
        })
        .unwrap();
    assert_eq!(dtype, payload_dtype::<D>());
    let shifted = tk_inner(x, x, &dim).re + 0.5;
    let expected = x
        .scale(engine, D::from_real(-4.0 / (shifted * shifted)))
        .unwrap();
    let data = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), data, data.len(), 4.0);
}

/// The tenferro dtype of a payload scalar.
fn payload_dtype<D: TensorScalar>() -> DType {
    host_tensor(&[D::zero()]).unwrap().dtype()
}

#[test]
fn scalar_arithmetic_single_precision() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg(), 1.7_f32, vec![1.0], su2_dim).x;
    check_single_precision_arithmetic(engine, &x, su2_dim);
    let z = case(
        engine,
        su2_leg(),
        Complex32::new(1.3, -0.6),
        vec![],
        su2_dim,
    )
    .x;
    check_single_precision_arithmetic(engine, &z, su2_dim);
}

/// Negative control: the flat-metric gradient of `Re inner(c,
/// normalize(x))` fails the TensorKit-metric oracle on SU(2), though the
/// TensorKit one passes it (`normalize_derivatives`).
#[test]
fn flat_metric_normalize_fails_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let flat = flat_metric(&fixture.check_normalize(engine), su2_dim);
    let loss = |engine: &mut CpuEngine, x: &TensorMap<_, f64>| {
        tk_inner(
            &fixture.cotangent,
            &x.normalize(engine, 2.0).unwrap(),
            &su2_dim,
        )
    };
    let expected = fixture.central_extrapolated(engine, 1.0, &loss).re;
    let got = tk_inner(&flat, &fixture.delta, &su2_dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the flat-metric gradient {got} passed the oracle {expected}"
    );
}

impl<R, D> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric,
{
    /// A tracked tree transform against its untracked twin `reference`
    /// and TensorKit's pullback `pullback`, written out with the untracked
    /// operation on the output cotangent `y = reference(c)`: the VJP and JVP
    /// match central differences ([`Self::check_map`]); the value and the
    /// JVP are the untracked transform's bit for bit (one kernel); the VJP
    /// is `pullback(y)` bit for bit; and the adjoint identity
    /// `Re inner(T δ, y) = Re inner(δ, T† y)` holds in TensorKit's metric.
    fn check_transform(
        &self,
        engine: &mut CpuEngine,
        tracked: impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> TensorMap<R, D, Tracked>,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
        pullback: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
    ) {
        let y = reference(engine, &self.cotangent);
        self.check_map(engine, &y, &tracked, &reference);
        let ad = AdRuntime::new().unwrap();
        let (value, vjp, jvps) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x).unwrap();
                let out = tracked(s, &x);
                let vjp = s.vjp(&out, &x, &y).unwrap();
                let jvps = self
                    .phases
                    .iter()
                    .map(|&phase| {
                        let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                        let jvp = s.jvp(&out, &x, &tangent).unwrap();
                        (tangent, jvp)
                    })
                    .collect::<Vec<_>>();
                Ok::<_, Error>((s.value(&out)?, vjp, jvps))
            })
            .unwrap();
        assert_eq!(
            value.dense_data().unwrap(),
            reference(engine, &self.x).dense_data().unwrap()
        );
        assert_eq!(
            vjp.dense_data().unwrap(),
            pullback(engine, &y).dense_data().unwrap()
        );
        let terms = self.x.dense_data().unwrap().len();
        for (tangent, jvp) in &jvps {
            assert_eq!(
                jvp.dense_data().unwrap(),
                reference(engine, tangent).dense_data().unwrap()
            );
            let forward = tk_inner(jvp, &y, &self.dim).re;
            let backward = tk_inner(tangent, &vjp, &self.dim).re;
            assert_close_scaled("adjoint identity", backward, forward, terms, 4.0);
        }
    }

    /// `|Re inner(T δ, y) - Re inner(δ, z)|` relative to the first, in the
    /// metric with sector weights `dim`: zero (to rounding) exactly when
    /// `z = T† y` in that metric.
    fn adjoint_defect(
        &self,
        engine: &mut CpuEngine,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
        z: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
        dim: &dyn Fn(&R::Sector) -> f64,
    ) -> f64 {
        let y = reference(engine, &self.cotangent);
        let forward = tk_inner(&reference(engine, &self.delta), &y, dim).re;
        let backward = tk_inner(&self.delta, &z(engine, &y), dim).re;
        (forward - backward).abs() / forward.abs()
    }
}

/// `ℤ₂ᶠ × U(1)` with odd-parity charged sectors: its permutations carry
/// fermionic signs and its odd legs twist by `-1`.
fn fermion_leg() -> GradedSpace<
    crate::sector::ProductFusionRule<
        crate::sector::FermionParityFusionRule,
        crate::sector::U1FusionRule,
    >,
> {
    use crate::sector::{
        FermionParityFusionRule, FermionParityIrrep, ProductFusionRule, ProductSector,
        U1FusionRule, U1Irrep,
    };
    let sector = |odd: bool, charge| {
        let parity = if odd {
            FermionParityIrrep::ODD
        } else {
            FermionParityIrrep::EVEN
        };
        ProductSector::new(parity, U1Irrep::new(charge).unwrap())
    };
    GradedSpace::try_new(
        Arc::new(ProductFusionRule::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap()),
        [
            (sector(false, 0), 2),
            (sector(true, 1), 2),
            (sector(true, -1), 1),
        ],
    )
    .unwrap()
}

/// The fixture is `V ⊗ V ← V` (axes `0, 1 | 2`). `permute((2, 0), (1,))`
/// moves a leg across the boundary each way; TensorKit's pullback permutes
/// back with `invperm((2, 0, 1)) = (1, 2, 0)` split at the source codomain
/// rank 2.
fn check_permute<R, D>(engine: &mut CpuEngine, case: &Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    case.check_transform(
        engine,
        |s, x| x.permute(s, &[2, 0], &[1]).unwrap(),
        |e, x| x.permute(e, &[2, 0], &[1]).unwrap(),
        |e, y| y.permute(e, &[1, 2], &[0]).unwrap(),
    );
}

/// The planar rotation `transpose((1, 2), (0,))` and TensorKit's pullback
/// `transpose(invperm((1, 2, 0)) = (2, 0, 1))`, split at rank 2; and
/// `repartition` to one and to three codomain legs, pulled back by
/// `repartition` to two.
fn check_planar<R, D>(engine: &mut CpuEngine, case: &Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    case.check_transform(
        engine,
        |s, x| x.transpose(s, &[1, 2], &[0]).unwrap(),
        |e, x| x.transpose(e, &[1, 2], &[0]).unwrap(),
        |e, y| y.transpose(e, &[2, 0], &[1]).unwrap(),
    );
    for n in [1, 3] {
        case.check_transform(
            engine,
            |s, x| x.repartition(s, n).unwrap(),
            |e, x| x.repartition(e, n).unwrap(),
            |e, y| y.repartition(e, 2).unwrap(),
        );
    }
}

/// `braid((2, 0), (1,), levels = (2, 0, 1))`: TensorKit's `braid_pb` braids
/// back with `invperm` and the levels carried to the output axes,
/// `levels[p] = (1, 2, 0)`, so each strand keeps its level.
fn check_braid<R, D>(engine: &mut CpuEngine, case: &Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorTransformDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    case.check_transform(
        engine,
        |s, x| x.braid(s, &[2, 0], &[1], &[2, 0, 1]).unwrap(),
        |e, x| x.braid(e, &[2, 0], &[1], &[2, 0, 1]).unwrap(),
        |e, y| y.braid(e, &[1, 2], &[0], &[1, 2, 0]).unwrap(),
    );
}

/// `twist` of a codomain and a domain leg, pulled back by the inverse twist
/// (TensorKit `inv = !inv`).
fn check_twist<R, D>(engine: &mut CpuEngine, case: &Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorTwistDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    case.check_transform(
        engine,
        |s, x| x.twist(s, &[0, 2], Direction::Forward).unwrap(),
        |e, x| x.twist(e, &[0, 2], Direction::Forward).unwrap(),
        |e, y| y.twist(e, &[0, 2], Direction::Inverse).unwrap(),
    );
}

/// `flip` of a codomain and a domain leg, pulled back by the inverse flip
/// on the flipped space (TensorKit `inv = !inv`).
fn check_flip<R, D>(engine: &mut CpuEngine, case: &Case<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorConstructionDispatch<R, D>
        + TypedAdjointSpace<R>
        + TypedSpaceModeDispatch<R>
        + TypedTensorFlipDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    case.check_transform(
        engine,
        |s, x| x.flip(s, &[1, 2], Direction::Forward).unwrap(),
        |e, x| x.flip(e, &[1, 2], Direction::Forward).unwrap(),
        |e, y| y.flip(e, &[1, 2], Direction::Inverse).unwrap(),
    );
}

#[test]
fn tree_transform_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = case(engine, u1_leg(), COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    check_permute(engine, &real);
    check_permute(engine, &complex);
    check_planar(engine, &real);
    check_flip(engine, &complex);
}

/// SU(2): nontrivial F (recoupling across the boundary changes the coupled
/// sector, so `dim(c)` enters the adjoint); `flip` of legs already flipped
/// to dual takes TensorKit's `isdual` branch, the Frobenius-Schur phase
/// `χ = -1` of half-integer spins.
#[test]
fn tree_transform_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let complex = case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    check_permute(engine, &real);
    check_planar(engine, &real);
    check_braid(engine, &real);
    check_flip(engine, &real);
    check_permute(engine, &complex);
    check_planar(engine, &complex);
    check_braid(engine, &complex);
    check_flip(engine, &complex);
    let dual = dual_legs(engine, real);
    let flipped = dual.x.flip(engine, &[1, 2], Direction::Forward).unwrap();
    assert_ne!(
        flipped.dense_data().unwrap(),
        dual.x.dense_data().unwrap(),
        "no χ = -1 block: the isdual branch is not exercised"
    );
    check_flip(engine, &dual);
    let dual = dual_legs(engine, complex);
    check_flip(engine, &dual);
}

/// `case` with legs 1 and 2 of every tensor flipped to dual, so a further
/// `flip` of them takes TensorKit's `isdual` coefficient branch.
fn dual_legs<R, D>(engine: &mut CpuEngine, mut case: Case<R, D>) -> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorFlipDispatch<R, D>,
    D: TensorScalar,
{
    for t in [&mut case.x, &mut case.cotangent, &mut case.delta] {
        *t = t.flip(engine, &[1, 2], Direction::Forward).unwrap();
    }
    case
}

/// SU(3) through checked Generic fusion, `8 ⊕ 1 ⊕ 3 ⊕ 3̄`: `8 ⊗ 8 → 8`
/// has multiplicity 2 and `3`, `3̄` are not self-dual; with its Weyl
/// dimension `dim(p, q) = (p + 1)(q + 1)(p + q + 2) / 2`.
#[cfg(feature = "cgc-gen")]
#[allow(clippy::type_complexity)]
fn su3_leg() -> (
    GradedSpace<crate::sector::LieGroupFusionRule<crate::sector::CheckedGenericAdmissionMode>>,
    fn(&crate::sector::LieIrrep) -> f64,
) {
    use crate::sector::{CheckedGenericAdmissionMode, LieGroupFusionRule};
    let group = || fusion_symbols::lie::GroupId::su(3).unwrap();
    let irrep = |labels: &[i64]| {
        fusion_symbols::lie::LieGroup::new(group())
            .unwrap()
            .irrep(labels)
            .unwrap()
    };
    let leg = GradedSpace::try_new(
        Arc::new(LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(group()).unwrap()),
        [
            (irrep(&[1, 1]), 2),
            (irrep(&[0, 0]), 1),
            (irrep(&[1, 0]), 2),
            (irrep(&[0, 1]), 1),
        ],
    )
    .unwrap();
    fn su3_dim(sector: &crate::sector::LieIrrep) -> f64 {
        let mut dynkin = sector.dynkin();
        let (p, q) = (dynkin.next().unwrap() as f64, dynkin.next().unwrap() as f64);
        (p + 1.0) * (q + 1.0) * (p + q + 2.0) / 2.0
    }
    (leg, su3_dim)
}

/// SU(3) through checked Generic fusion: `8 ⊗ 8 → 8` with multiplicity 2
/// and the non-self-dual `3`, `3̄`; and the flat payload metric fails the
/// adjoint identity of a `repartition` there, as on SU(2).
#[cfg(feature = "cgc-gen")]
#[test]
fn tree_transform_derivatives_su3() {
    let (leg, su3_dim) = su3_leg();
    let engine = &mut CpuEngine::serial();
    let real = case(engine, leg.clone(), REAL_ALPHA, vec![1.0], su3_dim);
    let complex = case(engine, leg, COMPLEX_ALPHA, complex_phases(), su3_dim);
    check_permute(engine, &real);
    check_planar(engine, &real);
    check_braid(engine, &real);
    check_flip(engine, &real);
    check_permute(engine, &complex);
    check_planar(engine, &complex);
    check_braid(engine, &complex);
    check_flip(engine, &complex);
    let repartition = |e: &mut CpuEngine, x: &TensorMap<_, f64>| x.repartition(e, 1).unwrap();
    let back = |e: &mut CpuEngine, y: &TensorMap<_, f64>| y.repartition(e, 2).unwrap();
    assert!(real.adjoint_defect(engine, repartition, back, &su3_dim) < 1e-12);
    assert!(real.adjoint_defect(engine, repartition, back, &|_| 1.0) > 1e-3);
}

/// Fibonacci: anyonic R in `braid`, complex θ in `twist`, both with F.
#[test]
fn tree_transform_derivatives_fibonacci() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim);
    check_braid(engine, &fixture);
    check_planar(engine, &fixture);
    check_twist(engine, &fixture);
    check_flip(engine, &fixture);
}

/// `ℤ₂ᶠ × U(1)`: fermionic signs in `permute` and `braid`, `θ = -1` on odd
/// legs in `twist`.
#[test]
fn tree_transform_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, fermion_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = case(
        engine,
        fermion_leg(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    );
    check_permute(engine, &real);
    check_twist(engine, &real);
    check_permute(engine, &complex);
    check_braid(engine, &complex);
    check_twist(engine, &complex);
    check_planar(engine, &complex);
    check_flip(engine, &complex);
}

/// Composed losses: `norm(permute(x))` on SU(2) and `inner(c, braid(x))`
/// on Fibonacci, against central differences of the untracked losses.
#[test]
fn composed_tree_transform_losses() {
    let engine = &mut CpuEngine::serial();
    let su2 = case(engine, su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    su2.check_scalar(
        engine,
        |s, x| x.permute(s, &[2, 0], &[1]).unwrap().norm(s, 2.0).unwrap(),
        |e, x| {
            let norm = x.permute(e, &[2, 0], &[1]).unwrap().norm(e, 2.0).unwrap();
            Complex64::new(norm, 0.0)
        },
    );
    let fib = case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim);
    let levels = [2, 0, 1];
    let c = fib.cotangent.braid(engine, &[2, 0], &[1], &levels).unwrap();
    fib.check_scalar(
        engine,
        |s, x| {
            let c = s.constant(&c).unwrap();
            let y = x.braid(s, &[2, 0], &[1], &levels).unwrap();
            c.inner(s, &y).unwrap()
        },
        |e, x| tk_inner(&c, &x.braid(e, &[2, 0], &[1], &levels).unwrap(), &fib_dim),
    );
}

/// Negative controls of the adjoint identity, each of which the tracked
/// VJP passes (`tree_transform_derivatives_*`): the inverse transform is
/// not the adjoint in the flat payload metric once a leg crosses the
/// boundary of an SU(2) tensor; braiding back with the levels reversed
/// (`R` where `R⁻¹ = R†` belongs) and twisting back with `θ` instead of
/// `θ̄` both fail on Fibonacci.
#[test]
fn tree_transform_wrong_adjoints_fail() {
    let engine = &mut CpuEngine::serial();
    let su2 = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let repartition = |e: &mut CpuEngine, x: &TensorMap<_, f64>| x.repartition(e, 1).unwrap();
    let back = |e: &mut CpuEngine, y: &TensorMap<_, f64>| y.repartition(e, 2).unwrap();
    assert!(su2.adjoint_defect(engine, repartition, back, &su2_dim) < 1e-12);
    assert!(su2.adjoint_defect(engine, repartition, back, &|_| 1.0) > 1e-3);

    let fib = case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim);
    let braid = |e: &mut CpuEngine, x: &TensorMap<_, Complex64>| {
        x.braid(e, &[2, 0], &[1], &[2, 0, 1]).unwrap()
    };
    let back = |e: &mut CpuEngine, y: &TensorMap<_, Complex64>| {
        y.braid(e, &[1, 2], &[0], &[1, 2, 0]).unwrap()
    };
    let reversed = |e: &mut CpuEngine, y: &TensorMap<_, Complex64>| {
        y.braid(e, &[1, 2], &[0], &[1, 0, 2]).unwrap()
    };
    assert!(fib.adjoint_defect(engine, braid, back, &fib_dim) < 1e-12);
    assert!(fib.adjoint_defect(engine, braid, reversed, &fib_dim) > 1e-3);

    let twist = |e: &mut CpuEngine, x: &TensorMap<_, Complex64>| {
        x.twist(e, &[0, 2], Direction::Forward).unwrap()
    };
    assert!(fib.adjoint_defect(engine, twist, twist, &fib_dim) > 1e-3);
}

/// The tracked transform runs the untracked multiplicity-free seam once
/// forward (its executor) and once more for the VJP (the inverse
/// transform's executor): no second implementation, and recording itself
/// replays nothing.
#[test]
fn tracked_transform_runs_the_untracked_seam() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    ad.session(engine, |s| {
        let x = s.variable(&fixture.x)?;
        let calls = crate::typed::probe::record();
        let y = x.permute(s, &[2, 0], &[1])?;
        assert_eq!(
            calls.get(crate::typed::probe::Event::TreeTransformSeamCall),
            1
        );
        let cotangent = fixture.cotangent.permute(&mut *s.engine, &[2, 0], &[1])?;
        let calls = crate::typed::probe::record();
        s.vjp(&y, &x, &cotangent)?;
        assert_eq!(
            calls.get(crate::typed::probe::Event::TreeTransformSeamCall),
            1
        );
        Ok::<_, Error>(())
    })
    .unwrap();
}

/// A transform into a destination has no tracked form: an eager value is
/// immutable, so the `_into` family is refused by name.
#[test]
fn tracked_transform_into_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let error = ad
        .session(engine, |s| {
            let x = s.variable(&fixture.x)?;
            let mut y = x.permute(s, &[1, 0], &[2])?;
            Ok::<_, Error>(
                x.permute_into(s, &[1, 0], &[2], Dest::scaled(&mut y, 1.0, 0.0))
                    .unwrap_err(),
            )
        })
        .unwrap();
    assert_eq!(
        error,
        Error::UnsupportedAutodiff {
            operation: "permute_into, braid_into, transpose_into and repartition_into"
        }
    );
}

/// [`case`] on the given codomain and domain legs.
fn case_spaces<R, D>(
    engine: &mut CpuEngine,
    (codomain, domain): (&[&GradedSpace<R>], &[&GradedSpace<R>]),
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
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            seed,
        )
        .unwrap()
    };
    Case {
        x: rand(engine, 11),
        cotangent: rand(engine, 12),
        delta: rand(engine, 13),
        alpha,
        phases,
        dim,
    }
}

/// The contraction fixtures: `A = V ⊗ V ← V` and `B = V ⊗ V* ← V`, so
/// TensorKit's `space(A, ·) = (V, V, V*)` and `space(B, ·) = (V, V*, V*)`;
/// and `M = V ← V ⊗ V` to compose with `A`. Each is a [`Case`] whose `x` is
/// differentiated while the other operands stay constant.
struct ContractFixture<R: TypedSectorAdmission, D> {
    a: Case<R, D>,
    b: Case<R, D>,
    m: Case<R, D>,
}

fn contract_fixture<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
) -> ContractFixture<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let dual = leg.dual().unwrap();
    // One runtime for all three: operands of two runtimes are refused.
    let a = case_spaces(engine, (&[leg, leg], &[leg]), alpha, phases.clone(), dim);
    let rand =
        |engine: &mut CpuEngine, codomain: &[&GradedSpace<R>], domain: &[&GradedSpace<R>], seed| {
            TensorMap::<R, D>::rand_with_seed(
                engine,
                a.x.runtime(),
                codomain.iter().copied(),
                domain.iter().copied(),
                seed,
            )
            .unwrap()
        };
    let b_spaces: (&[&GradedSpace<R>], &[&GradedSpace<R>]) = (&[leg, &dual], &[leg]);
    let b = Case {
        x: rand(engine, b_spaces.0, b_spaces.1, 21),
        cotangent: rand(engine, b_spaces.0, b_spaces.1, 22),
        delta: rand(engine, b_spaces.0, b_spaces.1, 23),
        alpha,
        phases: phases.clone(),
        dim,
    };
    let m = Case {
        x: rand(engine, &[leg], &[leg, leg], 31),
        cotangent: rand(engine, &[leg], &[leg, leg], 32),
        delta: rand(engine, &[leg], &[leg, leg], 33),
        alpha,
        phases,
        dim,
    };
    ContractFixture { a, b, m }
}

/// Two contracted pairs, `(A1, B2)` and `(A2, B0)`, and the open legs
/// swapped across the boundary: `C = B1 ← A0`.
const SPEC_TWO: ContractSpec<'static> = ContractSpec {
    lhs: &[1, 2],
    rhs: &[2, 0],
    codomain: &[1],
    domain: &[0],
};

/// One contracted pair `(A2, B0)` and a mixed output order: `C = B2 ⊗ A0 ←
/// A1 ⊗ B1`.
const SPEC_ONE: ContractSpec<'static> = ContractSpec {
    lhs: &[2],
    rhs: &[0],
    codomain: &[3, 0],
    domain: &[1, 2],
};

/// TensorKit's `tensorcontract!` pullback of [`SPEC_TWO`], derived by hand
/// from `ext/TensorKitChainRulesCoreExt/tensoroperations.jl:60-150` with
/// `pA = ((0,), (1, 2))`, `pB = ((2, 0), (1,))`, `pAB = ((1,), (0,))`
/// (0-based): `ipAB = (1, 0)`, `pΔC = ((1,), (0,))`.
///
/// - `ΔA`: `tB = twist(B, [non-dual of (2, 0)] ++ [dual of (1,)]) =
///   twist(B, (0, 1))`; `reverse(pB) = ((1,), (2, 0))` in `B†`'s axes
///   (`adjointtensorindex`: `0 → 1`, `1 → 2`, `2 → 0`) is `((2,), (0, 1))`;
///   `ipA = ((0, 1), (2,))`. As a `ContractSpec` on `(ΔC, tB†)`: contract
///   `ΔC` axis 0 with `tB†` axis 2, open legs `ΔC1, tB†0, tB†1` in place.
/// - `ΔB`: `tA = twist(A, [dual of (0,)] ++ [non-dual of (1, 2)]) =
///   twist(A, (1,))`; `reverse(pA) = ((1, 2), (0,))` in `A†`'s axes is
///   `((2, 0), (1,))`; `ipB = invperm((2, 0, 1)) = ((1, 2), (0,))`, whose
///   TensorKit labels `(A†2, A†0, ΔC0)` are `ContractSpec` labels
///   `(1, 0, 2)`.
fn spec_two_pullbacks() -> [(ContractSpec<'static>, &'static [usize]); 2] {
    [
        (
            ContractSpec {
                lhs: &[0],
                rhs: &[2],
                codomain: &[0, 1],
                domain: &[2],
            },
            &[0, 1],
        ),
        (
            ContractSpec {
                lhs: &[1],
                rhs: &[1],
                codomain: &[0, 2],
                domain: &[1],
            },
            &[1],
        ),
    ]
}

/// `A`'s dual leg `A2` and `B`'s non-dual leg `B0` open, the pair `(A1, B1)`
/// contracted: `C = A0 ⊗ B0 ← A2 ⊗ B2`. Each pullback then contracts a dual
/// leg of its second operand (`B†1`, the dual of `B0`; `ΔC2`, carrying
/// `A2`), so its own supertrace twist is exercised, and `tA` twists the
/// dual open `A2`.
const SPEC_OPEN_DUAL: ContractSpec<'static> = ContractSpec {
    lhs: &[1],
    rhs: &[1],
    codomain: &[0, 2],
    domain: &[1, 3],
};

/// [`spec_two_pullbacks`] for [`SPEC_OPEN_DUAL`]: `pA = ((0, 2), (1,))`,
/// `pB = ((1,), (0, 2))`, `pAB = ((0, 2), (1, 3))`, `ipAB = (0, 2, 1, 3)`,
/// `pΔC = ((0, 2), (1, 3))`.
///
/// - `ΔA`: `tB = twist(B, [non-dual of (1,)] ++ [dual of (0, 2)]) =
///   twist(B, (2,))`; `reverse(pB) = ((0, 2), (1,))` in `B†`'s axes is
///   `((1, 0), (2,))`; `ipA = invperm((0, 2, 1)) = ((0, 2), (1,))` over
///   labels `(ΔC0, ΔC2, B†2) = (0, 1, 2)`.
/// - `ΔB`: `tA = twist(A, [dual of (0, 2)] ++ [non-dual of (1,)]) =
///   twist(A, (2, 1))`; `reverse(pA) = ((1,), (0, 2))` in `A†`'s axes is
///   `((2,), (1, 0))`, contracted with `ΔC`'s `(0, 2)`; `ipB =
///   invperm((1, 0, 2)) = ((1, 0), (2,))` over labels `(A†2, ΔC1, ΔC3) =
///   (0, 1, 2)`.
fn spec_open_dual_pullbacks() -> [(ContractSpec<'static>, &'static [usize]); 2] {
    [
        (
            ContractSpec {
                lhs: &[1, 3],
                rhs: &[1, 0],
                codomain: &[0, 2],
                domain: &[1],
            },
            &[2],
        ),
        (
            ContractSpec {
                lhs: &[1, 0],
                rhs: &[0, 2],
                codomain: &[1, 0],
                domain: &[2],
            },
            &[2, 1],
        ),
    ]
}

/// [`spec_two_pullbacks`] for [`SPEC_ONE`]: `pA = ((0, 1), (2,))`, `pB =
/// ((0,), (1, 2))`, `pAB = ((3, 0), (1, 2))`, `ipAB = (1, 2, 3, 0)`, `pΔC =
/// ((1, 2), (3, 0))`. `ΔA`: `tB = twist(B, (0,) ++ (1, 2))`, `B†` axes
/// `((2, 0), (1,))`; `ΔB`: `tA` twists nothing (`A2` is dual, `A0`, `A1`
/// are not), `A†` axes `((0,), (1, 2))`, `ipB = ((0, 1), (2,))` over labels
/// `(A†0, ΔC3, ΔC0) = (0, 2, 1)`.
fn spec_one_pullbacks() -> [(ContractSpec<'static>, &'static [usize]); 2] {
    [
        (
            ContractSpec {
                lhs: &[3, 0],
                rhs: &[2, 0],
                codomain: &[0, 1],
                domain: &[2],
            },
            &[0, 1, 2],
        ),
        (
            ContractSpec {
                lhs: &[1, 2],
                rhs: &[1, 2],
                codomain: &[0, 2],
                domain: &[1],
            },
            &[],
        ),
    ]
}

/// TensorKit's pullback toward `A` written with untracked public operations:
/// `ΔA = contract(ΔC, twist(B, legs)†, spec)`.
fn pullback_a<R, D>(
    engine: &mut CpuEngine,
    y: &TensorMap<R, D>,
    b: &TensorMap<R, D>,
    (spec, legs): &(ContractSpec<'_>, &[usize]),
) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let tb = b.twist(engine, legs, Direction::Forward).unwrap();
    let tb = tb.adjoint(engine).unwrap();
    y.contract(engine, &tb, spec).unwrap()
}

/// `ΔB = contract(twist(A, legs)†, ΔC, spec)`.
fn pullback_b<R, D>(
    engine: &mut CpuEngine,
    y: &TensorMap<R, D>,
    a: &TensorMap<R, D>,
    (spec, legs): &(ContractSpec<'_>, &[usize]),
) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorContractDispatch<R, D>,
    D: TensorScalar,
{
    let ta = a.twist(engine, legs, Direction::Forward).unwrap();
    ta.adjoint(engine)
        .unwrap()
        .contract(engine, y, spec)
        .unwrap()
}

/// Each slot of `contract` with [`SPEC_TWO`], [`SPEC_ONE`] and
/// [`SPEC_OPEN_DUAL`], the other
/// operand constant, through [`Case::check_transform`]: central differences,
/// the value and JVP equal the untracked `contract` bit for bit, the VJP
/// equals TensorKit's pullback written out ([`pullback_a`],
/// [`pullback_b`]), and the adjoint identity holds in TensorKit's metric.
fn check_contract<R, D>(engine: &mut CpuEngine, fixture: &ContractFixture<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: TensorScalar + Numeric,
{
    let (a, b) = (&fixture.a.x, &fixture.b.x);
    for (spec, pullbacks) in [
        (SPEC_TWO, spec_two_pullbacks()),
        (SPEC_ONE, spec_one_pullbacks()),
        (SPEC_OPEN_DUAL, spec_open_dual_pullbacks()),
    ] {
        fixture.a.check_transform(
            engine,
            |s, x| {
                let b = s.constant(b).unwrap();
                x.contract(s, &b, &spec).unwrap()
            },
            |e, x| x.contract(e, b, &spec).unwrap(),
            |e, y| pullback_a(e, y, b, &pullbacks[0]),
        );
        fixture.b.check_transform(
            engine,
            |s, x| {
                let a = s.constant(a).unwrap();
                a.contract(s, x, &spec).unwrap()
            },
            |e, x| a.contract(e, x, &spec).unwrap(),
            |e, y| pullback_b(e, y, a, &pullbacks[1]),
        );
    }
}

/// Each slot of `compose` against TensorKit's `Δc * b'` and `a' * Δc`
/// (`ext/TensorKitChainRulesCoreExt/linalg.jl:14-17`).
fn check_compose<R, D>(engine: &mut CpuEngine, fixture: &ContractFixture<R, D>)
where
    R: TypedSectorAdmission + Send + Sync,
    R::Mode: TypedTensorContractDispatch<R, D> + TypedTensorConstructionDispatch<R, D>,
    D: TensorScalar + Numeric,
{
    let (a, m) = (&fixture.a.x, &fixture.m.x);
    fixture.a.check_transform(
        engine,
        |s, x| {
            let m = s.constant(m).unwrap();
            x.compose(s, &m).unwrap()
        },
        |e, x| x.compose(e, m).unwrap(),
        |e, y| {
            let m = m.adjoint(e).unwrap();
            y.compose(e, &m).unwrap()
        },
    );
    fixture.m.check_transform(
        engine,
        |s, x| {
            let a = s.constant(a).unwrap();
            a.compose(s, x).unwrap()
        },
        |e, x| a.compose(e, x).unwrap(),
        |e, y| a.adjoint(e).unwrap().compose(e, y).unwrap(),
    );
}

/// A three-tensor network done pairwise, `norm(contract(compose(x, M), x))`
/// with `x = A` in both slots of the contraction (the domain of `x·M`
/// against the codomain of `x`), against central
/// differences of the untracked loss.
fn check_contract_network<R, D>(engine: &mut CpuEngine, fixture: &ContractFixture<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: TensorScalar + Numeric,
{
    let m = &fixture.m.x;
    let spec = ContractSpec {
        lhs: &[2, 3],
        rhs: &[0, 1],
        codomain: &[0, 1],
        domain: &[2],
    };
    fixture.a.check_scalar(
        engine,
        |s, x| {
            let m = s.constant(m).unwrap();
            let xm = x.compose(s, &m).unwrap();
            xm.contract(s, x, &spec).unwrap().norm(s, 2.0).unwrap()
        },
        |e, x| {
            let xm = x.compose(e, m).unwrap();
            Complex64::new(xm.contract(e, x, &spec).unwrap().norm(e, 2.0).unwrap(), 0.0)
        },
    );
}

#[test]
fn contract_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    let leg = u1_leg();
    let real = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = contract_fixture(engine, &leg, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
}

/// SU(2): `dim(c)` differs across the coupled sectors a contraction maps
/// between, so a pullback in the flat payload metric would fail here.
#[test]
fn contract_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg();
    let real = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], su2_dim);
    let complex = contract_fixture(engine, &leg, COMPLEX_ALPHA, complex_phases(), su2_dim);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
}

/// `ℤ₂ᶠ × U(1)`: the forward contraction twists `B`'s dual contracted legs,
/// and both pullbacks twist the other operand (`tB`, `tA`) before
/// conjugating it; odd sectors make every one of these a sign.
#[test]
fn contract_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    let leg = fermion_leg();
    let real = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = contract_fixture(engine, &leg, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
}

/// Fibonacci admits `compose` (TensorKit `mul!` checks no braiding) and
/// refuses `contract` on a tracked tensor exactly as on an untracked one.
#[test]
fn compose_derivatives_fibonacci() {
    let engine = &mut CpuEngine::serial();
    let fixture = contract_fixture(engine, &fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim);
    check_compose(engine, &fixture);
    let untracked = fixture
        .a
        .x
        .contract(engine, &fixture.b.x, &SPEC_TWO)
        .unwrap_err();
    let ad = AdRuntime::new().unwrap();
    let tracked = ad
        .session(engine, |s| {
            let (a, b) = (s.variable(&fixture.a.x)?, s.constant(&fixture.b.x)?);
            Ok::<_, Error>(a.contract(s, &b, &SPEC_TWO).unwrap_err())
        })
        .unwrap();
    assert_eq!(tracked, untracked);
}

/// SU(3) through checked Generic fusion, with multiplicity 2 in `8 ⊗ 8`
/// and the non-self-dual `3`, `3̄`.
#[cfg(feature = "cgc-gen")]
#[test]
fn contract_derivatives_su3() {
    use crate::sector::{CheckedGenericAdmissionMode, LieGroupFusionRule};
    let group = || fusion_symbols::lie::GroupId::su(3).unwrap();
    let irrep = |labels: &[i64]| {
        fusion_symbols::lie::LieGroup::new(group())
            .unwrap()
            .irrep(labels)
            .unwrap()
    };
    let leg = GradedSpace::try_new(
        Arc::new(LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(group()).unwrap()),
        [
            (irrep(&[1, 1]), 1),
            (irrep(&[1, 0]), 2),
            (irrep(&[0, 1]), 1),
        ],
    )
    .unwrap();
    fn su3_dim(sector: &crate::sector::LieIrrep) -> f64 {
        let mut dynkin = sector.dynkin();
        let (p, q) = (dynkin.next().unwrap() as f64, dynkin.next().unwrap() as f64);
        (p + 1.0) * (q + 1.0) * (p + q + 2.0) / 2.0
    }
    let engine = &mut CpuEngine::serial();
    let real = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim);
    let complex = contract_fixture(engine, &leg, COMPLEX_ALPHA, complex_phases(), su3_dim);
    check_contract(engine, &real);
    check_compose(engine, &real);
    check_contract(engine, &complex);
    check_compose(engine, &complex);
}

/// `t` with every entry conjugated.
fn conjugated<R>(t: &TensorMap<R, Complex64>) -> TensorMap<R, Complex64> {
    t.with_data(t.dense_data().unwrap().iter().map(|z| z.conj()).collect())
}

/// Negative controls of the adjoint identity of `contract` toward `A` with
/// [`SPEC_TWO`], each of which the tracked VJP passes
/// (`contract_derivatives_*`): TensorKit's pullback is not the adjoint in
/// the flat payload metric on SU(2); without the conjugation of `B`
/// (`conjB′ = true`) it fails on complex payloads; and without the twist of
/// the other operand it fails on `ℤ₂ᶠ × U(1)`, toward `A` with [`SPEC_TWO`]
/// and toward both operands with [`SPEC_OPEN_DUAL`].
#[test]
fn contract_wrong_pullbacks_fail() {
    let engine = &mut CpuEngine::serial();
    let [pullback, _] = spec_two_pullbacks();
    fn reference<R: TensorRule<D>, D: TensorScalar>(
        b: &TensorMap<R, D>,
    ) -> impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D> + '_ {
        move |e, x| x.contract(e, b, &SPEC_TWO).unwrap()
    }

    let su2 = contract_fixture(engine, &su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let b = &su2.b.x;
    let tk = |e: &mut CpuEngine, y: &TensorMap<_, f64>| pullback_a(e, y, b, &pullback);
    assert!(su2.a.adjoint_defect(engine, reference(b), tk, &su2_dim) < 1e-12);
    assert!(su2.a.adjoint_defect(engine, reference(b), tk, &|_| 1.0) > 1e-3);

    let complex = contract_fixture(engine, &su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim);
    let b = &complex.b.x;
    let tk = |e: &mut CpuEngine, y: &TensorMap<_, Complex64>| pullback_a(e, y, b, &pullback);
    let unconjugated = |e: &mut CpuEngine, y: &TensorMap<_, Complex64>| {
        pullback_a(e, y, &conjugated(b), &pullback)
    };
    assert!(complex.a.adjoint_defect(engine, reference(b), tk, &su2_dim) < 1e-12);
    assert!(
        complex
            .a
            .adjoint_defect(engine, reference(b), unconjugated, &su2_dim)
            > 1e-3
    );

    let fermionic = contract_fixture(engine, &fermion_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let b = &fermionic.b.x;
    let tk = |e: &mut CpuEngine, y: &TensorMap<_, f64>| pullback_a(e, y, b, &pullback);
    let untwisted =
        |e: &mut CpuEngine, y: &TensorMap<_, f64>| pullback_a(e, y, b, &(pullback.0, &[]));
    assert!(
        fermionic
            .a
            .adjoint_defect(engine, reference(b), tk, &|_| 1.0)
            < 1e-12
    );
    assert!(
        fermionic
            .a
            .adjoint_defect(engine, reference(b), untwisted, &|_| 1.0)
            > 1e-3
    );

    // [`SPEC_OPEN_DUAL`], toward each operand: there the pullback's own
    // supertrace twist and `tA`'s dual open leg are not trivial.
    let [pullback_to_a, pullback_to_b] = spec_open_dual_pullbacks();
    let a = &fermionic.a.x;
    let to_a = |b: &TensorMap<_, f64>| {
        let b = b.clone();
        move |e: &mut CpuEngine, x: &TensorMap<_, f64>| x.contract(e, &b, &SPEC_OPEN_DUAL).unwrap()
    };
    let to_b =
        |e: &mut CpuEngine, x: &TensorMap<_, f64>| a.contract(e, x, &SPEC_OPEN_DUAL).unwrap();
    let defect_a = |engine: &mut CpuEngine, legs: &[usize]| {
        let z = |e: &mut CpuEngine, y: &TensorMap<_, f64>| {
            pullback_a(e, y, b, &(pullback_to_a.0, legs))
        };
        fermionic.a.adjoint_defect(engine, to_a(b), z, &|_| 1.0)
    };
    assert!(defect_a(engine, pullback_to_a.1) < 1e-12);
    assert!(defect_a(engine, &[]) > 1e-3);
    let defect_b = |engine: &mut CpuEngine, legs: &[usize]| {
        let z = |e: &mut CpuEngine, y: &TensorMap<_, f64>| {
            pullback_b(e, y, a, &(pullback_to_b.0, legs))
        };
        fermionic.b.adjoint_defect(engine, to_b, z, &|_| 1.0)
    };
    assert!(defect_b(engine, pullback_to_b.1) < 1e-12);
    assert!(defect_b(engine, &[]) > 1e-3);
}

/// The tracked contraction runs the untracked multiplicity-free contraction
/// once forward (its executor) and once more for the VJP toward one operand
/// (its pullback's executor): no second implementation, and recording
/// itself contracts nothing.
#[test]
fn tracked_contract_runs_the_untracked_seam() {
    let engine = &mut CpuEngine::serial();
    let fixture = contract_fixture(engine, &su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    ad.session(engine, |s| {
        let (a, b) = (s.variable(&fixture.a.x)?, s.constant(&fixture.b.x)?);
        let calls = crate::typed::probe::record();
        let c = a.contract(s, &b, &SPEC_TWO)?;
        assert_eq!(calls.get(crate::typed::probe::Event::ContractSeamCall), 1);
        let cotangent = fixture
            .a
            .cotangent
            .contract(&mut *s.engine, &fixture.b.x, &SPEC_TWO)?;
        let calls = crate::typed::probe::record();
        s.vjp(&c, &a, &cotangent)?;
        assert_eq!(calls.get(crate::typed::probe::Event::ContractSeamCall), 1);
        Ok::<_, Error>(())
    })
    .unwrap();
}

/// The destination and planar forms have no tracked form: `contract_into`
/// (an eager value is immutable) and `planar_contract` (TensorKit has no
/// rule) are refused by name.
#[test]
fn tracked_contract_into_and_planar_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = contract_fixture(engine, &u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let (into, planar) = ad
        .session(engine, |s| {
            let (a, b) = (s.variable(&fixture.a.x)?, s.constant(&fixture.b.x)?);
            let mut c = a.contract(s, &b, &SPEC_TWO)?;
            let into = a
                .contract_into(s, &b, &SPEC_TWO, Dest::scaled(&mut c, 1.0, 0.0))
                .unwrap_err();
            let planar = a.planar_contract(s, &b, &SPEC_TWO).unwrap_err();
            Ok::<_, Error>((into, planar))
        })
        .unwrap();
    assert_eq!(
        into,
        Error::UnsupportedAutodiff {
            operation: "contract_into"
        }
    );
    assert_eq!(
        planar,
        Error::UnsupportedAutodiff {
            operation: "planar_contract and planar_contract_into"
        }
    );
}

/// A `trace_pairs` fixture: the source spaces, the pairs, and TensorKit's
/// pullback derived by hand from
/// `ext/TensorKitChainRulesCoreExt/tensoroperations.jl:152-199` — the legs
/// `W = space(A, q₁)` of the identity `E`, the legs of `E` that
/// `twist!(E, filter(!isdual ∘ space(E), codomainind(E)))` twists, and
/// `pdA = invperm((p..., q₁..., q₂...))` as a [`ContractSpec`] over `ΔC`'s
/// open legs then `E`'s.
struct TraceSpec {
    pairs: &'static [(usize, usize)],
    /// Each leg of `W` as `(source axis, read dualized)`.
    identity: &'static [(usize, bool)],
    twist: &'static [usize],
    codomain: &'static [usize],
    domain: &'static [usize],
}

/// `A = V ⊗ V ⊗ V ← V ⊗ V ⊗ V`, two pairs crossing the boundary in opposite
/// order, `(0, 5)` and `(2, 3)`, so `C = V ← V` on axes `p = (1, 4)`.
/// `q₁ = (0, 2)`: `W = (V, V)`, both non-dual, both twisted. Over
/// `(p..., q₁..., q₂...) = (1, 4, 0, 2, 5, 3)`, `pdA = invperm = (2, 0, 3,
/// 5, 1, 4)`, split at 3.
const TRACE_TWO: TraceSpec = TraceSpec {
    pairs: &[(0, 5), (2, 3)],
    identity: &[(0, false), (2, false)],
    twist: &[0, 1],
    codomain: &[2, 0, 3],
    domain: &[5, 1, 4],
};

/// `A = V ⊗ V* ⊗ V ← V` traced over `(1, 0)` (two codomain legs, `q₁` the
/// dual one) and `(2, 3)`: a rank-0 `C`. `W = (V*, V)`, so only `E`'s second
/// leg is twisted. Over `(q₁..., q₂...) = (1, 2, 0, 3)`, `pdA = (2, 0, 1,
/// 3)`, split at 3.
const TRACE_ALL: TraceSpec = TraceSpec {
    pairs: &[(1, 0), (2, 3)],
    identity: &[(1, true), (2, false)],
    twist: &[1],
    codomain: &[2, 0, 1],
    domain: &[3],
};

/// `A = V ⊗ V* ⊗ V ← V ⊗ V` traced over `(3, 0)` and `(2, 1)`: the first
/// `q₁` leg is a domain leg, read dualized, so `W = (V*, V)` and only `E`'s
/// second leg is twisted; `C = () ← V` on axis `p = (4,)`. Over `(p...,
/// q₁..., q₂...) = (4, 3, 2, 0, 1)`, `pdA = (3, 4, 2, 1, 0)`, split at 3.
const TRACE_DOMAIN: TraceSpec = TraceSpec {
    pairs: &[(3, 0), (2, 1)],
    identity: &[(3, true), (2, false)],
    twist: &[1],
    codomain: &[3, 4, 2],
    domain: &[1, 0],
};

/// The [`TRACE_TWO`], [`TRACE_ALL`] and [`TRACE_DOMAIN`] sources on `leg`.
fn trace_cases<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
) -> [(Case<R, D>, TraceSpec); 3]
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let dual = leg.dual().unwrap();
    [
        (
            case_spaces(
                engine,
                (&[leg, leg, leg], &[leg, leg, leg]),
                alpha,
                phases.clone(),
                dim,
            ),
            TRACE_TWO,
        ),
        (
            case_spaces(
                engine,
                (&[leg, &dual, leg], &[leg]),
                alpha,
                phases.clone(),
                dim,
            ),
            TRACE_ALL,
        ),
        (
            case_spaces(
                engine,
                (&[leg, &dual, leg], &[leg, leg]),
                alpha,
                phases,
                dim,
            ),
            TRACE_DOMAIN,
        ),
    ]
}

/// TensorKit's pullback of `spec` written with untracked public operations:
/// `ΔA = contract(ΔC, twist(isomorphism(W ← W), twist), pdA)` over no pair.
fn trace_pullback<R, D>(
    engine: &mut CpuEngine,
    a: &TensorMap<R, D>,
    delta: &TensorMap<R, D>,
    spec: &TraceSpec,
    twist: &[usize],
) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    let (codomain, domain) = (a.codomain(), a.domain());
    let w: Vec<_> = spec
        .identity
        .iter()
        .map(|&(axis, _)| match axis.checked_sub(codomain.len()) {
            None => codomain[axis].clone(),
            Some(axis) => domain[axis].dual().unwrap(),
        })
        .collect();
    for (leg, &(_, dual)) in w.iter().zip(spec.identity) {
        assert_eq!(leg.is_dual(), dual, "the hand-derived isdual of W");
    }
    let e = TensorMap::<R, D>::isomorphism(engine, a.runtime(), &w, &w).unwrap();
    let e = e.twist(engine, twist, Direction::Forward).unwrap();
    delta
        .contract(
            engine,
            &e,
            &ContractSpec {
                lhs: &[],
                rhs: &[],
                codomain: spec.codomain,
                domain: spec.domain,
            },
        )
        .unwrap()
}

/// Tracked `trace_pairs` through [`Case::check_transform`]: central
/// differences, the value and JVP equal the untracked trace bit for bit, the
/// VJP equals TensorKit's pullback written out ([`trace_pullback`]), and the
/// adjoint identity holds in TensorKit's metric; and the gradient of the
/// scalar of a full trace (`scalar` after `trace_pairs`) against central
/// differences.
fn check_trace<R, D>(engine: &mut CpuEngine, (case, spec): &(Case<R, D>, TraceSpec))
where
    R: TensorRule<D> + Send + Sync,
    D: TensorScalar + Numeric,
{
    let x = &case.x;
    case.check_transform(
        engine,
        |s, t| t.trace_pairs(s, spec.pairs).unwrap(),
        |e, t| t.trace_pairs(e, spec.pairs).unwrap(),
        |e, y| trace_pullback(e, x, y, spec, spec.twist),
    );
    if x.trace_pairs(engine, spec.pairs).unwrap().rank() == 0 {
        case.check_scalar(
            engine,
            |s, t| t.trace_pairs(s, spec.pairs).unwrap().scalar(s).unwrap(),
            |e, t| {
                t.trace_pairs(e, spec.pairs)
                    .unwrap()
                    .scalar(e)
                    .unwrap()
                    .widen_complex()
            },
        );
    }
}

#[test]
fn trace_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    for fixture in trace_cases(engine, &u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &u1_leg(), COMPLEX_ALPHA, complex_phases(), |_| 1.0) {
        check_trace(engine, &fixture);
    }
}

/// SU(2): the trace weights `dim(g₁.coupled) / dim(g₁.uncoupled[1])` and
/// the pullback's identity on several pairs map between coupled sectors of
/// different `dim(c)`, so a flat-metric rule fails here.
#[test]
fn trace_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    for fixture in trace_cases(engine, &su2_leg(), REAL_ALPHA, vec![1.0], su2_dim) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &su2_leg(), COMPLEX_ALPHA, complex_phases(), su2_dim) {
        check_trace(engine, &fixture);
    }
}

/// `ℤ₂ᶠ × U(1)`: the forward trace twists each non-dual `q₁` leg and the
/// pullback's `E` twists the same legs, `-1` on odd sectors.
#[test]
fn trace_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    for fixture in trace_cases(engine, &fermion_leg(), REAL_ALPHA, vec![1.0], |_| 1.0) {
        check_trace(engine, &fixture);
    }
    let complex = trace_cases(
        engine,
        &fermion_leg(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    );
    for fixture in complex {
        check_trace(engine, &fixture);
    }
}

/// SU(3) through checked Generic fusion, with multiplicity 2 in `8 ⊗ 8`
/// and the non-self-dual `3`, `3̄`.
#[cfg(feature = "cgc-gen")]
#[test]
fn trace_derivatives_su3() {
    use crate::sector::{CheckedGenericAdmissionMode, LieGroupFusionRule};
    let group = || fusion_symbols::lie::GroupId::su(3).unwrap();
    let irrep = |labels: &[i64]| {
        fusion_symbols::lie::LieGroup::new(group())
            .unwrap()
            .irrep(labels)
            .unwrap()
    };
    let leg = GradedSpace::try_new(
        Arc::new(LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(group()).unwrap()),
        [
            (irrep(&[1, 1]), 1),
            (irrep(&[1, 0]), 1),
            (irrep(&[0, 1]), 1),
        ],
    )
    .unwrap();
    fn su3_dim(sector: &crate::sector::LieIrrep) -> f64 {
        let mut dynkin = sector.dynkin();
        let (p, q) = (dynkin.next().unwrap() as f64, dynkin.next().unwrap() as f64);
        (p + 1.0) * (q + 1.0) * (p + q + 2.0) / 2.0
    }
    let engine = &mut CpuEngine::serial();
    for fixture in trace_cases(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &leg, COMPLEX_ALPHA, complex_phases(), su3_dim) {
        check_trace(engine, &fixture);
    }
}

/// Negative controls of the adjoint identity of `trace_pairs`, each of which
/// the tracked VJP passes (`trace_derivatives_*`): TensorKit's pullback is
/// not the adjoint in the flat payload metric on SU(2); without `E`'s twist
/// it fails on `ℤ₂ᶠ × U(1)`; and twisting the dual leg of `W` as well (the
/// `isdual` filter dropped) fails there too.
#[test]
fn trace_wrong_pullbacks_fail() {
    let engine = &mut CpuEngine::serial();
    let [(su2, spec), _, _] = trace_cases(engine, &su2_leg(), REAL_ALPHA, vec![1.0], su2_dim);
    let trace = |e: &mut CpuEngine, t: &TensorMap<_, f64>| t.trace_pairs(e, spec.pairs).unwrap();
    let tk =
        |e: &mut CpuEngine, y: &TensorMap<_, f64>| trace_pullback(e, &su2.x, y, &spec, spec.twist);
    assert!(su2.adjoint_defect(engine, trace, tk, &su2_dim) < 1e-12);
    assert!(su2.adjoint_defect(engine, trace, tk, &|_| 1.0) > 1e-3);

    for (fermionic, spec) in trace_cases(engine, &fermion_leg(), REAL_ALPHA, vec![1.0], |_| 1.0) {
        let a = &fermionic.x;
        let trace =
            |e: &mut CpuEngine, t: &TensorMap<_, f64>| t.trace_pairs(e, spec.pairs).unwrap();
        let defect = |engine: &mut CpuEngine, twist: &[usize]| {
            let z =
                |e: &mut CpuEngine, y: &TensorMap<_, f64>| trace_pullback(e, a, y, &spec, twist);
            fermionic.adjoint_defect(engine, trace, z, &|_| 1.0)
        };
        assert!(defect(engine, spec.twist) < 1e-12);
        assert!(defect(engine, &[]) > 1e-3);
        if spec.twist.len() < spec.identity.len() {
            assert!(defect(engine, &[0, 1]) > 1e-3);
        }
    }
}

/// `trace_pairs_into` has no tracked form (an eager value is immutable): it
/// is refused by name after the checks it shares with the untracked one.
#[test]
fn tracked_trace_into_refused() {
    let engine = &mut CpuEngine::serial();
    let [(case, spec), _, _] = trace_cases(engine, &u1_leg(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let error = ad
        .session(engine, |s| {
            let x = s.variable(&case.x)?;
            let mut y = x.trace_pairs(s, spec.pairs)?;
            Ok::<_, Error>(
                x.trace_pairs_into(s, spec.pairs, Dest::scaled(&mut y, 1.0, 0.0))
                    .unwrap_err(),
            )
        })
        .unwrap();
    assert_eq!(
        error,
        Error::UnsupportedAutodiff {
            operation: "trace_pairs_into"
        }
    );
}

mod eigh;
mod leg;
mod qr;
mod svd;
