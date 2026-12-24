//! Tracked operations against independent oracles: central finite
//! differences of untracked evaluations, read through TensorKit's
//! dimension-weighted inner product written out here from the blocks and
//! hand-coded quantum dimensions (U(1): 1; SU(2): 2j + 1; Fibonacci: 1 and
//! the golden ratio). The perturbations are random tensors on the input's
//! spaces, so they stay in the symmetric (reduced-block) space.

use std::sync::Arc;

use num_complex::{Complex32, Complex64};

use super::*;
use crate::legs::{fz2_u1_legs, su2_dim, su2_leg_2_2_1, u1_leg_2_3_2};
use crate::tables::{fib_object, table_fibonacci, TableObject};
use crate::test_numerics::numerics::{assert_close_scaled, assert_slices_close_scaled, Numeric};
use factor::{factor_fixture, EighOp, Factorization, QrOp, STRICT};

/// The finite-difference step. Rounding, amplified by `1 / STEP`, is the
/// error left after [`richardson`] extrapolation.
const STEP: f64 = 1e-3;

/// `f'(0)` from central differences of `f` at steps `h = STEP` and `h/2`,
/// Richardson-extrapolated so the truncation error is `O(h⁴)`: exact up to
/// rounding for a loss of degree at most four in the step.
fn richardson(mut f: impl FnMut(f64) -> Complex64) -> Complex64 {
    let mut central = |h: f64| (f(h) - f(-h)) / (2.0 * h);
    let (full, half) = (central(STEP), central(STEP / 2.0));
    (half * 4.0 - full) / 3.0
}

/// [`richardson`] and the largest `|f(h)|` it evaluated. Its rounding error
/// is about `eps · max|f| / STEP` (each evaluation rounds relative to its own
/// magnitude, and the differences divide by the step), independent of the
/// derivative's size: a loss far larger than its derivative is compared at
/// that scale, not the derivative's.
fn richardson_scaled(mut f: impl FnMut(f64) -> Complex64) -> (Complex64, f64) {
    let mut scale = 0.0_f64;
    let value = richardson(|h| {
        let y = f(h);
        scale = scale.max(y.norm());
        y
    });
    (value, scale)
}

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
    let spaces = (&vec![leg; legs.0][..], &vec![leg; legs.1][..]);
    case_spaces(engine, spaces, alpha, phases, dim, 0)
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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

    /// `d f(x + t·phase·δ) / dt` at `t = 0`.
    fn derivative(
        &self,
        engine: &mut CpuEngine,
        phase: D,
        f: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> Complex64,
    ) -> Complex64 {
        richardson(|step| {
            let x = self.moved(engine, step, phase);
            f(engine, &x)
        })
    }

    /// The VJP and JVP of a tensor-valued tracked op against central
    /// differences of its untracked twin `reference`, so a nonlinear op is
    /// checked too: `Re inner(vjp, δ) = d Re inner(c, f(x))` and
    /// `inner(c, jvp(δ)) = d inner(c, f(x))`, `c` on the output space.
    fn check_map(
        &self,
        engine: &mut CpuEngine,
        cotangent: &TensorMap<R, D>,
        tracked: impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> TensorMap<R, D, Tracked>,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> TensorMap<R, D>,
    ) {
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let x = s.variable(&self.x).unwrap();
        let y = tracked(s, &x);
        let vjp = s.vjp(&y, &x, cotangent).unwrap();
        let vjp = s.value(&vjp).unwrap();
        let jvps = self
            .phases
            .iter()
            .map(|&phase| {
                let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                let jvp = s.jvp(&y, &x, &tangent).unwrap();
                s.value(&jvp).unwrap()
            })
            .collect::<Vec<_>>();
        let terms = self.x.dense_data().unwrap().len();
        for (&phase, jvp) in self.phases.iter().zip(&jvps) {
            let expected = self.derivative(engine, phase, |e, x| {
                tk_inner(cotangent, &reference(e, x), &self.dim)
            });
            let tangent = self.delta.scale(engine, phase).unwrap();
            let got = tk_inner(&vjp, &tangent, &self.dim).re;
            assert_close_scaled("vjp", got, expected.re, terms, 2.0 / STEP);
            let got = tk_inner(cotangent, jvp, &self.dim);
            assert_close_scaled("jvp", got, expected, terms, 2.0 / STEP);
        }
    }

    /// The gradient, JVP and (for a complex result) non-real-seed VJP of a
    /// scalar-valued tracked op against central differences of its
    /// untracked twin `reference`: `Re inner(grad, δ) = d Re f`, `jvp(δ) = df`, and
    /// `Re inner(vjp, δ) = Re(conj(seed)·df)`.
    fn check_scalar<L: TensorScalar>(
        &self,
        engine: &mut CpuEngine,
        tracked: impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar<L>,
        reference: impl Fn(&mut CpuEngine, &TensorMap<R, D>) -> Complex64,
    ) {
        let seed = Complex64::new(0.4, -1.1);
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let x = s.variable(&self.x).unwrap();
        let loss = tracked(s, &x);
        let grad = s.grad(&loss, &x).unwrap();
        let grad = s.value(&grad).unwrap();
        let jvps = self
            .phases
            .iter()
            .map(|&phase| {
                let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                let jvp = s.jvp(&loss, &x, &tangent).unwrap();
                s.value(&jvp).unwrap().widen_complex()
            })
            .collect::<Vec<_>>();
        let vjp = (loss.value.dtype() == DType::C64).then(|| {
            let vjp = s.vjp(&loss, &x, &L::from_complex64(seed)).unwrap();
            s.value(&vjp).unwrap()
        });
        let terms = self.x.dense_data().unwrap().len();
        for (&phase, &jvp) in self.phases.iter().zip(&jvps) {
            let expected = self.derivative(engine, phase, &reference);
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
    }

    /// `scale`, its output cotangent the fixture's.
    fn check_scale(&self, engine: &mut CpuEngine) {
        let alpha = self.alpha;
        self.check_map(
            engine,
            &self.cotangent,
            |s, x| x.scale(s, alpha).unwrap(),
            |e, x| x.scale(e, alpha).unwrap(),
        );
    }

    /// `inner(αx, αx)`, TensorKit's `norm(αx)^2`; a gradient in the flat
    /// payload metric would be off by `dim(c)` per sector.
    fn check_norm2(&self, engine: &mut CpuEngine) {
        let alpha = self.alpha;
        self.check_scalar(
            engine,
            |s, x| {
                let y = x.scale(s, alpha).unwrap();
                y.inner(s, &y).unwrap()
            },
            |e, x| {
                let y = x.scale(e, alpha).unwrap();
                tk_inner(&y, &y, &self.dim)
            },
        );
    }

    /// `inner` is conjugate-linear in its first slot and linear in its
    /// second: `inner(αx, c)` and `inner(c, αx)` with the constant `c`, the
    /// fixture's cotangent.
    fn check_inner_slots(&self, engine: &mut CpuEngine) {
        let (alpha, c) = (self.alpha, &self.cotangent);
        self.check_scalar(
            engine,
            |s, x| {
                let c = s.constant(c).unwrap();
                x.scale(s, alpha).unwrap().inner(s, &c).unwrap()
            },
            |e, x| tk_inner(&x.scale(e, alpha).unwrap(), c, &self.dim),
        );
        self.check_scalar(
            engine,
            |s, x| {
                let c = s.constant(c).unwrap();
                let y = x.scale(s, alpha).unwrap();
                c.inner(s, &y).unwrap()
            },
            |e, x| tk_inner(c, &x.scale(e, alpha).unwrap(), &self.dim),
        );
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

    fn check_norm(&self, engine: &mut CpuEngine) {
        self.check_scalar(
            engine,
            |s, x| x.norm(s).unwrap(),
            |e, x| Complex64::new(x.norm(e).unwrap().into(), 0.0),
        );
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
                    .norm(s)
                    .unwrap()
            },
            |e, x| {
                let a = x.adjoint(e).unwrap().materialize(e).unwrap();
                let y = a.axpby(e, alpha, &c, D::from_real(-0.7)).unwrap();
                Complex64::new(y.norm(e).unwrap().into(), 0.0)
            },
        );
    }

    /// Tracked `normalize` against central differences of the untracked
    /// one, and its VJP of a cotangent `c` against TensorKit's
    /// `(c − Re inner(x̂, c)·x̂) / n`, `n = norm(x)` and `x̂ = x / n` written out
    /// from the weighted inner product: the gradient of `Re inner(c,
    /// normalize(x))`, orthogonal to `x`.
    fn check_normalize(&self, engine: &mut CpuEngine) {
        let c = &self.cotangent;
        self.check_map(
            engine,
            c,
            |s, x| x.normalize(s).unwrap(),
            |e, x| x.normalize(e).unwrap(),
        );
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let x = s.variable(&self.x).unwrap();
        let y = x.normalize(s).unwrap();
        let vjp = s.vjp(&y, &x, c).unwrap();
        let vjp = s.value(&vjp).unwrap();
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
    }

    /// Losses composed with `AdScalar` arithmetic, against central
    /// differences: `inner(c, x) / norm(x)` (a payload-dtype scalar over the
    /// real norm) and `-(3 r - inner(x, x) r)` with `r = 1 / (norm(x) +
    /// 0.5)`, which reach `add`, `sub`, `mul`, `div`, `neg` and `recip` with
    /// tracked and plain operands.
    fn check_scalar_arithmetic(&self, engine: &mut CpuEngine)
    where
        D: FromNorm,
    {
        let c = &self.cotangent;
        self.check_scalar(
            engine,
            |s, x| {
                let c = s.constant(c).unwrap();
                let n = x.norm(s).unwrap();
                let n = D::from_norm(s, &n);
                c.inner(s, x).unwrap().div(s, &n).unwrap()
            },
            |e, x| tk_inner(c, x, &self.dim) / Into::<f64>::into(x.norm(e).unwrap()),
        );
        self.check_scalar(
            engine,
            |s, x| {
                let n = x.norm(s).unwrap();
                let squared = x.inner(s, x).unwrap();
                let half = <D as FactorScalar>::Real::from_real(0.5);
                let shifted = n.add(s, half).unwrap().recip(s).unwrap();
                let shifted = D::from_norm(s, &shifted);
                let product = squared.mul(s, &shifted).unwrap();
                shifted
                    .mul(s, D::from_real(3.0))
                    .unwrap()
                    .sub(s, &product)
                    .unwrap()
                    .neg(s)
                    .unwrap()
            },
            |e, x| {
                let n: f64 = x.norm(e).unwrap().into();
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

/// A norm as a scalar of the payload dtype, the explicit `convert` real
/// and complex scalar arithmetic needs (identity for `f64`).
trait FromNorm: TensorScalar {
    fn from_norm(
        s: &mut AdSession<'_>,
        norm: &AdScalar<<Self as FactorScalar>::Real>,
    ) -> AdScalar<Self>;
}

impl FromNorm for f64 {
    fn from_norm(_: &mut AdSession<'_>, norm: &AdScalar<f64>) -> AdScalar<f64> {
        AdScalar::new(norm.value.clone())
    }
}

impl FromNorm for Complex64 {
    fn from_norm(s: &mut AdSession<'_>, norm: &AdScalar<f64>) -> AdScalar<Complex64> {
        norm.convert(s).unwrap()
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

fn fib_leg() -> GradedSpace<crate::tables::TableCategoryRule> {
    GradedSpace::new(table_fibonacci(), [(fib_object(1), 2), (fib_object(2), 3)]).unwrap()
}

/// Z2 as `even ⊕ odd`, the spin-flip grading of the Ising models.
fn z2_leg(even: usize, odd: usize) -> GradedSpace<crate::sector::ZNFusionRule> {
    use crate::sector::{ZNFusionRule, ZNIrrep};
    GradedSpace::new(
        ZNFusionRule::new(2).unwrap(),
        [
            (ZNIrrep::new(0, 2).unwrap(), even),
            (ZNIrrep::new(1, 2).unwrap(), odd),
        ],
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

#[cfg(feature = "cgc-gen")]
type Su3Rule = crate::sector::LieGroupFusionRule<crate::sector::CheckedGenericAdmissionMode>;

/// SU(3) `8 ⊕ 1 ⊕ 3 ⊕ 3̄` by Dynkin labels and degeneracy: `8 ⊗ 8 → 8` has
/// multiplicity 2 and `3`, `3̄` are not self-dual.
#[cfg(feature = "cgc-gen")]
const SU3_SECTORS: &[([i64; 2], usize)] = &[([1, 1], 2), ([0, 0], 1), ([1, 0], 2), ([0, 1], 1)];

/// SU(3) through checked Generic fusion, `(dynkin, degeneracy)` sectors.
#[cfg(feature = "cgc-gen")]
fn su3_leg(sectors: &[([i64; 2], usize)]) -> GradedSpace<Su3Rule> {
    let rule = Arc::new(Su3Rule::generic(fusion_symbols::lie::GroupId::su(3).unwrap()).unwrap());
    let sectors: Vec<_> = sectors
        .iter()
        .map(|(labels, n)| (rule.category().irrep(labels).unwrap(), *n))
        .collect();
    GradedSpace::new(rule, sectors).unwrap()
}

#[cfg(feature = "cgc-gen")]
use crate::su3::su3_dim;

/// A scalar loss of a tracked input.
type LossOfA<'a, R, D, L> =
    &'a dyn Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar<L>;

// Fibonacci's F-symbols are complex, so its payloads are complex only.
const REAL_ALPHA: f64 = 1.7;
const COMPLEX_ALPHA: Complex64 = Complex64::new(1.3, -0.6);

fn complex_phases() -> Vec<Complex64> {
    vec![Complex64::new(1.0, 0.0), Complex64::i()]
}

#[test]
fn scale_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_scale(engine);
    case(
        engine,
        u1_leg_2_3_2(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    )
    .check_scale(engine);
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_scale(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_scale(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_scale(engine);
}

#[test]
fn norm2_gradient() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_norm2(engine);
    case(
        engine,
        u1_leg_2_3_2(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    )
    .check_norm2(engine);
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_norm2(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_norm2(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_norm2(engine);
}

#[test]
fn inner_slots() {
    let engine = &mut CpuEngine::serial();
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_inner_slots(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_inner_slots(engine);
}

/// An operation without a derivative rule refuses a tracked tensor by name
/// rather than computing on it untracked: `norm` with `p != 2` (TensorKit's
/// rule is `p = 2` only); the destination forms, whose in-place
/// destination an eager value cannot honour; and `planar_contract`, which
/// TensorKit has no rule for.
#[test]
fn unsupported_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = contract_fixture(engine, &u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let [(traced, spec), _, _] =
        trace_cases(engine, &u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let (x, b) = (
        s.variable(&fixture.a.x).unwrap(),
        s.constant(&fixture.b.x).unwrap(),
    );
    let mut y = s.variable(&fixture.a.cotangent).unwrap();
    let mut permuted = x.permute(s, &[1, 0], &[2]).unwrap();
    let mut c = x.contract(s, &b, SPEC_TWO).unwrap();
    let t = s.variable(&traced.x).unwrap();
    let mut trace = t.trace_pairs(s, spec.pairs).unwrap();
    let refusals = [
        (
            x.norm_with(s, f64::INFINITY).unwrap_err(),
            "norm with p != 2",
        ),
        (
            x.axpby_into(s, Dest::scaled(&mut y, 1.0, 1.0)).unwrap_err(),
            "axpby_into",
        ),
        (
            x.permute_into(s, &[1, 0], &[2], Dest::scaled(&mut permuted, 1.0, 0.0))
                .unwrap_err(),
            "permute_into, braid_into, transpose_into and repartition_into",
        ),
        (
            x.contract_into(s, &b, SPEC_TWO, Dest::scaled(&mut c, 1.0, 0.0))
                .unwrap_err(),
            "contract_into",
        ),
        (
            x.planar_contract(s, &b, SPEC_TWO).unwrap_err(),
            "planar_contract and planar_contract_into",
        ),
        (
            t.trace_pairs_into(s, spec.pairs, Dest::scaled(&mut trace, 1.0, 0.0))
                .unwrap_err(),
            "trace_pairs_into",
        ),
    ];
    for (error, operation) in refusals {
        assert_eq!(error, Error::UnsupportedAutodiff { operation });
    }
}

/// `value` returns the tracked payload unchanged, and tracked `scale`,
/// `adjoint`, `norm` and `normalize` compute bit for bit what the untracked
/// ones do (one kernel each), `normalize` in single precision too (its
/// reciprocal is taken in the `f32` norm's dtype).
#[test]
fn values_match_untracked() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    );
    let x = &fixture.x;
    let scaled = x.scale(engine, COMPLEX_ALPHA).unwrap();
    let adjoint = factor::adjoint(engine, x);
    let norm = x.norm(engine).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let xt = s.variable(x).unwrap();
    let y = xt.scale(s, COMPLEX_ALPHA).unwrap();
    let a = xt.adjoint(s).unwrap();
    let tracked_norm = read_scalar(&xt.norm(s).unwrap().value).re;
    let values = [
        s.value(&xt).unwrap(),
        s.value(&y).unwrap(),
        s.value(&a).unwrap(),
    ];
    for (tracked, untracked) in values.iter().zip([x, &scaled, &adjoint]) {
        assert_eq!(
            tracked.dense_data().unwrap(),
            untracked.dense_data().unwrap()
        );
    }
    assert_eq!(tracked_norm.to_bits(), norm.to_bits());

    let x = case(engine, su2_leg_2_2_1(), 1.7_f32, vec![1.0], su2_dim).x;
    let untracked = x.normalize(engine).unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&x).unwrap();
    let y = x.normalize(s).unwrap();
    let tracked = s.value(&y).unwrap();
    assert_eq!(
        tracked.dense_data().unwrap(),
        untracked.dense_data().unwrap()
    );
}

/// Tracked `normalize` refuses a zero tensor as the untracked one does.
#[test]
fn normalize_zero_refused() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).x;
    let zero = x.scale(engine, 0.0).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let tracked = s.variable(&zero).unwrap();
    let refused = tracked.normalize(s).unwrap_err();
    assert!(
        matches!(&refused, Error::InvalidArgument(reason) if reason.contains("norm is zero")),
        "{refused:?}"
    );
}

/// What a derivative is taken with respect to is refused, not answered with
/// zeros or a converted tangent: a constant carries no gradient
/// (`InvalidArgument`); and forward mode needs a variable itself, not a
/// value computed from one (refused by tenferro). A scalar tangent of
/// another dtype than its variable does not type-check.
#[test]
fn wrt_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&fixture.x).unwrap();
    let c = s.constant(&fixture.cotangent).unwrap();
    let loss = x.inner(s, &c).unwrap();
    let computed = x.scale(s, 2.0).unwrap();
    let constant = s.grad(&loss, &c).unwrap_err();
    let computed = s.jvp(&loss, &computed, &fixture.delta).unwrap_err();
    assert!(
        matches!(constant, Error::InvalidArgument(_)),
        "{constant:?}"
    );
    assert!(matches!(computed, Error::Autodiff(_)), "{computed:?}");
}

/// Tracked scalars outside an operation's domain are refused, not silently
/// changed: `ln` of a negative real scalar (Julia's `log` throws a
/// `DomainError`), where `ln(0)` is `-inf` and a complex scalar takes the
/// principal branch, `ln(-1) = iπ`. A complex factor on a real tensor does
/// not type-check: `scale` takes an `AdScalar` of the payload dtype.
#[test]
fn scalar_domain() {
    let engine = &mut CpuEngine::serial();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let refused = s.scalar_variable(-1.0_f64).unwrap().ln(s).unwrap_err();
    let zero = s.scalar_variable(0.0_f64).unwrap().ln(s).unwrap();
    let complex = s
        .scalar_variable(Complex64::new(-1.0, 0.0))
        .unwrap()
        .ln(s)
        .unwrap();
    let zero = s.value(&zero).unwrap();
    let complex = s.value(&complex).unwrap();
    assert!(matches!(refused, Error::InvalidArgument(_)), "{refused:?}");
    assert_eq!(zero, f64::NEG_INFINITY);
    assert_close_scaled(
        "ln(-1)",
        complex,
        Complex64::new(0.0, std::f64::consts::PI),
        1,
        1.0,
    );
}

/// A runtime serves one engine id: an engine under another id is refused
/// rather than replacing the modules the first one uses.
#[test]
fn second_engine_id_refused() {
    let ad = AdRuntime::new().unwrap();
    ad.session(&mut CpuEngine::serial()).unwrap();
    let id = EngineId::new("symtn.test-cpu.v1").unwrap();
    let other = &mut CpuEngine::serial().with_runtime_engine_id(id);
    let error = ad.session(other).unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[test]
fn axpby_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_axpby(engine);
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_axpby(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_axpby(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_axpby(engine);
}

#[test]
fn adjoint_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_adjoint(engine);
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_adjoint(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_adjoint(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_adjoint(engine);
}

#[test]
fn norm_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_norm(engine);
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_norm(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_norm(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_norm(engine);
}

/// At `x = 0` the norm's gradient is zero, not NaN: TensorKit divides by
/// `hypot(norm, eps)`.
#[test]
fn norm_gradient_at_zero() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let zero = fixture.x.scale(engine, 0.0).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&zero).unwrap();
    let loss = x.norm(s).unwrap();
    let grad = s.grad(&loss, &x).unwrap();
    let grad = s.value(&grad).unwrap();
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let xt = s.variable(x).unwrap();
    let loss = xt.norm(s).unwrap();
    let grad = s.grad(&loss, &xt).unwrap();
    let grad = s.value(&grad).unwrap();
    let h = Into::<f64>::into(x.norm(engine).unwrap()).hypot(D::EPS);
    let expected = x.scale(engine, D::from_real(1.0 / h)).unwrap();
    let data = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), data, data.len(), 1.0);
    grad
}

/// The norm's gradient is scale-invariant far above `sqrt(f64::MAX)`, where
/// `sqrt(n² + eps²)` would overflow, and is `x / eps` far below `eps`.
#[test]
fn norm_gradient_extreme_scales() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).x;
    let unit = check_norm_gradient(engine, &x);
    let large = x.scale(engine, 1e160).unwrap();
    let large = check_norm_gradient(engine, &large);
    let data = unit.dense_data().unwrap();
    assert_slices_close_scaled("scale", large.dense_data().unwrap(), data, data.len(), 1.0);
    let small = x.scale(engine, 1e-170).unwrap();
    check_norm_gradient(engine, &small);
}

/// Single precision: the `f32` epsilon and the conversion between a
/// `Complex32` payload and its `f32` norm.
#[test]
fn norm_gradient_f32() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg_2_2_1(), 1.7_f32, vec![1.0], su2_dim).x;
    check_norm_gradient(engine, &x);
    let z = case(
        engine,
        su2_leg_2_2_1(),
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
fn norm_value_out_of_range() {
    let engine = &mut CpuEngine::serial();
    let x = case_on(
        engine,
        &u1_leg_2_3_2(),
        (1, 1),
        REAL_ALPHA,
        vec![1.0],
        |_| 1.0,
    )
    .x;
    for scale in [1e-170, 1e170] {
        let x = x.scale(engine, scale).unwrap();
        let untracked = x.norm(engine).unwrap();
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let x = s.variable(&x).unwrap();
        let tracked = read_scalar(&x.norm(s).unwrap().value).re;
        assert_eq!(tracked.to_bits(), untracked.to_bits(), "scale {scale:e}");
    }
}

/// `tr` on `V ⊗ V ← V ⊗ V`, where several fusion trees share a coupled
/// sector, so the identity it transposes to has off-diagonal tree blocks.
#[test]
fn tr_derivatives() {
    let engine = &mut CpuEngine::serial();
    let endo = (2, 2);
    let (u1, su2, fib) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fib_leg());
    case_on(engine, &u1, endo, REAL_ALPHA, vec![1.0], |_| 1.0).check_tr(engine);
    case_on(engine, &su2, endo, REAL_ALPHA, vec![1.0], su2_dim).check_tr(engine);
    case_on(engine, &su2, endo, COMPLEX_ALPHA, complex_phases(), su2_dim).check_tr(engine);
    case_on(engine, &fib, endo, COMPLEX_ALPHA, complex_phases(), fib_dim).check_tr(engine);
}

#[test]
fn scalar_derivatives() {
    let engine = &mut CpuEngine::serial();
    rank0_case(engine, &u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0).check_scalar_value(engine);
    rank0_case(
        engine,
        &su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_scalar_value(engine);
}

/// Losses chained through several rules: `norm(α·x† + β·c†)` and, on an
/// endomorphism, `tr(α·x† + β·x)`; `norm(permute(x))` on SU(2) and
/// `inner(c, braid(x))` on Fibonacci.
#[test]
fn composed_losses() {
    let engine = &mut CpuEngine::serial();
    let (su2, fib) = (su2_leg_2_2_1(), fib_leg());
    case(engine, su2.clone(), REAL_ALPHA, vec![1.0], su2_dim).check_composed_norm(engine);
    let complex = case(
        engine,
        su2.clone(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    );
    complex.check_composed_norm(engine);
    complex.check_scalar(
        engine,
        |s, x| x.permute(s, &[2, 0], &[1]).unwrap().norm(s).unwrap(),
        |e, x| {
            let norm = x.permute(e, &[2, 0], &[1]).unwrap().norm(e).unwrap();
            Complex64::new(norm, 0.0)
        },
    );
    let fixture = case(
        engine,
        fib.clone(),
        COMPLEX_ALPHA,
        complex_phases(),
        fib_dim,
    );
    fixture.check_composed_norm(engine);
    let levels = [2, 0, 1];
    let c = fixture
        .cotangent
        .braid(engine, &[2, 0], &[1], &levels)
        .unwrap();
    fixture.check_scalar(
        engine,
        |s, x| {
            let c = s.constant(&c).unwrap();
            let y = x.braid(s, &[2, 0], &[1], &levels).unwrap();
            c.inner(s, &y).unwrap()
        },
        |e, x| tk_inner(&c, &x.braid(e, &[2, 0], &[1], &levels).unwrap(), &fib_dim),
    );
    let endo = (2, 2);
    case_on(engine, &su2, endo, COMPLEX_ALPHA, complex_phases(), su2_dim).check_composed_tr(engine);
    case_on(engine, &fib, endo, COMPLEX_ALPHA, complex_phases(), fib_dim).check_composed_tr(engine);
}

#[test]
fn normalize_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_normalize(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_normalize(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim).check_normalize(engine);
}

#[test]
fn scalar_arithmetic_derivatives() {
    let engine = &mut CpuEngine::serial();
    case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim).check_scalar_arithmetic(engine);
    case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_scalar_arithmetic(engine);
    case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim)
        .check_scalar_arithmetic(engine);
}

/// Single-precision arithmetic: `2 / (inner(x, x) + 0.5)` with payload-dtype
/// operands stays in the payload's precision (`f32`, `Complex32`), and its
/// gradient is TensorKit's `-4x / (inner(x, x) + 0.5)²`, written out here.
fn check_single_precision_arithmetic<R, D>(
    engine: &mut CpuEngine,
    x: &TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
) where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let xt = s.variable(x).unwrap();
    let loss = xt
        .inner(s, &xt)
        .unwrap()
        .add(s, D::from_real(0.5))
        .unwrap()
        .recip(s)
        .unwrap()
        .mul(s, D::from_real(2.0))
        .unwrap();
    let grad = s.grad(&loss, &xt).unwrap();
    let grad = s.value(&grad).unwrap();
    assert_eq!(loss.value.dtype(), payload_dtype::<D>());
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
fn scalar_arithmetic_f32() {
    let engine = &mut CpuEngine::serial();
    let x = case(engine, su2_leg_2_2_1(), 1.7_f32, vec![1.0], su2_dim).x;
    check_single_precision_arithmetic(engine, &x, su2_dim);
    let z = case(
        engine,
        su2_leg_2_2_1(),
        Complex32::new(1.3, -0.6),
        vec![],
        su2_dim,
    )
    .x;
    check_single_precision_arithmetic(engine, &z, su2_dim);
}

impl<R, D> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
        let s = &mut ad.session(engine).unwrap();
        let x = s.variable(&self.x).unwrap();
        let out = tracked(s, &x);
        let vjp = s.vjp(&out, &x, &y).unwrap();
        let vjp = s.value(&vjp).unwrap();
        let jvps = self
            .phases
            .iter()
            .map(|&phase| {
                let tangent = self.delta.scale(&mut *s.engine, phase).unwrap();
                let jvp = s.jvp(&out, &x, &tangent).unwrap();
                (tangent, s.value(&jvp).unwrap())
            })
            .collect::<Vec<_>>();
        let value = s.value(&out).unwrap();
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
{
    case.check_transform(
        engine,
        |s, x| x.flip(s, &[1, 2], Direction::Forward).unwrap(),
        |e, x| x.flip(e, &[1, 2], Direction::Forward).unwrap(),
        |e, y| y.flip(e, &[1, 2], Direction::Inverse).unwrap(),
    );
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

/// Every tree transform against [`Case::check_transform`]. SU(2): nontrivial
/// F (recoupling across the boundary changes the coupled sector, so
/// `dim(c)` enters the adjoint), and `flip` of legs already flipped to dual
/// takes TensorKit's `isdual` branch, the Frobenius-Schur phase `χ = -1` of
/// half-integer spins. Fibonacci: anyonic R in `braid`, complex θ in
/// `twist`, both with F. `ℤ₂ᶠ × U(1)`: fermionic signs in `permute` and
/// `braid`, `θ = -1` on odd legs in `twist`. SU(3): `8 ⊗ 8 → 8` with
/// multiplicity 2 and the non-self-dual `3`, `3̄`.
#[test]
fn tree_transform_derivatives() {
    let engine = &mut CpuEngine::serial();
    let real = case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = case(
        engine,
        u1_leg_2_3_2(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    );
    check_permute(engine, &real);
    check_permute(engine, &complex);
    check_planar(engine, &real);
    check_flip(engine, &complex);

    let real = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let complex = case(
        engine,
        su2_leg_2_2_1(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    );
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

    let fib = case(engine, fib_leg(), COMPLEX_ALPHA, complex_phases(), fib_dim);
    check_braid(engine, &fib);
    check_planar(engine, &fib);
    check_twist(engine, &fib);
    check_flip(engine, &fib);

    let real = case(engine, fz2_u1_legs().0, REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = case(
        engine,
        fz2_u1_legs().0,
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

    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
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
    }
}

/// The tracked transform runs the untracked multiplicity-free seam once
/// forward (its executor) and once more for the VJP (the inverse
/// transform's executor): no second implementation, and recording itself
/// replays nothing.
#[test]
fn transform_one_seam_call() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&fixture.x).unwrap();
    let calls = crate::typed::probe::record();
    let y = x.permute(s, &[2, 0], &[1]).unwrap();
    assert_eq!(
        calls.get(crate::typed::probe::Event::TreeTransformSeamCall),
        1
    );
    let cotangent = fixture
        .cotangent
        .permute(&mut *s.engine, &[2, 0], &[1])
        .unwrap();
    let calls = crate::typed::probe::record();
    s.vjp(&y, &x, &cotangent).unwrap();
    assert_eq!(
        calls.get(crate::typed::probe::Event::TreeTransformSeamCall),
        1
    );
}

/// A recorded transform's executor replays the transformer proved for its
/// source, operation and result space: once the inverse transform of the
/// VJP has run, a second VJP stages nothing.
#[test]
fn warm_transform_executor_stages_nothing() {
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&fixture.x).unwrap();
    let y = x.permute(s, &[2, 0], &[1]).unwrap();
    let cotangent = fixture
        .cotangent
        .permute(&mut *s.engine, &[2, 0], &[1])
        .unwrap();
    s.vjp(&y, &x, &cotangent).unwrap();
    let warm = record();
    s.vjp(&y, &x, &cotangent).unwrap();
    assert_eq!(warm.get(Event::TreeTransformStaged), 0);
}

/// [`case`] on the given codomain and domain legs, with
/// random tensors of seeds `seed + 1`, `seed + 2` and `seed + 3`.
fn case_spaces<R, D>(
    engine: &mut CpuEngine,
    (codomain, domain): (&[&GradedSpace<R>], &[&GradedSpace<R>]),
    alpha: D,
    phases: Vec<D>,
    dim: fn(&R::Sector) -> f64,
    seed: u64,
) -> Case<R, D>
where
    R: TypedSectorAdmission,
    R::Mode:
        TypedTensorConstructionDispatch<R, D> + TypedAdjointSpace<R> + TypedSpaceModeDispatch<R>,
    D: TensorScalar,
{
    let rand = |engine: &mut CpuEngine, seed| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            codomain.iter().copied(),
            domain.iter().copied(),
            seed,
        )
        .unwrap()
    };
    Case {
        x: rand(engine, seed + 1),
        cotangent: rand(engine, seed + 2),
        delta: rand(engine, seed + 3),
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
    let mut on = |spaces: (&[&GradedSpace<R>], &[&GradedSpace<R>]), seed| {
        case_spaces(engine, spaces, alpha, phases.clone(), dim, seed)
    };
    let a = on((&[leg, leg], &[leg]), 10);
    let b = on((&[leg, &dual], &[leg]), 20);
    let m = on((&[leg], &[leg, leg]), 30);
    ContractFixture { a, b, m }
}

/// Two contracted pairs, `(A1, B2)` and `(A2, B0)`, and the open legs
/// swapped across the boundary: `C = B1 ← A0`.
const SPEC_TWO: ContractSpec<'static> = ContractSpec::new(&[1, 2], &[2, 0], &[1], &[0]);

/// One contracted pair `(A2, B0)` and a mixed output order: `C = B2 ⊗ A0 ←
/// A1 ⊗ B1`.
const SPEC_ONE: ContractSpec<'static> = ContractSpec::new(&[2], &[0], &[3, 0], &[1, 2]);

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
        (ContractSpec::new(&[0], &[2], &[0, 1], &[2]), &[0, 1]),
        (ContractSpec::new(&[1], &[1], &[0, 2], &[1]), &[1]),
    ]
}

/// `A`'s dual leg `A2` and `B`'s non-dual leg `B0` open, the pair `(A1, B1)`
/// contracted: `C = A0 ⊗ B0 ← A2 ⊗ B2`. Each pullback then contracts a dual
/// leg of its second operand (`B†1`, the dual of `B0`; `ΔC2`, carrying
/// `A2`), so its own supertrace twist is exercised, and `tA` twists the
/// dual open `A2`.
const SPEC_OPEN_DUAL: ContractSpec<'static> = ContractSpec::new(&[1], &[1], &[0, 2], &[1, 3]);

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
        (ContractSpec::new(&[1, 3], &[1, 0], &[0, 2], &[1]), &[2]),
        (ContractSpec::new(&[1, 0], &[0, 2], &[1, 0], &[2]), &[2, 1]),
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
            ContractSpec::new(&[3, 0], &[2, 0], &[0, 1], &[2]),
            &[0, 1, 2],
        ),
        (ContractSpec::new(&[1, 2], &[1, 2], &[0, 2], &[1]), &[]),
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
    y.contract(engine, &tb, *spec).unwrap()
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
        .contract(engine, y, *spec)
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
                x.contract(s, &b, spec).unwrap()
            },
            |e, x| x.contract(e, b, spec).unwrap(),
            |e, y| pullback_a(e, y, b, &pullbacks[0]),
        );
        fixture.b.check_transform(
            engine,
            |s, x| {
                let a = s.constant(a).unwrap();
                a.contract(s, x, spec).unwrap()
            },
            |e, x| a.contract(e, x, spec).unwrap(),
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
{
    let m = &fixture.m.x;
    let spec = ContractSpec::new(&[2, 3], &[0, 1], &[0, 1], &[2]);
    fixture.a.check_scalar(
        engine,
        |s, x| {
            let m = s.constant(m).unwrap();
            let xm = x.compose(s, &m).unwrap();
            xm.contract(s, x, spec).unwrap().norm(s).unwrap()
        },
        |e, x| {
            let xm = x.compose(e, m).unwrap();
            Complex64::new(
                xm.contract(e, x, spec).unwrap().norm(e).unwrap().into(),
                0.0,
            )
        },
    );
}

/// `contract`, `compose` and a network of both. SU(2): `dim(c)` differs
/// across the coupled sectors a contraction maps between, so a pullback in
/// the flat payload metric would fail. `ℤ₂ᶠ × U(1)`: the forward contraction
/// twists `B`'s dual contracted legs, and both pullbacks twist the other
/// operand (`tB`, `tA`) before conjugating it; odd sectors make every one of
/// these a sign. SU(3): multiplicity 2 in `8 ⊗ 8` and the non-self-dual
/// `3`, `3̄`. Trivial: the plain dense contraction, one block.
#[test]
fn contract_derivatives() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let real = contract_fixture(engine, &u1, REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = contract_fixture(engine, &u1, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
    let real = contract_fixture(engine, &su2, REAL_ALPHA, vec![1.0], su2_dim);
    let complex = contract_fixture(engine, &su2, COMPLEX_ALPHA, complex_phases(), su2_dim);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
    let real = contract_fixture(engine, &fermion, REAL_ALPHA, vec![1.0], |_| 1.0);
    let complex = contract_fixture(engine, &fermion, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &real);
    }
    for check in [check_contract, check_compose, check_contract_network] {
        check(engine, &complex);
    }
    let trivial = GradedSpace::new(
        crate::sector::TrivialFusionRule,
        [(crate::sector::TrivialIrrep, 3)],
    )
    .unwrap();
    let fixture = contract_fixture(engine, &trivial, REAL_ALPHA, vec![1.0], |_| 1.0);
    check_contract(engine, &fixture);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(&[([1, 1], 1), ([1, 0], 2), ([0, 1], 1)]);
        let real = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim);
        let complex = contract_fixture(engine, &leg, COMPLEX_ALPHA, complex_phases(), su3_dim);
        check_contract(engine, &real);
        check_compose(engine, &real);
        check_contract(engine, &complex);
        check_compose(engine, &complex);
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
        .contract(engine, &fixture.b.x, SPEC_TWO)
        .unwrap_err();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (a, b) = (
        s.variable(&fixture.a.x).unwrap(),
        s.constant(&fixture.b.x).unwrap(),
    );
    let tracked = a.contract(s, &b, SPEC_TWO).unwrap_err();
    assert_eq!(tracked, untracked);
}

/// The tracked contraction runs the untracked multiplicity-free contraction
/// once forward (its executor) and once more for the VJP toward one operand
/// (its pullback's executor): no second implementation, and recording
/// itself contracts nothing.
#[test]
fn contract_one_seam_call() {
    let engine = &mut CpuEngine::serial();
    let fixture = contract_fixture(engine, &su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (a, b) = (
        s.variable(&fixture.a.x).unwrap(),
        s.constant(&fixture.b.x).unwrap(),
    );
    let calls = crate::typed::probe::record();
    let c = a.contract(s, &b, SPEC_TWO).unwrap();
    assert_eq!(calls.get(crate::typed::probe::Event::ContractSeamCall), 1);
    let cotangent = fixture
        .a
        .cotangent
        .contract(&mut *s.engine, &fixture.b.x, SPEC_TWO)
        .unwrap();
    let calls = crate::typed::probe::record();
    s.vjp(&c, &a, &cotangent).unwrap();
    assert_eq!(calls.get(crate::typed::probe::Event::ContractSeamCall), 1);
}

/// A recorded checked Generic contraction's executor replays the route the
/// recording kept: the JVP, whose tangent contractions are the recorded op,
/// stages nothing.
#[cfg(feature = "cgc-gen")]
#[test]
fn recorded_checked_contract_stages_nothing() {
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let leg = su3_leg(&[([1, 1], 1), ([1, 0], 2), ([0, 1], 1)]);
    let fixture = contract_fixture(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (a, b) = (
        s.variable(&fixture.a.x).unwrap(),
        s.constant(&fixture.b.x).unwrap(),
    );
    let c = a.contract(s, &b, SPEC_TWO).unwrap();
    let calls = record();
    s.jvp(&c, &a, &fixture.a.delta).unwrap();
    assert_eq!(calls.get(Event::CheckedContractStaged), 0);
}

/// The VJP toward `A` of `A·M` (`compose`, whose pullback `Δ·M†` reads a
/// lazy adjoint) or of `contract(A, B)` over [`SPEC_TWO`] (whose pullback
/// reads `B` twisted, then as its adjoint), run twice in one session: each
/// run's result and the contraction routes it planned.
fn vjp_twice<R, D>(
    engine: &mut CpuEngine,
    fixture: &ContractFixture<R, D>,
    compose: bool,
) -> [(Vec<D>, usize); 2]
where
    R: TensorRule<D> + Send + Sync,
    D: TensorScalar,
{
    let other = if compose { &fixture.m.x } else { &fixture.b.x };
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (a, b) = (
        s.variable(&fixture.a.x).unwrap(),
        s.constant(other).unwrap(),
    );
    let (c, cotangent) = if compose {
        let cotangent = fixture.a.cotangent.compose(&mut *s.engine, other).unwrap();
        (a.compose(s, &b).unwrap(), cotangent)
    } else {
        let cotangent = fixture
            .a
            .cotangent
            .contract(&mut *s.engine, other, SPEC_TWO)
            .unwrap();
        (a.contract(s, &b, SPEC_TWO).unwrap(), cotangent)
    };
    let mut run = || {
        let calls = crate::typed::probe::record();
        let vjp = s.vjp(&c, &a, &cotangent).unwrap();
        let data = s.value(&vjp).unwrap().dense_data().unwrap().to_vec();
        (
            data,
            calls.get(crate::typed::probe::Event::ContractRoutePlanned),
        )
    };
    [run(), run()]
}

/// A recorded contraction replays the route its first execution planned:
/// a warm VJP plans none, through a lazy-adjoint composition and a twisted
/// fermionic contraction alike, on spaces built before the cache reset that
/// empties the route cache for the cold run (isolated: the reset is
/// process-global).
#[test]
fn warm_vjp_plans_no_route() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_WARM_VJP_PLANS_NO_ROUTE",
        "typed::autodiff::tests::warm_vjp_plans_no_route",
    ) {
        return;
    }
    let engine = &mut CpuEngine::serial();
    let u1 = contract_fixture(engine, &u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let fermion = contract_fixture(engine, &fz2_u1_legs().0, REAL_ALPHA, vec![1.0], |_| 1.0);
    crate::cache::clear();
    for (planned, case) in [
        (vjp_twice(engine, &u1, true).map(|run| run.1), "compose"),
        (
            vjp_twice(engine, &fermion, false).map(|run| run.1),
            "fermionic contract",
        ),
    ] {
        assert_ne!(planned[0], 0, "{case}: cold");
        assert_eq!(planned[1], 0, "{case}: warm");
    }
}

/// A replayed resident route writes exactly what the build that planned it
/// wrote: bit for bit (the `Debug` form shows every bit but a NaN payload),
/// for a lazy-adjoint composition and a twisted fermionic contraction, real
/// and complex. Isolated: each cold run must start from an empty route cache.
#[test]
fn warm_vjp_replays_its_fresh_route() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_WARM_VJP_REPLAYS_ITS_FRESH_ROUTE",
        "typed::autodiff::tests::warm_vjp_replays_its_fresh_route",
    ) {
        return;
    }
    fn check<R, D>(engine: &mut CpuEngine, fixture: &ContractFixture<R, D>, compose: bool)
    where
        R: TensorRule<D> + Send + Sync,
        D: TensorScalar + std::fmt::Debug,
    {
        crate::cache::clear();
        let [(cold, built), (warm, rebuilt)] = vjp_twice(engine, fixture, compose);
        assert_eq!(
            (built != 0, rebuilt),
            (true, 0),
            "a fresh build, then a hit"
        );
        assert_eq!(format!("{warm:?}"), format!("{cold:?}"));
    }
    let engine = &mut CpuEngine::serial();
    let (u1, fermion) = (u1_leg_2_3_2(), fz2_u1_legs().0);
    let fixture = contract_fixture(engine, &u1, REAL_ALPHA, vec![1.0], |_| 1.0);
    check(engine, &fixture, true);
    let fixture = contract_fixture(engine, &u1, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    check(engine, &fixture, true);
    let fixture = contract_fixture(engine, &fermion, REAL_ALPHA, vec![1.0], |_| 1.0);
    check(engine, &fixture, false);
    let fixture = contract_fixture(engine, &fermion, COMPLEX_ALPHA, complex_phases(), |_| 1.0);
    check(engine, &fixture, false);
}

/// A warm multiplicity-free `contracted_space`, which replays nothing,
/// resolves no coefficient lane: the lane is resolved only to plan past the
/// core, and a warm call finds its route resident. The fixture's copyC
/// route misses the core. Isolated: the cold call must start from an empty
/// route cache.
#[test]
fn warm_contracted_space_resolves_no_lane() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_WARM_CONTRACTED_SPACE_RESOLVES_NO_LANE",
        "typed::autodiff::tests::warm_contracted_space_resolves_no_lane",
    ) {
        return;
    }
    use crate::sector::{charge, U1FusionRule};
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let rule = Arc::new(U1FusionRule);
    let open = GradedSpace::new(Arc::clone(&rule), [(charge(0), 2), (charge(1), 3)]).unwrap();
    let bond = GradedSpace::new(rule, [(charge(0), 4)]).unwrap();
    let a = TensorMap::<_, f64>::zeros(engine, [&open, &open], [&bond]).unwrap();
    let b = TensorMap::<_, f64>::zeros(engine, [&bond], [&open]).unwrap();
    let spec = ContractSpec::new(&[2], &[0], &[0, 2], &[1]);
    let mut space = || {
        <MultiplicityFreeAdmissionMode as TypedTensorContractDispatch<_, f64>>::contracted_space(
            crate::typed::EXEC,
            &mut engine.engines(),
            a.logical_space(),
            b.logical_space(),
            Some(spec),
        )
        .unwrap()
    };
    crate::cache::clear();
    let cold = record();
    space();
    assert_ne!(
        cold.get(Event::LaneLookup),
        0,
        "premise: a cold plan past the core"
    );
    let warm = record();
    space();
    assert_eq!(warm.get(Event::LaneLookup), 0);
}

/// A cold VJP publishes each route it plans once: the recorded destination
/// is the staged one (no cache reset in between), so the executor does not
/// publish it a second time, and the cache counts no duplicate build.
/// Isolated: the cache counters are process-global.
#[test]
fn cold_vjp_publishes_each_route_once() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_COLD_VJP_PUBLISHES_EACH_ROUTE_ONCE",
        "typed::autodiff::tests::cold_vjp_publishes_each_route_once",
    ) {
        return;
    }
    let duplicates = || {
        symtn_core::structure_cache_info(symtn_core::StructureCacheKind::CompletedTreeTransformer)
            .duplicate_builds()
    };
    let engine = &mut CpuEngine::serial();
    let u1 = contract_fixture(engine, &u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let fermion = contract_fixture(engine, &fz2_u1_legs().0, REAL_ALPHA, vec![1.0], |_| 1.0);
    let before = duplicates();
    let [(_, planned), _] = vjp_twice(engine, &u1, true);
    assert_ne!(planned, 0, "compose: cold");
    let [(_, planned), _] = vjp_twice(engine, &fermion, false);
    assert_ne!(planned, 0, "fermionic contract: cold");
    assert_eq!(duplicates(), before);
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
    let mut on = |spaces: (&[&GradedSpace<R>], &[&GradedSpace<R>])| {
        case_spaces(engine, spaces, alpha, phases.clone(), dim, 10)
    };
    [
        (on((&[leg, leg, leg], &[leg, leg, leg])), TRACE_TWO),
        (on((&[leg, &dual, leg], &[leg])), TRACE_ALL),
        (on((&[leg, &dual, leg], &[leg, leg])), TRACE_DOMAIN),
    ]
}

/// TensorKit's pullback of `spec` written with untracked public operations:
/// `ΔA = contract(ΔC, twist(isomorphism(W ← W), twist), pdA)` over no pair.
fn trace_pullback<R, D>(
    engine: &mut CpuEngine,
    a: &TensorMap<R, D>,
    delta: &TensorMap<R, D>,
    spec: &TraceSpec,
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
    let e = TensorMap::<R, D>::isomorphism(engine, &w, &w).unwrap();
    let e = e.twist(engine, spec.twist, Direction::Forward).unwrap();
    delta
        .contract(
            engine,
            &e,
            ContractSpec::new(&[], &[], spec.codomain, spec.domain),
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
    D: TensorScalar + Numeric + FactorScalar<Real: TensorScalar>,
{
    let x = &case.x;
    case.check_transform(
        engine,
        |s, t| t.trace_pairs(s, spec.pairs).unwrap(),
        |e, t| t.trace_pairs(e, spec.pairs).unwrap(),
        |e, y| trace_pullback(e, x, y, spec),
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

/// A recorded trace's executor replays the compiled trace its recording
/// published, through the resident probe: its JVP stages nothing.
#[test]
fn recorded_trace_stages_nothing() {
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let [(case, spec), _, _] =
        trace_cases(engine, &su2_leg_2_2_1(), REAL_ALPHA, vec![1.0], su2_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&case.x).unwrap();
    let y = x.trace_pairs(s, spec.pairs).unwrap();
    let calls = record();
    s.jvp(&y, &x, &case.delta).unwrap();
    assert_eq!(calls.get(Event::TraceStaged), 0);
}

/// [`recorded_trace_stages_nothing`] in checked Generic, whose compiled
/// trace is resident once the recording committed its space.
#[cfg(feature = "cgc-gen")]
#[test]
fn recorded_checked_trace_stages_nothing() {
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let leg = su3_leg(&[([1, 1], 1), ([1, 0], 1), ([0, 1], 1)]);
    let [(case, spec), _, _] = trace_cases(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&case.x).unwrap();
    let y = x.trace_pairs(s, spec.pairs).unwrap();
    let calls = record();
    s.jvp(&y, &x, &case.delta).unwrap();
    assert_eq!(calls.get(Event::TraceStaged), 0);
}

/// `trace_pairs` on the [`trace_cases`] sources. SU(2): the trace weights
/// `dim(g₁.coupled) / dim(g₁.uncoupled[1])` and the pullback's identity on
/// several pairs map between coupled sectors of different `dim(c)`, so a
/// flat-metric rule fails here. `ℤ₂ᶠ × U(1)`: the forward trace twists each
/// non-dual `q₁` leg and the pullback's `E` twists the same legs, `-1` on odd
/// sectors. `Alternating`: complex R, so the pullback's coefficients are the
/// trace's conjugates. SU(3): multiplicity 2 in `8 ⊗ 8` and the non-self-dual
/// `3`, `3̄`.
#[test]
fn trace_derivatives() {
    use crate::alternating_category::{alternating, Charge};
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    for fixture in trace_cases(engine, &u1, REAL_ALPHA, vec![1.0], |_| 1.0) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &u1, COMPLEX_ALPHA, complex_phases(), |_| 1.0) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &su2, REAL_ALPHA, vec![1.0], su2_dim) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &su2, COMPLEX_ALPHA, complex_phases(), su2_dim) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &fermion, REAL_ALPHA, vec![1.0], |_| 1.0) {
        check_trace(engine, &fixture);
    }
    for fixture in trace_cases(engine, &fermion, COMPLEX_ALPHA, complex_phases(), |_| 1.0) {
        check_trace(engine, &fixture);
    }
    let complex = GradedSpace::new(
        alternating(true),
        [
            (Charge(0, 0, 0), 1),
            (Charge(1, 0, 1), 2),
            (Charge(1, 2, 0), 1),
        ],
    )
    .unwrap();
    for fixture in trace_cases(engine, &complex, COMPLEX_ALPHA, complex_phases(), |_| 1.0) {
        check_trace(engine, &fixture);
    }
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(&[([1, 1], 1), ([1, 0], 1), ([0, 1], 1)]);
        for fixture in trace_cases(engine, &leg, REAL_ALPHA, vec![1.0], su3_dim) {
            check_trace(engine, &fixture);
        }
        for fixture in trace_cases(engine, &leg, COMPLEX_ALPHA, complex_phases(), su3_dim) {
            check_trace(engine, &fixture);
        }
    }
}

/// Tracked `convert` holds the Host conversion's elements, on its space.
fn check_tracked_convert<From, To>(engine: &mut CpuEngine, seed: u64)
where
    From: TensorScalar + FactorScalar + PayloadConversion<To>,
    To: TensorScalar + PartialEq + std::fmt::Debug,
    <crate::sector::U1FusionRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<crate::sector::U1FusionRule, From>,
{
    let leg = u1_leg_2_3_2();
    let x: TensorMap<crate::sector::U1FusionRule, From> =
        TensorMap::rand_with_seed(engine, [&leg, &leg], [&leg], seed).unwrap();
    let want = x.convert::<To>(engine).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let xt = s.variable(&x).unwrap();
    let converted = xt.convert::<To>(s).unwrap();
    let got = s.value(&converted).unwrap();
    assert!(got.logical_space().space() == want.logical_space().space());
    assert_eq!(got.dense_data().unwrap(), want.dense_data().unwrap());
}

/// Every `PayloadConversion` pair on tracked storage.
#[test]
fn convert_tracked_matches_host() {
    let engine = &mut CpuEngine::serial();
    check_tracked_convert::<f32, f64>(engine, 1);
    check_tracked_convert::<f32, Complex32>(engine, 2);
    check_tracked_convert::<f32, Complex64>(engine, 3);
    check_tracked_convert::<f64, Complex64>(engine, 4);
    check_tracked_convert::<Complex32, Complex64>(engine, 5);
    check_tracked_convert::<f64, f32>(engine, 6);
    check_tracked_convert::<Complex64, Complex32>(engine, 7);
    check_tracked_convert::<f32, f32>(engine, 8);
    check_tracked_convert::<f64, f64>(engine, 9);
    check_tracked_convert::<Complex32, Complex32>(engine, 10);
    check_tracked_convert::<Complex64, Complex64>(engine, 11);
}

/// `convert` of a real `x` to complex: for `L = inner(y, convert(x))`
/// (`dim(c) = 1`), `Re L = Σ Re(y) x`, so the gradient is `Re(y)`; the
/// imaginary part of the cotangent is dropped by the real embedding.
#[test]
fn convert_gradient_real_to_complex() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(engine, u1_leg_2_3_2(), REAL_ALPHA, vec![1.0], |_| 1.0);
    let c = fixture.cotangent.convert::<Complex64>(engine).unwrap();
    let d = fixture.delta.convert::<Complex64>(engine).unwrap();
    // `Re(y) = 0.3 c`; `Im(y) = 0.8 c + 1.1 δ`.
    let y = c
        .axpby(
            engine,
            Complex64::new(0.3, 0.8),
            &d,
            Complex64::new(0.0, 1.1),
        )
        .unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let x = s.variable(&fixture.x).unwrap();
    let yt = s.constant(&y).unwrap();
    let converted = x.convert::<Complex64>(s).unwrap();
    let loss = yt.inner(s, &converted).unwrap();
    let grad = s.grad(&loss, &x).unwrap();
    let grad = s.value(&grad).unwrap();
    let want: Vec<f64> = fixture
        .cotangent
        .dense_data()
        .unwrap()
        .iter()
        .map(|&c| 0.3 * c)
        .collect();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), &want, want.len(), 1.0);
}

/// `convert` narrowing `Complex64 -> Complex32`: for
/// `L = inner(y, convert(z))` the gradient of `Re L` is `y`, widened back.
#[test]
fn convert_gradient_narrowing() {
    let engine = &mut CpuEngine::serial();
    let fixture = case(
        engine,
        u1_leg_2_3_2(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    );
    let y = fixture.cotangent.convert::<Complex32>(engine).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let z = s.variable(&fixture.x).unwrap();
    let yt = s.constant(&y).unwrap();
    let converted = z.convert::<Complex32>(s).unwrap();
    let loss = yt.inner(s, &converted).unwrap();
    let grad = s.grad(&loss, &z).unwrap();
    let grad = s.value(&grad).unwrap();
    let want: Vec<Complex64> = y
        .dense_data()
        .unwrap()
        .iter()
        .map(|c| Complex64::new(f64::from(c.re), f64::from(c.im)))
        .collect();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), &want, want.len(), 1.0);
}

mod eigh;
mod factor;
mod leg;
mod nested;
mod polar;
mod qr;
mod spectral;
mod svd;
mod trg;
