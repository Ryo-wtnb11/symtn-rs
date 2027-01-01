//! Tracked `eigh_full` and `eigh_trunc`: MatrixAlgebraKit's pullback and
//! pushforward on every coupled sector, against central differences of losses of the untracked
//! decomposition (gauge-invariant ones, and in forward mode the gauged
//! eigenvectors themselves), its second derivatives against closed forms
//! and central differences of the first, the degeneracy policies on exactly
//! degenerate spectra, and the specific heat of the Ising cylinder.

use super::super::factor::payload_spectrum;
use super::factor::*;
use super::*;
use crate::fixtures::{codomain_axes, domain_axes};

type Fixture<R, D> = FactorFixture<R, D, EighOp>;

/// `eigh_trunc` cut at magnitude 1.
pub(super) struct EighTruncOp;

impl Factorization for EighTruncOp {
    type Factors<T> = Eigh<T, T>;
    const NAME: &'static str = "eigh_full";
    const DELTA: f64 = EighOp::DELTA;

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &Tensor<R, D, Tracked>,
    ) -> Result<TrackedFactors<Self, R, D>, Error>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let (tol, cut) = (HermitianTol::DEFAULT, Truncation::absolute_cutoff(1.0));
        let (Eigh { d, v }, _) = a.eigh_trunc(s, &rows, &cols, tol, &cut)?;
        let d = d.convert(s).unwrap();
        Ok(Eigh { d, v })
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &Tensor<R, D>,
    ) -> Result<Eigh<Tensor<R, D>, Tensor<R, D>>, Error>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let (tol, cut) = (HermitianTol::DEFAULT, Truncation::absolute_cutoff(1.0));
        let (Eigh { d, v }, _) = a.eigh_trunc(engine, &rows, &cols, tol, &cut)?;
        Ok(Eigh {
            d: payload_spectrum(&mut engine.engines(), &d)?,
            v,
        })
    }

    fn parts<T>(f: &Eigh<T, T>) -> Vec<&T> {
        EighOp::parts(f)
    }

    fn admissible<R, D>(engine: &mut CpuEngine, t: Tensor<R, D>) -> Tensor<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        EighOp::admissible(engine, t)
    }

    fn with_spectrum<R, D>(
        engine: &mut CpuEngine,
        x: &Tensor<R, D>,
        values: &dyn Fn(usize) -> Vec<f64>,
    ) -> Tensor<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        EighOp::with_spectrum(engine, x, values)
    }
}

/// With the legs of each side swapped the tracked factors are the untracked
/// ones bit for bit.
fn check_moved_roles<R, D>(engine: &mut CpuEngine, a: &Tensor<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let (rows, cols, tol) = ([1, 0], [3, 2], HermitianTol::DEFAULT);
    let cut = Truncation::absolute_cutoff(1.0);
    let (want, _) = a.eigh_trunc(engine, &rows, &cols, tol, &cut).unwrap();
    let want_d = want.d.materialize(engine).unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(a).unwrap();
    let (got, _) = a.eigh_trunc(s, &rows, &cols, tol, &cut).unwrap();
    let (d, v) = (s.value(&got.d).unwrap(), s.value(&got.v).unwrap());
    assert!(d.dense_data().unwrap() == want_d.dense_data().unwrap());
    assert!(v.dense_data().unwrap() == want.v.dense_data().unwrap());
}

/// `0.35, -1.1, 1.85, -2.6, …`: [`EighTruncOp`] keeps all but the first.
fn signed(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (0.35 + 0.75 * i as f64) * [1.0, -1.0][i % 2])
        .collect()
}

/// `tr f(D_W)`, `f = x³`, has a closed form in the untracked `V D V† = A`:
/// its derivative along `δ` is `Σ_W g(λ_i) K_ii` and its second one `Σ_ij
/// |K_ij|² (g(λ_i) − g(λ_j))/(λ_i − λ_j)`, `g'(λ_i)` on the diagonal, with
/// `K = V†δV`, `g = 3x²` on the kept eigenvalues and zero on the others: the
/// pairs across the cut enter with the discarded one at zero.
fn check_kept_cube<R, D>(engine: &mut CpuEngine, fixture: &FactorFixture<R, D, EighTruncOp>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let f = EighOp::untracked(engine, &fixture.a).unwrap();
    let v_adjoint = f.v.adjoint(engine).unwrap();
    let k = v_adjoint.compose(engine, &fixture.delta).unwrap();
    let k = k.compose(engine, &f.v).unwrap();
    let (lambda, k_data) = (f.d.dense_data().unwrap(), k.dense_data().unwrap());
    let kept = |x: f64| if x.abs() >= 1.0 { x } else { 0.0 };
    let mut orders = [
        vec![D::from_real(0.0); lambda.len()],
        vec![D::from_real(0.0); lambda.len()],
    ];
    for (_, start, n, _) in blocks(&f.d) {
        let at = |data: &[D], i: usize, j: usize| data[start + i + j * n].widen_complex();
        for i in 0..n {
            let (x, g) = (at(lambda, i, i).re, 3.0 * kept(at(lambda, i, i).re).powi(2));
            let mut second = 6.0 * kept(x) * at(k_data, i, i).norm_sqr();
            for j in (0..n).filter(|&j| j != i) {
                let y = at(lambda, j, j).re;
                second += at(k_data, i, j).norm_sqr() * (g - 3.0 * kept(y).powi(2)) / (x - y);
            }
            orders[0][start + i * (n + 1)] = D::from_real(g * at(k_data, i, i).re);
            orders[1][start + i * (n + 1)] = D::from_real(second);
        }
    }
    let [first, second] =
        orders.map(|terms| f.d.with_data(terms).tr(engine).unwrap().widen_complex().re);
    let cubic: TrackedLoss<'_, R, D, EighTruncOp> = &|s, f| cube(s, &f.d).tr(s).unwrap();
    let (grad, _) = fixture.grad(engine, STRICT, cubic).unwrap();
    let got = tk_inner(&grad, &fixture.delta, &fixture.dim).re;
    let terms = lambda.len();
    assert_close_scaled("grad", got, first, terms, 64.0);
    fixture.check_second(engine, STRICT, cubic, second, Reverse::Full);
}

/// Tracked `eigh_trunc` keeps the untracked bits, and under `Strict`, with
/// no caution, `Re inner(C, V D² V†)` on its kept pairs, of both signs, and
/// the projector `Re inner(P, V V†)`, which reaches the discarded vectors
/// through the gaps across the cut, have the central differences as their
/// first derivatives in both modes and as their second ones in every
/// composition; [`check_kept_cube`] too. The SU(2) and SU(3) legs hold a
/// sector of order one, which the cut empties.
#[test]
fn eigh_trunc_derivatives() {
    fn check<R, D>(
        engine: &mut CpuEngine,
        leg: &GradedSpace<R>,
        shape: (usize, usize),
        dim: fn(&R::Sector) -> f64,
    ) where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        let f = factor_fixture::<EighTruncOp, _, D>(engine, leg, shape, dim, Some(&signed));
        check_values(engine, &f);
        if shape == (2, 2) {
            check_moved_roles(engine, &f.a);
        }
        let product: TrackedLoss<'_, R, D, EighTruncOp> = &|s, kept| {
            let c = s.constant(&f.c).unwrap();
            let y = sandwich_square(s, &kept.v, &kept.d);
            c.inner(s, &y).unwrap()
        };
        let product_value: Loss<'_, R, D, EighTruncOp> = &|e, kept| {
            let y = sandwich_square(e, &kept.v, &kept.d);
            f.c.inner(e, &y).unwrap().widen_complex()
        };
        let projector: TrackedLoss<'_, R, D, EighTruncOp> = &|s, kept| {
            let p = s.constant(&f.p).unwrap();
            let y = gram(s, &kept.v, false);
            p.inner(s, &y).unwrap()
        };
        let projector_value: Loss<'_, R, D, EighTruncOp> = &|e, kept| {
            let y = gram(e, &kept.v, false);
            f.p.inner(e, &y).unwrap().widen_complex()
        };
        for (tracked, value) in [(product, product_value), (projector, projector_value)] {
            f.check_loss(engine, STRICT, tracked, value);
            f.check_jvp(engine, STRICT, tracked, value);
            let want = f.central_second(engine, STRICT, tracked);
            f.check_second(engine, STRICT, tracked, want, Reverse::Full);
        }
        check_kept_cube(engine, &f);
    }
    let engine = &mut CpuEngine::serial();
    check::<_, f64>(engine, &u1_leg_2_3_2(), (2, 2), |_| 1.0);
    check::<_, Complex64>(engine, &su2_leg_2_2_1(), (2, 2), su2_dim);
    check::<_, Complex64>(engine, &fz2_u1_legs().0, (2, 2), |_| 1.0);
    #[cfg(feature = "cgc-gen")]
    check::<_, Complex64>(engine, &su3_leg(SU3_SECTORS), (1, 1), su3_dim);
}

/// `loss` of `eigh_trunc`'s `(d, v)` by `cut`, with the legs of each side of
/// `A` in the order `rows` and `cols`; with `composed`, of `eigh_full`
/// restricted by the selection of its values.
#[allow(clippy::type_complexity)]
fn truncated<'a, R, D>(
    (rows, cols): (&'a [usize], &'a [usize]),
    cut: &'a Truncation,
    composed: bool,
    loss: TrackedLoss<'a, R, D, EighTruncOp>,
) -> impl Fn(&mut AdSession<'_>, &Tensor<R, D, Tracked>) -> AdScalar<D> + 'a
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude,
{
    move |s, a| {
        let tol = HermitianTol::DEFAULT;
        let Eigh { d, v } = if composed {
            let Eigh { d, v } = a.eigh_full(s, rows, cols, tol).unwrap();
            let value = s.value(&d).unwrap();
            let spectra = value.diagview(s).unwrap();
            let kept = value.domain()[0].find_truncated(&spectra, cut).unwrap();
            let kept = kept.selection;
            Eigh {
                d: d.restrict_leg(s, &[(0, &kept), (1, &kept)]).unwrap(),
                v: v.restrict_leg(s, &[(rows.len(), &kept)]).unwrap(),
            }
        } else {
            a.eigh_trunc(s, rows, cols, tol, cut).unwrap().0
        };
        let d = d.convert(s).unwrap();
        loss(s, &Eigh { d, v })
    }
}

/// First and second derivatives through `eigh_trunc` are those through the
/// hand composition, for some, all and none of the pairs kept, on dual legs,
/// with the legs of each side swapped, in every dtype.
#[test]
fn eigh_trunc_matches_composition() {
    fn check<R, D>(
        engine: &mut CpuEngine,
        legs: &[&GradedSpace<R>],
        dim: fn(&R::Sector) -> f64,
        tol: FactorizationAdTol,
    ) where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        let f = factor_fixture_on::<EighTruncOp, _, D>(engine, (legs, legs), dim, Some(&signed));
        let loss: TrackedLoss<'_, R, D, EighTruncOp> = &|s, kept| {
            let y = sandwich_square(s, &kept.v, &kept.d);
            let y = super::svd::first_rows(s, &y);
            against_c(s, &y)
        };
        let n = legs.len();
        let in_order: Vec<usize> = (0..2 * n).collect();
        let swapped: Vec<usize> = (0..n).rev().chain((n..2 * n).rev()).collect();
        for roles in [&in_order, &swapped] {
            for cutoff in [1.0, 0.0, 1e6] {
                let cut = Truncation::absolute_cutoff(cutoff);
                let of = |composed| truncated(roles.split_at(n), &cut, composed, loss);
                f.check_same_derivatives(engine, tol, &of(false), &of(true));
            }
        }
    }
    let engine = &mut CpuEngine::serial();
    let single = FactorizationAdTol {
        degeneracy_atol: 1e-4,
        gauge_atol: 1e-2,
        ..STRICT
    };
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let (u1_dual, fermion_dual) = (u1.dual().unwrap(), fermion.dual().unwrap());
    check::<_, f32>(engine, &[&u1, &u1_dual], |_| 1.0, single);
    check::<_, f64>(engine, &[&su2, &su2.dual().unwrap()], su2_dim, STRICT);
    check::<_, Complex32>(engine, &[&su2, &su2], su2_dim, single);
    check::<_, Complex64>(engine, &[&fermion_dual, &fermion], |_| 1.0, STRICT);
    #[cfg(feature = "cgc-gen")]
    check::<_, Complex64>(engine, &[&su3_leg(SU3_SECTORS)], su3_dim, STRICT);
}

/// Sessions of one `AdRuntime` share its derivative programs, not across
/// kept sets: `A` and `-A` keep as many pairs of every sector, at opposite
/// ends of the ascending spectrum, and each gets the gradient a runtime of
/// its own gives.
#[test]
fn kept_set_keys_program() {
    let engine = &mut CpuEngine::serial();
    let leg = u1_leg_2_3_2();
    let values = |n: usize| (0..n).map(|i| 0.5 + 0.75 * i as f64).collect();
    let mut f = factor_fixture::<EighTruncOp, _, f64>(engine, &leg, (2, 2), |_| 1.0, Some(&values));
    let ad = AdRuntime::new().unwrap();
    for _ in 0..2 {
        let loss: TrackedLoss<'_, _, _, EighTruncOp> = &|s, kept| {
            let y = sandwich_square(s, &kept.v, &kept.d);
            against_c(s, &y)
        };
        let (shared, _) = f.grad_on(&ad, engine, STRICT, loss).unwrap();
        let (own, _) = f.grad(engine, STRICT, loss).unwrap();
        assert_eq!(shared.dense_data().unwrap(), own.dense_data().unwrap());
        f.a = f.a.scale(engine, -1.0).unwrap();
    }
}

/// `c` on the kept columns of `V` and zero on the others, for the full
/// factors `f` cut at magnitude 1 (every eigenvalue ascending).
fn on_whole_bond<R, D>(f: &Eigh<Tensor<R, D>, Tensor<R, D>>, c: &Tensor<R, D>) -> Tensor<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let (d, c_data) = (f.d.dense_data().unwrap(), c.dense_data().unwrap());
    let mut data = vec![D::from_real(0.0); f.v.dense_data().unwrap().len()];
    let (bond, cut) = (blocks(&f.d), blocks(c));
    for (sector, start, rows, cols) in blocks(&f.v) {
        let values = bond.iter().find(|block| block.0 == sector).unwrap().1;
        let Some(cut) = cut.iter().find(|block| block.0 == sector) else {
            continue;
        };
        let kept = (0..cols).filter(|j| d[values + j * (cols + 1)].widen_complex().norm() >= 1.0);
        for (to, column) in kept.zip(c_data[cut.1..].chunks(rows)) {
            data[start + to * rows..][..rows].copy_from_slice(column);
        }
    }
    f.v.with_data(data)
}

/// The gauge of a truncated decomposition is judged on the whole bond.
/// Degenerate pairs wholly kept and wholly discarded never refuse the
/// projector `Re inner(C, V_W V_W†)`, whose derivative is the central
/// difference. A degenerate pair with the cut between its two values makes
/// `V_W V_W†` itself depend on the basis: `Strict` refuses the projector
/// loss with that pair's residual and `Broadened` cautions, in both modes
/// exactly where the hand composition does, while `Re tr D_W³` passes. A
/// loss of `V_W` itself is refused for its phases.
#[test]
fn eigh_trunc_judges_gauge() {
    fn check<R, D>(engine: &mut CpuEngine, leg: &GradedSpace<R>, dim: fn(&R::Sector) -> f64)
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        let pairs = |n: usize| [0.5, 0.5, 2.0, 2.0].into_iter().cycle().take(n).collect();
        let f = factor_fixture::<EighTruncOp, _, D>(engine, leg, (2, 2), dim, Some(&pairs));
        // Not `V_W D_W² V_W†`: the rule has no term between the two vectors
        // of an exactly degenerate pair, which that loss reads.
        f.check_loss(
            engine,
            STRICT,
            &|s, kept| {
                let c = s.constant(&f.c).unwrap();
                let y = gram(s, &kept.v, false);
                c.inner(s, &y).unwrap()
            },
            &|e, kept| {
                let y = gram(e, &kept.v, false);
                f.c.inner(e, &y).unwrap().widen_complex()
            },
        );

        let split = |n: usize| {
            let mut values = separated(n);
            values.iter_mut().for_each(|x| *x += 2.0);
            values[0] = 1.0 - 1e-12;
            if n > 1 {
                values[1] = 1.0 + 1e-12;
            }
            values
        };
        let f = factor_fixture::<EighTruncOp, _, D>(engine, leg, (2, 2), dim, Some(&split));
        let (full, kept) = (
            EighOp::untracked(engine, &f.a).unwrap(),
            EighTruncOp::untracked(engine, &f.a).unwrap(),
        );
        let over = |engine: &mut CpuEngine, c: &Tensor<R, D>| -> Vec<_> {
            gauge_residuals(engine, &full, &on_whole_bond(&full, c))
                .into_iter()
                .filter(|&(_, residual)| residual > STRICT.gauge_atol)
                .collect()
        };
        let projector: TrackedLoss<'_, R, D, EighTruncOp> = &|s, kept| {
            let c = s.constant(&f.c).unwrap();
            let y = gram(s, &kept.v, false);
            c.inner(s, &y).unwrap()
        };
        // `C` is Hermitian, so the projector loss's cotangent is `2 C V_W`.
        let c = f.c.compose(engine, &kept.v).unwrap();
        let c = c.scale(engine, D::from_real(2.0)).unwrap();
        let across = over(engine, &c);
        f.check_gauge_refusal(engine, projector, across[0], &across);
        let cut = Truncation::absolute_cutoff(1.0);
        let of = |composed| truncated((&[0, 1], &[2, 3]), &cut, composed, projector);
        f.check_same_derivatives(engine, broadened(1e-6), &of(false), &of(true));
        let phases = over(engine, &c_on(&kept.v));
        let on_v = &gauge_dependent::<EighOp, R, D>;
        f.check_gauge_refusal(engine, on_v, phases[0], &phases);

        let cubic: TrackedLoss<'_, R, D, EighTruncOp> = &|s, f| cube(s, &f.d).tr(s).unwrap();
        let (_, cautions) = f.grad(engine, STRICT, cubic).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
    }
    let engine = &mut CpuEngine::serial();
    check::<_, f64>(engine, &u1_leg_2_3_2(), |_| 1.0);
    check::<_, Complex64>(engine, &su2_leg_2_2_1(), su2_dim);
}

/// Ascending, gaps of `0.75`, the smallest `0.1`.
pub(super) fn separated(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.75 * i as f64 + 0.1).collect()
}

/// The three losses `Re tr(D³)`, `Re inner(C, V D² V†)` and `Re inner(P,
/// V₀ V₀†)` against central differences under `tol`, with no caution.
pub(super) fn check<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>, tol: FactorizationAdTol)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    fixture.check_loss(
        engine,
        tol,
        &|s, f| cube(s, &f.d).tr(s).unwrap(),
        &|e, f| cube(e, &f.d).tr(e).unwrap().widen_complex(),
    );
    fixture.check_loss(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = sandwich_square(s, &f.v, &f.d);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = sandwich_square(e, &f.v, &f.d);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_projector(engine, tol, 1);
}

/// The losses of [`check`] in forward mode, and `Re inner(C, V)`: the
/// untracked `eigh_full` makes each column's first largest entry real
/// non-negative, so `V(A + tδ)` is smooth in `t` and its central difference
/// is the tangent of the gauged factor, which a complex `δV` that left the
/// gauge fails.
pub(super) fn check_forward<R, D>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D>,
    tol: FactorizationAdTol,
) where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| cube(s, &f.d).tr(s).unwrap(),
        &|e, f| cube(e, &f.d).tr(e).unwrap().widen_complex(),
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = sandwich_square(s, &f.v, &f.d);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = sandwich_square(e, &f.v, &f.d);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = bond_projector(s, &f.v, 1);
            p.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = bond_projector(e, &f.v, 1);
            fixture.p.inner(e, &y).unwrap().widen_complex()
        },
    );
    let near = fixture.along(engine, GAUGED_STEP);
    near.check_jvp(engine, tol, &gauge_dependent::<EighOp, _, _>, &|e, f| {
        c_on(&f.v).inner(e, &f.v).unwrap().widen_complex()
    });
}

/// The scale of `δ` for the gauged eigenvectors: the gauge jumps where two
/// entries of a column tie for the largest magnitude, and on the complex
/// U(1) fixture the nearest tie along `δ` lies between `t = 0.0005` and
/// `0.001`, inside the central difference's steps.
const GAUGED_STEP: f64 = 0.1;

/// Second derivatives along `δ` under `Strict`: `Re tr(D³) = Re tr(A³)`
/// has `6 Re tr(A δ²)`, `Re inner(C, V D² V†) = Re inner(C, A²)` has `2 Re
/// inner(C, δ²)` (closed forms, every composition); the projector onto the
/// lowest eigenvector of each sector and the gauged `Re inner(C, V)`
/// against central differences of the AD first derivative (the gauged
/// loss in forward mode only: its cotangent is gauge-dependent).
pub(super) fn check_second<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (a, delta) = (&fixture.a, &fixture.delta);
    let square = delta.compose(engine, delta).unwrap();
    let want = 6.0
        * a.compose(engine, &square)
            .unwrap()
            .tr(engine)
            .unwrap()
            .widen_complex()
            .re;
    fixture.check_second(
        engine,
        STRICT,
        &|s, f| cube(s, &f.d).tr(s).unwrap(),
        want,
        Reverse::Full,
    );
    let want = 2.0 * fixture.c.inner(engine, &square).unwrap().widen_complex().re;
    let rebuilt: TrackedLoss<'_, R, D, EighOp> = &|s, f| {
        let c = s.constant(&fixture.c).unwrap();
        let y = sandwich_square(s, &f.v, &f.d);
        c.inner(s, &y).unwrap()
    };
    fixture.check_second(engine, STRICT, rebuilt, want, Reverse::Full);
    let projector: TrackedLoss<'_, R, D, EighOp> = &|s, f| {
        let p = s.constant(&fixture.p).unwrap();
        let y = bond_projector(s, &f.v, 1);
        p.inner(s, &y).unwrap()
    };
    let want = fixture.central_second(engine, STRICT, projector);
    fixture.check_second(engine, STRICT, projector, want, Reverse::Full);
    let gauged = &gauge_dependent::<EighOp, _, _>;
    let near = fixture.along(engine, GAUGED_STEP);
    let want = near.central_second(engine, STRICT, gauged);
    near.check_second(engine, STRICT, gauged, want, Reverse::None);
}

/// The second derivative of `Re tr(D³)` under `Broadened` at `ε`, every
/// composition. Why not central differences of the first derivative: the
/// first derivative `3 tr(D² δD)` has no inverse gap at all, so its
/// central difference is the exact second derivative; the broadening
/// enters only through the eigenvectors' tangent inside the derivative
/// program. With `K = V†δA V` per coupled sector, `δλ_i = K_ii` and the
/// broadened `δ²λ_i = 2 Σ_{j≠i} |K_ij|² g(λ_i − λ_j)`, `g(x) = x/(x² + ε)`
/// in place of `1/x`, so the oracle is `Σ_c dim(c) Σ_i (6 λ_i K_ii² + 6
/// λ_i² Σ_{j≠i} |K_ij|² g(λ_i − λ_j))`, written out from the untracked
/// factors.
fn check_second_broadened<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>, epsilon: f64)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let f = EighOp::untracked(engine, &fixture.a).unwrap();
    let v_adjoint = f.v.adjoint(engine).unwrap();
    let k = v_adjoint
        .compose(engine, &fixture.delta)
        .unwrap()
        .compose(engine, &f.v)
        .unwrap();
    let (lambda, k_data) = (f.d.dense_data().unwrap(), k.dense_data().unwrap());
    let mut terms = vec![D::from_real(0.0); lambda.len()];
    let space = f.d.logical_space().space();
    for region in crate::typed::numeric::sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
    {
        let (start, n) = (region.range().start, region.rows());
        let at = |data: &[D], i: usize, j: usize| data[start + i + j * n].widen_complex();
        for i in 0..n {
            let l = at(lambda, i, i).re;
            let mut value = 6.0 * l * at(k_data, i, i).re.powi(2);
            for j in (0..n).filter(|&j| j != i) {
                let x = l - at(lambda, j, j).re;
                value += 6.0 * l * l * at(k_data, i, j).norm_sqr() * x / (x * x + epsilon);
            }
            terms[start + i * (n + 1)] = D::from_real(value);
        }
    }
    let want = f.d.with_data(terms).tr(engine).unwrap().widen_complex().re;
    let cubic: TrackedLoss<'_, R, D, EighOp> = &|s, f| cube(s, &f.d).tr(s).unwrap();
    fixture.check_second(engine, broadened(epsilon), cubic, want, Reverse::Full);
}

/// `V ⊗ V ← V ⊗ V` couples to spin 0 through 2 with blocks of several
/// fusion trees each, so `dim(c)` reaches 5; SU(3) through checked Generic
/// fusion stages its factor spaces by the checked mode's own compact-factor
/// plan.
#[test]
fn eigh_derivatives() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let f = factor_fixture::<EighOp, _, f64>(engine, &u1, (2, 2), |_| 1.0, Some(&separated));
    check(engine, &f, STRICT);
    let f = factor_fixture::<EighOp, _, Complex64>(engine, &u1, (2, 2), |_| 1.0, Some(&separated));
    check(engine, &f, STRICT);
    let f = factor_fixture::<EighOp, _, f64>(engine, &su2, (2, 2), su2_dim, Some(&separated));
    check(engine, &f, STRICT);
    let f = factor_fixture::<EighOp, _, Complex64>(engine, &su2, (2, 2), su2_dim, Some(&separated));
    check(engine, &f, STRICT);
    let f = factor_fixture::<EighOp, _, f64>(engine, &fermion, (2, 2), |_| 1.0, Some(&separated));
    check(engine, &f, STRICT);
    let f =
        factor_fixture::<EighOp, _, Complex64>(engine, &fermion, (2, 2), |_| 1.0, Some(&separated));
    check(engine, &f, STRICT);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        let some: Option<&dyn Fn(usize) -> Vec<f64>> = Some(&separated);
        let f = factor_fixture::<EighOp, _, f64>(engine, &leg, (1, 1), su3_dim, some);
        check(engine, &f, STRICT);
        let f = factor_fixture::<EighOp, _, Complex64>(engine, &leg, (1, 1), su3_dim, some);
        check(engine, &f, STRICT);
    }
}

/// The gauge residual MatrixAlgebraKit's `eigh_pullback!` measures
/// (`src/pullbacks/eigh.jl:25-27`), written out per sector from the
/// untracked factors for a loss whose `V` cotangent is `C_V`: the largest
/// `|(X − X†)/2|_ij` with `X = V†C_V` over pairs closer than the
/// degeneracy tolerance, the diagonal included.
pub(super) fn gauge_residuals<R, D>(
    engine: &mut CpuEngine,
    f: &Eigh<Tensor<R, D>, Tensor<R, D>>,
    c_v: &Tensor<R, D>,
) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let x = f.v.adjoint(engine).unwrap().compose(engine, c_v).unwrap();
    let (x_data, d_data) = (x.dense_data().unwrap(), f.d.dense_data().unwrap());
    let space = f.d.logical_space().space();
    crate::typed::numeric::sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
        .map(|region| {
            let (start, n) = (region.range().start, region.rows());
            let at = |data: &[D], i: usize, j: usize| data[start + i + j * n].widen_complex();
            let mut residual = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    if (at(d_data, j, j).re - at(d_data, i, i).re).abs() < STRICT.degeneracy_atol {
                        residual = residual
                            .max(((at(x_data, i, j) - at(x_data, j, i).conj()) * 0.5).norm());
                    }
                }
            }
            (region.coupled(), residual)
        })
        .collect()
}

/// A gauge-invariant loss of a degenerate spectrum passes `Strict`:
/// `Re tr(V D² V†) = tr(A²)`, whose TensorKit gradient is `2A`.
#[test]
fn degenerate_gauge_invariant() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 2),
        su2_dim,
        Some(&|n| (0..n).map(|i| if i < 2 { 1.0 } else { 2.0 }).collect()),
    );
    let (grad, cautions) = fixture
        .grad(engine, STRICT, &|s, f| {
            sandwich_square(s, &f.v, &f.d).tr(s).unwrap()
        })
        .unwrap();
    assert!(cautions.is_empty());
    let expected = fixture.a.scale(engine, Complex64::new(2.0, 0.0)).unwrap();
    let data = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), data, data.len(), 8.0);
}

/// `ε` comparable to the squared gaps changes the factors by more than one
/// part in a million, so every sector with a present off-diagonal term is
/// cautioned, with its smallest gap.
#[test]
fn broadened_change_cautioned() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, f64>(
        engine,
        &u1_leg_2_3_2(),
        (2, 2),
        |_| 1.0,
        Some(&separated),
    );
    let gap = separated(2)[1] - separated(2)[0];
    let (_, cautions) = fixture
        .grad(engine, broadened(0.1), &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = bond_projector(s, &f.v, 1);
            p.inner(s, &y).unwrap()
        })
        .unwrap();
    assert!(!cautions.is_empty());
    for caution in &cautions {
        assert_eq!((caution.operation, caution.epsilon), ("eigh_full", 0.1));
        assert_close_scaled("gap", caution.smallest_gap, gap, 8, 1.0);
    }
}

/// Strict on a degenerate spectrum through the projector onto a whole
/// degenerate subspace (the two lowest, equal, eigenvalues of each sector):
/// the gauge part vanishes, the factors between the subspace and the rest
/// are exact, and the gradient passes central differences.
#[test]
fn degenerate_subspace_projector() {
    let engine = &mut CpuEngine::serial();
    let values = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| if i < 2 { 0.5 } else { 0.75 * i as f64 })
            .collect()
    };
    let real =
        factor_fixture::<EighOp, _, f64>(engine, &su2_leg_2_2_1(), (2, 2), su2_dim, Some(&values));
    real.check_projector(engine, STRICT, 2);
    let complex = factor_fixture::<EighOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 2),
        su2_dim,
        Some(&values),
    );
    complex.check_projector(engine, STRICT, 2);
}

/// Sessions of one `AdRuntime` share its cached derivative programs, and
/// each still gets its own record: `Broadened` cautions and `Strict`
/// refusals reach every session, not only the first.
#[test]
fn session_records_isolated() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, Complex64>(
        engine,
        &u1_leg_2_3_2(),
        (2, 2),
        |_| 1.0,
        Some(&degenerate),
    );
    let ad = AdRuntime::new().unwrap();
    for _ in 0..3 {
        let (_, cautions) = fixture
            .grad_on(
                &ad,
                engine,
                broadened(1e-6),
                &gauge_dependent::<EighOp, _, _>,
            )
            .unwrap();
        assert!(!cautions.is_empty());
    }
    for _ in 0..3 {
        let refused = fixture
            .grad_on(&ad, engine, STRICT, &gauge_dependent::<EighOp, _, _>)
            .unwrap_err();
        assert!(
            matches!(refused, Error::GaugeDependentCotangent { .. }),
            "{refused:?}"
        );
    }
}

/// A session keeps the worst caution per operation and sector: a milder
/// later record (smaller residual, other `ε`) does not overwrite the
/// residual or `ε`, though its smaller gap is kept; a worse one does.
#[test]
fn caution_keeps_worst() {
    let sector = crate::sector::SectorId::new(0);
    let record = |smallest_gap, epsilon, gauge_residual| Caution {
        operation: "eigh_full",
        sector,
        smallest_gap,
        epsilon,
        gauge_residual,
    };
    let mut log = AdLog::default();
    log.caution(record(0.5, 1e-6, 2.0));
    log.caution(record(0.1, 1e-3, 1.0));
    assert_eq!(log.cautions, [record(0.1, 1e-6, 2.0)]);
    log.caution(record(0.3, 1e-4, 3.0));
    assert_eq!(log.cautions, [record(0.1, 1e-4, 3.0)]);
}

/// [`check_forward`] and [`check_second`] (under `Strict`, and under
/// `Broadened` at an `ε` that changes every factor) on U(1), SU(2) (a
/// dropped `dim(c)` shows as a wrong weight), fℤ₂ ⊠ U(1) and SU(3) through
/// checked Generic fusion, real and complex, with multi-dimensional blocks.
#[test]
fn eigh_forward_and_second_order() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    macro_rules! run {
        ($leg:expr, $shape:expr, $dim:expr, $($scalar:ty),*) => {$(
            let f = factor_fixture::<EighOp, _, $scalar>(engine, $leg, $shape, $dim, Some(&separated));
            check_forward(engine, &f, STRICT);
            check_second(engine, &f);
            check_second_broadened(engine, &f, 0.1);
        )*};
    }
    run!(&u1, (2, 2), |_| 1.0, f64, Complex64);
    run!(&su2, (2, 2), su2_dim, f64, Complex64);
    run!(&fermion, (2, 2), |_| 1.0, f64, Complex64);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        run!(&leg, (1, 1), su3_dim, f64, Complex64);
    }
}

/// Forward mode through an exactly degenerate spectrum never refuses: under
/// `Strict` and `Broadened` alike the tangent is finite and every sector
/// whose tangent `K = V†δA V` has a degenerate off-diagonal pair records a
/// caution with that gap, the policy's `ε` and the pair's residual.
#[test]
fn degenerate_forward_cautioned() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 2),
        su2_dim,
        Some(&degenerate),
    );
    for (tol, epsilon) in [(STRICT, 0.0), (broadened(1e-6), 1e-6)] {
        let (value, cautions) = fixture
            .jvp_at(engine, &fixture.a, tol, &gauge_dependent::<EighOp, _, _>)
            .unwrap();
        assert!(value.is_finite());
        assert!(!cautions.is_empty());
        for caution in &cautions {
            assert_eq!((caution.operation, caution.epsilon), ("eigh_full", epsilon));
            assert!(caution.smallest_gap < STRICT.degeneracy_atol);
            assert!(caution.gauge_residual > STRICT.gauge_atol);
        }
    }
}

/// The 2D Ising model on cylinders of circumference `L = 3` and `4`: the
/// row-to-row transfer matrix `T(β)` on `L` spins (symmetric split, `T_{s
/// s'} = exp(βJ E(s, s'))`, `E = ½Σ s_i s_{i+1} + ½Σ s'_i s'_{i+1} + Σ s_i
/// s'_i`, periodic in `i`) is graded by the spin flip into two `2ᴸ⁻¹ ×
/// 2ᴸ⁻¹` blocks and built by tracked `exp`, `scale` and `axpby` from `β`; `ln
/// λ_max` is read from tracked `eigh_full`. Kaufman's finite-width result
/// (Phys. Rev. 76, 1232 (1949)) is `ln λ_max = (L/2) ln(2 sinh 2K) + ½
/// Σ_q γ_q`, `cosh γ_q = cosh 2K coth 2K − cos q`, `q = π(2j + 1)/L`, `K =
/// βJ`; its second β-derivative, the specific heat over `β²` per row, is
/// written out from `c(K) = sinh 2K + 1/sinh 2K − cos q`: `γ' = c'/sinh γ`,
/// `γ'' = (c'' − cosh γ γ'²)/sinh γ`. Checked by `jvp` of `jvp`, `jvp` of
/// `grad` and `grad` of `grad` at three temperatures, across the critical
/// point `K_c ≈ 0.4407`.
#[test]
fn ising_cylinder_specific_heat() {
    let engine = &mut CpuEngine::serial();
    ising_cylinder::<3>(engine);
    ising_cylinder::<4>(engine);
}

fn ising_cylinder<const L: usize>(engine: &mut CpuEngine) {
    let j = 1.0_f64;
    let even = crate::sector::ZNIrrep::new(0, 2).unwrap();
    let half = 1 << (L - 1);
    let leg = z2_leg(half, half);
    // Representative `r` of a flip orbit: `s_0 = +1`, `s_i` from bit `i − 1`.
    let spins = |r: usize, flip: bool| -> [i32; L] {
        let sign = if flip { -1 } else { 1 };
        std::array::from_fn(|i| {
            sign * if i > 0 && (r >> (i - 1)) & 1 == 1 {
                -1
            } else {
                1
            }
        })
    };
    let twice_energy = |s: [i32; L], t: [i32; L]| -> i32 {
        (0..L)
            .map(|i| s[i] * s[(i + 1) % L] + t[i] * t[(i + 1) % L] + 2 * s[i] * t[i])
            .sum()
    };
    // Every `2E`, and the flip-graded indicator of each: `T = Σ_E e^{βJE}
    // M_E` with `M_E = [E(s, s') = E] ± [E(s, −s') = E]` in the even (odd)
    // block.
    let mut energies: Vec<i32> = (0..half)
        .flat_map(|r| (0..half).flat_map(move |t| [(r, t, false), (r, t, true)]))
        .map(|(r, t, flip)| twice_energy(spins(r, false), spins(t, flip)))
        .collect();
    energies.sort_unstable();
    energies.dedup();
    let indicators: Vec<_> = energies
        .iter()
        .map(|&e| {
            Tensor::<_, f64>::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
                let parity = if *trees.coupled() == even { 1.0 } else { -1.0 };
                let hit = |flip| {
                    f64::from(u8::from(
                        twice_energy(spins(at[0], false), spins(at[1], flip)) == e,
                    ))
                };
                hit(false) + parity * hit(true)
            })
            .unwrap()
        })
        .collect();
    let largest = LegSelection::new(&leg, [(even, half - 1..half)]).unwrap();
    let tol = STRICT;
    for k in [0.3_f64, 0.4407, 0.6] {
        let beta_value = k / j;
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        s.set_factorization_tol(tol).unwrap();
        let beta = s.scalar_variable(beta_value).unwrap();
        let mut t: Option<Tensor<_, f64, Tracked>> = None;
        for (&e, m) in energies.iter().zip(&indicators) {
            let weight = beta.mul(s, j * f64::from(e) / 2.0).unwrap().exp(s).unwrap();
            let term = s.constant(m).unwrap().scale(s, &weight).unwrap();
            t = Some(match t {
                None => term,
                Some(t) => t.axpby(s, 1.0, &term, 1.0).unwrap(),
            });
        }
        let d = EighOp::tracked(s, &t.unwrap()).unwrap().d;
        let lambda = d
            .restrict_leg(s, &[(0, &largest), (1, &largest)])
            .unwrap()
            .tr(s)
            .unwrap();
        let ln_lambda = lambda.ln(s).unwrap();
        let forward = s.jvp(&ln_lambda, &beta, &1.0).unwrap();
        let reverse = s.grad(&ln_lambda, &beta).unwrap();
        let seconds = [
            s.jvp(&forward, &beta, &1.0).unwrap(),
            s.jvp(&reverse, &beta, &1.0).unwrap(),
            s.grad(&reverse, &beta).unwrap(),
        ];
        let seconds = seconds.map(|second| s.value(&second).unwrap());
        let (u, l) = (2.0 * k, L as f64);
        let mut want = -l / 2.0 * 4.0 / u.sinh().powi(2);
        for q in (0..L).map(|n| std::f64::consts::PI * (2 * n + 1) as f64 / l) {
            let c = u.sinh() + 1.0 / u.sinh() - q.cos();
            let dc = 2.0 * (u.cosh() - u.cosh() / u.sinh().powi(2));
            let ddc = 4.0 * (u.sinh() - 1.0 / u.sinh() + 2.0 * u.cosh().powi(2) / u.sinh().powi(3));
            let gamma = c.acosh();
            let dgamma = dc / gamma.sinh();
            want += 0.5 * (ddc - gamma.cosh() * dgamma * dgamma) / gamma.sinh();
        }
        let want = j * j * want;
        for got in seconds {
            assert_close_scaled("d² ln λ_max / dβ²", got, want, 64, 16.0);
        }
    }
}

/// `PhaseEntryOp` gathers `X_{I_j j}` onto the bond diagonal, `I_j` the
/// first row of largest modulus in column `j` of `V` (written out here, per
/// coupled sector); the gradient of `Re inner(C, gather)` toward `X` puts
/// `C`'s diagonal back at those entries.
#[test]
fn phase_entry_gathers_and_scatters() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 2),
        su2_dim,
        Some(&separated),
    );
    let f = EighOp::untracked(engine, &fixture.a).unwrap();
    let (x, c) = (
        c_on(&f.v),
        c_on(&f.d).scale(engine, Complex64::new(0.3, -1.1)).unwrap(),
    );
    let (v_data, x_data, c_data) = (
        f.v.dense_data().unwrap(),
        x.dense_data().unwrap(),
        c.dense_data().unwrap(),
    );
    let mut gathered = vec![Complex64::ZERO; c_data.len()];
    let mut scattered = vec![Complex64::ZERO; x_data.len()];
    let bond = regions(&f.d);
    for region in regions(&f.v).iter() {
        let partner = bond
            .iter()
            .find(|b| b.coupled() == region.coupled())
            .unwrap();
        let (rows, start, k) = (region.rows(), region.range().start, region.cols());
        for j in 0..k {
            let column = |i: usize| v_data[start + i + j * rows].norm_sqr();
            let largest =
                (1..rows).fold(0, |best, i| if column(i) > column(best) { i } else { best });
            let (entry, diagonal) = (
                start + largest + j * rows,
                partner.range().start + j * (k + 1),
            );
            gathered[diagonal] = x_data[entry];
            scattered[entry] = c_data[diagonal];
        }
    }
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (v, xt) = (s.variable(&f.v).unwrap(), s.variable(&x).unwrap());
    let g = super::super::phase::gather(&mut s.engines(), &v, &xt, f.d.logical_space()).unwrap();
    let loss = s.constant(&c).unwrap().inner(s, &g).unwrap();
    let toward_x = s.grad(&loss, &xt).unwrap();
    let value = s.value(&g).unwrap();
    let toward_x = s.value(&toward_x).unwrap();
    assert_eq!(value.dense_data().unwrap(), &gathered[..]);
    assert_eq!(toward_x.dense_data().unwrap(), &scattered[..]);
}

/// The phase-gauge correction divides by the gauged entry exactly
/// (MatrixAlgebraKit `src/pushforwards/eigh.jl:17`): on a spectrum a
/// hundred times larger, under a `degeneracy_atol` of 1 (far below every
/// gap, at least 75, yet above every entry of a unit vector but a lone 1),
/// the gauged `Re inner(C, V)` still matches the central difference of the
/// gauged factor, real and complex.
#[test]
fn gauge_correction_has_no_cut() {
    let engine = &mut CpuEngine::serial();
    let large: &dyn Fn(usize) -> Vec<f64> = &|n| separated(n).iter().map(|x| 100.0 * x).collect();
    let tol = FactorizationAdTol {
        degeneracy_atol: 1.0,
        ..STRICT
    };
    let leg = su2_leg_2_2_1();
    let real = factor_fixture::<EighOp, _, f64>(engine, &leg, (2, 2), su2_dim, Some(large));
    let complex =
        factor_fixture::<EighOp, _, Complex64>(engine, &leg, (2, 2), su2_dim, Some(large));
    real.along(engine, GAUGED_STEP).check_jvp(
        engine,
        tol,
        &gauge_dependent::<EighOp, _, _>,
        &|e, f| c_on(&f.v).inner(e, &f.v).unwrap().widen_complex(),
    );
    complex.along(engine, GAUGED_STEP).check_jvp(
        engine,
        tol,
        &gauge_dependent::<EighOp, _, _>,
        &|e, f| c_on(&f.v).inner(e, &f.v).unwrap().widen_complex(),
    );
}

/// The contraction-seam calls of a `grad`, and the operand elements they
/// read, of a loss that reads `F`'s `D`, and with `vectors` its `V`, through
/// `inner` alone.
fn grad_contractions<F, R>(engine: &mut CpuEngine, a: &Tensor<R, f64>, vectors: bool) -> [usize; 2]
where
    F: Factorization<
        Factors<Tensor<R, f64, Tracked>> = Eigh<Tensor<R, f64, Tracked>, Tensor<R, f64, Tracked>>,
    >,
    R: TensorRule<f64> + Send + Sync + std::fmt::Debug,
{
    use crate::typed::probe::Event;
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(a).unwrap();
    let f = F::tracked(s, &a).unwrap();
    let mut loss = against_c(s, &f.d);
    if vectors {
        let on_v = against_c(s, &f.v);
        loss = loss.add(s, &on_v).unwrap();
    }
    let calls = crate::typed::probe::record();
    s.grad(&loss, &a).unwrap();
    [Event::ContractSeamCall, Event::RecordedOperandElement].map(|event| calls.get(event))
}

/// A symmetric matrix on the SU(2) leg with the given eigenvalues per sector.
fn su2_matrix(
    engine: &mut CpuEngine,
    values: &dyn Fn(usize) -> Vec<f64>,
) -> Tensor<crate::su2::Su2Rule, f64> {
    let leg = su2_leg_2_2_1();
    factor_fixture::<EighOp, _, f64>(engine, &leg, (2, 2), su2_dim, Some(values)).a
}

/// The full pullback runs MatrixAlgebraKit's three products, `V†ΔV`, `V·M`
/// and `(VM)·V†`, each one contraction over every coupled sector at once.
#[test]
fn full_pullback_three_products() {
    let engine = &mut CpuEngine::serial();
    let a = su2_matrix(engine, &signed);
    let v = EighOp::untracked(engine, &a).unwrap().v;
    let n = v.dense_data().unwrap().len();
    let full = grad_contractions::<EighOp, _>(engine, &a, true);
    assert_eq!(full, [3, 6 * n]);
}

/// A first-order pass through a cut runs the three products on the kept
/// columns alone: `V†ΔV_W`, `V·M`, `(VM)·V_W†`.
#[test]
fn cut_pullback_kept_columns() {
    let engine = &mut CpuEngine::serial();
    let len = |t: &Tensor<_, f64>| t.dense_data().unwrap().len();
    let a = su2_matrix(engine, &signed);
    let v = EighOp::untracked(engine, &a).unwrap().v;
    let v_w = EighTruncOp::untracked(engine, &a).unwrap().v;
    let x = v.adjoint(engine).unwrap().compose(engine, &v_w).unwrap();
    let (n, p, x) = (len(&v), len(&v_w), len(&x));
    assert!(p < n);
    let kept = grad_contractions::<EighTruncOp, _>(engine, &a, true);
    assert_eq!(kept, [3, (n + p) + (n + x) + (p + p)]);
}

/// A cotangent on the kept `D` alone takes one product of kept columns.
#[test]
fn cut_values_pullback_one_product() {
    let engine = &mut CpuEngine::serial();
    let a = su2_matrix(engine, &signed);
    let v_w = EighTruncOp::untracked(engine, &a).unwrap().v;
    let p = v_w.dense_data().unwrap().len();
    let values = grad_contractions::<EighTruncOp, _>(engine, &a, false);
    assert_eq!(values, [1, p + p]);
}

/// With nothing discarded, the truncated pullback is the full rule.
#[test]
fn uncut_pullback_is_full() {
    let engine = &mut CpuEngine::serial();
    let a = su2_matrix(engine, &|n| separated(n).iter().map(|x| x + 1.0).collect());
    for vectors in [true, false] {
        assert_eq!(
            grad_contractions::<EighTruncOp, _>(engine, &a, vectors),
            grad_contractions::<EighOp, _>(engine, &a, vectors)
        );
    }
}

/// With nothing discarded the kept factors are the full ones, and the
/// operation either truncation records holds each of them once.
#[test]
fn uncut_holds_factors_once() {
    use crate::typed::probe::{record, Event};
    let engine = &mut CpuEngine::serial();
    let a = su2_matrix(engine, &|n| separated(n).iter().map(|x| x + 1.0).collect());
    let eigh = EighOp::untracked(engine, &a).unwrap();
    let svd = SvdOp::untracked(engine, &a).unwrap();
    let all = Truncation::absolute_cutoff(0.0);
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&a).unwrap();
    let calls = record();
    let (_eigh, _) = a
        .eigh_trunc(s, &[0, 1], &[2, 3], HermitianTol::DEFAULT, &all)
        .unwrap();
    let held = calls.get(Event::KeptFactorOutput);
    assert_eq!(held, EighOp::parts(&eigh).len(), "eigh_trunc");
    let calls = record();
    let (_svd, _) = a.svd_trunc(s, &[0, 1], &[2, 3], &all).unwrap();
    let held = calls.get(Event::KeptFactorOutput);
    assert_eq!(held, SvdOp::parts(&svd).len(), "svd_trunc");
}

/// Executing the recorded truncated operation, as a derivative program that
/// replays it does, gives the outputs it was recorded with.
#[test]
fn replay_gives_recorded_outputs() {
    use super::super::{eigh::EighKind, kept::kept_op, svd::SvdKind};
    fn bits(value: &EagerTensor) -> Vec<u64> {
        let guard = value.value().unwrap();
        let data = guard.as_slice::<f64>().unwrap();
        data.iter().map(|x| x.to_bits()).collect()
    }
    fn spaces<R>(parts: &[&Tensor<R, f64>]) -> Vec<BoundDynamicFusionMapSpace<R>> {
        parts.iter().map(|t| t.logical_space().clone()).collect()
    }
    let engine = &mut CpuEngine::serial();
    let a = su2_matrix(engine, &signed);
    let full = EighOp::untracked(engine, &a).unwrap();
    let eigh_spaces = spaces(&EighOp::parts(&full));
    let full = SvdOp::untracked(engine, &a).unwrap();
    let svd_spaces = spaces(&SvdOp::parts(&full));
    let cut = Truncation::absolute_cutoff(1.0);
    let tol = HermitianTol::DEFAULT;
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&a).unwrap();
    let input = payload(&a).unwrap();

    let (Eigh { d, v }, found) = a.eigh_trunc(s, &[0, 1], &[2, 3], tol, &cut).unwrap();
    let kind = EighKind { hermitian_tol: tol };
    let (op, _) = kept_op::<_, f64, _>(
        a.logical_space(),
        eigh_spaces,
        kind,
        &found.selection,
        STRICT,
    )
    .unwrap();
    let replay = record_all(&mut s.engines(), Arc::new(op), &[input]).unwrap();
    assert!(bits(&replay[0]) == bits(payload(&d).unwrap()), "d");
    assert!(bits(&replay[1]) == bits(payload(&v).unwrap()), "v");

    let (Svd { u, s: values, vh }, found) = a.svd_trunc(s, &[0, 1], &[2, 3], &cut).unwrap();
    let (op, _) = kept_op::<_, f64, _>(
        a.logical_space(),
        svd_spaces,
        SvdKind,
        &found.selection,
        STRICT,
    )
    .unwrap();
    let replay = record_all(&mut s.engines(), Arc::new(op), &[input]).unwrap();
    assert!(bits(&replay[0]) == bits(payload(&u).unwrap()), "u");
    assert!(bits(&replay[1]) == bits(payload(&values).unwrap()), "s");
    assert!(bits(&replay[2]) == bits(payload(&vh).unwrap()), "vh");
}
