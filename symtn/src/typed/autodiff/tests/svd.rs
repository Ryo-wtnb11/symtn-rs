//! Tracked `svd_compact` and `svd_trunc`:
//! MatrixAlgebraKit's pullback and pushforward on every coupled sector,
//! against central differences of gauge-invariant losses of the untracked
//! decomposition (and in forward mode of the gauged factors themselves),
//! exact gradients of losses that are functions of `A`, second derivatives
//! against closed forms and central differences of the first, and the
//! degeneracy policies on rank-deficient and degenerate spectra.

use super::factor::*;
use super::*;
use crate::fixtures::{codomain_axes, domain_axes};

type Fixture<R, D> = FactorFixture<R, D, SvdOp>;

/// `U S² Vᴴ`: gauge-invariant, with cotangents on every factor.
fn rebuilt_with_squares<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>, TensorMap<R, D, S>>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    f.u.compose(&mut *cx, &f.s)
        .unwrap()
        .compose(&mut *cx, &f.s)
        .unwrap()
        .compose(&mut *cx, &f.vh)
        .unwrap()
}

/// `U S Vᴴ`.
fn rebuilt<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>, TensorMap<R, D, S>>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    f.u.compose(&mut *cx, &f.s)
        .unwrap()
        .compose(&mut *cx, &f.vh)
        .unwrap()
}

/// The kept set of `truncation` on the spectrum `s`, read as `f64`.
fn kept_set<R, D>(
    cx: &mut impl ExecContext,
    s: &TensorMap<R, D>,
    truncation: &Truncation,
) -> TruncatedSelection<R>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let spectra: Vec<_> = s
        .diagview(cx)
        .unwrap()
        .into_iter()
        .map(|entry| SectorSpectrum {
            sector: entry.sector,
            values: entry.values.iter().map(|v| v.widen_complex().re).collect(),
        })
        .collect();
    s.domain()[0].find_truncated(&spectra, truncation).unwrap()
}

/// `f` cut to `selection` of its bond: `restrict_leg` on `u`, `s` and `vh`.
fn restricted<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>, TensorMap<R, D, S>>,
    selection: &LegSelection<R>,
) -> Svd<TensorMap<R, D, S>, TensorMap<R, D, S>>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
    S: RestrictExec<R, D>,
{
    Svd {
        u: f.u
            .restrict_leg(&mut *cx, &[(f.u.codomain_rank(), selection)])
            .unwrap(),
        s: f.s
            .restrict_leg(&mut *cx, &[(0, selection), (1, selection)])
            .unwrap(),
        vh: f.vh.restrict_leg(&mut *cx, &[(0, selection)]).unwrap(),
    }
}

/// The gauge-invariant losses `Re tr(S³)`, `Re inner(C, U S² Vᴴ)`, `Re
/// inner(P, U₀U₀ᴴ)` and `Re inner(C', V₀V₀ᴴ)` (a cotangent on `Vᴴ` alone)
/// under `tol`.
pub(super) fn check<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>, tol: FactorizationAdTol)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    fixture.check_loss(
        engine,
        tol,
        &|s, f| cube(s, &f.s).tr(s).unwrap(),
        &|e, f| cube(e, &f.s).tr(e).unwrap().widen_complex(),
    );
    fixture.check_projector(engine, tol, 1);
    fixture.check_loss(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = rebuilt_with_squares(s, f);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = rebuilt_with_squares(e, f);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_loss(
        engine,
        tol,
        &|s, f| {
            let y = right_projector(s, f);
            against_c(s, &y)
        },
        &|e, f| {
            let y = right_projector(e, f);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
    );
}

/// `V₀ V₀ᴴ` for the first row of `Vᴴ` in every sector: invariant under its
/// phase, read from `Vᴴ` alone.
fn right_projector<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>, TensorMap<R, D, S>>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    let v = f.vh.adjoint(&mut *cx).unwrap();
    bond_projector(cx, &v, 1)
}

/// The losses of [`check`], `Re inner(C, U S Vᴴ)`, `Re inner(P, U S² Uᴴ)`
/// and the projector `V₀V₀ᴴ` read from `Vᴴ` alone in forward mode, and the
/// gauged factors `Re inner(C_U, U)` and `Re inner(C_V, Vᴴ)`: the untracked
/// `svd_compact` makes each `U` column's first largest entry real
/// non-negative and moves the `Vᴴ` row's phase with it, so both factors are
/// smooth in `A` and their central differences are the tangents of the
/// gauged factors, which a complex `δU` or `δVᴴ` that left the gauge fails
/// (`δVᴴ` alone included: the gauged `Vᴴ` moves with `U`'s phases).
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
        &|s, f| cube(s, &f.s).tr(s).unwrap(),
        &|e, f| cube(e, &f.s).tr(e).unwrap().widen_complex(),
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = rebuilt(s, f);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = rebuilt(e, f);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = rebuilt_with_squares(s, f);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = rebuilt_with_squares(e, f);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = sandwich_square(s, &f.u, &f.s);
            p.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = sandwich_square(e, &f.u, &f.s);
            fixture.p.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = bond_projector(s, &f.u, 1);
            p.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = bond_projector(e, &f.u, 1);
            fixture.p.inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        tol,
        &|s, f| {
            let y = right_projector(s, f);
            against_c(s, &y)
        },
        &|e, f| {
            let y = right_projector(e, f);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(engine, tol, &|s, f| against_c(s, &f.u), &|e, f| {
        c_on(&f.u).inner(e, &f.u).unwrap().widen_complex()
    });
    fixture.check_jvp(engine, tol, &|s, f| against_c(s, &f.vh), &|e, f| {
        c_on(&f.vh).inner(e, &f.vh).unwrap().widen_complex()
    });
}

/// Second derivatives along `δ` under `Strict`, by `jvp` of `jvp` and, for
/// the gauge-invariant losses, every composition with `grad`
/// ([`Reverse::Full`]): `Re tr(S⁴) = tr(B²)`,
/// `B = AᴴA`, has `2 Re tr(B'²) + 4 Re tr(B δᴴδ)`, `B' = δᴴA + Aᴴδ`, and
/// `Re inner(P, U S² Uᴴ) = Re inner(P, A Aᴴ)` has `2 Re inner(P, δ δᴴ)`
/// (closed forms); the leading projector and the gauged `U` and `Vᴴ`
/// against central differences of the AD first derivative (the gauged
/// losses in forward mode only: their cotangents are gauge-dependent).
pub(super) fn check_second<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (a, delta) = (&fixture.a, &fixture.delta);
    let (a_adjoint, delta_adjoint) = (a.adjoint(engine).unwrap(), delta.adjoint(engine).unwrap());
    let b = a_adjoint.compose(engine, a).unwrap();
    let a_delta = a_adjoint.compose(engine, delta).unwrap();
    let b_prime = delta_adjoint
        .compose(engine, a)
        .unwrap()
        .axpby(engine, D::from_real(1.0), &a_delta, D::from_real(1.0))
        .unwrap();
    let trace = |engine: &mut CpuEngine, x: &TensorMap<R, D>, y: &TensorMap<R, D>| {
        x.compose(engine, y)
            .unwrap()
            .tr(engine)
            .unwrap()
            .widen_complex()
            .re
    };
    let delta_square = delta_adjoint.compose(engine, delta).unwrap();
    let want = 2.0 * trace(engine, &b_prime, &b_prime) + 4.0 * trace(engine, &b, &delta_square);
    let quartic: TrackedLoss<'_, R, D, SvdOp> = &|s, f| {
        let square = f.s.compose(s, &f.s).unwrap();
        square.compose(s, &square).unwrap().tr(s).unwrap()
    };
    fixture.check_second(engine, STRICT, quartic, want, Reverse::Full);
    let outer = delta.compose(engine, &delta_adjoint).unwrap();
    let want = 2.0 * fixture.p.inner(engine, &outer).unwrap().widen_complex().re;
    let left: TrackedLoss<'_, R, D, SvdOp> = &|s, f| {
        let p = s.constant(&fixture.p).unwrap();
        let y = sandwich_square(s, &f.u, &f.s);
        p.inner(s, &y).unwrap()
    };
    fixture.check_second(engine, STRICT, left, want, Reverse::Full);
    let projector: TrackedLoss<'_, R, D, SvdOp> = &|s, f| {
        let p = s.constant(&fixture.p).unwrap();
        let y = bond_projector(s, &f.u, 1);
        p.inner(s, &y).unwrap()
    };
    let want = fixture.central_second(engine, STRICT, projector);
    fixture.check_second(engine, STRICT, projector, want, Reverse::Full);
    for gauged in [
        &(|s: &mut AdSession<'_>, f: &TrackedFactors<SvdOp, R, D>| against_c(s, &f.u))
            as TrackedLoss<'_, R, D, SvdOp>,
        &|s, f| against_c(s, &f.vh),
    ] {
        let want = fixture.central_second(engine, STRICT, gauged);
        fixture.check_second(engine, STRICT, gauged, want, Reverse::None);
    }
}

/// The second derivative of `Re tr S` along `δ` under `tol`, by `jvp` of
/// `jvp`, against MatrixAlgebraKit's pushforward written out by hand (a
/// closed form, not central differences: under `Broadened` the broadening
/// enters only through the singular vectors' tangent inside the derivative
/// program). With `σ_i = Re u_iᴴ A v_i` and `A'' = 0`, `δ²σ_i = Re(δu_iᴴ δA
/// v_i + u_iᴴ δA δv_i)`; per coupled sector, with `K = Uᴴ δA V`,
/// `δU = U Ω_U + (δA V − U K) S⁻¹` and `δV = V Ω_V + (δAᴴ U − V Kᴴ) S⁻¹`,
/// `Ω_U = H + A`, `Ω_V = H − A`, `H_ji = h(K)_ji g(σ_i − σ_j)`,
/// `A_ji = a(K)_ji/(σ_i + σ_j)`, it is `Σ_j Re(conj(Ω_U,ji) K_ji + K_ij Ω_V,ji) + (‖x_i‖² +
/// ‖y_i‖²)/σ_i` for the columns `x_i` of `δA V − U K` and the rows `y_i`
/// of `Uᴴ δA − K Vᴴ`; the phase correction cancels between `δu_i` and
/// `δv_i`. `g` is `1/x` under `Strict` and `x/(x² + ε)` under `Broadened`;
/// the sum is weighted by `dim(c)` through `tr`. Under `Strict` the oracle
/// is checked against central differences of the AD first derivative too,
/// and it is the second derivative of `Re tr S` itself, so every
/// composition with `grad` must reach it ([`Reverse::Full`]); under
/// `Broadened` it is the forward program's, which the reverse one, broadened
/// in the pullback instead, need not equal.
fn check_second_trace<R, D>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D>,
    tol: FactorizationAdTol,
) where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let delta = &fixture.delta;
    let v = f.vh.adjoint(engine).unwrap();
    let av = delta.compose(engine, &v).unwrap();
    let k = f.u.adjoint(engine).unwrap().compose(engine, &av).unwrap();
    let uk = f.u.compose(engine, &k).unwrap();
    let x = av
        .axpby(engine, D::from_real(1.0), &uk, D::from_real(-1.0))
        .unwrap();
    let ua = f.u.adjoint(engine).unwrap().compose(engine, delta).unwrap();
    let kv = k.compose(engine, &f.vh).unwrap();
    let y = ua
        .axpby(engine, D::from_real(1.0), &kv, D::from_real(-1.0))
        .unwrap();
    let g = |gap: f64| match tol.policy {
        DegeneracyPolicy::Strict => 1.0 / gap,
        DegeneracyPolicy::Broadened { epsilon } => gap / (gap * gap + epsilon),
    };
    let (s_data, k_data) = (f.s.dense_data().unwrap(), k.dense_data().unwrap());
    let (x_data, y_data) = (x.dense_data().unwrap(), y.dense_data().unwrap());
    let (x_regions, y_regions) = (regions(&x), regions(&y));
    let mut terms = vec![D::from_real(0.0); s_data.len()];
    for region in regions(&f.s).iter() {
        let (start, n) = (region.range().start, region.rows());
        let at = |data: &[D], i: usize, j: usize| data[start + i + j * n].widen_complex();
        let sigma = |i: usize| at(s_data, i, i).re;
        let of = |regions: &[symtn_core::CoupledSectorRegion]| {
            regions
                .iter()
                .find(|r| r.coupled() == region.coupled())
                .unwrap()
                .clone()
        };
        let (xr, yr) = (of(&x_regions), of(&y_regions));
        for i in 0..n {
            let mut value = 0.0;
            for j in 0..n {
                let (kji, kij) = (at(k_data, j, i), at(k_data, i, j));
                let (h, a) = ((kji + kij.conj()) * 0.5, (kji - kij.conj()) * 0.5);
                let h = if i == j {
                    Complex64::ZERO
                } else {
                    h * g(sigma(i) - sigma(j))
                };
                let a = a / (sigma(i) + sigma(j));
                value += ((h + a).conj() * kji + kij * (h - a)).re;
            }
            let column: f64 = (0..xr.rows())
                .map(|row| {
                    x_data[xr.range().start + row + i * xr.rows()]
                        .widen_complex()
                        .norm_sqr()
                })
                .sum();
            let row: f64 = (0..yr.cols())
                .map(|col| {
                    y_data[yr.range().start + i + col * yr.rows()]
                        .widen_complex()
                        .norm_sqr()
                })
                .sum();
            value += (column + row) / sigma(i);
            terms[start + i * (n + 1)] = D::from_real(value);
        }
    }
    let want = f.s.with_data(terms).tr(engine).unwrap().widen_complex().re;
    let trace: TrackedLoss<'_, R, D, SvdOp> = &|s, f| f.s.tr(s).unwrap();
    if tol.policy == DegeneracyPolicy::Strict {
        let central = fixture.central_second(engine, tol, trace);
        let terms = fixture.a.dense_data().unwrap().len();
        assert_oracle("oracle", want, central, terms, 4.0 / STEP);
    }
    let reverse = match tol.policy {
        DegeneracyPolicy::Strict => Reverse::Full,
        DegeneracyPolicy::Broadened { .. } => Reverse::None,
    };
    fixture.check_second(engine, tol, trace, want, reverse);
}

/// [`check_forward`], [`check_second`] and [`check_second_trace`] (under
/// `Strict`, and under `Broadened` at an `ε` that changes every factor) on
/// tall blocks (`U` has a complement), wide ones (`Vᴴ` has one), square
/// ones (neither, SU(2) `V ⊗ V ← V ⊗ V`), a tensor with one tall and one
/// wide ([`mixed_fixture`]), on U(1), SU(2) (a dropped
/// `dim(c)` shows as a wrong weight), fℤ₂ ⊠ U(1) and SU(3) through checked
/// Generic fusion, real and complex.
#[test]
fn svd_forward_and_second_order() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    macro_rules! run {
        ($leg:expr, $shape:expr, $dim:expr, $($scalar:ty),*) => {$(
            let f = factor_fixture::<SvdOp, _, $scalar>(engine, $leg, $shape, $dim, Some(&descending));
            check_forward(engine, &f, STRICT);
            check_second(engine, &f);
            check_second_trace(engine, &f, STRICT);
            check_second_trace(engine, &f, broadened(0.1));
        )*};
    }
    for shape in [(2, 1), (1, 2)] {
        run!(&u1, shape, |_| 1.0, f64, Complex64);
        run!(&su2, shape, su2_dim, f64, Complex64);
        run!(&fermion, shape, |_| 1.0, f64, Complex64);
    }
    run!(&su2, (2, 2), su2_dim, f64, Complex64);
    let f = mixed_fixture::<f64>(engine);
    check_forward(engine, &f, STRICT);
    check_second(engine, &f);
    let f = mixed_fixture::<Complex64>(engine);
    check_forward(engine, &f, STRICT);
    check_second(engine, &f);
    check_second_trace(engine, &f, broadened(0.1));
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        run!(&leg, (1, 1), su3_dim, f64, Complex64);
    }
}

/// Tall blocks (`V ⊗ V ← V`, `U` has a complement) and wide ones
/// (`V ← V ⊗ V`, `Vᴴ` has one); SU(3) through checked Generic fusion stages
/// its factor spaces by the checked mode's own compact-factor plan.
#[test]
fn svd_derivatives() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2) = (u1_leg_2_3_2(), su2_leg_2_2_1());
    for shape in [(2, 1), (1, 2)] {
        let f = factor_fixture::<SvdOp, _, f64>(engine, &u1, shape, |_| 1.0, Some(&descending));
        check(engine, &f, STRICT);
        let f =
            factor_fixture::<SvdOp, _, Complex64>(engine, &u1, shape, |_| 1.0, Some(&descending));
        check(engine, &f, STRICT);
        let f = factor_fixture::<SvdOp, _, f64>(engine, &su2, shape, su2_dim, Some(&descending));
        check(engine, &f, STRICT);
        let f =
            factor_fixture::<SvdOp, _, Complex64>(engine, &su2, shape, su2_dim, Some(&descending));
        check(engine, &f, STRICT);
    }
    let fermion = fz2_u1_legs().0;
    let f = factor_fixture::<SvdOp, _, f64>(engine, &fermion, (2, 1), |_| 1.0, Some(&descending));
    check(engine, &f, STRICT);
    let f =
        factor_fixture::<SvdOp, _, Complex64>(engine, &fermion, (2, 1), |_| 1.0, Some(&descending));
    check(engine, &f, STRICT);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        let f = factor_fixture::<SvdOp, _, f64>(engine, &leg, (1, 1), su3_dim, Some(&descending));
        check(engine, &f, STRICT);
        let f =
            factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (1, 1), su3_dim, Some(&descending));
        check(engine, &f, STRICT);
    }
}

/// The gauge residual of MatrixAlgebraKit's `svd_pullback!`
/// (`src/pullbacks/svd.jl:34, 87-88`) for a `U` cotangent `C_U` alone,
/// written out per sector from the untracked factors: the larger of its two
/// components ([`gauge_components`]).
pub(super) fn gauge_residuals<R, D>(
    engine: &mut CpuEngine,
    f: &<SvdOp as Factorization>::Factors<TensorMap<R, D>>,
    c_u: &TensorMap<R, D>,
) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    gauge_components(engine, f, c_u)
        .into_iter()
        .map(|(sector, [columns, pairs])| (sector, columns.max(pairs)))
        .collect()
}

/// The two gauge-dependent components of a `U` cotangent `C_U` per sector,
/// written out from the untracked factors: `[columns, pairs]`, the largest
/// `|C_U|` entry in a column past the rank (`svd.jl:34`), and the largest
/// `|(X − X†)/2|_ij`, `X = U†C_U`, over pairs of values inside the rank
/// closer than the degeneracy tolerance, the diagonal included
/// (`svd.jl:87-88`).
fn gauge_components<R, D>(
    engine: &mut CpuEngine,
    f: &<SvdOp as Factorization>::Factors<TensorMap<R, D>>,
    c_u: &TensorMap<R, D>,
) -> Vec<(crate::sector::SectorId, [f64; 2])>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let x = f.u.adjoint(engine).unwrap().compose(engine, c_u).unwrap();
    let (x_data, s_data, c_data) = (
        x.dense_data().unwrap(),
        f.s.dense_data().unwrap(),
        c_u.dense_data().unwrap(),
    );
    let s_space = f.s.logical_space().space();
    let u_space = f.u.logical_space().space();
    let u_regions =
        crate::typed::numeric::sector_regions(u_space.structure(), u_space.nout()).unwrap();
    crate::typed::numeric::sector_regions(s_space.structure(), s_space.nout())
        .unwrap()
        .iter()
        .map(|region| {
            let (start, k) = (region.range().start, region.rows());
            let at = |data: &[D], i: usize, j: usize| data[start + i + j * k].widen_complex();
            let rank = (0..k)
                .take_while(|&i| at(s_data, i, i).re >= STRICT.rank_atol)
                .count();
            let mut pairs = 0.0_f64;
            for i in 0..rank {
                for j in 0..rank {
                    if (at(s_data, j, j).re - at(s_data, i, i).re).abs() < STRICT.degeneracy_atol {
                        pairs =
                            pairs.max(((at(x_data, i, j) - at(x_data, j, i).conj()) * 0.5).norm());
                    }
                }
            }
            let u_region = u_regions
                .iter()
                .find(|candidate| candidate.coupled() == region.coupled())
                .unwrap();
            let m = u_region.rows();
            let mut columns = 0.0_f64;
            for (index, value) in c_data[u_region.range()].iter().enumerate() {
                if index / m.max(1) >= rank {
                    columns = columns.max(value.widen_complex().norm());
                }
            }
            (region.coupled(), [columns, pairs])
        })
        .collect()
}

/// A rank-deficient spectrum ([`deficient`]): `Re tr(S S) = ‖A‖²` passes
/// `Strict` with its exact gradient `2A`, and the leading projector, whose
/// derivative runs through the complement of the kept columns, passes
/// central differences.
#[test]
fn rank_deficient_gauge_invariant() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&deficient),
    );
    let terms = fixture.a.dense_data().unwrap().len();
    let (grad, cautions) = fixture
        .grad(engine, STRICT, &|s, f| {
            f.s.compose(s, &f.s).unwrap().tr(s).unwrap()
        })
        .unwrap();
    assert!(cautions.is_empty());
    let expected = fixture.a.scale(engine, Complex64::new(2.0, 0.0)).unwrap();
    let expected = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), expected, terms, 8.0);
    fixture.check_projector(engine, STRICT, 1);
}

/// A cotangent on a value or column past the rank is gauge-dependent, as
/// MatrixAlgebraKit counts it (`src/pullbacks/svd.jl:94`): `Re inner(C, U S
/// Vᴴ)` puts `(UᴴCV)_jj` on the zero value; `ΔS = 1` on it is refused with
/// its magnitude `1`; and a `U` cotangent on a
/// column past the rank is refused under `Strict` and cautioned under
/// `Broadened`.
#[test]
fn past_rank_cotangent_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&deficient),
    );
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let s_space = f.s.logical_space().space();
    let mut data = vec![Complex64::new(0.0, 0.0); s_space.required_len()];
    for region in crate::typed::numeric::sector_regions(s_space.structure(), s_space.nout())
        .unwrap()
        .iter()
    {
        let (start, k) = (region.range().start, region.rows());
        for i in 0..k {
            let at = start + i * (k + 1);
            if f.s.dense_data().unwrap()[at].re < STRICT.rank_atol {
                data[at] = Complex64::ONE;
            }
        }
    }
    let on_past_rank = f.s.with_data(data);
    let product: TrackedLoss<'_, _, Complex64, SvdOp> = &|s, f| {
        let c = s.constant(&fixture.c).unwrap();
        let y = rebuilt(s, f);
        c.inner(s, &y).unwrap()
    };
    let on_zero: TrackedLoss<'_, _, Complex64, SvdOp> = &|s, f| {
        let c = s.constant(&on_past_rank).unwrap();
        c.inner(s, &f.s).unwrap()
    };
    for (loss, magnitude) in [(product, None), (on_zero, Some(1.0))] {
        let refused = fixture.grad(engine, STRICT, loss).unwrap_err();
        let Error::GaugeDependentCotangent {
            operation: "svd_compact",
            magnitude: got,
            ..
        } = refused
        else {
            panic!("{refused:?}");
        };
        if let Some(magnitude) = magnitude {
            assert!((got - magnitude).abs() < 1e-12, "{got}");
        }
    }
    // Both components are over the tolerance here: the columns past the
    // rank and, the payload being complex, the phases inside it. The pullback
    // checks the columns before the pairs, so `Strict` refuses the first
    // sector whose columns are over with their residual, or failing that the
    // first one whose pairs are; a caution keeps each sector's larger.
    let c_u = c_on(&f.u);
    let components = gauge_components(engine, &f, &c_u);
    let over_in = |component: usize| {
        components
            .iter()
            .find(|(_, residuals)| residuals[component] > STRICT.gauge_atol)
            .map(|&(sector, residuals)| (sector, residuals[component]))
    };
    let first = over_in(0)
        .or_else(|| over_in(1))
        .expect("a component is over");
    let over: Vec<_> = components
        .iter()
        .map(|&(sector, [columns, pairs])| (sector, columns.max(pairs)))
        .filter(|&(_, residual)| residual > STRICT.gauge_atol)
        .collect();
    let loss: TrackedLoss<'_, _, Complex64, SvdOp> = &gauge_dependent::<SvdOp, _, _>;
    fixture.check_gauge_refusal(engine, loss, first, &over);
}

/// The rank is set by `rank_atol`, not `degeneracy_atol`, as in
/// MatrixAlgebraKit (`svd_rank`, `src/pullbacks/svd.jl:1, 137`): each
/// sector's smallest value `0.01` lies below `degeneracy_atol = 0.1` but
/// above `rank_atol = 1e-3`, so it is inside the rank and `Re tr S` has its
/// exact gradient `U Vᴴ`. With `rank_atol` raised to `degeneracy_atol` it
/// is past the rank, and `ΔS = 1` on it is gauge-dependent (`svd.jl:94`).
#[test]
fn rank_atol_sets_rank() {
    let engine = &mut CpuEngine::serial();
    let small = |k: usize| {
        let mut values = descending(k);
        values[k - 1] = 0.01;
        values
    };
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&small),
    );
    let tol = FactorizationAdTol {
        degeneracy_atol: 0.1,
        rank_atol: 1e-3,
        ..STRICT
    };
    let trace: TrackedLoss<'_, _, Complex64, SvdOp> = &|s, f| f.s.tr(s).unwrap();
    let (grad, _) = fixture.grad(engine, tol, trace).unwrap();
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let expected = f.u.compose(engine, &f.vh).unwrap();
    let terms = fixture.a.dense_data().unwrap().len();
    assert_slices_close_scaled(
        "grad",
        grad.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        terms,
        8.0,
    );
    let coupled = FactorizationAdTol {
        rank_atol: 0.1,
        ..tol
    };
    let refused = fixture.grad(engine, coupled, trace).unwrap_err();
    assert!(
        matches!(
            refused,
            Error::GaugeDependentCotangent {
                operation: "svd_compact",
                ..
            }
        ),
        "{refused:?}"
    );
}

/// A value below `rank_atol` counts as zero (MatrixAlgebraKit `svd_rank`,
/// `src/pullbacks/svd.jl:1, 137`): with each sector's smallest value `0.01`
/// and `rank_atol = 0.1`, the gradient of the leading projector equals the
/// central difference of the same loss at the tensor whose value there is
/// zero, on the same singular vectors.
#[test]
fn rank_cut_is_zero_value() {
    let engine = &mut CpuEngine::serial();
    let small = |k: usize| {
        let mut values = descending(k);
        if k > 1 {
            values[k - 1] = 0.01;
        }
        values
    };
    let leg = su2_leg_2_2_1();
    let cut = factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (2, 1), su2_dim, Some(&small));
    let zero =
        factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (2, 1), su2_dim, Some(&deficient));
    let tol = FactorizationAdTol {
        rank_atol: 0.1,
        ..STRICT
    };
    let (grad, _) = cut
        .grad(engine, tol, &|s, f| {
            let p = s.constant(&cut.p).unwrap();
            let y = bond_projector(s, &f.u, 1);
            p.inner(s, &y).unwrap()
        })
        .unwrap();
    let want = zero.central(engine, &|e, f| {
        let y = bond_projector(e, &f.u, 1);
        zero.p.inner(e, &y).unwrap().widen_complex()
    });
    let got = tk_inner(&grad, &cut.delta, &su2_dim).re;
    let terms = cut.a.dense_data().unwrap().len();
    assert_oracle("grad", got, want, terms, 2.0 / STEP);
}

/// On a real rank-deficient spectrum the singular vectors have no phase
/// gauge, so a `U` cotangent on a column past the rank and a `Vᴴ` cotangent
/// on a row past it are gauge-dependent by those entries alone
/// (`src/pullbacks/svd.jl:34, 61`): `Strict` refuses the first sector with
/// such an entry, with its largest, written out here from the untracked
/// factors.
#[test]
fn past_rank_vector_cotangent_refused() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<SvdOp, _, f64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&deficient),
    );
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let bond = regions(&f.s);
    let s_data = f.s.dense_data().unwrap();
    let rank = |sector| {
        let region = bond.iter().find(|r| r.coupled() == sector).unwrap();
        let (start, k) = (region.range().start, region.rows());
        (0..k)
            .take_while(|&i| s_data[start + i * (k + 1)] >= STRICT.rank_atol)
            .count()
    };
    let losses: [(TrackedLoss<'_, _, f64, SvdOp>, &TensorMap<_, f64>, bool); 2] = [
        (&|s, f| against_c(s, &f.u), &f.u, true),
        (&|s, f| against_c(s, &f.vh), &f.vh, false),
    ];
    for (loss, factor, columns) in losses {
        let c = c_on(factor);
        let c_data = c.dense_data().unwrap();
        let (sector, magnitude) = regions(factor)
            .iter()
            .find_map(|region| {
                let rows = region.rows().max(1);
                let r = rank(region.coupled());
                let largest = c_data[region.range()]
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        if columns {
                            index / rows >= r
                        } else {
                            index % rows >= r
                        }
                    })
                    .fold(0.0_f64, |max, (_, value)| max.max(value.abs()));
                (largest > STRICT.gauge_atol).then_some((region.coupled(), largest))
            })
            .expect("a sector has an entry past the rank");
        let refused = fixture.grad(engine, STRICT, loss).unwrap_err();
        let Error::GaugeDependentCotangent {
            operation: "svd_compact",
            sector: got_sector,
            magnitude: got,
        } = refused
        else {
            panic!("{refused:?}");
        };
        assert_eq!(got_sector, sector);
        assert!(
            (got - magnitude).abs() <= 1e-15 * magnitude,
            "{got} {magnitude}"
        );
    }
}

/// A cotangent of the converted `s` off the real axis is dropped by the
/// conversion's reverse (MatrixAlgebraKit's `real.(ΔS)`,
/// `src/pullbacks/svd.jl:93`): `Re inner(i D, S)` for a real diagonal `D`
/// is zero for every `A`, since `S` is real, and so is its gradient.
#[test]
fn imaginary_value_cotangent_dropped() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&descending),
    );
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let d = with_diagonal(&f.s, &|k| (1..=k).map(|i| i as f64).collect())
        .scale(engine, Complex64::i())
        .unwrap();
    let (grad, _) = fixture
        .grad(engine, STRICT, &|s, f| {
            let d = s.constant(&d).unwrap();
            d.inner(s, &f.s).unwrap()
        })
        .unwrap();
    assert!(grad.dense_data().unwrap().iter().all(|v| v.norm() == 0.0));
}

/// Each sector's two largest values far above the rest: `3`, `2.5`, then
/// `1 − 0.1 i`, so a cut between them is stable under the differences.
fn gapped(k: usize) -> Vec<f64> {
    (0..k)
        .map(|i| match i {
            0 => 3.0,
            1 => 2.5,
            _ => 1.0 - 0.1 * i as f64,
        })
        .collect()
}

/// `svd_trunc` by the `K`-th of [`truncations`].
struct TruncOp<const K: usize>;

/// A rank, a max-weight rank and a tolerance cut at the gap of a [`gapped`]
/// spectrum, each keeping exactly the values above `2`.
fn truncations<R, D>(cx: &mut impl ExecContext, a: &TensorMap<R, D>) -> [Truncation; 3]
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let cut = Truncation::absolute_cutoff(2.0);
    let (rows, cols) = (codomain_axes(a), domain_axes(a));
    let (_, found) = a.svd_trunc(cx, &rows, &cols, &cut).unwrap();
    let rank = found.selection.subspace().dim().unwrap().round() as usize;
    [
        Truncation::rank(rank),
        Truncation::rank_max_weight(rank, 0.0),
        cut,
    ]
}

impl<const K: usize> Factorization for TruncOp<K> {
    type Factors<T> = Svd<T, T>;
    const NAME: &'static str = "svd_compact";

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<TrackedFactors<Self, R, D>, Error>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let value = s.value(a)?;
        let truncation = &truncations(s, &value)[K];
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let (cut, _) = a.svd_trunc(s, &rows, &cols, truncation)?;
        Ok(tracked_payload_svd(s, cut))
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<Self::Factors<TensorMap<R, D>>, Error>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let truncation = &truncations(engine, a)[K];
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let (cut, _) = a.svd_trunc(engine, &rows, &cols, truncation)?;
        payload_svd(engine, cut)
    }

    fn parts<T>(f: &Svd<T, T>) -> Vec<&T> {
        vec![&f.u, &f.s, &f.vh]
    }
}

/// The truncated SVD against central differences of the untracked one:
/// `Re inner(C, U' S' Vᴴ')` and the projector `Re inner(P, U'U'ᴴ)`, which
/// depends on the discarded vectors through the gaps across the cut; by
/// `grad` and by `jvp`, and their second derivatives by every composition
/// ([`Reverse::Full`]) under `Strict`, with no caution, against central
/// differences of the AD first derivative of the same truncated program.
// The rule applied to the kept factors alone (the compact SVD of `A' = U'S'Vᴴ'`,
// whose discarded values are zero and below the rank, so no gap to them
// enters) is not enough: it misses those cross terms and fails the
// projector loss's central difference.
fn check_truncated<R, D, const K: usize>(
    engine: &mut CpuEngine,
    fixture: &FactorFixture<R, D, TruncOp<K>>,
) where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let product: TrackedLoss<'_, R, D, TruncOp<K>> = &|s, f| {
        let c = s.constant(&fixture.c).unwrap();
        let y = rebuilt(s, f);
        c.inner(s, &y).unwrap()
    };
    let product_value: Loss<'_, R, D, TruncOp<K>> = &|e, f| {
        let y = rebuilt(e, f);
        fixture.c.inner(e, &y).unwrap().widen_complex()
    };
    let projector: TrackedLoss<'_, R, D, TruncOp<K>> = &|s, f| {
        let p = s.constant(&fixture.p).unwrap();
        let y = bond_projector(s, &f.u, usize::MAX);
        p.inner(s, &y).unwrap()
    };
    let projector_value: Loss<'_, R, D, TruncOp<K>> = &|e, f| {
        let y = bond_projector(e, &f.u, usize::MAX);
        fixture.p.inner(e, &y).unwrap().widen_complex()
    };
    for (tracked, value) in [(product, product_value), (projector, projector_value)] {
        fixture.check_loss(engine, STRICT, tracked, value);
        fixture.check_jvp(engine, STRICT, tracked, value);
        let want = fixture.central_second(engine, STRICT, tracked);
        fixture.check_second(engine, STRICT, tracked, want, Reverse::Full);
    }
}

/// [`check_truncated`] for a rank, a max-weight rank and a tolerance cut, on
/// tall and wide blocks, U(1) and SU(2), real and complex.
#[test]
fn truncated_svd_derivatives() {
    let engine = &mut CpuEngine::serial();
    macro_rules! run {
        ($($k:literal),*) => {$(
            let f = factor_fixture::<TruncOp<$k>, _, f64>(
                engine, &u1_leg_2_3_2(), (2, 1), |_| 1.0, Some(&gapped),
            );
            check_truncated(engine, &f);
            let f = factor_fixture::<TruncOp<$k>, _, Complex64>(
                engine, &u1_leg_2_3_2(), (1, 2), |_| 1.0, Some(&gapped),
            );
            check_truncated(engine, &f);
            let f = factor_fixture::<TruncOp<$k>, _, Complex64>(
                engine, &su2_leg_2_2_1(), (2, 1), su2_dim, Some(&gapped),
            );
            check_truncated(engine, &f);
        )*};
    }
    run!(0, 1, 2);
}

/// `B'`: `y` restricted to the first position of every sector of its first
/// codomain leg, a second `restrict_leg` after the truncation's.
fn first_rows<R, D, S>(cx: &mut impl ExecContext, y: &TensorMap<R, D, S>) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: RestrictExec<R, D>,
{
    let leg = y.codomain()[0].clone();
    let first = LegSelection::new(
        &leg,
        leg.sectors()
            .unwrap()
            .into_iter()
            .map(|sector| (sector, 0..1)),
    )
    .unwrap();
    y.restrict_leg(&mut *cx, &[(0, &first)]).unwrap()
}

/// Two emissions of one rule agree to rounding: the gradient through
/// `svd_trunc`, whose pullback runs on the kept positions, equals the
/// gradient through `svd_compact` and three `restrict_leg`, whose pullback is
/// the compact rule on cotangents zero-filled off them, for `Re inner(C, B')`
/// with `B'` [`first_rows`] of `U' S' Vᴴ'`. And by linearity, adding `Re tr S`
/// of the compact spectrum to the truncated loss adds its gradient.
fn check_kept_matches_full<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let truncation = Truncation::absolute_cutoff(2.0);
    let (rows, cols) = (codomain_axes(&fixture.a), domain_axes(&fixture.a));
    let kept_loss = |s: &mut AdSession<'_>, cut: &TrackedFactors<SvdOp, R, D>| {
        let y = rebuilt(s, cut);
        let y = first_rows(s, &y);
        against_c(s, &y)
    };
    let entry = |s: &mut AdSession<'_>, a: &TensorMap<R, D, Tracked>| {
        let (cut, _) = a.svd_trunc(s, &rows, &cols, &truncation).unwrap();
        let cut = tracked_payload_svd(s, cut);
        kept_loss(s, &cut)
    };
    let composed = |s: &mut AdSession<'_>, a: &TensorMap<R, D, Tracked>| {
        let f = SvdOp::tracked(s, a).unwrap();
        let values = s.value(&f.s).unwrap();
        let selection = kept_set(s, &values, &truncation).selection;
        let cut = restricted(s, &f, &selection);
        kept_loss(s, &cut)
    };
    let trace = |s: &mut AdSession<'_>, a: &TensorMap<R, D, Tracked>| {
        SvdOp::tracked(s, a).unwrap().s.tr(s).unwrap()
    };
    let grad = |engine: &mut CpuEngine, loss: LossOfA<'_, R, D, D>| {
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        s.set_factorization_tol(STRICT).unwrap();
        let a = s.variable(&fixture.a).unwrap();
        let loss = loss(s, &a);
        let grad = s.grad(&loss, &a).unwrap();
        s.value(&grad).unwrap()
    };
    let terms = fixture.a.dense_data().unwrap().len();
    let kept = grad(engine, &entry);
    let full = grad(engine, &composed);
    assert_slices_close_scaled(
        "svd_trunc",
        kept.dense_data().unwrap(),
        full.dense_data().unwrap(),
        terms,
        8.0,
    );
    let sum = grad(engine, &|s, a| {
        let kept = entry(s, a);
        let trace = trace(s, a);
        kept.add(s, &trace).unwrap()
    });
    let trace_grad = grad(engine, &trace);
    let parts = kept
        .axpby(engine, D::from_real(1.0), &trace_grad, D::from_real(1.0))
        .unwrap();
    assert_slices_close_scaled(
        "linearity",
        sum.dense_data().unwrap(),
        parts.dense_data().unwrap(),
        terms,
        8.0,
    );
}

#[test]
fn kept_path_matches_full() {
    let engine = &mut CpuEngine::serial();
    let fixture =
        factor_fixture::<SvdOp, _, f64>(engine, &u1_leg_2_3_2(), (2, 1), |_| 1.0, Some(&gapped));
    check_kept_matches_full(engine, &fixture);
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &u1_leg_2_3_2(),
        (1, 2),
        |_| 1.0,
        Some(&gapped),
    );
    check_kept_matches_full(engine, &fixture);
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&gapped),
    );
    check_kept_matches_full(engine, &fixture);
}

/// Every sector's two largest values equal, the rest separated below.
fn degenerate_top(k: usize) -> Vec<f64> {
    (0..k)
        .map(|i| if i < 2 { 2.0 } else { 1.5 - 0.25 * i as f64 })
        .collect()
}

/// The projector onto the whole leading degenerate subspace (the two equal
/// values of each sector) is smooth and gauge-invariant: under `Strict`
/// its gradient passes central differences, the inverse gaps between the
/// subspace and the rest being exact and those inside it cut by `inv_safe`.
/// Negative control: with `degeneracy_atol` below the rounding-level gaps
/// inside the subspace, so that `inv_safe` cuts nothing, the rule divides
/// rounding noise by rounding noise and fails the same oracle.
#[test]
fn inv_safe_needed() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&degenerate_top),
    );
    fixture.check_projector(engine, STRICT, 2);
    let unguarded = FactorizationAdTol {
        degeneracy_atol: f64::MIN_POSITIVE,
        ..STRICT
    };
    let (grad, _) = fixture
        .grad(engine, unguarded, &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = bond_projector(s, &f.u, 2);
            p.inner(s, &y).unwrap()
        })
        .unwrap();
    let got = tk_inner(&grad, &fixture.delta, &su2_dim).re;
    let expected = fixture.central(engine, &|e, f| {
        let y = bond_projector(e, &f.u, 2);
        fixture.p.inner(e, &y).unwrap().widen_complex()
    });
    let expected = expected.value;
    assert!(
        !got.is_finite() || (got - expected).abs() > 1e-3 * expected.abs(),
        "the unguarded gradient {got} passed the oracle {expected}"
    );
}

/// The tangents of `U` and `Vᴴ` keep the frames orthonormal, `Uᴴ δU` and
/// `Vᴴ δVᴴᴴ` anti-Hermitian, including the columns (rows) past the rank,
/// which MatrixAlgebraKit fixes that way (`src/pushforwards/svd.jl:38-43,
/// 53-58`): written out from the untracked factors and the `jvp`s.
fn check_tangent_frame<R, D>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D>,
    f: &<SvdOp as Factorization>::Factors<TensorMap<R, D>>,
) where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&fixture.a).unwrap();
    let tracked = SvdOp::tracked(s, &a).unwrap();
    let delta_u = s.jvp(&tracked.u, &a, &fixture.delta).unwrap();
    let delta_vh = s.jvp(&tracked.vh, &a, &fixture.delta).unwrap();
    let (delta_u, delta_vh) = (s.value(&delta_u).unwrap(), s.value(&delta_vh).unwrap());
    let delta_v = delta_vh.adjoint(engine).unwrap();
    for x in [
        f.u.adjoint(engine)
            .unwrap()
            .compose(engine, &delta_u)
            .unwrap(),
        f.vh.compose(engine, &delta_v).unwrap(),
    ] {
        let adjoint = super::factor::adjoint(engine, &x);
        let hermitian = x
            .axpby(engine, D::from_real(1.0), &adjoint, D::from_real(1.0))
            .unwrap();
        let largest = hermitian
            .dense_data()
            .unwrap()
            .iter()
            .fold(0.0_f64, |max, value| max.max(value.widen_complex().norm()));
        assert!(largest < 1e-12, "{largest}");
    }
}

/// Forward mode through a rank-deficient spectrum ([`deficient`]) and a
/// degenerate one ([`degenerate`]) never refuses. Under `Strict` and
/// `Broadened` alike the tangent is finite and every sector of order at
/// least 2 records a caution with the policy's `ε` and a residual over
/// `gauge_atol`: past the rank, the tangent `K = Uᴴ δA V` has entries in
/// the rows and columns of the singular vectors there, which are a gauge
/// (the rule drops only the block past the rank on both sides, `K₂₂`, and
/// reads the mixed blocks); on the degenerate pairs, the Hermitian part it
/// divides by a zero gap. On the rank-deficient spectrum the frames' tangents stay
/// orthonormal ([`check_tangent_frame`]), and the leading projectors of `U`
/// and of `Vᴴ` are gauge-invariant, their tangents still matching central
/// differences: through the complement outside the factors on tall and
/// wide blocks, and through the vectors past the rank alone on square
/// ones (`V ⊗ V ← V ⊗ V`).
#[test]
fn deficient_and_degenerate_forward_cautioned() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let tracked: [TrackedLoss<'_, _, Complex64, SvdOp>; 2] = [
        &|s, f| {
            let y = bond_projector(s, &f.u, 1);
            against_c(s, &y)
        },
        &|s, f| {
            let y = right_projector(s, f);
            against_c(s, &y)
        },
    ];
    let untracked: [Loss<'_, _, Complex64, SvdOp>; 2] = [
        &|e, f| {
            let y = bond_projector(e, &f.u, 1);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
        &|e, f| {
            let y = right_projector(e, f);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
    ];
    for shape in [(2, 1), (1, 2), (2, 2)] {
        for (values, degenerate_gap) in [
            (&deficient as &dyn Fn(usize) -> Vec<f64>, false),
            (&degenerate, true),
        ] {
            let fixture =
                factor_fixture::<SvdOp, _, Complex64>(engine, &leg, shape, su2_dim, Some(values));
            let f = SvdOp::untracked(engine, &fixture.a).unwrap();
            let space = f.s.logical_space().space();
            let mut want: Vec<_> =
                crate::typed::numeric::sector_regions(space.structure(), space.nout())
                    .unwrap()
                    .iter()
                    .filter(|region| region.rows() > 1)
                    .map(|region| region.coupled())
                    .collect();
            want.sort();
            assert!(!want.is_empty());
            for (tol, epsilon) in [(STRICT, 0.0), (broadened(1e-6), 1e-6)] {
                let (value, cautions) = fixture
                    .jvp_at(engine, &fixture.a, tol, &gauge_dependent::<SvdOp, _, _>)
                    .unwrap();
                assert!(value.is_finite());
                let mut sectors: Vec<_> = cautions.iter().map(|caution| caution.sector).collect();
                sectors.sort();
                assert_eq!(sectors, want, "{cautions:?}");
                for caution in &cautions {
                    assert_eq!(
                        (caution.operation, caution.epsilon),
                        ("svd_compact", epsilon)
                    );
                    assert!(caution.gauge_residual > STRICT.gauge_atol, "{caution:?}");
                    assert_eq!(
                        caution.smallest_gap < STRICT.degeneracy_atol,
                        degenerate_gap,
                        "{caution:?}"
                    );
                }
            }
            if degenerate_gap {
                continue;
            }
            check_tangent_frame(engine, &fixture, &f);
            let terms = fixture.a.dense_data().unwrap().len();
            for (tracked, value) in tracked.into_iter().zip(untracked) {
                let (got, cautions) = fixture.jvp_at(engine, &fixture.a, STRICT, tracked).unwrap();
                assert!(!cautions.is_empty());
                let expected = fixture.central(engine, value);
                assert_oracle("jvp", got, expected, terms, 2.0 / STEP);
            }
        }
    }
}

/// The sectors `svd_trunc` by `truncation` cautions under `Strict` in
/// forward mode on `Re inner(C, U_W S_W Vᴴ_W)`: by `jvp` along `δ`, which
/// reads the kept factors alone, or by `jvp` of that `jvp`, whose first
/// derivative reads the compact factors.
fn trunc_cautions<R, D>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D>,
    truncation: &Truncation,
    second: bool,
) -> Vec<crate::sector::SectorId>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&fixture.a).unwrap();
    let (rows, cols) = (codomain_axes(&a), domain_axes(&a));
    let (f, _) = a.svd_trunc(s, &rows, &cols, truncation).unwrap();
    let f = tracked_payload_svd(s, f);
    let y = rebuilt(s, &f);
    let loss = against_c(s, &y);
    let mut dl = s.jvp(&loss, &a, &fixture.delta).unwrap();
    if second {
        dl = s.jvp(&dl, &a, &fixture.delta).unwrap();
    }
    assert!(s.value(&dl).unwrap().widen_complex().re.is_finite());
    let cautions = s.cautions();
    let mut sectors: Vec<_> = cautions.iter().map(|caution| caution.sector).collect();
    sectors.sort();
    sectors
}

/// `svd_trunc`'s forward check judges only the gauge reaching the kept
/// vectors while no compact factor carries a tangent. On `U Σ Vᴴ` with
/// `Σ = [3, 1, 1]` in the sector of bond 3 and `[3, 0]` in the others, cut
/// at `2`, the degenerate pair and the zero past the rank lie wholly in
/// `W̄`, and `jvp` records no caution; `jvp` of `jvp` reads the compact
/// factors and cautions on every sector, as `svd_compact` does. Cut to
/// rank 6, `W` keeps a zero past the rank, a gauge of its own vector,
/// cautioned too. With `Σ = [3, 2, 2]` there, cut to one of the `2`s, the pair straddles `W` and
/// `W̄` and `jvp` cautions on that sector alone, the zeros still in `W̄`.
#[test]
fn trunc_forward_judges_kept_gauge() {
    fn with_bond_3(middle: f64) -> impl Fn(usize) -> Vec<f64> {
        move |k| match k {
            3 => vec![3.0, middle, middle],
            _ => vec![3.0, 0.0],
        }
    }
    fn check<D>(engine: &mut CpuEngine)
    where
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        let leg = u1_leg_2_3_2();
        let fixture = |engine: &mut CpuEngine, middle| {
            factor_fixture::<SvdOp, _, D>(engine, &leg, (2, 1), |_| 1.0, Some(&with_bond_3(middle)))
        };
        let discarded = fixture(engine, 1.0);
        let f = SvdOp::untracked(engine, &discarded.a).unwrap();
        let regions = regions(&f.s);
        let bond_3: Vec<_> = (regions.iter())
            .filter(|region| region.rows() == 3)
            .map(|region| region.coupled())
            .collect();
        let mut every: Vec<_> = regions.iter().map(|region| region.coupled()).collect();
        every.sort();
        assert_eq!((bond_3.len(), every.len()), (1, 3));
        let cut = Truncation::absolute_cutoff(2.0);
        assert_eq!(trunc_cautions(engine, &discarded, &cut, false), []);
        assert_eq!(trunc_cautions(engine, &discarded, &cut, true), every);
        // Every nonzero value and one of the two zeros: the kept zero is a
        // gauge of `W`, cautioned with the degenerate pair now wholly kept.
        let with_a_zero = trunc_cautions(engine, &discarded, &Truncation::rank(6), false);
        assert_eq!(with_a_zero.len(), 2, "{with_a_zero:?}");
        assert!(with_a_zero.contains(&bond_3[0]), "{with_a_zero:?}");
        // One `3` per sector, then one of the two `2`s.
        let straddling = fixture(engine, 2.0);
        let one_of_two = Truncation::rank(every.len() + 1);
        assert_eq!(
            trunc_cautions(engine, &straddling, &one_of_two, false),
            bond_3
        );
    }
    let engine = &mut CpuEngine::serial();
    check::<f64>(engine);
    check::<Complex64>(engine);
}

/// Nested pushforwards reach any order, and one `grad` over them: `Re
/// tr(S⁴) = tr(B²)`, `B(t) = (A + tδ)ᴴ(A + tδ) = B + tB' + t²δᴴδ`, has the
/// third derivative `12 Re tr(B' δᴴδ)`, by `jvp` of `jvp` of `jvp` and by
/// `Re inner(δ, grad(jvp(jvp)))`.
#[test]
fn svd_third_order() {
    let engine = &mut CpuEngine::serial();
    let real = factor_fixture::<SvdOp, _, f64>(
        engine,
        &u1_leg_2_3_2(),
        (1, 2),
        |_| 1.0,
        Some(&descending),
    );
    check_third(engine, &real, |f| &f.s);
    let complex = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&descending),
    );
    check_third(engine, &complex, |f| &f.s);
}

/// `A` on `a ← b` with U(1) legs `a` (charges 0, 1 of degeneracy 3, 2) and
/// `b` (2, 3): the charge-0 block is tall (`3 × 2`) and the charge-1 block
/// wide (`2 × 3`), so one tensor has a complement outside `U` in one
/// sector and outside `V` in another; [`descending`] values on the bond.
fn mixed_fixture<D>(engine: &mut CpuEngine) -> Fixture<crate::sector::U1FusionRule, D>
where
    D: FactorizationScalar + SpectrumMagnitude,
{
    let (a, b) = (
        crate::legs::u1_leg(&[(0, 3), (1, 2)]),
        crate::legs::u1_leg(&[(0, 2), (1, 3)]),
    );
    factor_fixture_on(engine, (&[&a], &[&b]), |_| 1.0, Some(&descending))
}

/// Contraction-seam calls of a `jvp` of a loss that reads `u`, `s` and `vh`
/// through `inner` alone.
fn jvp_contractions<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>) -> usize
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let (cu, cs, cv) = (c_on(&f.u), c_on(&f.s), c_on(&f.vh));
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&fixture.a).unwrap();
    let f = SvdOp::tracked(s, &a).unwrap();
    let mut loss = s.constant(&cu).unwrap().inner(s, &f.u).unwrap();
    for (c, t) in [(&cs, &f.s), (&cv, &f.vh)] {
        let term = s.constant(c).unwrap().inner(s, t).unwrap();
        loss = loss.add(s, &term).unwrap();
    }
    let calls = crate::typed::probe::record();
    s.jvp(&loss, &a, &fixture.delta).unwrap();
    calls.get(crate::typed::probe::Event::ContractSeamCall)
}

/// The pushforward runs MatrixAlgebraKit's products and no more, each one
/// contraction over every coupled sector at once: `δA V`, `Uᴴ(δA V)`, `U·X`
/// and `Xᴴ·Vᴴ` on blocks with no complement (`V ⊗ V ← V ⊗ V`, square in
/// every sector: 4), and `U·𝒦` for a complement outside `U` (tall, `V ⊗ V ←
/// V`: 5), or `𝒦·Vᴴ` outside `V` with `𝒦 = (Uᴴ δA) V` (wide, `V ← V ⊗ V`:
/// 5), or both with `Uᴴ δA` too when one tensor has a tall and a wide
/// sector ([`mixed_fixture`]: 7), real or complex: the phase correction
/// scales columns elementwise and folds into `Xᴴ·Vᴴ`.
#[test]
fn pushforward_contractions() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    for (shape, want) in [((2, 2), 4), ((2, 1), 5), ((1, 2), 5)] {
        let f = factor_fixture::<SvdOp, _, f64>(engine, &leg, shape, su2_dim, Some(&descending));
        assert_eq!(jvp_contractions(engine, &f), want, "{shape:?} f64");
        let f =
            factor_fixture::<SvdOp, _, Complex64>(engine, &leg, shape, su2_dim, Some(&descending));
        assert_eq!(jvp_contractions(engine, &f), want, "{shape:?} c64");
    }
    let f = mixed_fixture::<f64>(engine);
    assert_eq!(jvp_contractions(engine, &f), 7, "mixed f64");
    let f = mixed_fixture::<Complex64>(engine);
    assert_eq!(jvp_contractions(engine, &f), 7, "mixed c64");
}

/// Contraction-seam calls of a `grad` of `Σ Re inner(C_t, t)` over the
/// factors `reads` selects of `u`, `s`, `vh`, through `svd_trunc` by
/// `truncation` or, without one, `svd_compact`. Under `Broadened`, which
/// cautions rather than refuses the gauge-dependent part of such a loss.
fn grad_contractions<R, D>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D>,
    reads: [bool; 3],
    truncation: Option<&Truncation>,
) -> usize
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (rows, cols) = (codomain_axes(&fixture.a), domain_axes(&fixture.a));
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(broadened(1e-12)).unwrap();
    let a = s.variable(&fixture.a).unwrap();
    let f = match truncation {
        Some(truncation) => a.svd_trunc(s, &rows, &cols, truncation).unwrap().0,
        None => a.svd_compact(s, &rows, &cols).unwrap(),
    };
    let mut loss: Option<AdScalar<D>> = None;
    let f = tracked_payload_svd(s, f);
    for (t, read) in [&f.u, &f.s, &f.vh].into_iter().zip(reads) {
        if read {
            let term = against_c(s, t);
            loss = Some(match loss {
                Some(loss) => loss.add(s, &term).unwrap(),
                None => term,
            });
        }
    }
    let loss = loss.expect("the loss reads a factor");
    let calls = crate::typed::probe::record();
    s.grad(&loss, &a).unwrap();
    calls.get(crate::typed::probe::Event::ContractSeamCall)
}

/// The pullback runs its products and no more, each one contraction over
/// every coupled sector at once: `UᴴΔU` with a `U` cotangent, `ΔVᴴ V` with a
/// `Vᴴ` one, `U N` with either, the outer product onto `Vᴴ_W` always, the
/// one from `U_W` with a `Vᴴ` cotangent or a cut, and `N[W, W̄] Vᴴ_W̄` with a
/// cut and a vector cotangent. Compact: `u`, `s` and `vh` 5, `s` alone 1,
/// `u` alone 3; truncated with a cut, `u`, `s` and `vh` 6 and `u` alone 5;
/// on tall, wide and
/// square blocks and a tensor with both ([`mixed_fixture`]), real and
/// complex.
#[test]
fn pullback_contractions() {
    let engine = &mut CpuEngine::serial();
    let cut = Truncation::absolute_cutoff(1.0);
    let want = |[u, _, vh]: [bool; 3], complement: bool| {
        let vectors = u || vh;
        let cross = vectors && complement;
        usize::from(u)
            + usize::from(vh)
            + usize::from(vectors)
            + 1
            + usize::from(vh || cross)
            + usize::from(cross)
    };
    fn check<R, D>(
        engine: &mut CpuEngine,
        fixture: &Fixture<R, D>,
        cut: &Truncation,
        want: &dyn Fn([bool; 3], bool) -> usize,
    ) where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        let (rows, cols) = (codomain_axes(&fixture.a), domain_axes(&fixture.a));
        let (_, found) = fixture.a.svd_trunc(engine, &rows, &cols, cut).unwrap();
        assert!(!found.selection.is_full());
        for reads in [[true; 3], [false, true, false], [true, false, false]] {
            assert_eq!(
                grad_contractions(engine, fixture, reads, None),
                want(reads, false),
                "{reads:?}"
            );
        }
        for reads in [[true; 3], [true, false, false]] {
            assert_eq!(
                grad_contractions(engine, fixture, reads, Some(cut)),
                want(reads, true),
                "truncated {reads:?}"
            );
        }
    }
    let leg = su2_leg_2_2_1();
    for shape in [(2, 2), (2, 1), (1, 2)] {
        let f = factor_fixture::<SvdOp, _, f64>(engine, &leg, shape, su2_dim, Some(&descending));
        check(engine, &f, &cut, &want);
        let f =
            factor_fixture::<SvdOp, _, Complex64>(engine, &leg, shape, su2_dim, Some(&descending));
        check(engine, &f, &cut, &want);
    }
    let f = mixed_fixture::<f64>(engine);
    check(engine, &f, &cut, &want);
    let f = mixed_fixture::<Complex64>(engine);
    check(engine, &f, &cut, &want);
}
