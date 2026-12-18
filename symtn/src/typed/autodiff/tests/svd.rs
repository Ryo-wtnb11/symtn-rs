//! Tracked `svd_compact` and the truncated SVD composed from it:
//! MatrixAlgebraKit's pullback on every coupled sector, against central
//! differences of gauge-invariant losses of the untracked decomposition,
//! exact gradients of losses that are functions of `A`, and the degeneracy
//! policies on rank-deficient spectra.

use super::factor::*;
use super::*;

type Fixture<R, D> = FactorFixture<R, D, SvdOp>;

/// `U S² Vᴴ`: gauge-invariant, with cotangents on every factor.
fn rebuilt_square<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>>,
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
fn rebuilt<R, D, S>(cx: &mut impl ExecContext, f: &Svd<TensorMap<R, D, S>>) -> TensorMap<R, D, S>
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

/// `S³`, whose trace is `Σ_c dim(c) Σ σ³`.
fn cube<R, D, S>(cx: &mut impl ExecContext, f: &Svd<TensorMap<R, D, S>>) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    f.s.compose(&mut *cx, &f.s)
        .unwrap()
        .compose(&mut *cx, &f.s)
        .unwrap()
}

/// `f` truncated by `truncation` on `spectra`: `find_truncated` on the
/// bond, then `restrict_leg` on `u`, `s` and `vh`.
fn truncated<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>>,
    spectra: &[SectorSpectrum<R::Sector, D>],
    truncation: &Truncation,
) -> Svd<TensorMap<R, D, S>>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
    D: SpectrumMagnitude,
    S: RestrictExec<R, D>,
{
    let bond = f.s.domain()[0].clone();
    let selection = bond.find_truncated(spectra, truncation).unwrap().selection;
    Svd {
        u: f.u
            .restrict_leg(&mut *cx, &[(f.u.codomain_rank(), &selection)])
            .unwrap(),
        s: f.s
            .restrict_leg(&mut *cx, &[(0, &selection), (1, &selection)])
            .unwrap(),
        vh: f.vh.restrict_leg(&mut *cx, &[(0, &selection)]).unwrap(),
    }
}

/// The three gauge-invariant losses `Re tr(S³)`, `Re inner(C, U S² Vᴴ)`
/// and `Re inner(P, U₀U₀ᴴ)` under `tol`.
pub(super) fn check<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>, tol: FactorizationAdTol)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    fixture.check_loss(engine, tol, &|s, f| cube(s, f).tr(s).unwrap(), &|e, f| {
        cube(e, f).tr(e).unwrap().widen_complex()
    });
    fixture.check_projector(engine, tol, 1);
    fixture.check_loss(
        engine,
        tol,
        &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = rebuilt_square(s, f);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = rebuilt_square(e, f);
            fixture.c.inner(e, &y).unwrap().widen_complex()
        },
    );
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
/// written out per sector from the untracked factors: the largest
/// `|(X − X†)/2|_ij`, `X = U†C_U`, over pairs of kept values closer than
/// the degeneracy tolerance (the diagonal included), and the largest
/// `|C_U|` entry in a column past the rank.
pub(super) fn gauge_residuals<R, D>(
    engine: &mut CpuEngine,
    f: &Svd<TensorMap<R, D>>,
    c_u: &TensorMap<R, D>,
) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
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
            let mut residual = 0.0_f64;
            for i in 0..rank {
                for j in 0..rank {
                    if (at(s_data, j, j).re - at(s_data, i, i).re).abs() < STRICT.degeneracy_atol {
                        residual = residual
                            .max(((at(x_data, i, j) - at(x_data, j, i).conj()) * 0.5).norm());
                    }
                }
            }
            let u_region = u_regions
                .iter()
                .find(|candidate| candidate.coupled() == region.coupled())
                .unwrap();
            let m = u_region.rows();
            for (index, value) in c_data[u_region.range()].iter().enumerate() {
                if index / m.max(1) >= rank {
                    residual = residual.max(value.widen_complex().norm());
                }
            }
            (region.coupled(), residual)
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
/// Vᴴ)` puts `(UᴴCV)_jj` on the zero value; a purely imaginary `ΔS = i` on
/// it is refused with its complex magnitude `1`; and a `U` cotangent on a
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
                data[at] = Complex64::i();
            }
        }
    }
    let imaginary = f.s.with_data(data);
    let product: TrackedLoss<'_, _, Complex64, SvdOp> = &|s, f| {
        let c = s.constant(&fixture.c).unwrap();
        let y = rebuilt(s, f);
        c.inner(s, &y).unwrap()
    };
    let on_zero: TrackedLoss<'_, _, Complex64, SvdOp> = &|s, f| {
        let c = s.constant(&imaginary).unwrap();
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
    fixture.check_gauge(engine);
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

/// The truncated SVD composed from tracked `svd_compact`, the detached
/// spectrum and tracked `restrict_leg`, against central differences of the
/// untracked truncated SVD, for a rank, a max-weight rank and a tolerance
/// cut at the gap: `Re inner(C, U' S' Vᴴ')` and the projector
/// `Re inner(P, U'U'ᴴ)`, which depends on the discarded vectors through the
/// gaps across the cut.
// The rule applied to the kept factors alone (the compact SVD of `A' = U'S'Vᴴ'`,
// whose discarded values are zero and below the rank, so no gap to them
// enters) is not enough: it misses those cross terms and fails the
// projector loss's central difference.
fn check_truncated<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric + SpectrumMagnitude,
{
    // The budget that keeps exactly the values above the gap.
    let f = SvdOp::untracked(engine, &fixture.a).unwrap();
    let spectra = f.s.diagview(engine).unwrap();
    let rank = spectra
        .iter()
        .map(|entry| {
            let kept = entry
                .values
                .iter()
                .filter(|v| v.widen_complex().re > 2.0)
                .count();
            kept * (fixture.dim)(&entry.sector) as usize
        })
        .sum();
    for truncation in [
        Truncation::rank(rank),
        Truncation::rank_max_weight(rank, 0.0).unwrap(),
        Truncation::absolute_cutoff(2.0).unwrap(),
    ] {
        let cut = |cx: &mut CpuEngine, f: &Svd<TensorMap<R, D>>| {
            let spectra = f.s.diagview(&mut *cx).unwrap();
            truncated(cx, f, &spectra, &truncation)
        };
        let tracked_cut = |s: &mut AdSession<'_>, f: &Svd<TensorMap<R, D, Tracked>>| {
            let spectra = s.value(&f.s).unwrap().diagview(&mut *s).unwrap();
            truncated(s, f, &spectra, &truncation)
        };
        fixture.check_loss(
            engine,
            STRICT,
            &|s, f| {
                let c = s.constant(&fixture.c).unwrap();
                let cut = tracked_cut(s, f);
                let y = rebuilt(s, &cut);
                c.inner(s, &y).unwrap()
            },
            &|e, f| {
                let cut = cut(e, f);
                let y = rebuilt(e, &cut);
                fixture.c.inner(e, &y).unwrap().widen_complex()
            },
        );
        fixture.check_loss(
            engine,
            STRICT,
            &|s, f| {
                let p = s.constant(&fixture.p).unwrap();
                let cut = tracked_cut(s, f);
                let y = bond_projector(s, &cut.u, usize::MAX);
                p.inner(s, &y).unwrap()
            },
            &|e, f| {
                let cut = cut(e, f);
                let y = bond_projector(e, &cut.u, usize::MAX);
                fixture.p.inner(e, &y).unwrap().widen_complex()
            },
        );
    }
}

#[test]
fn truncated_svd_derivatives() {
    let engine = &mut CpuEngine::serial();
    let fixture =
        factor_fixture::<SvdOp, _, f64>(engine, &u1_leg_2_3_2(), (2, 1), |_| 1.0, Some(&gapped));
    check_truncated(engine, &fixture);
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &u1_leg_2_3_2(),
        (1, 2),
        |_| 1.0,
        Some(&gapped),
    );
    check_truncated(engine, &fixture);
    let fixture = factor_fixture::<SvdOp, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&gapped),
    );
    check_truncated(engine, &fixture);
}

/// The kept-set path agrees with the full path to rounding. A truncated
/// loss gives cotangents that vanish off the kept positions, so its
/// pullback runs on those alone; adding `Re tr S` of the untruncated
/// spectrum puts `ΔS` on every position, so the sum runs on all of them,
/// and its gradient is, by linearity, the sum of the two taken apart.
fn check_kept_matches_full<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric + SpectrumMagnitude,
{
    let truncation = Truncation::absolute_cutoff(2.0).unwrap();
    let kept = |s: &mut AdSession<'_>, f: &Svd<TensorMap<R, D, Tracked>>| {
        let c = s.constant(&fixture.c).unwrap();
        let spectra = s.value(&f.s).unwrap().diagview(&mut *s).unwrap();
        let cut = truncated(s, f, &spectra, &truncation);
        let y = rebuilt(s, &cut);
        c.inner(s, &y).unwrap()
    };
    let full = |s: &mut AdSession<'_>, f: &Svd<TensorMap<R, D, Tracked>>| f.s.tr(s).unwrap();
    let (kept_grad, _) = fixture.grad(engine, STRICT, &kept).unwrap();
    let (full_grad, _) = fixture.grad(engine, STRICT, &full).unwrap();
    let (sum_grad, _) = fixture
        .grad(engine, STRICT, &|s, f| {
            let kept = kept(s, f);
            let full = full(s, f);
            kept.add(s, &full).unwrap()
        })
        .unwrap();
    let parts = kept_grad
        .axpby(engine, D::from_real(1.0), &full_grad, D::from_real(1.0))
        .unwrap();
    let terms = fixture.a.dense_data().unwrap().len();
    assert_slices_close_scaled(
        "grad",
        sum_grad.dense_data().unwrap(),
        parts.dense_data().unwrap(),
        terms,
        8.0,
    );
}

#[test]
fn kept_path_matches_full() {
    let engine = &mut CpuEngine::serial();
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
    assert!(
        !got.is_finite() || (got - expected).abs() > 1e-3 * expected.abs(),
        "the unguarded gradient {got} passed the oracle {expected}"
    );
}
