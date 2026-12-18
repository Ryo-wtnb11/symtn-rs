//! Tracked `svd_compact` and the truncated SVD composed from it:
//! MatrixAlgebraKit's pullback on every coupled sector, against central
//! differences of gauge-invariant losses of the untracked decomposition,
//! exact gradients of losses that are functions of `A`, and the degeneracy
//! policies on exactly degenerate and rank-deficient spectra.
//!
//! A fixture is `A = U Σ Vᴴ` with `U`, `Vᴴ` the factors of a random tensor
//! and `Σ` a chosen diagonal on its bond, so every singular value (gap, cut
//! and zero) is set by hand.

use super::eigh::{roles, with_diagonal, STRICT};
use super::*;

struct Singular<R: TypedSectorAdmission, D> {
    a: TensorMap<R, D>,
    delta: TensorMap<R, D>,
    /// A constant on `A`'s space.
    c: TensorMap<R, D>,
    /// A constant on `codomain(A) ← codomain(A)`.
    p: TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
}

/// The untracked decomposition with a dense `s`, as a tracked one returns
/// it.
fn svd<R, D>(engine: &mut CpuEngine, a: &TensorMap<R, D>) -> Svd<TensorMap<R, D>>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let (rows, cols) = roles(a);
    let Svd { u, s, vh } = a.svd_compact(engine, &rows, &cols).unwrap();
    Svd {
        u,
        s: s.materialize(engine).unwrap(),
        vh,
    }
}

/// `codomain` copies of `leg` ← `domain` copies, with singular values
/// `values(k)` in every coupled sector of compact bond `k`.
fn singular<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    (codomain, domain): (usize, usize),
    dim: fn(&R::Sector) -> f64,
    values: &dyn Fn(usize) -> Vec<f64>,
) -> Singular<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let runtime = Runtime::new();
    let mut rand = |seed, codomain, domain| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; codomain],
            vec![leg; domain],
            seed,
        )
        .unwrap()
    };
    let (x, delta, c, p) = (
        rand(1, codomain, domain),
        rand(3, codomain, domain),
        rand(2, codomain, domain),
        rand(4, codomain, codomain),
    );
    // A small perturbation: the projector losses have large higher
    // derivatives, which the extrapolated central difference must not see.
    let delta = delta.scale(engine, D::from_real(0.1)).unwrap();
    let Svd { u, s, vh } = svd(engine, &x);
    let sigma = with_diagonal(&s, values);
    let a = u
        .compose(engine, &sigma)
        .unwrap()
        .compose(engine, &vh)
        .unwrap();
    Singular {
        a,
        delta,
        c,
        p,
        dim,
    }
}

/// Descending, gaps of `0.75`, the smallest `0.5`.
fn separated(k: usize) -> Vec<f64> {
    (0..k).map(|i| 0.5 + 0.75 * (k - 1 - i) as f64).collect()
}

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

/// `U₀ U₀ᴴ` with `U₀` the leading `count` left singular vectors of every
/// sector (all of a smaller one): invariant under their phases.
fn leading_projector<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Svd<TensorMap<R, D, S>>,
    count: usize,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    let bond = f.u.domain()[0].clone();
    let leading = LegSelection::try_new(
        &bond,
        bond.sectors()
            .unwrap()
            .into_iter()
            .zip(bond.degeneracies().iter().copied())
            .map(|(sector, n)| (sector, 0..count.min(n))),
    )
    .unwrap();
    let kept =
        f.u.restrict_leg(&mut *cx, &[(f.u.codomain_rank(), &leading)])
            .unwrap();
    let adjoint = kept.adjoint(&mut *cx).unwrap();
    kept.compose(&mut *cx, &adjoint).unwrap()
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

type TrackedLoss<'a, R, D> =
    &'a dyn Fn(&mut AdSession<'_>, &Svd<TensorMap<R, D, Tracked>>) -> AdScalar;
type Loss<'a, R, D> = &'a dyn Fn(&mut CpuEngine, &Svd<TensorMap<R, D>>) -> Complex64;

impl<R, D> Singular<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    /// The gradient of `tracked` under `tol`, and the session's cautions.
    fn grad(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        AdRuntime::new().unwrap().session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let a = s.variable(&self.a)?;
            let (rows, cols) = roles(&a);
            let f = a.svd_compact(s, &rows, &cols).unwrap();
            let loss = tracked(s, &f);
            let grad = s.grad(&loss, &a)?;
            Ok((grad, s.cautions()))
        })
    }

    /// `(L(A + hδ) − L(A − hδ)) / 2h`, extrapolated from `h` and `h/2`.
    fn central(&self, engine: &mut CpuEngine, loss: Loss<'_, R, D>) -> f64 {
        let mut at = |step: f64| {
            let mut value = |step: f64| {
                let a = self
                    .a
                    .axpby(engine, D::from_real(1.0), &self.delta, D::from_real(step))
                    .unwrap();
                let f = svd(engine, &a);
                loss(engine, &f).re
            };
            (value(step) - value(-step)) / (2.0 * step)
        };
        let (full, half) = (at(STEP), at(STEP / 2.0));
        (4.0 * half - full) / 3.0
    }

    /// `Re inner(grad, δ)` in TensorKit's metric against the central
    /// difference, with no caution recorded; returns the gradient.
    fn check_loss(
        &self,
        engine: &mut CpuEngine,
        tracked: TrackedLoss<'_, R, D>,
        loss: Loss<'_, R, D>,
    ) -> TensorMap<R, D> {
        let (grad, cautions) = self.grad(engine, STRICT, tracked).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.central(engine, loss);
        let got = tk_inner(&grad, &self.delta, &self.dim).re;
        let terms = self.a.dense_data().unwrap().len();
        assert_close_scaled("grad", got, expected, terms, 2.0 / STEP);
        grad
    }

    /// The three gauge-invariant losses `Re tr(S³)`, `Re inner(C, U S² Vᴴ)`
    /// and `Re inner(P, U₀U₀ᴴ)`; returns the gradient of the second.
    fn check(&self, engine: &mut CpuEngine) -> TensorMap<R, D> {
        self.check_loss(engine, &|s, f| cube(s, f).tr(s).unwrap(), &|e, f| {
            cube(e, f).tr(e).unwrap().widen_complex()
        });
        self.check_loss(
            engine,
            &|s, f| {
                let p = s.constant(&self.p).unwrap();
                let y = leading_projector(s, f, 1);
                p.inner(s, &y).unwrap()
            },
            &|e, f| {
                let y = leading_projector(e, f, 1);
                self.p.inner(e, &y).unwrap().widen_complex()
            },
        );
        self.check_loss(
            engine,
            &|s, f| {
                let c = s.constant(&self.c).unwrap();
                let y = rebuilt_square(s, f);
                c.inner(s, &y).unwrap()
            },
            &|e, f| {
                let y = rebuilt_square(e, f);
                self.c.inner(e, &y).unwrap().widen_complex()
            },
        )
    }
}

/// Tall blocks (`V ⊗ V ← V`, `U` has a complement) and wide ones
/// (`V ← V ⊗ V`, `Vᴴ` has one).
#[test]
fn svd_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    for shape in [(2, 1), (1, 2)] {
        singular::<_, f64>(engine, &u1_leg(), shape, |_| 1.0, &separated).check(engine);
        singular::<_, Complex64>(engine, &u1_leg(), shape, |_| 1.0, &separated).check(engine);
    }
}

#[test]
fn svd_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    for shape in [(2, 1), (1, 2)] {
        singular::<_, f64>(engine, &su2_leg(), shape, su2_dim, &separated).check(engine);
        singular::<_, Complex64>(engine, &su2_leg(), shape, su2_dim, &separated).check(engine);
    }
}

#[test]
fn svd_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    singular::<_, f64>(engine, &fermion_leg(), (2, 1), |_| 1.0, &separated).check(engine);
    singular::<_, Complex64>(engine, &fermion_leg(), (2, 1), |_| 1.0, &separated).check(engine);
}

/// SU(3) through checked Generic fusion: the factor spaces are staged by
/// the checked mode's own compact-factor plan.
#[cfg(feature = "cgc-gen")]
#[test]
fn svd_derivatives_su3() {
    let engine = &mut CpuEngine::serial();
    let (leg, dim) = su3_leg();
    singular::<_, f64>(engine, &leg, (1, 1), dim, &separated).check(engine);
    singular::<_, Complex64>(engine, &leg, (1, 1), dim, &separated).check(engine);
}

/// Negative control: the flat-metric gradient of `Re inner(C, U S² Vᴴ)`
/// fails the TensorKit-metric oracle on SU(2).
#[test]
fn flat_metric_svd_fails_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, f64>(engine, &su2_leg(), (2, 1), su2_dim, &separated);
    let flat = flat_metric(&fixture.check(engine), su2_dim);
    let expected = fixture.central(engine, &|e, f| {
        let y = rebuilt_square(e, f);
        fixture.c.inner(e, &y).unwrap().widen_complex()
    });
    let got = tk_inner(&flat, &fixture.delta, &su2_dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the flat-metric gradient {got} passed the oracle {expected}"
    );
}

/// The tracked factors are the untracked ones bit for bit (`s` dense), a
/// nonfinite input is refused with the untracked error, and forward mode
/// is refused.
#[test]
fn tracked_svd_runs_the_untracked_kernel() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &separated);
    let mut data = fixture.a.dense_data().unwrap().to_vec();
    data[0] = Complex64::new(f64::NAN, 0.0);
    let nonfinite = fixture.a.with_data(data);
    let (rows, cols) = roles(&fixture.a);
    let untracked_error = nonfinite.svd_compact(engine, &rows, &cols).unwrap_err();
    let untracked = svd(engine, &fixture.a);
    let ad = AdRuntime::new().unwrap();
    let (u, s, vh, error, forward) = ad
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let a = s.variable(&fixture.a)?;
            let f = a.svd_compact(s, &rows, &cols)?;
            let nonfinite = s.variable(&nonfinite)?;
            let error = nonfinite.svd_compact(s, &rows, &cols).unwrap_err();
            let forward = s.jvp(&f.u, &a, &fixture.delta).unwrap_err();
            Ok::<_, Error>((
                s.value(&f.u)?,
                s.value(&f.s)?,
                s.value(&f.vh)?,
                error,
                forward,
            ))
        })
        .unwrap();
    assert_eq!(u.dense_data().unwrap(), untracked.u.dense_data().unwrap());
    assert_eq!(s.dense_data().unwrap(), untracked.s.dense_data().unwrap());
    assert_eq!(vh.dense_data().unwrap(), untracked.vh.dense_data().unwrap());
    assert_eq!(error, untracked_error);
    assert_eq!(
        forward,
        Error::UnsupportedAutodiff {
            operation: "svd_compact in forward mode"
        }
    );
}

/// Every singular value `2`: each sector is one degenerate subspace.
fn degenerate(k: usize) -> Vec<f64> {
    vec![2.0; k]
}

/// A fixed dense tensor on `u`'s space, `sin(0.7 k) + i cos(1.3 k)` at
/// payload index `k` (its real part for a real payload).
fn c_on<R, D: TensorScalar>(u: &TensorMap<R, D>) -> TensorMap<R, D> {
    let data = (0..u.dense_data().unwrap().len())
        .map(|k| {
            let k = k as f64;
            <D as FactorScalar>::from_complex64(Complex64::new((0.7 * k).sin(), (1.3 * k).cos()))
        })
        .collect();
    u.with_data(data)
}

/// `Re inner(C_U, U)`: it changes with the basis chosen in a degenerate
/// subspace, and with the columns past the rank.
fn gauge_dependent<R, D>() -> impl Fn(&mut AdSession<'_>, &Svd<TensorMap<R, D, Tracked>>) -> AdScalar
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar,
{
    |s, f| {
        let u = s.value(&f.u).unwrap();
        let c = s.constant(&c_on(&u)).unwrap();
        c.inner(s, &f.u).unwrap()
    }
}

/// The gauge residual of MatrixAlgebraKit's `svd_pullback!`
/// (`src/pullbacks/svd.jl:34, 87-88`) for a `U` cotangent `C_U` alone,
/// written out per sector from the untracked factors: the largest
/// `|(X − X†)/2|_ij`, `X = U†C_U`, over pairs of kept values closer than
/// the degeneracy tolerance (the diagonal included), and the largest
/// `|C_U|` entry in a column past the rank.
fn gauge_residuals<R, D>(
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

/// A gauge-dependent loss: `Strict` refuses it with the first sector over
/// `gauge_atol` and its residual; `Broadened` returns a finite gradient and
/// records one caution per such sector, with that residual.
fn check_gauge_dependent<R, D>(engine: &mut CpuEngine, fixture: &Singular<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    let tracked = gauge_dependent::<R, D>();
    let f = svd(engine, &fixture.a);
    let c_u = c_on(&f.u);
    let over: Vec<_> = gauge_residuals(engine, &f, &c_u)
        .into_iter()
        .filter(|&(_, residual)| residual > STRICT.gauge_atol)
        .collect();
    assert!(!over.is_empty(), "no sector is gauge-dependent");
    let terms = fixture.a.dense_data().unwrap().len();

    let refused = fixture.grad(engine, STRICT, &tracked).unwrap_err();
    let Error::GaugeDependentCotangent {
        operation,
        sector,
        magnitude,
    } = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!((operation, sector), ("svd_compact", over[0].0));
    assert_close_scaled("magnitude", magnitude, over[0].1, terms, 1.0);

    let broadened = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: 1e-6 },
        ..STRICT
    };
    let (grad, cautions) = fixture.grad(engine, broadened, &tracked).unwrap();
    assert!(grad
        .dense_data()
        .unwrap()
        .iter()
        .all(|value| value.widen_complex().is_finite()));
    assert_eq!(cautions.len(), over.len());
    for (caution, &(sector, residual)) in cautions.iter().zip(&over) {
        assert_eq!(
            (caution.operation, caution.sector, caution.epsilon),
            ("svd_compact", sector, 1e-6)
        );
        assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
    }
}

#[test]
fn degenerate_gauge_dependent_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &u1_leg(), (2, 1), |_| 1.0, &degenerate);
    check_gauge_dependent(engine, &fixture);
}

#[test]
fn degenerate_gauge_dependent_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, f64>(engine, &su2_leg(), (1, 2), su2_dim, &degenerate);
    check_gauge_dependent(engine, &fixture);
}

/// Every sector of order at least 2 loses its smallest value: a zero
/// singular value, so the sector is rank-deficient.
fn deficient(k: usize) -> Vec<f64> {
    let mut values = separated(k);
    if k > 1 {
        values[k - 1] = 0.0;
    }
    values
}

/// A rank-deficient spectrum. `Re tr(S S) = ‖A‖²` passes `Strict` with
/// its exact gradient `2A`, and the leading projector, whose derivative
/// runs through the complement of the kept columns, passes central
/// differences. A cotangent on a value or column past the rank is refused:
/// `Re inner(C, U S Vᴴ)` puts `(UᴴCV)_jj` on the zero value, which
/// MatrixAlgebraKit counts as gauge-dependent (`src/pullbacks/svd.jl:94`),
/// as is a `U` cotangent on a column past the rank.
#[test]
fn rank_deficient_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &deficient);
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
    fixture.check_loss(
        engine,
        &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = leading_projector(s, f, 1);
            p.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = leading_projector(e, f, 1);
            fixture.p.inner(e, &y).unwrap().widen_complex()
        },
    );
    let refused = fixture
        .grad(engine, STRICT, &|s, f| {
            let c = s.constant(&fixture.c).unwrap();
            let y = rebuilt(s, f);
            c.inner(s, &y).unwrap()
        })
        .unwrap_err();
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
    // A purely imaginary `ΔS` on the zero value is gauge too: MatrixAlgebraKit
    // measures its complex magnitude.
    let f = svd(engine, &fixture.a);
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
                data[at] = Complex64::new(0.0, 1.0);
            }
        }
    }
    let imaginary = f.s.with_data(data);
    let refused = fixture
        .grad(engine, STRICT, &|s, f| {
            let c = s.constant(&imaginary).unwrap();
            c.inner(s, &f.s).unwrap()
        })
        .unwrap_err();
    assert!(
        matches!(refused, Error::GaugeDependentCotangent { magnitude, .. } if (magnitude - 1.0).abs() < 1e-12),
        "{refused:?}"
    );
    check_gauge_dependent(engine, &fixture);
}

/// The rank is set by `rank_atol`, not `degeneracy_atol`, as in
/// MatrixAlgebraKit (`svd_rank`, `src/pullbacks/svd.jl:1, 137`): each
/// sector's smallest value `0.01` lies below `degeneracy_atol = 0.1` but
/// above `rank_atol = 1e-3`, so it is inside the rank and `Re tr S` has its
/// exact gradient `U Vᴴ`. With `rank_atol` raised to `degeneracy_atol` it
/// is past the rank, and `ΔS = 1` on it is gauge-dependent (`svd.jl:94`).
#[test]
fn rank_atol_sets_rank_su2() {
    let engine = &mut CpuEngine::serial();
    let small = |k: usize| {
        let mut values = separated(k);
        values[k - 1] = 0.01;
        values
    };
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &small);
    let tol = FactorizationAdTol {
        degeneracy_atol: 0.1,
        rank_atol: 1e-3,
        ..STRICT
    };
    let trace =
        |s: &mut AdSession<'_>, f: &Svd<TensorMap<_, Complex64, Tracked>>| f.s.tr(s).unwrap();
    let (grad, _) = fixture.grad(engine, tol, &trace).unwrap();
    let f = svd(engine, &fixture.a);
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
    let refused = fixture.grad(engine, coupled, &trace).unwrap_err();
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
fn check_truncated<R, D>(engine: &mut CpuEngine, fixture: &Singular<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric + SpectrumMagnitude,
{
    // The budget that keeps exactly the values above the gap.
    let f = svd(engine, &fixture.a);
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
            &|s, f| {
                let p = s.constant(&fixture.p).unwrap();
                let cut = tracked_cut(s, f);
                let y = leading_projector(s, &cut, usize::MAX);
                p.inner(s, &y).unwrap()
            },
            &|e, f| {
                let cut = cut(e, f);
                let y = leading_projector(e, &cut, usize::MAX);
                fixture.p.inner(e, &y).unwrap().widen_complex()
            },
        );
    }
}

#[test]
fn truncated_svd_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, f64>(engine, &u1_leg(), (2, 1), |_| 1.0, &gapped);
    check_truncated(engine, &fixture);
    let fixture = singular::<_, Complex64>(engine, &u1_leg(), (1, 2), |_| 1.0, &gapped);
    check_truncated(engine, &fixture);
}

#[test]
fn truncated_svd_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &gapped);
    check_truncated(engine, &fixture);
}

/// The kept-set path agrees with the full path to rounding. A truncated
/// loss gives cotangents that vanish off the kept positions, so its
/// pullback runs on those alone; adding `Re tr S` of the untruncated
/// spectrum puts `ΔS` on every position, so the sum runs on all of them,
/// and its gradient is, by linearity, the sum of the two taken apart.
fn check_kept_matches_full<R, D>(engine: &mut CpuEngine, fixture: &Singular<R, D>)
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
fn kept_path_matches_full_path() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &u1_leg(), (1, 2), |_| 1.0, &gapped);
    check_kept_matches_full(engine, &fixture);
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &gapped);
    check_kept_matches_full(engine, &fixture);
}

/// Negative control for the cross terms with the discarded vectors: the
/// rule applied to the kept factors alone (the compact SVD of the truncated
/// matrix `A' = U'S'Vᴴ'`, whose discarded values are zero and below the
/// rank, so no gap to them enters) fails the central difference of the
/// truncated projector loss of `A` that the composition passes
/// (`truncated_svd_derivatives_u1`).
#[test]
fn truncated_without_discarded_vectors_fails_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, f64>(engine, &u1_leg(), (2, 1), |_| 1.0, &gapped);
    let truncation = Truncation::absolute_cutoff(2.0).unwrap();
    let f = svd(engine, &fixture.a);
    let spectra = f.s.diagview(engine).unwrap();
    let cut = truncated(engine, &f, &spectra, &truncation);
    let kept = rebuilt(engine, &cut);
    let kept_only = Singular {
        a: kept,
        delta: fixture.delta.clone(),
        c: fixture.c.clone(),
        p: fixture.p.clone(),
        dim: fixture.dim,
    };
    let (grad, _) = kept_only
        .grad(engine, STRICT, &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let spectra = s.value(&f.s).unwrap().diagview(&mut *s).unwrap();
            let cut = truncated(s, f, &spectra, &truncation);
            let y = leading_projector(s, &cut, usize::MAX);
            p.inner(s, &y).unwrap()
        })
        .unwrap();
    let expected = fixture.central(engine, &|e, f| {
        let spectra = f.s.diagview(&mut *e).unwrap();
        let cut = truncated(e, f, &spectra, &truncation);
        let y = leading_projector(e, &cut, usize::MAX);
        fixture.p.inner(e, &y).unwrap().widen_complex()
    });
    let got = tk_inner(&grad, &fixture.delta, &fixture.dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the kept-factors-only gradient {got} passed the oracle {expected}"
    );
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
fn degenerate_subspace_projector_needs_inv_safe_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &degenerate_top);
    let tracked = |s: &mut AdSession<'_>, f: &Svd<TensorMap<_, Complex64, Tracked>>| {
        let p = s.constant(&fixture.p).unwrap();
        let y = leading_projector(s, f, 2);
        p.inner(s, &y).unwrap()
    };
    let loss = |e: &mut CpuEngine, f: &Svd<TensorMap<_, Complex64>>| {
        let y = leading_projector(e, f, 2);
        fixture.p.inner(e, &y).unwrap().widen_complex()
    };
    fixture.check_loss(engine, &tracked, &loss);
    let unguarded = FactorizationAdTol {
        degeneracy_atol: f64::MIN_POSITIVE,
        ..STRICT
    };
    let (grad, _) = fixture.grad(engine, unguarded, &tracked).unwrap();
    let got = tk_inner(&grad, &fixture.delta, &su2_dim).re;
    let expected = fixture.central(engine, &loss);
    assert!(
        !got.is_finite() || (got - expected).abs() > 1e-3 * expected.abs(),
        "the unguarded gradient {got} passed the oracle {expected}"
    );
}

/// `Broadened` with `ε` far below every squared gap is the exact rule.
#[test]
fn broadened_separated_matches_differences_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = singular::<_, Complex64>(engine, &su2_leg(), (2, 1), su2_dim, &separated);
    let tol = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: 1e-12 },
        ..STRICT
    };
    let (grad, cautions) = fixture
        .grad(engine, tol, &|s, f| {
            let p = s.constant(&fixture.p).unwrap();
            let y = leading_projector(s, f, 1);
            p.inner(s, &y).unwrap()
        })
        .unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");
    let expected = fixture.central(engine, &|e, f| {
        let y = leading_projector(e, f, 1);
        fixture.p.inner(e, &y).unwrap().widen_complex()
    });
    let got = tk_inner(&grad, &fixture.delta, &su2_dim).re;
    let terms = fixture.a.dense_data().unwrap().len();
    assert_close_scaled("grad", got, expected, terms, 2.0 / STEP);
}
