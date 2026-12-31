//! Tracked `eigh_full` and `eigh_trunc`: MatrixAlgebraKit's pullback and pushforward on every
//! coupled sector, against central differences of losses of the untracked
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
struct EighTruncOp;

impl Factorization for EighTruncOp {
    type Factors<T> = Eigh<T, T>;
    const NAME: &'static str = "eigh_trunc";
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

/// Tracked `eigh_trunc` keeps the untracked bits, and the derivative of `Re
/// inner(C, V D² V†)` on its kept pairs, of both signs, is the central
/// difference in both modes.
#[test]
fn eigh_trunc_derivatives() {
    fn check<R, D>(engine: &mut CpuEngine, leg: &GradedSpace<R>, dim: fn(&R::Sector) -> f64)
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude + Numeric,
    {
        // 0.35, -1.1, 1.85, -2.6, ...
        let signed = |n: usize| {
            let value = |i: usize| (0.35 + 0.75 * i as f64) * [1.0, -1.0][i % 2];
            (0..n).map(value).collect::<Vec<_>>()
        };
        let f = factor_fixture::<EighTruncOp, _, D>(engine, leg, (2, 2), dim, Some(&signed));
        check_values(engine, &f);
        check_moved_roles(engine, &f.a);
        let tracked: TrackedLoss<'_, R, D, EighTruncOp> = &|s, kept| {
            let c = s.constant(&f.c).unwrap();
            let y = sandwich_square(s, &kept.v, &kept.d);
            c.inner(s, &y).unwrap()
        };
        let untracked: Loss<'_, R, D, EighTruncOp> = &|e, kept| {
            let y = sandwich_square(e, &kept.v, &kept.d);
            f.c.inner(e, &y).unwrap().widen_complex()
        };
        f.check_loss(engine, STRICT, tracked, untracked);
        f.check_jvp(engine, STRICT, tracked, untracked);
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

/// The pullback runs MatrixAlgebraKit's three products, `V†ΔV`, `V·M` and
/// `(VM)·V†`, each one contraction over every coupled sector at once: a
/// gradient of a loss that reads `V` and `D` through `inner` alone enters
/// the contraction seam exactly three times.
#[test]
fn pullback_three_contractions() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, f64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 2),
        su2_dim,
        Some(&separated),
    );
    let f = EighOp::untracked(engine, &fixture.a).unwrap();
    let (cv, cd) = (c_on(&f.v), c_on(&f.d));
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.variable(&fixture.a).unwrap();
    let f = EighOp::tracked(s, &a).unwrap();
    let (cv, cd) = (s.constant(&cv).unwrap(), s.constant(&cd).unwrap());
    let on_v = cv.inner(s, &f.v).unwrap();
    let on_d = cd.inner(s, &f.d).unwrap();
    let loss = on_v.add(s, &on_d).unwrap();
    let calls = crate::typed::probe::record();
    s.grad(&loss, &a).unwrap();
    assert_eq!(calls.get(crate::typed::probe::Event::ContractSeamCall), 3);
}
