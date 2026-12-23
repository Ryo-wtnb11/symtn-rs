//! `SpectralScaleOp` against a dense per-sector oracle written out here:
//! `S(X) ∘ G` with the closed forms of `g⁽ᵏ⁾` for `k ≤ 2` typed in by hand,
//! and its derivatives against central differences of that oracle, on
//! blocks of the bond and, for the column and row factors, on blocks whose
//! columns (rows) are the bond's. The perturbation of the spectrum is a
//! dense random tensor, so a rule that read more of `D` than its real
//! diagonal would fail.

use super::super::spectral::{spectral_scale, spectral_sum, Check, Kernel, Part, Spectral, Term};
use super::factor::{
    against_c, blocks, broadened, descending, descending_with_last, with_diagonal, Operator, STRICT,
};
use super::*;
use crate::fixtures::{codomain_axes, domain_axes};
use crate::test_errors::ErrorKind;

/// The `Broadened` tolerances of the value and derivative checks: `ε`
/// comparable to the squared gaps, so broadening changes every factor.
fn wide() -> FactorizationAdTol {
    broadened(0.1)
}

fn spec(kernel: Kernel, order: u8, part: Part) -> Spectral {
    Spectral {
        kernel,
        order,
        part,
        check: Check::None,
        ranked: false,
    }
}

/// `g⁽ᵏ⁾(x)`: `inv_safe`'s derivatives above the cut `degeneracy_atol`
/// (zero below), or those of `x/(x² + ε)`.
fn g(x: f64, order: u8, epsilon: Option<f64>) -> f64 {
    let e = epsilon.unwrap_or_default();
    let q = x * x + e;
    match (epsilon, order) {
        (None, _) => reciprocal(x, order, STRICT.degeneracy_atol),
        (Some(_), 0) => x / q,
        (Some(_), 1) => (e - x * x) / (q * q),
        (Some(_), 2) => 2.0 * x * (x * x - 3.0 * e) / (q * q * q),
        _ => unreachable!("the oracle covers orders 0 to 2"),
    }
}

/// `(1/x)⁽ᵏ⁾`, zero below `cut` and at `x = 0`: the column factor has no
/// cut (`0`), the inverse singular values cut at `rank_atol`.
fn reciprocal(x: f64, order: u8, cut: f64) -> f64 {
    match order {
        _ if x.abs() < cut || x == 0.0 => 0.0,
        0 => 1.0 / x,
        1 => -1.0 / (x * x),
        2 => 2.0 / (x * x * x),
        _ => unreachable!("the oracle covers orders 0 to 2"),
    }
}

/// `S(x)` at `(i, j)` of a column-major `k × k` block read by `at`.
fn part_of(part: Part, at: &dyn Fn(usize, usize) -> Complex64, i: usize, j: usize) -> Complex64 {
    match part {
        Part::All => at(i, j),
        Part::Hermitian => (at(i, j) + at(j, i).conj()) * 0.5,
        Part::AntiHermitian => (at(i, j) - at(j, i).conj()) * 0.5,
        Part::Adjoint => at(j, i).conj(),
    }
}

/// `S(x) ∘ G(d)` per coupled sector of `x`, `G` from the real diagonal of
/// `d`'s block of that sector.
fn oracle<R, D>(
    x: &TensorMap<R, D>,
    d: &TensorMap<R, D>,
    spec: Spectral,
    tol: FactorizationAdTol,
) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let (xs, ds) = (x.dense_data().unwrap(), d.dense_data().unwrap());
    let epsilon = match tol.policy {
        DegeneracyPolicy::Strict => None,
        DegeneracyPolicy::Broadened { epsilon } => Some(epsilon),
    };
    let bond = blocks(d);
    let mut out = xs.to_vec();
    for (sector, start, rows, cols) in blocks(x) {
        let &(_, d_start, k, _) = bond.iter().find(|b| b.0 == sector).unwrap();
        let at = |i: usize, j: usize| xs[start + i + j * rows].widen_complex();
        let lambda = |i: usize| ds[d_start + i * (k + 1)].widen_complex().re;
        let inside = |i: usize| lambda(i) >= tol.rank_atol;
        for j in 0..cols {
            for i in 0..rows {
                let z = part_of(spec.part, &at, i, j);
                let value = match spec.kernel {
                    _ if spec.ranked && !(inside(i) && inside(j)) => Complex64::ZERO,
                    Kernel::DiagRe if i == j => Complex64::new(z.re, 0.0),
                    Kernel::DiagRe => Complex64::ZERO,
                    Kernel::Diff if i == j => Complex64::ZERO,
                    Kernel::Diff => z * g(lambda(j) - lambda(i), spec.order, epsilon),
                    Kernel::Sum => z * g(lambda(i) + lambda(j), spec.order, None),
                    Kernel::Col => z * reciprocal(lambda(j), spec.order, 0.0),
                    Kernel::ColValue => match spec.order {
                        0 => z * lambda(j),
                        1 => z,
                        _ => Complex64::ZERO,
                    },
                    // The complement factors vanish on a block with no
                    // more rows (columns) than the bond.
                    Kernel::RankCol if rows == k => Complex64::ZERO,
                    Kernel::RankRow if cols == k => Complex64::ZERO,
                    Kernel::RankCol | Kernel::InvCol => {
                        z * reciprocal(lambda(j), spec.order, tol.rank_atol)
                    }
                    Kernel::RankRow | Kernel::InvRow => {
                        z * reciprocal(lambda(i), spec.order, tol.rank_atol)
                    }
                    Kernel::RankDiagRe if i == j && inside(i) => Complex64::new(z.re, 0.0),
                    Kernel::BelowRank if inside(i) && inside(j) => z,
                    Kernel::FromRank if inside(i) && !inside(j) => {
                        z * reciprocal(lambda(i), spec.order, 0.0)
                    }
                    Kernel::ToRank if !inside(i) && inside(j) => {
                        z * reciprocal(lambda(j), spec.order, 0.0)
                    }
                    Kernel::BelowRank | Kernel::FromRank | Kernel::ToRank | Kernel::RankDiagRe => {
                        Complex64::ZERO
                    }
                    Kernel::DiagPow(_) => unreachable!("the power has its closed forms below"),
                };
                out[start + i + j * rows] = <D as FactorScalar>::from_complex64(value);
            }
        }
    }
    x.with_data(out)
}

/// The tracked op of `x` (and `d`, unless the kernel is `DiagRe`).
fn tracked<R, D>(
    s: &mut AdSession<'_>,
    x: &TensorMap<R, D, Tracked>,
    d: &TensorMap<R, D, Tracked>,
    spec: Spectral,
    tol: FactorizationAdTol,
) -> Result<TensorMap<R, D, Tracked>, Error>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: TensorScalar,
{
    let d = (spec.kernel != Kernel::DiagRe).then_some(d);
    spectral_scale(&mut s.engines(), x, d, spec, "eigh_full", tol)
}

/// Runs `f` as a derivative call does, with the session's log active and a
/// failure read back as the typed error an executor recorded: the checked
/// instances are emitted by derivative rules, which run there.
fn in_derivative_call<T>(
    s: &mut AdSession<'_>,
    f: impl FnOnce(&mut AdSession<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let log = s.state.log();
    let _active = log.activate();
    f(s).map_err(|error| log.take(error))
}

/// A block `x` on `x_legs` copies of the leg (codomain, domain), a
/// spectrum `d` (real diagonal, `values(k)` per sector) on the bond `legs ←
/// legs`, a constant `c` on `x`'s space, and per parameter `t₁`, `t₂` a
/// direction `[δX, δD]`, `δD` dense and scaled by `0.1` to keep the high
/// derivatives of `g` out of the extrapolated central differences.
struct Fixture<R: TypedSectorAdmission, D> {
    x: TensorMap<R, D>,
    d: TensorMap<R, D>,
    c: TensorMap<R, D>,
    dirs: [[TensorMap<R, D>; 2]; 2],
    dim: fn(&R::Sector) -> f64,
}

fn fixture<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    legs: usize,
    values: &dyn Fn(usize) -> Vec<f64>,
    dim: fn(&R::Sector) -> f64,
) -> Fixture<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    fixture_on(engine, leg, legs, (legs, legs), values, dim)
}

fn fixture_on<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    legs: usize,
    (codomain, domain): (usize, usize),
    values: &dyn Fn(usize) -> Vec<f64>,
    dim: fn(&R::Sector) -> f64,
) -> Fixture<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let mut rand = |seed, (codomain, domain): (usize, usize)| {
        TensorMap::<R, D>::rand_with_seed(engine, vec![leg; codomain], vec![leg; domain], seed)
            .unwrap()
    };
    let (on_x, on_bond) = ((codomain, domain), (legs, legs));
    let [x, c, dx1, dx2] =
        [(1, on_x), (3, on_x), (4, on_x), (6, on_x)].map(|(seed, shape)| rand(seed, shape));
    let [d, dd1, dd2] = [2, 5, 7].map(|seed| rand(seed, on_bond));
    let small = D::from_real(0.1);
    Fixture {
        x,
        d: with_diagonal(&d, values),
        c,
        dirs: [
            [dx1, dd1.scale(engine, small).unwrap()],
            [dx2, dd2.scale(engine, small).unwrap()],
        ],
        dim,
    }
}

impl<R, D> Fixture<R, D>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric,
{
    fn operator(&self) -> Operator<'_, R, D> {
        Operator {
            inputs: vec![&self.x, &self.d],
            dirs: self.dirs.iter().map(|dirs| dirs.iter().collect()).collect(),
            c: &self.c,
            dim: self.dim,
        }
    }

    /// The tracked value equals the oracle's.
    fn check_values(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol) {
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let (x, d) = (s.constant(&self.x).unwrap(), s.constant(&self.d).unwrap());
        let f = tracked(s, &x, &d, spec, tol).unwrap();
        let got = s.value(&f).unwrap();
        let want = oracle(&self.x, &self.d, spec, tol);
        let what = format!("{spec:?} {tol:?}");
        assert_slices_close_scaled(
            &what,
            got.dense_data().unwrap(),
            want.dense_data().unwrap(),
            4,
            1.0,
        );
    }

    /// [`Operator::check_derivatives`] against the oracle.
    fn check_derivatives(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol)
    where
        D: AdTangent<AdScalar<D>>,
    {
        self.operator().check_derivatives(
            engine,
            &format!("{spec:?} {tol:?}"),
            &|s, x| tracked(s, &x[0], &x[1], spec, tol),
            &|x| oracle(&x[0], &x[1], spec, tol),
        );
    }

    /// [`Operator::check_transpose`] toward `X` and, unless `G` is constant
    /// in it, toward `D`.
    fn check_transpose(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol) {
        let constant = matches!(
            spec.kernel,
            Kernel::DiagRe | Kernel::BelowRank | Kernel::RankDiagRe
        );
        self.operator().check_transpose(
            engine,
            &format!("{spec:?}"),
            if constant { 1 } else { 2 },
            &|s, x| tracked(s, &x[0], &x[1], spec, tol),
        );
    }
}

/// Every kernel, order `0..=2` and part (`DiagRe` and `Col` take all of
/// `X`).
fn all_specs() -> Vec<Spectral> {
    let parts = [Part::All, Part::Hermitian, Part::AntiHermitian];
    let mut specs = vec![spec(Kernel::DiagRe, 0, Part::All)];
    specs.extend((0..=2).map(|order| spec(Kernel::Col, order, Part::All)));
    for part in parts {
        for order in 0..=2 {
            specs.push(spec(Kernel::Diff, order, part));
            specs.push(spec(Kernel::Sum, order, part));
        }
    }
    specs
}

fn check_all<R, D>(engine: &mut CpuEngine, f: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric + AdTangent<AdScalar<D>>,
{
    for spec in all_specs() {
        for tol in [STRICT, wide()] {
            f.check_values(engine, spec, tol);
        }
    }
    // The family's closure: orders 0 to 2, so second derivatives run the
    // kernels up to order 4; the gap factor in every part.
    let derived = [
        (spec(Kernel::Diff, 0, Part::AntiHermitian), true),
        (spec(Kernel::Diff, 1, Part::Hermitian), true),
        (spec(Kernel::Diff, 2, Part::All), true),
        (spec(Kernel::Sum, 0, Part::Hermitian), false),
        (spec(Kernel::Sum, 1, Part::AntiHermitian), false),
        (spec(Kernel::Col, 0, Part::All), false),
        (spec(Kernel::Col, 1, Part::All), false),
        (spec(Kernel::DiagRe, 0, Part::All), false),
    ];
    for (spec, both) in derived {
        let tols: &[FactorizationAdTol] = if both {
            &[STRICT, wide()][..]
        } else {
            &[STRICT][..]
        };
        for &tol in tols {
            f.check_derivatives(engine, spec, tol);
            f.check_transpose(engine, spec, tol);
        }
    }
    // The gap factor eigh's pullback emits, at an `ε` far below every
    // squared gap: an odd-order diagonal `g'(0) = 1/ε` would leave its
    // transpose toward `D` with rounding amplified by `1/ε`.
    let gap = spec(Kernel::Diff, 0, Part::AntiHermitian);
    f.check_transpose(engine, gap, broadened(1e-12));
}

/// Values and derivatives of every order on U(1), SU(2) (a dropped `dim(c)`
/// shows as a wrong weight) and fℤ₂ ⊠ U(1), real and complex, with
/// multi-dimensional blocks, equal spectra across sectors, and on SU(2) a
/// two-leg endomorphism whose coupled blocks stack several fusion trees.
#[test]
fn spectral_scale_against_oracle() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let values: &dyn Fn(usize) -> Vec<f64> = &descending;
    let f = fixture::<_, f64>(engine, &u1, 1, values, |_| 1.0);
    check_all(engine, &f);
    let f = fixture::<_, Complex64>(engine, &u1, 1, values, |_| 1.0);
    check_all(engine, &f);
    let f = fixture::<_, f64>(engine, &su2, 1, values, su2_dim);
    check_all(engine, &f);
    let f = fixture::<_, Complex64>(engine, &su2, 1, values, su2_dim);
    check_all(engine, &f);
    let f = fixture::<_, Complex64>(engine, &su2, 2, values, su2_dim);
    check_all(engine, &f);
    let f = fixture::<_, f64>(engine, &fermion, 1, values, |_| 1.0);
    check_all(engine, &f);
    let f = fixture::<_, Complex64>(engine, &fermion, 1, values, |_| 1.0);
    check_all(engine, &f);
}

/// The tolerances of the rank kernels' checks: `rank_atol` far above
/// rounding, so a value past the rank stays past it under the central
/// differences' steps.
const RANKED: FactorizationAdTol = FactorizationAdTol {
    rank_atol: 0.3,
    ..STRICT
};

/// [`descending`] with the smallest value of every sector of order at least
/// 2 set to `0.1`, below [`RANKED`]'s `rank_atol`: past the rank.
fn ranked_spectrum(k: usize) -> Vec<f64> {
    descending_with_last(k, 0.1)
}

/// `spec` masked to the rank.
fn ranked(kernel: Kernel, order: u8, part: Part) -> Spectral {
    Spectral {
        ranked: true,
        ..spec(kernel, order, part)
    }
}

/// Values, derivatives (first and second, both modes) and the dot-product
/// test of each of `specs` under `tol`.
fn check_specs<R, D>(
    engine: &mut CpuEngine,
    f: &Fixture<R, D>,
    specs: &[Spectral],
    tol: FactorizationAdTol,
) where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric + AdTangent<AdScalar<D>>,
{
    for &spec in specs {
        f.check_values(engine, spec, tol);
        f.check_derivatives(engine, spec, tol);
        f.check_transpose(engine, spec, tol);
    }
}

/// The SVD's kernels on a spectrum with a value past the rank in every
/// sector of order at least 2: the rank masks and the scaled blocks across
/// the rank and the kernels masked to the rank on blocks of the bond, and
/// the column (row) factors on blocks
/// whose columns (rows) are the bond's, `U`'s shape `V ⊗ V ← V` (`Vᴴ`'s `V
/// ← V ⊗ V`), and on the bond itself, where the complement factors vanish
/// and the inverse singular values do not; on U(1), SU(2) and fℤ₂ ⊠ U(1),
/// real and complex.
#[test]
fn spectral_scale_rank_kernels() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let square = [
        spec(Kernel::BelowRank, 0, Part::All),
        spec(Kernel::FromRank, 0, Part::All),
        spec(Kernel::FromRank, 1, Part::All),
        spec(Kernel::ToRank, 0, Part::All),
        spec(Kernel::ToRank, 1, Part::All),
        spec(Kernel::FromRank, 0, Part::Adjoint),
        spec(Kernel::FromRank, 1, Part::Adjoint),
        spec(Kernel::ToRank, 0, Part::Adjoint),
        spec(Kernel::ToRank, 1, Part::Adjoint),
        spec(Kernel::RankCol, 0, Part::All),
        spec(Kernel::RankRow, 0, Part::All),
        spec(Kernel::InvCol, 0, Part::All),
        spec(Kernel::InvRow, 0, Part::All),
        spec(Kernel::RankDiagRe, 0, Part::All),
        ranked(Kernel::Diff, 0, Part::AntiHermitian),
        ranked(Kernel::Diff, 1, Part::Hermitian),
        ranked(Kernel::Sum, 0, Part::AntiHermitian),
        ranked(Kernel::InvCol, 0, Part::All),
        ranked(Kernel::InvRow, 1, Part::All),
    ];
    let cols = [
        spec(Kernel::Col, 0, Part::All),
        spec(Kernel::Col, 1, Part::All),
        spec(Kernel::ColValue, 0, Part::All),
        spec(Kernel::ColValue, 1, Part::All),
        spec(Kernel::RankCol, 0, Part::All),
        spec(Kernel::RankCol, 1, Part::All),
        spec(Kernel::InvCol, 0, Part::All),
        spec(Kernel::InvCol, 1, Part::All),
    ];
    let rows = [
        spec(Kernel::RankRow, 0, Part::All),
        spec(Kernel::RankRow, 1, Part::All),
        spec(Kernel::InvRow, 0, Part::All),
        spec(Kernel::InvRow, 1, Part::All),
    ];
    macro_rules! run {
        ($leg:expr, $dim:expr, $($scalar:ty),*) => {$(
            for (shape, specs) in [((1, 1), &square[..]), ((2, 1), &cols[..]), ((1, 2), &rows[..])] {
                let f = fixture_on::<_, $scalar>(engine, $leg, 1, shape, &ranked_spectrum, $dim);
                check_specs(engine, &f, specs, RANKED);
            }
        )*};
    }
    run!(&u1, |_| 1.0, f64, Complex64);
    run!(&su2, su2_dim, f64, Complex64);
    run!(&fermion, |_| 1.0, f64, Complex64);
}

/// Negative controls of the oracles above. A rule toward `D` that kept the
/// kernel's order (`C(X) ∘ g⁽ᵏ⁾` instead of `g⁽ᵏ⁺¹⁾`) fails the central
/// difference that the tracked `jvp` passes, and the hand-built correct
/// order passes it; a transpose toward `X` that kept the part `S` instead
/// of exchanging it for an antisymmetric kernel fails the dot-product test
/// that the tracked `vjp` passes.
#[test]
fn spectral_scale_negative_controls() {
    let engine = &mut CpuEngine::serial();
    let f = fixture::<_, Complex64>(engine, &su2_leg_2_2_1(), 1, &descending, su2_dim);
    let terms = f.x.dense_data().unwrap().len();
    let gap = spec(Kernel::Diff, 0, Part::Hermitian);
    let [dx, dd] = &f.dirs[0];
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (x, d) = (s.variable(&f.x).unwrap(), s.variable(&f.d).unwrap());
    let y = tracked(s, &x, &d, gap, STRICT).unwrap();
    let along_d = s.jvp(&y, &d, dd).unwrap();
    let along_x = s.jvp(&y, &x, dx).unwrap();
    let back_x = s.vjp(&y, &x, &f.c).unwrap();
    let along_d = s.value(&along_d).unwrap();
    let along_x = s.value(&along_x).unwrap();
    let back_x = s.value(&back_x).unwrap();

    let central = richardson(|h| {
        let d =
            f.d.axpby(engine, Complex64::ONE, dd, Complex64::new(h, 0.0))
                .unwrap();
        tk_inner(&f.c, &oracle(&f.x, &d, gap, STRICT), &su2_dim)
    })
    .re;
    let got = tk_inner(&f.c, &along_d, &su2_dim).re;
    assert_close_scaled("jvp toward D", got, central, terms, 2.0 / STEP);
    // `S̃(X δΛ − δΛ X) ∘ g⁽ᵐ⁾`, `S̃` the exchanged part, at order `m`.
    let lambda = oracle(dd, &f.d, spec(Kernel::DiagRe, 0, Part::All), STRICT);
    let (x_lambda, lambda_x) = (
        f.x.compose(engine, &lambda).unwrap(),
        lambda.compose(engine, &f.x).unwrap(),
    );
    let commutator = x_lambda
        .axpby(engine, Complex64::ONE, &lambda_x, -Complex64::ONE)
        .unwrap();
    let term = |order| {
        let y = oracle(
            &commutator,
            &f.d,
            spec(Kernel::Diff, order, Part::AntiHermitian),
            STRICT,
        );
        tk_inner(&f.c, &y, &su2_dim).re
    };
    assert_close_scaled("next order", term(1), central, terms, 2.0 / STEP);
    let kept = term(0);
    assert!(
        (kept - central).abs() > 1e-3 * central.abs(),
        "the same-order rule {kept} passed the central difference {central}"
    );

    let jvp_side = tk_inner(&f.c, &along_x, &su2_dim).re;
    let vjp_side = tk_inner(&back_x, dx, &su2_dim).re;
    assert_close_scaled("vjp toward X", vjp_side, jvp_side, terms, 4.0);
    let unexchanged = tk_inner(&oracle(&f.c, &f.d, gap, STRICT), dx, &su2_dim).re;
    assert!(
        (unexchanged - jvp_side).abs() > 1e-3 * jvp_side.abs(),
        "the unexchanged transpose {unexchanged} passed the dot-product test {jvp_side}"
    );
}

/// [`descending`] with the two largest values of every sector of order at
/// least 2 made equal: one degenerate pair per such sector.
fn one_pair(k: usize) -> Vec<f64> {
    let mut values = descending(k);
    if k > 1 {
        values[1] = values[0];
    }
    values
}

/// The largest `|S(x)_ij|` on pairs with `|λ_j − λ_i| < degeneracy_atol`
/// per sector, written out from the blocks, for the sectors over
/// `gauge_atol`; the diagonal counts only for a cotangent (`phase`), where
/// it is the phase gauge.
fn over<R, D>(
    x: &TensorMap<R, D>,
    d: &TensorMap<R, D>,
    part: Part,
    phase: bool,
) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let (xs, ds) = (x.dense_data().unwrap(), d.dense_data().unwrap());
    let mut over = Vec::new();
    for (sector, start, k, _) in blocks(x) {
        let at = |i: usize, j: usize| xs[start + i + j * k].widen_complex();
        let lambda = |i: usize| ds[start + i * (k + 1)].widen_complex().re;
        let mut residual: f64 = 0.0;
        for j in 0..k {
            for i in 0..k {
                if (lambda(j) - lambda(i)).abs() < STRICT.degeneracy_atol && (phase || i != j) {
                    residual = residual.max(part_of(part, &at, i, j).norm());
                }
            }
        }
        if residual > STRICT.gauge_atol {
            over.push((sector, residual));
        }
    }
    over
}

/// The checked gap factor on a spectrum with degenerate pairs. As a
/// cotangent: `Strict` refuses the first sector over `gauge_atol` with its
/// residual, `Broadened` cautions every such sector. As a tangent: both
/// policies caution every such sector (`ε = 0` under `Strict`) and return
/// the policy's values. Unchecked, nothing is reported. Outside a
/// derivative call a checked op does not run.
fn check_policies<R, D>(engine: &mut CpuEngine, f: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric,
{
    let terms = f.x.dense_data().unwrap().len();
    let cotangent = Spectral {
        check: Check::Cotangent,
        ..spec(Kernel::Diff, 0, Part::AntiHermitian)
    };
    let tangent = Spectral {
        check: Check::Tangent,
        ..spec(Kernel::Diff, 0, Part::All)
    };
    let epsilon = 1e-12;
    let run = |engine: &mut CpuEngine, spec, tol, active| run_checked(engine, f, spec, tol, active);
    // A cotangent sector of order 1 has only its phase, and no gap.
    let check_cautions =
        |cautions: &[Caution], over: &[(crate::sector::SectorId, f64)], epsilon, phase: bool| {
            assert_eq!(cautions.len(), over.len(), "{cautions:?}");
            for (caution, &(sector, residual)) in cautions.iter().zip(over) {
                assert_eq!(
                    (caution.operation, caution.sector, caution.epsilon),
                    ("eigh_full", sector, epsilon)
                );
                assert!(
                    caution.smallest_gap < STRICT.degeneracy_atol
                        || (phase && caution.smallest_gap.is_infinite()),
                    "{caution:?}"
                );
                assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
            }
        };

    let refusing = over(&f.x, &f.d, Part::AntiHermitian, true);
    assert!(!refusing.is_empty(), "no sector is gauge-dependent");
    let refused = run(engine, cotangent, STRICT, true).unwrap_err();
    let Error::GaugeDependentCotangent {
        operation,
        sector,
        magnitude,
    } = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!((operation, sector), ("eigh_full", refusing[0].0));
    assert_close_scaled("magnitude", magnitude, refusing[0].1, terms, 1.0);
    let (_, cautions) = run(engine, cotangent, broadened(epsilon), true).unwrap();
    check_cautions(&cautions, &refusing, epsilon, true);

    let tangent_over = over(&f.x, &f.d, Part::All, false);
    assert!(!tangent_over.is_empty(), "no sector is degenerate");
    for (tol, epsilon) in [(STRICT, 0.0), (broadened(epsilon), epsilon)] {
        let (y, cautions) = run(engine, tangent, tol, true).unwrap();
        check_cautions(&cautions, &tangent_over, epsilon, false);
        let want = oracle(&f.x, &f.d, tangent, tol);
        assert_slices_close_scaled(
            "tangent",
            y.dense_data().unwrap(),
            want.dense_data().unwrap(),
            4,
            1.0,
        );
    }

    let unchecked = spec(Kernel::Diff, 0, Part::AntiHermitian);
    let (_, cautions) = run(engine, unchecked, STRICT, false).unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");

    let outside = run(engine, cotangent, STRICT, false).unwrap_err();
    assert!(
        matches!(&outside, Error::Autodiff(reason) if reason.contains("runs only inside")),
        "{outside:?}"
    );
}

/// `spec` of `f` recorded in a session, inside a derivative call when
/// `active`: the value and the session's cautions, or the typed error.
fn run_checked<R, D>(
    engine: &mut CpuEngine,
    f: &Fixture<R, D>,
    spec: Spectral,
    tol: FactorizationAdTol,
    active: bool,
) -> Result<(TensorMap<R, D>, Vec<Caution>), Error>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let (x, d) = (s.constant(&f.x).unwrap(), s.constant(&f.d).unwrap());
    let y = if active {
        in_derivative_call(s, |s| tracked(s, &x, &d, spec, tol))
    } else {
        tracked(s, &x, &d, spec, tol)
    };
    y.and_then(|y| s.value(&y)).map(|y| (y, s.cautions()))
}

#[test]
fn spectral_scale_degeneracy_policy() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2) = (u1_leg_2_3_2(), su2_leg_2_2_1());
    let f = fixture::<_, f64>(engine, &u1, 1, &one_pair, |_| 1.0);
    check_policies(engine, &f);
    let f = fixture::<_, Complex64>(engine, &su2, 1, &one_pair, su2_dim);
    check_policies(engine, &f);
}

/// A tangent on a nondegenerate spectrum inside the rank is cautioned under
/// neither policy, by the gap factor or the rank mask: its diagonal `K_ii`
/// is the value's tangent, not a gauge direction, so neither a sector of
/// order 1 nor any other has a residual.
#[test]
fn spectral_scale_tangent_nondegenerate_quiet() {
    let engine = &mut CpuEngine::serial();
    let f = fixture::<_, f64>(engine, &u1_leg_2_3_2(), 1, &descending, |_| 1.0);
    let g = fixture::<_, Complex64>(engine, &su2_leg_2_2_1(), 1, &descending, su2_dim);
    for kernel in [Kernel::Diff, Kernel::BelowRank] {
        let tangent = Spectral {
            check: Check::Tangent,
            ..spec(kernel, 0, Part::All)
        };
        for tol in [STRICT, broadened(1e-12)] {
            let (_, cautions) = run_checked(engine, &f, tangent, tol, true).unwrap();
            assert!(cautions.is_empty(), "{cautions:?}");
            let (_, cautions) = run_checked(engine, &g, tangent, tol, true).unwrap();
            assert!(cautions.is_empty(), "{cautions:?}");
        }
    }
}

/// The rank mask checked as the SVD's tangent `K`: on a spectrum with a
/// degenerate pair in one sector and a value past the rank in another, both policies caution every
/// sector whose largest entry past the rank, or Hermitian part on a
/// degenerate pair inside it, exceeds `gauge_atol` (written out here from
/// the blocks), with the smallest gap inside the rank and the policy's `ε`,
/// and the values are the plain mask's. The largest entry past the rank is
/// in a mixed block, `K_02`, inside the rank on one side only.
#[test]
fn spectral_scale_rank_tangent_cautioned() {
    let engine = &mut CpuEngine::serial();
    // Order 2: a degenerate pair; order 3: a value past the rank.
    let values = |k: usize| {
        let mut values = descending(k);
        match k {
            2 => values[1] = values[0],
            3 => values[2] = 0.1,
            _ => {}
        }
        values
    };
    let mut f = fixture::<_, Complex64>(engine, &u1_leg_2_3_2(), 1, &values, |_| 1.0);
    let mut mixed = f.x.dense_data().unwrap().to_vec();
    let &(_, start, k, _) = blocks(&f.x).iter().find(|b| b.2 == 3).unwrap();
    mixed[start + 2 * k] = Complex64::new(10.0, 0.0);
    f.x = f.x.with_data(mixed);
    let terms = f.x.dense_data().unwrap().len();
    let (xs, ds) = (f.x.dense_data().unwrap(), f.d.dense_data().unwrap());
    let mut want = Vec::new();
    for (sector, start, k, _) in blocks(&f.x) {
        let at = |i: usize, j: usize| xs[start + i + j * k].widen_complex();
        let lambda = |i: usize| ds[start + i * (k + 1)].widen_complex().re;
        let inside = |i: usize| lambda(i) >= RANKED.rank_atol;
        let (mut residual, mut gap) = (0.0_f64, f64::INFINITY);
        for j in 0..k {
            for i in 0..k {
                if !(inside(i) && inside(j)) {
                    residual = residual.max(at(i, j).norm());
                } else if i != j {
                    let distance = (lambda(j) - lambda(i)).abs();
                    gap = gap.min(distance);
                    if distance < RANKED.degeneracy_atol {
                        residual = residual.max(part_of(Part::Hermitian, &at, i, j).norm());
                    }
                }
            }
        }
        if residual > RANKED.gauge_atol {
            want.push((sector, residual, gap));
        }
    }
    assert!(want.iter().any(|w| w.2 < RANKED.degeneracy_atol));
    assert!(want.iter().any(|w| w.2 > RANKED.degeneracy_atol));
    let tangent = Spectral {
        check: Check::Tangent,
        ..spec(Kernel::BelowRank, 0, Part::All)
    };
    let broadened = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: 1e-12 },
        ..RANKED
    };
    for (tol, epsilon) in [(RANKED, 0.0), (broadened, 1e-12)] {
        let (y, cautions) = run_checked(engine, &f, tangent, tol, true).unwrap();
        assert_eq!(cautions.len(), want.len(), "{cautions:?}");
        for (caution, &(sector, residual, gap)) in cautions.iter().zip(&want) {
            assert_eq!(
                (caution.operation, caution.sector, caution.epsilon),
                ("eigh_full", sector, epsilon)
            );
            assert_eq!(caution.smallest_gap, gap);
            assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
        }
        let plain = oracle(&f.x, &f.d, tangent, tol);
        assert_eq!(y.dense_data().unwrap(), plain.dense_data().unwrap());
    }
}

/// The inverse singular values and the diagonal inside the rank checked as
/// a cotangent's gauge-dependent part, on a spectrum with a value past the
/// rank: the entries each kernel zeroes there (a column for `InvCol` on
/// `U`'s shape, a row for `InvRow` on `Vᴴ`'s, the complex modulus of the
/// diagonal for `RankDiagRe` on the bond), written out here from the
/// blocks. `Strict` refuses the first sector over `gauge_atol` with its
/// largest such entry; `Broadened` cautions every such sector with it and
/// returns the plain kernel's values.
#[test]
fn spectral_scale_rank_cotangent_checked() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    for (kernel, shape) in [
        (Kernel::InvCol, (2, 1)),
        (Kernel::InvRow, (1, 2)),
        (Kernel::RankDiagRe, (1, 1)),
    ] {
        let f = fixture_on::<_, Complex64>(engine, &leg, 1, shape, &ranked_spectrum, su2_dim);
        let terms = f.x.dense_data().unwrap().len();
        let (xs, ds) = (f.x.dense_data().unwrap(), f.d.dense_data().unwrap());
        let bond = blocks(&f.d);
        let mut want = Vec::new();
        for (sector, start, rows, cols) in blocks(&f.x) {
            let &(_, d_start, k, _) = bond.iter().find(|b| b.0 == sector).unwrap();
            let past = |i: usize| ds[d_start + i * (k + 1)].re < RANKED.rank_atol;
            let mut residual = 0.0_f64;
            for j in 0..cols {
                for i in 0..rows {
                    let dropped = match kernel {
                        Kernel::InvCol => past(j),
                        Kernel::InvRow => past(i),
                        _ => i == j && past(i),
                    };
                    if dropped {
                        residual = residual.max(xs[start + i + j * rows].norm());
                    }
                }
            }
            if residual > RANKED.gauge_atol {
                want.push((sector, residual));
            }
        }
        assert!(!want.is_empty(), "{kernel:?}: no entry past the rank");
        let checked = Spectral {
            check: Check::Cotangent,
            ..spec(kernel, 0, Part::All)
        };
        let refused = run_checked(engine, &f, checked, RANKED, true).unwrap_err();
        let Error::GaugeDependentCotangent {
            operation: "eigh_full",
            sector,
            magnitude,
        } = refused
        else {
            panic!("{refused:?}");
        };
        assert_eq!(sector, want[0].0, "{kernel:?}");
        assert_close_scaled("magnitude", magnitude, want[0].1, terms, 1.0);
        let broadened = FactorizationAdTol {
            policy: DegeneracyPolicy::Broadened { epsilon: 1e-12 },
            ..RANKED
        };
        let (y, cautions) = run_checked(engine, &f, checked, broadened, true).unwrap();
        assert_eq!(cautions.len(), want.len(), "{kernel:?} {cautions:?}");
        for (caution, &(sector, residual)) in cautions.iter().zip(&want) {
            assert_eq!(caution.sector, sector);
            assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
        }
        let plain = oracle(&f.x, &f.d, checked, broadened);
        assert_eq!(y.dense_data().unwrap(), plain.dense_data().unwrap());
    }
}

/// The sum `terms` over the first blocks of `[X, C, δX₂]` in one op: its
/// value is the sum of the oracle over the terms, each on its weighted
/// blocks; its tangent toward each block and `D` matches the central
/// difference of that sum; its transpose toward each passes the dot-product
/// test; and its second derivatives along all of them at once, in every
/// mode, match the central differences.
fn check_sum<R, D>(engine: &mut CpuEngine, f: &Fixture<R, D>, what: &str, terms: &[Term])
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric + AdTangent<AdScalar<D>>,
{
    let operands = terms.iter().flat_map(|term| &term.operands);
    let read = 1 + operands.map(|&(input, _)| input).max().unwrap();
    let one = D::from_real(1.0);
    let oracle_sum = |inputs: &[TensorMap<R, D>]| {
        let engine = &mut CpuEngine::serial();
        let (d, xs) = inputs.split_last().unwrap();
        let mut total = xs[0].scale(engine, D::from_real(0.0)).unwrap();
        for term in terms {
            let mut combined = xs[0].scale(engine, D::from_real(0.0)).unwrap();
            for &(input, c) in &term.operands {
                combined = combined
                    .axpby(engine, one, &xs[input], D::from_real(c))
                    .unwrap();
            }
            let value = oracle(&combined, d, term.spec, RANKED);
            total = total.axpby(engine, one, &value, one).unwrap();
        }
        total
    };
    let tracked_sum = |s: &mut AdSession<'_>, inputs: &[TensorMap<R, D, Tracked>]| {
        let (d, xs) = inputs.split_last().unwrap();
        let xs: Vec<_> = xs.iter().collect();
        spectral_sum(
            &mut s.engines(),
            &xs,
            d,
            terms.to_vec(),
            "svd_compact",
            RANKED,
        )
    };
    let [[dx1, dd1], [dx2, dd2]] = &f.dirs;
    let (blocks, along) = ([&f.x, &f.c, dx2], [dx1, dx2, &f.x]);
    let mut inputs = blocks[..read].to_vec();
    inputs.push(&f.d);
    let dirs = [dd1, dd2].map(|dd| along[..read].iter().copied().chain([dd]).collect());
    let operator = Operator {
        inputs,
        dirs: dirs.into(),
        c: &f.c,
        dim: f.dim,
    };
    let terms_len = f.x.dense_data().unwrap().len();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    let variables: Vec<_> = operator
        .inputs
        .iter()
        .map(|input| s.variable(input).unwrap())
        .collect();
    let y = tracked_sum(s, &variables).unwrap();
    let tangents: Vec<_> = variables
        .iter()
        .zip(&operator.dirs[0])
        .map(|(v, &dir)| s.jvp(&y, v, dir).unwrap())
        .collect();
    let value = s.value(&y).unwrap();
    let tangents: Vec<_> = tangents.iter().map(|t| s.value(t).unwrap()).collect();
    let start: Vec<_> = operator.inputs.iter().map(|&input| input.clone()).collect();
    assert_slices_close_scaled(
        what,
        value.dense_data().unwrap(),
        oracle_sum(&start).dense_data().unwrap(),
        4,
        1.0,
    );
    for (input, tangent) in tangents.iter().enumerate() {
        let central = richardson(|h| {
            let mut moved = start.clone();
            moved[input] = moved[input]
                .axpby(engine, one, operator.dirs[0][input], D::from_real(h))
                .unwrap();
            tk_inner(&f.c, &oracle_sum(&moved), &f.dim)
        })
        .re;
        let got = tk_inner(&f.c, tangent, &f.dim).re;
        let what = format!("{what} jvp {input}");
        assert_close_scaled(&what, got, central, terms_len, 2.0 / STEP);
    }
    operator.check_transpose(engine, what, read + 1, &tracked_sum);
    operator.check_derivatives(engine, what, &tracked_sum, &oracle_sum);
}

/// The sums the SVD's rules emit, on a spectrum with a value past the rank:
/// the pullback's middle factor with its `diag(Re ΔS)` term, and the two of
/// the pushforward, `H + A + L − Lᴴ` and `H − A − N + Nᴴ − i diag(φ)`, which
/// read one block and its adjoint with opposite weights. Real and complex,
/// U(1) and SU(2).
#[test]
fn spectral_sum_against_oracle() {
    let term = |spec, operands: &[(usize, f64)]| Term {
        spec,
        operands: operands.to_vec(),
    };
    let skew = Part::AntiHermitian;
    let sums = [
        (
            "pullback",
            vec![
                term(ranked(Kernel::Diff, 0, skew), &[(0, 1.0), (1, -1.0)]),
                term(ranked(Kernel::Sum, 0, skew), &[(0, 1.0), (1, 1.0)]),
                term(ranked(Kernel::InvCol, 0, Part::All), &[(0, -1.0)]),
                term(ranked(Kernel::InvRow, 0, Part::All), &[(1, -1.0)]),
                // The in-rank real diagonal of a generic block.
                term(spec(Kernel::RankDiagRe, 0, Part::All), &[(1, 0.5)]),
            ],
        ),
        (
            "pushforward of U",
            vec![
                term(spec(Kernel::Diff, 0, Part::Hermitian), &[(0, 1.0)]),
                term(spec(Kernel::Sum, 0, skew), &[(0, 1.0)]),
                term(spec(Kernel::ToRank, 0, Part::All), &[(1, 1.0)]),
                term(spec(Kernel::FromRank, 0, Part::Adjoint), &[(1, -1.0)]),
            ],
        ),
        (
            "pushforward of Vᴴ",
            vec![
                term(spec(Kernel::Diff, 0, Part::Hermitian), &[(0, 1.0)]),
                term(spec(Kernel::Sum, 0, skew), &[(0, -1.0)]),
                term(spec(Kernel::FromRank, 0, Part::All), &[(1, -1.0)]),
                term(spec(Kernel::ToRank, 0, Part::Adjoint), &[(1, 1.0)]),
                term(spec(Kernel::BelowRank, 0, Part::All), &[(2, -1.0)]),
            ],
        ),
    ];
    let engine = &mut CpuEngine::serial();
    let real = fixture::<_, f64>(engine, &u1_leg_2_3_2(), 1, &ranked_spectrum, |_| 1.0);
    let complex = fixture::<_, Complex64>(engine, &su2_leg_2_2_1(), 1, &ranked_spectrum, su2_dim);
    for (what, terms) in &sums {
        check_sum(engine, &real, what, terms);
        check_sum(engine, &complex, what, terms);
    }
}

/// A sum runs only the terms its emitter builds; any other is refused as an
/// internal error rather than computed by a pass that does not handle it: a
/// tangent check, a cotangent check off the gap factor, a complement factor,
/// no block, a block read twice or with weight zero, the adjoint part off
/// the blocks across the rank, and a rank mask on the diagonal kernel.
#[test]
fn spectral_sum_other_terms_refused() {
    let engine = &mut CpuEngine::serial();
    let f = fixture::<_, f64>(engine, &u1_leg_2_3_2(), 1, &ranked_spectrum, |_| 1.0);
    let checked = |kernel, check| Spectral {
        check,
        ..spec(kernel, 0, Part::All)
    };
    let refused = [
        (checked(Kernel::Diff, Check::Tangent), vec![(0, 1.0)]),
        (checked(Kernel::InvCol, Check::Cotangent), vec![(0, 1.0)]),
        (spec(Kernel::RankCol, 0, Part::All), vec![(0, 1.0)]),
        (spec(Kernel::Sum, 0, Part::All), vec![]),
        (spec(Kernel::Sum, 0, Part::All), vec![(0, 1.0), (0, 1.0)]),
        (spec(Kernel::Sum, 0, Part::All), vec![(0, 0.0)]),
        (spec(Kernel::Sum, 0, Part::Adjoint), vec![(0, 1.0)]),
        (ranked(Kernel::RankDiagRe, 0, Part::All), vec![(0, 1.0)]),
    ];
    for (spec, operands) in refused {
        let ad = AdRuntime::new().unwrap();
        let s = &mut ad.session(engine).unwrap();
        let (x, d) = (s.constant(&f.x).unwrap(), s.constant(&f.d).unwrap());
        let terms = vec![Term { spec, operands }];
        let error =
            spectral_sum(&mut s.engines(), &[&x], &d, terms, "svd_compact", RANKED).unwrap_err();
        assert!(matches!(error, Error::Internal(_)), "{spec:?}: {error:?}");
    }
}

/// `x^p` and its first three derivatives above the cut, typed in.
fn derivs(p: f64, x: f64) -> [f64; 4] {
    let r = x.sqrt();
    if p == 0.5 {
        [r, 0.5 / r, -0.25 / (x * r), 0.375 / (x * x * r)]
    } else if p == -1.0 {
        [
            1.0 / x,
            -1.0 / (x * x),
            2.0 / (x * x * x),
            -6.0 / (x * x * x * x),
        ]
    } else if p == -0.5 {
        [
            1.0 / r,
            -0.5 / (x * r),
            0.75 / (x * x * r),
            -1.875 / (x * x * x * r),
        ]
    } else {
        unreachable!("the oracle covers p = 0.5, -1 and -0.5")
    }
}

/// The powers the oracle covers.
const POWERS: [f64; 3] = [0.5, -1.0, -0.5];

/// A loss of one tracked tensor.
type PowLoss<'a, R, D> = &'a dyn Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar<D>;

/// `dⁿ Re L(x + tδ)/dtⁿ` at `t = 0` under [`STRICT`], `n = 1, 2, 3`, by every
/// composition: `jvp`, `Re⟨grad, δ⟩`; `jvp(jvp)`, `Re⟨jvp(grad), δ⟩`,
/// `Re⟨grad(Re⟨δ, grad⟩), δ⟩`; `jvp(jvp(jvp))`, `Re⟨grad(Re⟨δ,
/// grad(Re⟨δ, grad⟩)⟩), δ⟩`. And the session's cautions.
fn compositions<R, D>(
    engine: &mut CpuEngine,
    x: &TensorMap<R, D>,
    delta: &TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
    loss: PowLoss<'_, R, D>,
) -> ([f64; 7], Vec<Caution>)
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar,
{
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let v = s.variable(x).unwrap();
    let l = loss(s, &v);
    let d1 = s.jvp(&l, &v, delta).unwrap();
    let d2 = s.jvp(&d1, &v, delta).unwrap();
    let d3 = s.jvp(&d2, &v, delta).unwrap();
    let g = s.grad(&l, &v).unwrap();
    let hd = s.jvp(&g, &v, delta).unwrap();
    let along = s.constant(delta).unwrap();
    let projected = along.inner(s, &g).unwrap();
    let g2 = s.grad(&projected, &v).unwrap();
    let projected = along.inner(s, &g2).unwrap();
    let g3 = s.grad(&projected, &v).unwrap();
    let first = s.value(&d1).unwrap().widen_complex().re;
    let second = s.value(&d2).unwrap().widen_complex().re;
    let third = s.value(&d3).unwrap().widen_complex().re;
    let tensors = [
        s.value(&g).unwrap(),
        s.value(&hd).unwrap(),
        s.value(&g2).unwrap(),
        s.value(&g3).unwrap(),
    ];
    let cautions = s.cautions();
    let [g, hd, g2, g3] = tensors.map(|t| tk_inner(&t, delta, &dim).re);
    ([first, g, second, hd, g2, third, g3], cautions)
}

/// The derivative orders of [`compositions`]' entries.
const ORDERS: [usize; 7] = [1, 1, 2, 2, 2, 3, 3];

/// `Re⟨c, y⟩` for `y = d^p` of the tracked `d`.
fn power_loss<'a, R, D>(
    c: &'a TensorMap<R, D>,
    p: f64,
) -> impl Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar<D> + 'a
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar,
{
    move |s, d| {
        let c = s.constant(c).unwrap();
        let y = d.diagonal_pow(s, p).unwrap();
        c.inner(s, &y).unwrap()
    }
}

/// `f(λ, at)` on every diagonal entry of `d`, `λ` its real value there and
/// `at` its payload index, zero elsewhere: a closed form as a tensor on
/// `d`'s space.
fn on_diagonal<R, D>(d: &TensorMap<R, D>, f: &dyn Fn(f64, usize) -> f64) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let ds = d.dense_data().unwrap();
    let mut data = vec![D::zero(); ds.len()];
    for (_, start, k, _) in blocks(d) {
        for i in 0..k {
            let at = start + i * (k + 1);
            data[at] = D::from_real(f(ds[at].widen_complex().re, at));
        }
    }
    d.with_data(data)
}

/// A diagonal `d` with [`descending`] values on `leg ← leg`, a dense
/// constant `c` and a dense direction `δ` there.
fn power_fixture<R, D>(engine: &mut CpuEngine, leg: &GradedSpace<R>) -> [TensorMap<R, D>; 3]
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let [d, c, delta] = [11, 12, 13]
        .map(|seed| TensorMap::<R, D>::rand_with_seed(engine, vec![leg], vec![leg], seed).unwrap());
    [with_diagonal(&d, &descending), c, delta]
}

/// `d^p` is `x^p` on every sector's diagonal, zero elsewhere, on `d`'s
/// space; for `p = 0.5` it is bitwise the untracked `map_diagonal(|x|
/// x.powf(0.5))` of the same values. On U(1) with sectors of different
/// sizes in `f64`, and on SU(2) in `Complex64`.
#[test]
fn diagonal_pow_value() {
    fn check<R, D>(engine: &mut CpuEngine, leg: &GradedSpace<R>)
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + Numeric,
    {
        let [d, c, _] = power_fixture::<R, D>(engine, leg);
        for p in POWERS {
            let ad = AdRuntime::new().unwrap();
            let s = &mut ad.session(engine).unwrap();
            s.set_factorization_tol(STRICT).unwrap();
            let v = s.constant(&d).unwrap();
            let y = v.diagonal_pow(s, p).unwrap();
            let got = s.value(&y).unwrap();
            assert!(got.logical_space().space() == d.logical_space().space());
            let want = on_diagonal(&d, &|x, _| derivs(p, x)[0]);
            let terms = c.dense_data().unwrap().len();
            assert_slices_close_scaled(
                &format!("p = {p}"),
                got.dense_data().unwrap(),
                want.dense_data().unwrap(),
                terms,
                1.0,
            );
        }
    }
    let engine = &mut CpuEngine::serial();
    check::<_, f64>(engine, &u1_leg_2_3_2());
    check::<_, Complex64>(engine, &su2_leg_2_2_1());

    let leg = u1_leg_2_3_2();
    let [d, _, _] = power_fixture::<_, f64>(engine, &leg);
    let spectra = d
        .diagview(engine)
        .unwrap()
        .into_iter()
        .map(|s| (s.sector, s.values));
    let compact = TensorMap::diagonal(engine, &leg, spectra)
        .unwrap()
        .map_diagonal(engine, |x| x.powf(0.5))
        .unwrap();
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let v = s.constant(&d).unwrap();
    let y = v.diagonal_pow(s, 0.5).unwrap();
    let got = s.value(&y).unwrap();
    let values = |spectra: Vec<SectorSpectrum<_, f64>>| -> Vec<f64> {
        spectra.into_iter().flat_map(|s| s.values).collect()
    };
    assert_eq!(
        values(got.diagview(engine).unwrap()),
        values(compact.diagview(engine).unwrap())
    );
}

/// First, second and third derivatives of `Re⟨c, d^p⟩` along a dense `δ`
/// by every composition against `Σ_c dim(c) Σ_i Re(c_ii) g⁽ⁿ⁾(λ_i) δλ_iⁿ`,
/// `δλ_i = Re δ_ii`; `c` and `δ` dense (complex on SU(2)), so a rule
/// reading more than `δ`'s real diagonal fails.
#[test]
fn diagonal_pow_derivatives() {
    fn check<R, D>(engine: &mut CpuEngine, leg: &GradedSpace<R>, dim: fn(&R::Sector) -> f64)
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + Numeric,
    {
        let [d, c, delta] = power_fixture::<R, D>(engine, leg);
        let terms = d.dense_data().unwrap().len();
        let deltas = delta.dense_data().unwrap();
        for p in POWERS {
            let (got, _) = compositions(engine, &d, &delta, dim, &power_loss(&c, p));
            for (what, (got, n)) in got.into_iter().zip(ORDERS).enumerate() {
                let want = on_diagonal(&d, &|x, at| {
                    derivs(p, x)[n] * deltas[at].widen_complex().re.powi(n as i32)
                });
                let want = tk_inner(&c, &want, &dim).re;
                assert_close_scaled(&format!("p = {p}, entry {what}"), got, want, terms, 64.0);
            }
        }
    }
    let engine = &mut CpuEngine::serial();
    check::<_, f64>(engine, &u1_leg_2_3_2(), |_| 1.0);
    check::<_, Complex64>(engine, &su2_leg_2_2_1(), su2_dim);
}

/// The symmetric split of a truncated SVD, `u ∘ √s` and `√s ∘ vh`, rebuilds
/// `u ∘ s ∘ vh` (`√s ∘ √s = s`), so every derivative of `Re⟨c, (u ∘ √s) ∘
/// (√s ∘ vh)⟩` up to the third, by every composition, equals that of `Re⟨c,
/// u ∘ s ∘ vh⟩`; likewise the split pseudo-inverse `(vh† ∘ s^{-1/2}) ∘
/// (s^{-1/2} ∘ u†)` and `vh† ∘ s⁻¹ ∘ u†`; and `s⁻¹ ∘ s` is the identity on
/// the bond, with zero derivatives. On `V ⊗ V ← V ⊗ V`, U(1), `f64`, a rank
/// truncation keeping 20 of 49 values.
#[test]
fn diagonal_pow_through_svd() {
    type T = TensorMap<crate::sector::U1FusionRule, f64, Tracked>;
    let engine = &mut CpuEngine::serial();
    let leg = u1_leg_2_3_2();
    let [x, c, delta] = [21, 22, 23].map(|seed| {
        TensorMap::<_, f64>::rand_with_seed(engine, vec![&leg; 2], vec![&leg; 2], seed).unwrap()
    });
    let (rows, cols) = (codomain_axes(&x), domain_axes(&x));
    let cut = Truncation::rank(20);
    let factors = |s: &mut AdSession<'_>, a: &T| a.svd_trunc(s, &rows, &cols, &cut).unwrap().0;
    let against = |s: &mut AdSession<'_>, y: &T| {
        let c = s.constant(&c).unwrap();
        c.inner(s, y).unwrap()
    };
    let power = |s: &mut AdSession<'_>, d: &T, p| d.diagonal_pow(s, p).unwrap();
    let compose = |s: &mut AdSession<'_>, a: &T, b: &T| a.compose(s, b).unwrap();
    let adjoint = |s: &mut AdSession<'_>, a: &T| a.adjoint(s).unwrap();
    let split: PowLoss<'_, _, f64> = &|s, a| {
        let f = factors(s, a);
        let root = power(s, &f.s, 0.5);
        let (left, right) = (compose(s, &f.u, &root), compose(s, &root, &f.vh));
        let y = compose(s, &left, &right);
        against(s, &y)
    };
    let whole: PowLoss<'_, _, f64> = &|s, a| {
        let f = factors(s, a);
        let us = compose(s, &f.u, &f.s);
        let y = compose(s, &us, &f.vh);
        against(s, &y)
    };
    let split_inverse: PowLoss<'_, _, f64> = &|s, a| {
        let f = factors(s, a);
        let root = power(s, &f.s, -0.5);
        let (v, uh) = (adjoint(s, &f.vh), adjoint(s, &f.u));
        let (left, right) = (compose(s, &v, &root), compose(s, &root, &uh));
        let y = compose(s, &left, &right);
        against(s, &y)
    };
    let whole_inverse: PowLoss<'_, _, f64> = &|s, a| {
        let f = factors(s, a);
        let inverse = power(s, &f.s, -1.0);
        let (v, uh) = (adjoint(s, &f.vh), adjoint(s, &f.u));
        let vs = compose(s, &v, &inverse);
        let y = compose(s, &vs, &uh);
        against(s, &y)
    };
    let terms = x.dense_data().unwrap().len();
    for (what, lhs, rhs) in [
        ("split", split, whole),
        ("split inverse", split_inverse, whole_inverse),
    ] {
        let (got, _) = compositions(engine, &x, &delta, |_| 1.0, lhs);
        let (want, _) = compositions(engine, &x, &delta, |_| 1.0, rhs);
        for (entry, (got, want)) in got.into_iter().zip(want).enumerate() {
            assert_close_scaled(&format!("{what}, entry {entry}"), got, want, terms, 64.0);
        }
    }

    let unit = |s: &mut AdSession<'_>, a: &T| {
        let f = factors(s, a);
        let inverse = power(s, &f.s, -1.0);
        compose(s, &inverse, &f.s)
    };
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine).unwrap();
    s.set_factorization_tol(STRICT).unwrap();
    let a = s.constant(&x).unwrap();
    let y = unit(s, &a);
    let value = s.value(&y).unwrap();
    let identity = on_diagonal(&value, &|_, _| 1.0);
    let bond = value.dense_data().unwrap().len();
    assert_slices_close_scaled(
        "s⁻¹ ∘ s",
        value.dense_data().unwrap(),
        identity.dense_data().unwrap(),
        bond,
        1.0,
    );
    let (got, _) = compositions(engine, &x, &delta, |_| 1.0, &|s, a| {
        let y = unit(s, a);
        against_c(s, &y)
    });
    for (entry, got) in got.into_iter().enumerate() {
        assert_close_scaled(&format!("s⁻¹ ∘ s, entry {entry}"), got, 0.0, terms, 64.0);
    }
}

/// `f` in a new session under `tol` (none when absent): its result and the
/// session's cautions.
fn in_session<T>(
    engine: &mut CpuEngine,
    tol: Option<FactorizationAdTol>,
    f: impl FnOnce(&mut AdSession<'_>) -> Result<T, Error>,
) -> Result<(T, Vec<Caution>), Error> {
    let ad = AdRuntime::new().unwrap();
    let s = &mut ad.session(engine)?;
    if let Some(tol) = tol {
        s.set_factorization_tol(tol)?;
    }
    let t = f(s)?;
    Ok((t, s.cautions()))
}

/// A dense `V ← V`, `V` one sector of dimension 2.
fn two_by_two<D: FactorizationScalar>(
    engine: &mut CpuEngine,
    seed: u64,
) -> TensorMap<crate::sector::U1FusionRule, D> {
    let leg = crate::legs::u1_leg(&[(0, 2)]);
    TensorMap::rand_with_seed(engine, vec![&leg], vec![&leg], seed).unwrap()
}

/// `values` on the diagonal of `t`'s one sector, zero elsewhere.
fn diag<R: TypedSectorAdmission, D: TensorScalar>(
    t: &TensorMap<R, D>,
    values: [f64; 2],
) -> TensorMap<R, D> {
    with_diagonal(t, &move |_| values.to_vec())
}

/// The `σ = 0` boundary at `λ = (2, 0)` under [`STRICT`]: the value is
/// `(2^p, 0)` (`√` exact below `rank_atol` too); a tangent `δλ = (1, 1)`
/// is `(p 2^(p−1), 0)` and cautions once with the dropped `1`, `δλ = (1,
/// 0)` does not; a cotangent `c_ii = (1, 1)` is refused under `Strict` and
/// cautioned under `Broadened`, `c_ii = (1, 0)` is neither. The silent
/// rows carry an imaginary `i` on the cut entry, which the power never
/// reads, so it is not a residual either (`|Re X_ii|`). A non-negative
/// integer power is never cut: `p = 2` at `λ = 0` has value and first
/// derivative zero, second derivative `2 δλ²`, and no caution.
#[test]
fn diagonal_pow_zero_value() {
    let engine = &mut CpuEngine::serial();
    let t = two_by_two::<Complex64>(engine, 31);
    let d = diag(&t, [2.0, 0.0]);
    let sector = blocks(&d)[0].0;
    let caution = |epsilon| Caution {
        operation: "diagonal_pow",
        sector,
        smallest_gap: f64::INFINITY,
        epsilon,
        gauge_residual: 1.0,
    };
    let both = diag(&t, [1.0, 1.0]);
    let mut first = diag(&t, [1.0, 0.0]).dense_data().unwrap().to_vec();
    first[3] = Complex64::i();
    let first = t.with_data(first);
    for p in POWERS {
        let ((value, tangents), cautions) = in_session(engine, Some(STRICT), |s| {
            let v = s.variable(&d)?;
            let y = v.diagonal_pow(s, p)?;
            let value = s.value(&y)?;
            let along = s.jvp(&y, &v, &both)?;
            let along = s.value(&along)?;
            Ok((value, along))
        })
        .unwrap();
        let close = |what: &str, got: &TensorMap<_, Complex64>, want: [f64; 4]| {
            let want = want.map(|x| Complex64::new(x, 0.0));
            assert_slices_close_scaled(what, got.dense_data().unwrap(), &want, 4, 1.0);
        };
        close("value", &value, [derivs(p, 2.0)[0], 0.0, 0.0, 0.0]);
        close("tangent", &tangents, [derivs(p, 2.0)[1], 0.0, 0.0, 0.0]);
        assert_eq!(cautions, [caution(0.0)], "p = {p}");
        let (_, cautions) = in_session(engine, Some(STRICT), |s| {
            let v = s.variable(&d)?;
            let y = v.diagonal_pow(s, p)?;
            s.jvp(&y, &v, &first).map(drop)
        })
        .unwrap();
        assert!(cautions.is_empty(), "p = {p}: {cautions:?}");

        let grad = |engine: &mut CpuEngine, c: &TensorMap<_, Complex64>, tol| {
            in_session(engine, Some(tol), |s| {
                let v = s.variable(&d)?;
                let loss = power_loss(c, p)(s, &v);
                s.grad(&loss, &v).map(drop)
            })
        };
        let refused = grad(engine, &both, STRICT).unwrap_err();
        assert!(
            matches!(
                refused,
                Error::GaugeDependentCotangent { operation: "diagonal_pow", sector: at, magnitude }
                    if at == sector && magnitude == 1.0
            ),
            "p = {p}: {refused:?}"
        );
        let (_, cautions) = grad(engine, &both, broadened(1e-6)).unwrap();
        assert_eq!(cautions, [caution(1e-6)], "p = {p}");
        let (_, cautions) = grad(engine, &first, STRICT).unwrap();
        assert!(cautions.is_empty(), "p = {p}: {cautions:?}");
    }

    let tiny = diag(&t, [2.0, 1e-12]);
    let (root, _) = in_session(engine, Some(STRICT), |s| {
        let v = s.constant(&tiny)?;
        let y = v.diagonal_pow(s, 0.5)?;
        s.value(&y)
    })
    .unwrap();
    let want = [2.0_f64.sqrt(), 0.0, 0.0, 1e-6].map(|x| Complex64::new(x, 0.0));
    assert_slices_close_scaled("√ below the cut", root.dense_data().unwrap(), &want, 4, 1.0);

    let only_zero = diag(&t, [0.0, 1.0]);
    let (got, cautions) = compositions(engine, &d, &both, |_| 1.0, &power_loss(&only_zero, 2.0));
    for (entry, (got, n)) in got.into_iter().zip(ORDERS).enumerate() {
        let want = if n == 2 { 2.0 } else { 0.0 };
        assert_close_scaled(&format!("p = 2, entry {entry}"), got, want, 4, 1.0);
    }
    assert!(cautions.is_empty(), "{cautions:?}");
}

/// Each refusal of `diagonal_pow`, by its reason: a power that is not
/// finite, no session tolerances, a receiver that is not `V ← V`, an entry
/// off the diagonal, an imaginary diagonal, a negative value with a
/// non-integer power. A negative value with an integer power is computed.
#[test]
fn diagonal_pow_input_refused() {
    let engine = &mut CpuEngine::serial();
    let leg = crate::legs::u1_leg(&[(0, 2)]);
    let dense = two_by_two::<f64>(engine, 32);
    let (d, negative) = (diag(&dense, [1.0, 2.0]), diag(&dense, [1.0, -1.0]));
    let wide = TensorMap::<_, f64>::rand_with_seed(engine, vec![&leg; 2], vec![&leg], 33).unwrap();
    let mut complex = diag(&two_by_two::<Complex64>(engine, 34), [1.0, 2.0]);
    let mut data = complex.dense_data().unwrap().to_vec();
    data[3] = Complex64::new(2.0, 0.5);
    complex = complex.with_data(data);

    let pow = |engine: &mut CpuEngine, t: &TensorMap<_, f64>, p, tol| {
        in_session(engine, tol, |s| {
            let v = s.constant(t)?;
            let y = v.diagonal_pow(s, p)?;
            s.value(&y)
        })
        .map(|(value, _)| value)
    };
    let tol = Some(STRICT);
    for (what, result, reason) in [
        ("NaN", pow(engine, &d, f64::NAN, tol), "finite"),
        ("∞", pow(engine, &d, f64::INFINITY, tol), "finite"),
        (
            "no tolerances",
            pow(engine, &d, 0.5, None),
            "set_factorization_tol",
        ),
        ("rank (2, 1)", pow(engine, &wide, 0.5, tol), "V <- V"),
        (
            "off-diagonal",
            pow(engine, &dense, 0.5, tol),
            "real diagonal",
        ),
        (
            "negative",
            pow(engine, &negative, 0.5, tol),
            "integer power",
        ),
    ] {
        assert!(result.is_invalid_argument(reason), "{what}: {result:?}");
    }
    let imaginary = in_session(engine, tol, |s| {
        let v = s.constant(&complex)?;
        v.diagonal_pow(s, 0.5).map(drop)
    });
    assert!(
        imaginary.is_invalid_argument("real diagonal"),
        "{imaginary:?}"
    );

    let inverse = pow(engine, &negative, -1.0, tol).unwrap();
    assert_eq!(inverse.dense_data().unwrap(), [1.0, 0.0, 0.0, -1.0]);
}

/// The op key carries `p`: in one session of one runtime, the gradients of
/// `Re⟨c, d^0.5⟩` and then `Re⟨c, d⁻¹⟩` each match their own closed form,
/// where a key without `p` would replay the first program.
#[test]
fn diagonal_pow_distinct_powers() {
    let engine = &mut CpuEngine::serial();
    let [d, c, delta] = power_fixture::<_, f64>(engine, &u1_leg_2_3_2());
    let powers = [0.5, -1.0];
    let (grads, _) = in_session(engine, Some(STRICT), |s| {
        let v = s.variable(&d)?;
        let mut grads = Vec::new();
        for p in powers {
            let loss = power_loss(&c, p)(s, &v);
            let grad = s.grad(&loss, &v)?;
            grads.push(s.value(&grad)?);
        }
        Ok(grads)
    })
    .unwrap();
    let deltas = delta.dense_data().unwrap();
    for (p, grad) in powers.into_iter().zip(grads) {
        let want = on_diagonal(&d, &|x, at| derivs(p, x)[1] * deltas[at]);
        let want = tk_inner(&c, &want, &|_| 1.0).re;
        let got = tk_inner(&grad, &delta, &|_| 1.0).re;
        assert_close_scaled(&format!("p = {p}"), got, want, deltas.len(), 64.0);
    }
}
