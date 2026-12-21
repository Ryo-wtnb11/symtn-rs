//! `SpectralScaleOp` against a dense per-sector oracle written out here:
//! `S(X) ∘ G` with the closed forms of `g⁽ᵏ⁾` for `k ≤ 2` typed in by hand,
//! and its derivatives against central differences of that oracle, on
//! blocks of the bond and, for the column and row factors, on blocks whose
//! columns (rows) are the bond's. The perturbation of the spectrum is a
//! dense random tensor, so a rule that read more of `D` than its real
//! diagonal would fail.

use super::super::spectral::{spectral_scale, spectral_sum, Check, Kernel, Part, Spectral, Term};
use super::factor::{broadened, descending, with_diagonal, STRICT};
use super::*;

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
    }
}

/// Each coupled sector's `(sector, start, rows, cols)` of a dense payload.
fn sectors<R, D>(t: &TensorMap<R, D>) -> Vec<(crate::sector::SectorId, usize, usize, usize)>
where
    R: TypedSectorAdmission,
{
    let space = t.logical_space().space();
    crate::typed::numeric::sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
        .map(|region| {
            (
                region.coupled(),
                region.range().start,
                region.rows(),
                region.cols(),
            )
        })
        .collect()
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
    let bond = sectors(d);
    let mut out = xs.to_vec();
    for (sector, start, rows, cols) in sectors(x) {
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
    R: TensorRule<D> + Send + Sync,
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
    let runtime = Runtime::new();
    let mut rand = |seed, (codomain, domain): (usize, usize)| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; codomain],
            vec![leg; domain],
            seed,
        )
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
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    /// `(x, d)` moved by `t₁` and `t₂` along their directions.
    fn at(&self, engine: &mut CpuEngine, t: [f64; 2]) -> [TensorMap<R, D>; 2] {
        let one = D::from_real(1.0);
        [0, 1].map(|input| {
            let base = if input == 0 { &self.x } else { &self.d };
            let moved = base
                .axpby(engine, one, &self.dirs[0][input], D::from_real(t[0]))
                .unwrap();
            moved
                .axpby(engine, one, &self.dirs[1][input], D::from_real(t[1]))
                .unwrap()
        })
    }

    /// `L = Re inner(C, f) + ½ inner(f, f)` of the oracle at `t`.
    fn loss(
        &self,
        engine: &mut CpuEngine,
        spec: Spectral,
        tol: FactorizationAdTol,
        t: [f64; 2],
    ) -> Complex64 {
        let [x, d] = self.at(engine, t);
        let f = oracle(&x, &d, spec, tol);
        tk_inner(&self.c, &f, &self.dim) + tk_inner(&f, &f, &self.dim) * 0.5
    }

    /// The tracked value equals the oracle's.
    fn check_values(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol) {
        let got = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, d) = (s.constant(&self.x)?, s.constant(&self.d)?);
                let f = tracked(s, &x, &d, spec, tol)?;
                s.value(&f)
            })
            .unwrap();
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

    /// `L` along `t₁`: its first derivative (`jvp`, `grad`) and its second
    /// (`jvp ∘ jvp`, `jvp ∘ grad`, `grad ∘ grad`) against central
    /// differences of the oracle, and the mixed `∂²L/∂t₁∂t₂` both ways
    /// against them and against each other: the Hessian is symmetric.
    fn check_derivatives(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol)
    where
        D: AdTangent<AdScalar>,
    {
        let zero = D::from_real(0.0);
        let one = D::from_real(1.0);
        let (first, second, mixed) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let t = [s.scalar_variable(zero)?, s.scalar_variable(zero)?];
                let mut moved = [s.constant(&self.x)?, s.constant(&self.d)?];
                for (param, dirs) in t.iter().zip(&self.dirs) {
                    for (input, dir) in moved.iter_mut().zip(dirs) {
                        let step = s.constant(dir)?.scale(s, param).unwrap();
                        *input = input.axpby(s, one, &step, one).unwrap();
                    }
                }
                let [x, d] = &moved;
                let f = tracked(s, x, d, spec, tol)?;
                let c = s.constant(&self.c)?;
                let half = f.inner(s, &f).unwrap().mul(s, 0.5)?;
                let l = c.inner(s, &f).unwrap().add(s, &half)?;
                let forward = s.jvp(&l, &t[0], &one)?;
                let reverse = [s.grad(&l, &t[0])?, s.grad(&l, &t[1])?];
                let second = [
                    s.jvp(&forward, &t[0], &one)?,
                    s.jvp(&reverse[0], &t[0], &one)?,
                    s.grad(&reverse[0], &t[0])?,
                ];
                let mixed = [
                    s.jvp(&reverse[0], &t[1], &one)?,
                    s.jvp(&reverse[1], &t[0], &one)?,
                ];
                let read = |s: &AdSession<'_>, v: &AdScalar| s.value(v).unwrap().re;
                Ok::<_, Error>((
                    [read(s, &forward), read(s, &reverse[0])],
                    second.map(|v| read(s, &v)),
                    mixed.map(|v| read(s, &v)),
                ))
            })
            .unwrap();
        let what = format!("{spec:?} {tol:?}");
        let terms = self.x.dense_data().unwrap().len();
        let magnitude = self.loss(engine, spec, tol, [0.0, 0.0]).norm().max(1.0);
        let want = richardson(|h| self.loss(engine, spec, tol, [h, 0.0])).re;
        for got in first {
            assert_close_scaled(&what, got, want, terms, magnitude * 2.0 / STEP);
        }
        let nested = 4.0 * magnitude / (STEP * STEP);
        let want = richardson(|h| richardson(|k| self.loss(engine, spec, tol, [h + k, 0.0]))).re;
        for got in second {
            assert_close_scaled(&what, got, want, terms, nested);
        }
        let want = richardson(|h| richardson(|k| self.loss(engine, spec, tol, [k, h]))).re;
        for got in mixed {
            assert_close_scaled(&what, got, want, terms, nested);
        }
        assert_close_scaled(&what, mixed[0], mixed[1], terms, nested);
    }

    /// The dot-product test toward each input: `Re inner(C, J δ) = Re
    /// inner(Jᵀ C, δ)` for `jvp` and `vjp` toward `X` and, unless `G` is
    /// constant in it, toward `D`.
    fn check_transpose(&self, engine: &mut CpuEngine, spec: Spectral, tol: FactorizationAdTol) {
        let constant = matches!(
            spec.kernel,
            Kernel::DiagRe | Kernel::BelowRank | Kernel::RankDiagRe
        );
        let inputs = if constant { 1 } else { 2 };
        let pairs = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, d) = (s.variable(&self.x)?, s.variable(&self.d)?);
                let f = tracked(s, &x, &d, spec, tol)?;
                let mut pairs = Vec::new();
                for (input, wrt) in [&x, &d].into_iter().enumerate().take(inputs) {
                    let along = s.jvp(&f, wrt, &self.dirs[0][input])?;
                    let back = s.vjp(&f, wrt, &self.c)?;
                    pairs.push((input, s.value(&along)?, s.value(&back)?));
                }
                Ok::<_, Error>(pairs)
            })
            .unwrap();
        let terms = self.x.dense_data().unwrap().len();
        for (input, along, back) in pairs {
            let lhs = tk_inner(&self.c, &along, &self.dim).re;
            let rhs = tk_inner(&back, &self.dirs[0][input], &self.dim).re;
            assert_close_scaled(&format!("{spec:?} input {input}"), lhs, rhs, terms, 4.0);
        }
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
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric + AdTangent<AdScalar>,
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
    let mut values = descending(k);
    if k > 1 {
        values[k - 1] = 0.1;
    }
    values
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
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric + AdTangent<AdScalar>,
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
    let (along_d, along_x, back_x) = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let (x, d) = (s.variable(&f.x)?, s.variable(&f.d)?);
            let y = tracked(s, &x, &d, gap, STRICT)?;
            let along_d = s.jvp(&y, &d, dd)?;
            let along_x = s.jvp(&y, &x, dx)?;
            let back_x = s.vjp(&y, &x, &f.c)?;
            Ok::<_, Error>((s.value(&along_d)?, s.value(&along_x)?, s.value(&back_x)?))
        })
        .unwrap();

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
    for (sector, start, k, _) in sectors(x) {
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
    R: TensorRule<D> + Send + Sync,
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
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar,
{
    AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let (x, d) = (s.constant(&f.x)?, s.constant(&f.d)?);
            let y = if active {
                in_derivative_call(s, |s| tracked(s, &x, &d, spec, tol))
            } else {
                tracked(s, &x, &d, spec, tol)
            };
            Ok::<_, Error>(y.and_then(|y| s.value(&y)).map(|y| (y, s.cautions())))
        })
        .unwrap()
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
/// and the values are the plain mask's.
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
    let f = fixture::<_, Complex64>(engine, &u1_leg_2_3_2(), 1, &values, |_| 1.0);
    let terms = f.x.dense_data().unwrap().len();
    let (xs, ds) = (f.x.dense_data().unwrap(), f.d.dense_data().unwrap());
    let mut want = Vec::new();
    for (sector, start, k, _) in sectors(&f.x) {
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
        let bond = sectors(&f.d);
        let mut want = Vec::new();
        for (sector, start, rows, cols) in sectors(&f.x) {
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

/// A sum of terms over two blocks in one op, the SVD pullback's middle
/// factor with its `diag(Re ΔS)` term: its value is the sum of the oracle over the terms, each on its
/// weighted blocks; its tangent along `[δX₀, δX₁, δD]` matches the central
/// difference of that sum; and its transpose toward each input passes the
/// dot-product test. Real and complex, U(1) and SU(2).
fn check_sum<R, D>(engine: &mut CpuEngine, f: &Fixture<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    let terms = || {
        let term = |kernel, part, operands: Vec<(usize, f64)>| Term {
            spec: ranked(kernel, 0, part),
            operands,
        };
        vec![
            term(Kernel::Diff, Part::AntiHermitian, vec![(0, 1.0), (1, -1.0)]),
            term(Kernel::Sum, Part::AntiHermitian, vec![(0, 1.0), (1, 1.0)]),
            term(Kernel::InvCol, Part::All, vec![(0, -1.0)]),
            term(Kernel::InvRow, Part::All, vec![(1, -1.0)]),
            // The in-rank real diagonal of a generic block.
            Term {
                spec: spec(Kernel::RankDiagRe, 0, Part::All),
                operands: vec![(1, 0.5)],
            },
        ]
    };
    let one = D::from_real(1.0);
    let oracle_sum = |engine: &mut CpuEngine, xs: [&TensorMap<R, D>; 2], d: &TensorMap<R, D>| {
        let mut total = xs[0].scale(engine, D::from_real(0.0)).unwrap();
        for term in terms() {
            let mut combined = xs[0].scale(engine, D::from_real(0.0)).unwrap();
            for (input, c) in term.operands {
                combined = combined
                    .axpby(engine, one, xs[input], D::from_real(c))
                    .unwrap();
            }
            let value = oracle(&combined, d, term.spec, RANKED);
            total = total.axpby(engine, one, &value, one).unwrap();
        }
        total
    };
    let (x0, x1, d) = (&f.x, &f.c, &f.d);
    let (dx0, dx1, dd) = (&f.dirs[0][0], &f.dirs[1][0], &f.dirs[0][1]);
    let terms_len = x0.dense_data().unwrap().len();
    let (value, along, backs) = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let (v0, v1, vd) = (s.variable(x0)?, s.variable(x1)?, s.variable(d)?);
            let y = spectral_sum(
                &mut s.engines(),
                &[&v0, &v1],
                &vd,
                terms(),
                "svd_compact",
                RANKED,
            )?;
            let along = [
                s.jvp(&y, &v0, dx0)?,
                s.jvp(&y, &v1, dx1)?,
                s.jvp(&y, &vd, dd)?,
            ];
            let backs = [
                s.vjp(&y, &v0, &f.c)?,
                s.vjp(&y, &v1, &f.c)?,
                s.vjp(&y, &vd, &f.c)?,
            ];
            Ok::<_, Error>((
                s.value(&y)?,
                along.map(|t| s.value(&t).unwrap()),
                backs.map(|t| s.value(&t).unwrap()),
            ))
        })
        .unwrap();
    let want = oracle_sum(engine, [x0, x1], d);
    assert_slices_close_scaled(
        "value",
        value.dense_data().unwrap(),
        want.dense_data().unwrap(),
        4,
        1.0,
    );
    let dirs = [dx0, dx1, dd];
    for (input, dir) in dirs.into_iter().enumerate() {
        let central = richardson(|h| {
            let mut moved = [x0.clone(), x1.clone(), d.clone()];
            moved[input] = moved[input]
                .axpby(engine, one, dir, D::from_real(h))
                .unwrap();
            let y = oracle_sum(engine, [&moved[0], &moved[1]], &moved[2]);
            tk_inner(&f.c, &y, &f.dim)
        })
        .re;
        let got = tk_inner(&f.c, &along[input], &f.dim).re;
        assert_close_scaled("jvp", got, central, terms_len, 2.0 / STEP);
        let back = tk_inner(&backs[input], dir, &f.dim).re;
        assert_close_scaled("vjp", back, got, terms_len, 4.0);
    }
}

#[test]
fn spectral_sum_against_oracle() {
    let engine = &mut CpuEngine::serial();
    let f = fixture::<_, f64>(engine, &u1_leg_2_3_2(), 1, &ranked_spectrum, |_| 1.0);
    check_sum(engine, &f);
    let f = fixture::<_, Complex64>(engine, &su2_leg_2_2_1(), 1, &ranked_spectrum, su2_dim);
    check_sum(engine, &f);
}

/// A sum runs only the terms its emitter builds; any other is refused as an
/// internal error rather than computed by a pass that does not handle it: a
/// tangent check, a cotangent check off the gap factor, a complement factor,
/// three blocks, and a rank mask on the diagonal kernel.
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
        (
            spec(Kernel::Sum, 0, Part::All),
            vec![(0, 1.0), (0, 1.0), (0, 1.0)],
        ),
        (ranked(Kernel::RankDiagRe, 0, Part::All), vec![(0, 1.0)]),
    ];
    for (spec, operands) in refused {
        let error = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, d) = (s.constant(&f.x)?, s.constant(&f.d)?);
                let terms = vec![Term { spec, operands }];
                Ok::<_, Error>(
                    spectral_sum(&mut s.engines(), &[&x], &d, terms, "svd_compact", RANKED)
                        .unwrap_err(),
                )
            })
            .unwrap();
        assert!(matches!(error, Error::Internal(_)), "{spec:?}: {error:?}");
    }
}

/// An invariant failure is reported under the rule role that met it: the
/// transpose of a spectral scale is not labelled as its linearization.
#[test]
fn order_overflow_names_its_role() {
    let top = spec(Kernel::Col, u8::MAX, Part::All);
    for role in [
        SemanticAdRuleRole::Linearize,
        SemanticAdRuleRole::LinearTranspose,
    ] {
        assert!(matches!(
            top.next(role),
            Err(SemanticAdError::Invariant { role: reported, .. }) if reported == role
        ));
    }
}
