//! The fixture shared by the factorization tests, and the contracts every
//! tracked factorization keeps: its factors are the untracked kernel's, it
//! needs the session's tolerances, and a gauge-dependent cotangent is refused
//! under `Strict` and cautioned under `Broadened`.
//!
//! A fixture is `A` with a spectrum set by hand on the factors of a random
//! tensor (`W Λ W†` for `eigh_full`, `U Σ Vᴴ` otherwise), so every gap, cut
//! and zero is chosen; perturbations are random tensors in the
//! factorization's domain (Hermitian for `eigh_full`).

use std::marker::PhantomData;

use super::*;
use crate::fixtures::{codomain_axes, domain_axes};

/// The tolerances of every nondegenerate check: a degenerate pair would
/// have a gap below `1e-10`, a zero singular value or pivot would be below
/// `1e-10`; a gauge-invariant loss has a gauge part at rounding level.
pub(super) const STRICT: FactorizationAdTol = FactorizationAdTol {
    degeneracy_atol: 1e-10,
    rank_atol: 1e-10,
    gauge_atol: 1e-8,
    policy: DegeneracyPolicy::Strict,
};

/// `STRICT` with the `Broadened` policy at `epsilon`.
pub(super) fn broadened(epsilon: f64) -> FactorizationAdTol {
    FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon },
        ..STRICT
    }
}

/// The tracked factors of `F`.
pub(super) type TrackedFactors<F, R, D> = <F as Factorization>::Factors<TensorMap<R, D, Tracked>>;

/// A tracked factorization and its untracked kernel, with diagonal factors
/// materialized dense as the tracked one returns them.
pub(super) trait Factorization {
    type Factors<T>;
    const NAME: &'static str;
    /// The scale of the fixture's perturbation: `0.1` keeps the large higher
    /// derivatives of the SVD and QR projector losses out of the extrapolated
    /// central difference.
    const DELTA: f64 = 0.1;

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<TrackedFactors<Self, R, D>, FacadeError<R>>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude;

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<Self::Factors<TensorMap<R, D>>, FacadeError<R>>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude;

    /// Every factor, in order.
    fn parts<T>(f: &Self::Factors<T>) -> Vec<&T>;

    /// `t` projected into the factorization's domain.
    fn admissible<R, D>(_engine: &mut CpuEngine, t: TensorMap<R, D>) -> TensorMap<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        t
    }

    /// `U Σ Vᴴ` with `Σ` holding `values(k)` in every sector of bond `k`,
    /// on the singular vectors of `x`.
    fn with_spectrum<R, D>(
        engine: &mut CpuEngine,
        x: &TensorMap<R, D>,
        values: &dyn Fn(usize) -> Vec<f64>,
    ) -> TensorMap<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let Svd { u, s, vh } = SvdOp::untracked(engine, x).unwrap();
        let sigma = with_diagonal(&s, values);
        u.compose(engine, &sigma)
            .unwrap()
            .compose(engine, &vh)
            .unwrap()
    }
}

pub(super) struct EighOp;
pub(super) struct SvdOp;
/// `qr_compact`, or `lq_compact` when `LQ`; factors `[q, r]` or `[l, q]`.
pub(super) struct QrOp<const LQ: bool>;

impl Factorization for EighOp {
    type Factors<T> = Eigh<T>;
    const NAME: &'static str = "eigh_full";
    // The eigh losses never needed a smaller step; at `0.1` the shrunken
    // `|want|` tightens `assert_close_scaled`'s bound below rounding.
    const DELTA: f64 = 1.0;

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<Eigh<TensorMap<R, D, Tracked>>, FacadeError<R>>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        a.eigh_full(s, &rows, &cols, HermitianTol::DEFAULT)
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<Eigh<TensorMap<R, D>>, FacadeError<R>>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let Eigh { d, v } = a.eigh_full(engine, &rows, &cols, HermitianTol::DEFAULT)?;
        Ok(Eigh {
            d: d.materialize(engine)?,
            v,
        })
    }

    fn parts<T>(f: &Eigh<T>) -> Vec<&T> {
        vec![&f.d, &f.v]
    }

    fn admissible<R, D>(engine: &mut CpuEngine, t: TensorMap<R, D>) -> TensorMap<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        hermitian(engine, &t)
    }

    /// `W Λ W†` with `Λ` holding `values(n)` in every sector of order `n`,
    /// on the eigenvectors of `x`.
    fn with_spectrum<R, D>(
        engine: &mut CpuEngine,
        x: &TensorMap<R, D>,
        values: &dyn Fn(usize) -> Vec<f64>,
    ) -> TensorMap<R, D>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let Eigh { d, v: w } = Self::untracked(engine, x).unwrap();
        let lambda = with_diagonal(&d, values);
        let w_adjoint = w.adjoint(engine).unwrap();
        let a = w
            .compose(engine, &lambda)
            .unwrap()
            .compose(engine, &w_adjoint)
            .unwrap();
        hermitian(engine, &a)
    }
}

impl Factorization for SvdOp {
    type Factors<T> = Svd<T>;
    const NAME: &'static str = "svd_compact";

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<Svd<TensorMap<R, D, Tracked>>, FacadeError<R>>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        a.svd_compact(s, &rows, &cols)
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<Svd<TensorMap<R, D>>, FacadeError<R>>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        let Svd { u, s, vh } = a.svd_compact(engine, &rows, &cols)?;
        Ok(Svd {
            u,
            s: s.materialize(engine)?,
            vh,
        })
    }

    fn parts<T>(f: &Svd<T>) -> Vec<&T> {
        vec![&f.u, &f.s, &f.vh]
    }
}

impl<const LQ: bool> Factorization for QrOp<LQ> {
    type Factors<T> = [T; 2];
    const NAME: &'static str = if LQ { "lq_compact" } else { "qr_compact" };

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<[TensorMap<R, D, Tracked>; 2], FacadeError<R>>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        Ok(if LQ {
            let Lq { l, q } = a.lq_compact(s, &rows, &cols)?;
            [l, q]
        } else {
            let Qr { q, r } = a.qr_compact(s, &rows, &cols)?;
            [q, r]
        })
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<[TensorMap<R, D>; 2], FacadeError<R>>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        Ok(if LQ {
            let Lq { l, q } = a.lq_compact(engine, &rows, &cols)?;
            [l, q]
        } else {
            let Qr { q, r } = a.qr_compact(engine, &rows, &cols)?;
            [q, r]
        })
    }

    fn parts<T>(f: &[T; 2]) -> Vec<&T> {
        f.iter().collect()
    }
}

/// `left_polar`, or `right_polar` when `RIGHT`; factors `[w, p]` or
/// `[p, wh]`.
pub(super) struct PolarOp<const RIGHT: bool>;

impl<const RIGHT: bool> Factorization for PolarOp<RIGHT> {
    type Factors<T> = [T; 2];
    const NAME: &'static str = if RIGHT { "right_polar" } else { "left_polar" };

    fn tracked<R, D>(
        s: &mut AdSession<'_>,
        a: &TensorMap<R, D, Tracked>,
    ) -> Result<[TensorMap<R, D, Tracked>; 2], FacadeError<R>>
    where
        R: TensorRule<D> + Send + Sync + std::fmt::Debug,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        Ok(if RIGHT {
            let RightPolar { p, wh } = a.right_polar(s, &rows, &cols)?;
            [p, wh]
        } else {
            let LeftPolar { w, p } = a.left_polar(s, &rows, &cols)?;
            [w, p]
        })
    }

    fn untracked<R, D>(
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
    ) -> Result<[TensorMap<R, D>; 2], FacadeError<R>>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        let (rows, cols) = (codomain_axes(a), domain_axes(a));
        Ok(if RIGHT {
            let RightPolar { p, wh } = a.right_polar(engine, &rows, &cols)?;
            [p, wh]
        } else {
            let LeftPolar { w, p } = a.left_polar(engine, &rows, &cols)?;
            [w, p]
        })
    }

    fn parts<T>(f: &[T; 2]) -> Vec<&T> {
        f.iter().collect()
    }
}

/// A factorization with a bond of eigen- or singular vectors whose phases
/// (and, in a degenerate subspace, basis) are a gauge.
pub(super) trait Gauged: Factorization {
    /// The factor carrying the gauge in its bond columns: `V` or `U`.
    fn gauge_factor<T>(f: &Self::Factors<T>) -> &T;

    /// MatrixAlgebraKit's gauge residual per sector for the gauge-factor
    /// cotangent `c`, written out from the untracked factors.
    fn gauge_residuals<R, D>(
        engine: &mut CpuEngine,
        f: &Self::Factors<TensorMap<R, D>>,
        c: &TensorMap<R, D>,
    ) -> Vec<(crate::sector::SectorId, f64)>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude;
}

impl Gauged for EighOp {
    fn gauge_factor<T>(f: &Eigh<T>) -> &T {
        &f.v
    }

    fn gauge_residuals<R, D>(
        engine: &mut CpuEngine,
        f: &Eigh<TensorMap<R, D>>,
        c: &TensorMap<R, D>,
    ) -> Vec<(crate::sector::SectorId, f64)>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        super::eigh::gauge_residuals(engine, f, c)
    }
}

impl Gauged for SvdOp {
    fn gauge_factor<T>(f: &Svd<T>) -> &T {
        &f.u
    }

    fn gauge_residuals<R, D>(
        engine: &mut CpuEngine,
        f: &Svd<TensorMap<R, D>>,
        c: &TensorMap<R, D>,
    ) -> Vec<(crate::sector::SectorId, f64)>
    where
        R: TensorRule<D>,
        D: FactorizationScalar + SpectrumMagnitude,
    {
        super::svd::gauge_residuals(engine, f, c)
    }
}

/// `Re inner(C_G, G)` for the gauge factor `G` and the constant
/// `C_G = c_on(G)`: it changes with the basis chosen in a degenerate
/// subspace, and with the columns past the rank.
pub(super) fn gauge_dependent<F, R, D>(
    s: &mut AdSession<'_>,
    f: &TrackedFactors<F, R, D>,
) -> AdScalar
where
    F: Gauged,
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let g = F::gauge_factor(f);
    let value = s.value(g).unwrap();
    let c = s.constant(&c_on(&value)).unwrap();
    c.inner(s, g).unwrap()
}

/// Each coupled sector of a dense payload on `t`'s space, with its
/// contiguous column-major region.
pub(super) fn regions<R, D, S>(t: &TensorMap<R, D, S>) -> Arc<[symtn_core::CoupledSectorRegion]> {
    let space = t.logical_space().space();
    crate::typed::numeric::sector_regions(space.structure(), space.nout()).unwrap()
}

/// Each coupled sector's `(sector, start, rows, cols)` of a dense payload.
pub(super) fn blocks<R, D>(
    t: &TensorMap<R, D>,
) -> Vec<(crate::sector::SectorId, usize, usize, usize)>
where
    R: TypedSectorAdmission,
{
    regions(t)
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

/// `t`'s adjoint, materialized.
pub(super) fn adjoint<R, D>(engine: &mut CpuEngine, t: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    t.adjoint(engine).unwrap().materialize(engine).unwrap()
}

/// `X³` of a diagonal factor `X` (`D` of `eigh`, `S` of the SVD), whose
/// trace is `Σ_c dim(c) Σ x³`: a cotangent reaches `X` alone.
pub(super) fn cube<R, D, S>(cx: &mut impl ExecContext, x: &TensorMap<R, D, S>) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    x.compose(&mut *cx, x)
        .unwrap()
        .compose(&mut *cx, x)
        .unwrap()
}

/// `B X² Bᴴ` of a basis `B` and a diagonal factor `X` (`V D² V†`, `U S²
/// Uᴴ = A Aᴴ`): gauge-invariant, with derivatives on both factors.
pub(super) fn sandwich_square<R, D, S>(
    cx: &mut impl ExecContext,
    basis: &TensorMap<R, D, S>,
    x: &TensorMap<R, D, S>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let adjoint = basis.adjoint(&mut *cx).unwrap();
    basis
        .compose(&mut *cx, x)
        .unwrap()
        .compose(&mut *cx, x)
        .unwrap()
        .compose(&mut *cx, &adjoint)
        .unwrap()
}

/// `X Xᴴ`, or `Xᴴ X` when `adjoint_first`: the projector onto an
/// isometry's range (domain), or a factor's Gram matrix.
pub(super) fn gram<R, D, S>(
    cx: &mut impl ExecContext,
    x: &TensorMap<R, D, S>,
    adjoint_first: bool,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let adjoint = x.adjoint(&mut *cx).unwrap();
    if adjoint_first {
        adjoint.compose(&mut *cx, x).unwrap()
    } else {
        x.compose(&mut *cx, &adjoint).unwrap()
    }
}

pub(super) fn hermitian<R, D>(engine: &mut CpuEngine, x: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    let adjoint = adjoint(engine, x);
    x.axpby(engine, D::from_real(0.5), &adjoint, D::from_real(0.5))
        .unwrap()
}

/// `values(n)` written on the diagonal of each sector of a dense
/// `bond <- bond` tensor, zero elsewhere.
pub(super) fn with_diagonal<R, D>(
    d: &TensorMap<R, D>,
    values: &dyn Fn(usize) -> Vec<f64>,
) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let space = d.logical_space().space();
    let mut data = vec![D::zero(); space.required_len()];
    for region in crate::typed::numeric::sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
    {
        let (start, n) = (region.range().start, region.rows());
        for (i, value) in values(n).into_iter().enumerate() {
            data[start + i * (n + 1)] = D::from_real(value);
        }
    }
    d.with_data(data)
}

/// Descending, gaps of `0.75`, the smallest `0.5`.
pub(super) fn descending(k: usize) -> Vec<f64> {
    (0..k).map(|i| 0.5 + 0.75 * (k - 1 - i) as f64).collect()
}

/// [`descending`] with the smallest value of every sector of order at least
/// 2 set to zero: the sector is rank-deficient.
pub(super) fn deficient(k: usize) -> Vec<f64> {
    descending_with_last(k, 0.0)
}

/// [`descending`] with its last value, of more than one, set to `last`.
pub(super) fn descending_with_last(k: usize, last: f64) -> Vec<f64> {
    let mut values = descending(k);
    if k > 1 {
        values[k - 1] = last;
    }
    values
}

/// Every value `2`: each sector is one degenerate subspace.
pub(super) fn degenerate(k: usize) -> Vec<f64> {
    vec![2.0; k]
}

/// A fixed dense tensor on `t`'s space, `sin(a k) + i cos(b k)` at payload
/// index `k` (its real part for a real payload).
pub(super) fn wave<R, D: TensorScalar>(t: &TensorMap<R, D>, a: f64, b: f64) -> TensorMap<R, D> {
    let data = (0..t.dense_data().unwrap().len())
        .map(|k| {
            let k = k as f64;
            <D as FactorScalar>::from_complex64(Complex64::new((a * k).sin(), (b * k).cos()))
        })
        .collect();
    t.with_data(data)
}

/// [`wave`] at `a = 0.7`, `b = 1.3`.
pub(super) fn c_on<R, D: TensorScalar>(t: &TensorMap<R, D>) -> TensorMap<R, D> {
    wave(t, 0.7, 1.3)
}

/// `Re inner(C, y)` for the constant `C = c_on(y)` of `y`'s value.
pub(super) fn against_c<R, D>(s: &mut AdSession<'_>, y: &TensorMap<R, D, Tracked>) -> AdScalar
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let value = s.value(y).unwrap();
    let c = s.constant(&c_on(&value)).unwrap();
    c.inner(s, y).unwrap()
}

/// `B₀ B₀†` with `B₀` the first `count` columns of `factor`'s bond (its
/// last leg) in every sector, all of a smaller one: invariant under the
/// phases of those columns.
pub(super) fn bond_projector<R, D, S>(
    cx: &mut impl ExecContext,
    factor: &TensorMap<R, D, S>,
    count: usize,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    let bond = factor.domain()[0].clone();
    let first = LegSelection::try_new(
        &bond,
        bond.sectors()
            .unwrap()
            .into_iter()
            .zip(bond.degeneracies().iter().copied())
            .map(|(sector, n)| (sector, 0..count.min(n))),
    )
    .unwrap();
    let kept = factor
        .restrict_leg(&mut *cx, &[(factor.codomain_rank(), &first)])
        .unwrap();
    let adjoint = kept.adjoint(&mut *cx).unwrap();
    kept.compose(&mut *cx, &adjoint).unwrap()
}

/// Which reverse-mode second derivatives [`FactorFixture::check_second`]
/// checks besides `jvp` of `jvp`.
#[derive(Clone, Copy)]
pub(super) enum Reverse {
    None,
    /// Every composition: `jvp` and `grad` of a `grad`, and `grad` of a
    /// `jvp`.
    Full,
}

/// A real oracle and the magnitude its error scales with: for a central
/// difference ([`richardson_scaled`]), the largest value of the function it
/// differenced, whose rounding over the step dominates; for a closed form,
/// its own size.
#[derive(Clone, Copy, Debug)]
pub(super) struct Oracle {
    pub(super) value: f64,
    pub(super) scale: f64,
}

impl From<f64> for Oracle {
    fn from(value: f64) -> Self {
        Self {
            value,
            scale: value.abs(),
        }
    }
}

impl Oracle {
    pub(super) fn central((value, scale): (Complex64, f64)) -> Self {
        Self {
            value: value.re,
            scale,
        }
    }
}

/// `|got − oracle| ≤ K √terms eps max(1, |oracle|, scale) · conditioning`:
/// the workspace rule ([`crate::test_numerics::numerics::tolerance`]) at
/// the oracle's own error scale, `conditioning` the step's amplification.
#[track_caller]
pub(super) fn assert_oracle(what: &str, got: f64, oracle: Oracle, terms: usize, conditioning: f64) {
    let scale = oracle.scale.max(oracle.value.abs());
    let bound = crate::test_numerics::numerics::tolerance::<f64>(terms, scale) * conditioning;
    let error = (got - oracle.value).abs();
    assert!(
        error <= bound,
        "{what}: {got:?} against the oracle {oracle:?} (error {error:e} > tolerance {bound:e})"
    );
}

pub(super) type TrackedLoss<'a, R, D, F> = &'a dyn Fn(
    &mut AdSession<'_>,
    &<F as Factorization>::Factors<TensorMap<R, D, Tracked>>,
) -> AdScalar;
pub(super) type Loss<'a, R, D, F> =
    &'a dyn Fn(&mut CpuEngine, &<F as Factorization>::Factors<TensorMap<R, D>>) -> Complex64;

/// `a`, the perturbation `delta`, and constants `c` on `a`'s space and `p`
/// on `codomain(a) ← codomain(a)`.
pub(super) struct FactorFixture<R: TypedSectorAdmission, D, F> {
    pub(super) a: TensorMap<R, D>,
    pub(super) delta: TensorMap<R, D>,
    pub(super) c: TensorMap<R, D>,
    pub(super) p: TensorMap<R, D>,
    pub(super) dim: fn(&R::Sector) -> f64,
    pub(super) op: PhantomData<F>,
}

/// `codomain` copies of `leg` ← `domain` copies: a random `A`, or with
/// `values`, `F::with_spectrum` on a random tensor.
pub(super) fn factor_fixture<F, R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    (codomain, domain): (usize, usize),
    dim: fn(&R::Sector) -> f64,
    values: Option<&dyn Fn(usize) -> Vec<f64>>,
) -> FactorFixture<R, D, F>
where
    F: Factorization,
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    factor_fixture_on(
        engine,
        (&vec![leg; codomain], &vec![leg; domain]),
        dim,
        values,
    )
}

/// [`factor_fixture`] on the legs `codomain ← domain`.
pub(super) fn factor_fixture_on<F, R, D>(
    engine: &mut CpuEngine,
    (codomain, domain): (&[&GradedSpace<R>], &[&GradedSpace<R>]),
    dim: fn(&R::Sector) -> f64,
    values: Option<&dyn Fn(usize) -> Vec<f64>>,
) -> FactorFixture<R, D, F>
where
    F: Factorization,
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let runtime = Runtime::new();
    let rand = |engine: &mut CpuEngine, seed| {
        let t = TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            codomain.to_vec(),
            domain.to_vec(),
            seed,
        )
        .unwrap();
        F::admissible(engine, t)
    };
    let x = rand(engine, 1);
    let c = rand(engine, 2);
    let delta = rand(engine, 3)
        .scale(engine, D::from_real(F::DELTA))
        .unwrap();
    let p = TensorMap::<R, D>::rand_with_seed(
        engine,
        &runtime,
        codomain.to_vec(),
        codomain.to_vec(),
        4,
    )
    .unwrap();
    let a = match values {
        Some(values) => F::with_spectrum(engine, &x, values),
        None => x,
    };
    FactorFixture {
        a,
        delta,
        c,
        p,
        dim,
        op: PhantomData,
    }
}

impl<R, D, F> FactorFixture<R, D, F>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
    F: Factorization,
{
    /// The gradient of `tracked` under `tol`, and the session's cautions.
    pub(super) fn grad(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        self.grad_on(&AdRuntime::new().unwrap(), engine, tol, tracked)
    }

    /// [`Self::grad`] in a new session of `ad`.
    pub(super) fn grad_on(
        &self,
        ad: &AdRuntime,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        ad.session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let a = s.variable(&self.a)?;
            let f = F::tracked(s, &a).unwrap();
            let loss = tracked(s, &f);
            let grad = s.grad(&loss, &a)?;
            Ok((s.value(&grad)?, s.cautions()))
        })
    }

    /// The fixture with `δ` scaled by `scale`.
    pub(super) fn along(&self, engine: &mut CpuEngine, scale: f64) -> Self {
        FactorFixture {
            a: self.a.clone(),
            delta: self.delta.scale(engine, D::from_real(scale)).unwrap(),
            c: self.c.clone(),
            p: self.p.clone(),
            dim: self.dim,
            op: PhantomData,
        }
    }

    /// `d Re L(A + tδ) / dt` at `a = A + tδ`, by `jvp` along `δ` under
    /// `tol`, and the session's cautions.
    pub(super) fn jvp_at(
        &self,
        engine: &mut CpuEngine,
        a: &TensorMap<R, D>,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
    ) -> Result<(f64, Vec<Caution>), Error> {
        AdRuntime::new().unwrap().session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let a = s.variable(a)?;
            let f = F::tracked(s, &a).unwrap();
            let loss = tracked(s, &f);
            let dl = s.jvp(&loss, &a, &self.delta)?;
            Ok((s.value(&dl)?.re, s.cautions()))
        })
    }

    /// `jvp` of `tracked` along `δ` under `tol` against the central
    /// difference of `loss`, with no caution recorded.
    pub(super) fn check_jvp(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
        loss: Loss<'_, R, D, F>,
    ) {
        let (got, cautions) = self.jvp_at(engine, &self.a, tol, tracked).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.central(engine, loss);
        let terms = self.a.dense_data().unwrap().len();
        assert_oracle("jvp", got, expected, terms, 2.0 / STEP);
    }

    /// `d² Re L(A + tδ) / dt²` at `t = 0` as the central difference of the
    /// AD first derivative ([`Self::jvp_at`]) under `tol`.
    pub(super) fn central_second(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
    ) -> Oracle {
        Oracle::central(richardson_scaled(|step| {
            let a = self
                .a
                .axpby(engine, D::from_real(1.0), &self.delta, D::from_real(step))
                .unwrap();
            Complex64::from(self.jvp_at(engine, &a, tol, tracked).unwrap().0)
        }))
    }

    /// The second derivative of `tracked` along `δ` under `tol` against
    /// `want`: `jvp` of `jvp`; with [`Reverse::Full`], also `jvp` of `grad`
    /// (`Hδ`), `grad` of `Re inner(δ, grad)` and `grad` of the `jvp` (`Hδ`
    /// again, each of which must equal it), and the Hessian's symmetry `Re
    /// inner(c, Hδ) = Re inner(δ, Hc)`. Under `Strict` no caution is
    /// recorded.
    pub(super) fn check_second(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
        want: impl Into<Oracle>,
        reverse: Reverse,
    ) {
        let want = want.into();
        let (forward, hessian, cautions) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                s.set_factorization_tol(tol)?;
                let a = s.variable(&self.a)?;
                let f = F::tracked(s, &a).unwrap();
                let loss = tracked(s, &f);
                let dl = s.jvp(&loss, &a, &self.delta)?;
                let ddl = s.jvp(&dl, &a, &self.delta)?;
                let values = |s: &mut AdSession<'_>, ts: &[TensorMap<R, D, Tracked>]| {
                    ts.iter().map(|t| s.value(t).unwrap()).collect::<Vec<_>>()
                };
                let hessian = match reverse {
                    Reverse::None => None,
                    Reverse::Full => {
                        let g = s.grad(&loss, &a)?;
                        let hd = s.jvp(&g, &a, &self.delta)?;
                        let hc = s.jvp(&g, &a, &self.c)?;
                        let delta = s.constant(&self.delta)?;
                        let projected = delta.inner(s, &g).unwrap();
                        let hd_reverse = s.grad(&projected, &a)?;
                        let hd_over_forward = s.grad(&dl, &a)?;
                        Some(values(s, &[hd, hc, hd_reverse, hd_over_forward]))
                    }
                };
                Ok::<_, Error>((s.value(&ddl)?.re, hessian, s.cautions()))
            })
            .unwrap();
        if tol.policy == DegeneracyPolicy::Strict {
            assert!(cautions.is_empty(), "{cautions:?}");
        }
        let terms = self.a.dense_data().unwrap().len();
        let conditioning = 4.0 / STEP;
        assert_oracle("jvp(jvp)", forward, want, terms, conditioning);
        let Some(hessian) = hessian else {
            return;
        };
        let (hd, hc) = (&hessian[0], &hessian[1]);
        let got = tk_inner(&self.delta, hd, &self.dim).re;
        assert_oracle("jvp(grad)", got, want, terms, conditioning);
        for (what, other) in ["grad(grad)", "grad(jvp)"].into_iter().zip(&hessian[2..]) {
            assert_slices_close_scaled(
                what,
                other.dense_data().unwrap(),
                hd.dense_data().unwrap(),
                terms,
                64.0,
            );
        }
        let lhs = tk_inner(&self.c, hd, &self.dim).re;
        let rhs = tk_inner(&self.delta, hc, &self.dim).re;
        assert_close_scaled("symmetric", lhs, rhs, terms, 64.0);
    }

    /// `d Re L(A + tδ) / dt` at `t = 0`.
    pub(super) fn central(&self, engine: &mut CpuEngine, loss: Loss<'_, R, D, F>) -> Oracle {
        Oracle::central(richardson_scaled(|step| {
            let a = self
                .a
                .axpby(engine, D::from_real(1.0), &self.delta, D::from_real(step))
                .unwrap();
            let f = F::untracked(engine, &a).unwrap();
            loss(engine, &f)
        }))
    }

    /// `Re inner(grad, δ)` in TensorKit's metric against the central
    /// difference under `tol`, with no caution recorded.
    pub(super) fn check_loss(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<'_, R, D, F>,
        loss: Loss<'_, R, D, F>,
    ) {
        let (grad, cautions) = self.grad(engine, tol, tracked).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.central(engine, loss);
        let got = tk_inner(&grad, &self.delta, &self.dim).re;
        let terms = self.a.dense_data().unwrap().len();
        assert_oracle("grad", got, expected, terms, 2.0 / STEP);
    }

    /// A gauge-dependent loss whose per-sector gauge residuals over
    /// `gauge_atol`, written out from the untracked factors, are `over`:
    /// `Strict` refuses it with `first`, the sector and residual of the first
    /// failing check (`over[0]` for a loss over the tolerance in one
    /// component); `Broadened` returns a finite gradient and records one
    /// caution per such sector, with its residual, `ε`, and a gap below the
    /// degeneracy tolerance (or none).
    pub(super) fn check_gauge_refusal(
        &self,
        engine: &mut CpuEngine,
        tracked: TrackedLoss<'_, R, D, F>,
        first: (crate::sector::SectorId, f64),
        over: &[(crate::sector::SectorId, f64)],
    ) {
        assert!(!over.is_empty(), "no sector is gauge-dependent");
        let terms = self.a.dense_data().unwrap().len();
        let refused = self.grad(engine, STRICT, tracked).unwrap_err();
        let Error::GaugeDependentCotangent {
            operation,
            sector,
            magnitude,
        } = refused
        else {
            panic!("{refused:?}");
        };
        assert_eq!((operation, sector), (F::NAME, first.0));
        assert_close_scaled("magnitude", magnitude, first.1, terms, 1.0);

        let epsilon = 1e-6;
        let (grad, cautions) = self.grad(engine, broadened(epsilon), tracked).unwrap();
        assert!(grad
            .dense_data()
            .unwrap()
            .iter()
            .all(|value| value.widen_complex().is_finite()));
        assert_eq!(cautions.len(), over.len());
        for (caution, &(sector, residual)) in cautions.iter().zip(over) {
            assert_eq!(
                (caution.operation, caution.sector, caution.epsilon),
                (F::NAME, sector, epsilon)
            );
            assert!(
                caution.smallest_gap < STRICT.degeneracy_atol || caution.smallest_gap.is_infinite()
            );
            assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
        }
    }
}

impl<R, D, F> FactorFixture<R, D, F>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
    F: Gauged,
{
    /// `Re inner(P, B₀B₀†)` for the projector onto the first `count` bond
    /// columns of the gauge factor in every sector, under `tol`, against
    /// central differences: invariant under the gauge, and not a polynomial
    /// in `A`.
    pub(super) fn check_projector(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        count: usize,
    ) {
        self.check_loss(
            engine,
            tol,
            &|s, f| {
                let p = s.constant(&self.p).unwrap();
                let y = bond_projector(s, F::gauge_factor(f), count);
                p.inner(s, &y).unwrap()
            },
            &|e, f| {
                let y = bond_projector(e, F::gauge_factor(f), count);
                self.p.inner(e, &y).unwrap().widen_complex()
            },
        );
    }

    /// [`Self::check_gauge_refusal`] of [`gauge_dependent`], with the
    /// sectors over `gauge_atol` read from [`Gauged::gauge_residuals`].
    pub(super) fn check_gauge(&self, engine: &mut CpuEngine) {
        let f = F::untracked(engine, &self.a).unwrap();
        let c = c_on(F::gauge_factor(&f));
        let over: Vec<_> = F::gauge_residuals(engine, &f, &c)
            .into_iter()
            .filter(|&(_, residual)| residual > STRICT.gauge_atol)
            .collect();
        let first = *over.first().expect("no sector is gauge-dependent");
        self.check_gauge_refusal(engine, &gauge_dependent::<F, R, D>, first, &over);
    }
}

/// `jvp ∘ jvp ∘ jvp` and `grad` of `jvp ∘ jvp` of `Re tr X⁴` for the
/// factor `X` that `positive` reads (`S` of the SVD, `P` of a polar), whose
/// fourth power has the trace of `(AᴴA)²`: against `12 tr(B₁ B₂)`, `B₁ =
/// Aᴴδ + δᴴA`, `B₂ = δᴴδ`.
pub(super) fn check_third<F, R, D>(
    engine: &mut CpuEngine,
    fixture: &FactorFixture<R, D, F>,
    positive: impl Fn(&TrackedFactors<F, R, D>) -> &TensorMap<R, D, Tracked>,
) where
    F: Factorization,
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (a, delta) = (&fixture.a, &fixture.delta);
    let (a_adjoint, delta_adjoint) = (a.adjoint(engine).unwrap(), delta.adjoint(engine).unwrap());
    let a_delta = a_adjoint.compose(engine, delta).unwrap();
    let b_one = delta_adjoint
        .compose(engine, a)
        .unwrap()
        .axpby(engine, D::from_real(1.0), &a_delta, D::from_real(1.0))
        .unwrap();
    let b_two = delta_adjoint.compose(engine, delta).unwrap();
    let want = 12.0
        * b_one
            .compose(engine, &b_two)
            .unwrap()
            .tr(engine)
            .unwrap()
            .widen_complex()
            .re;
    let [forward, reverse] = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let x = s.variable(a)?;
            let f = F::tracked(s, &x).unwrap();
            let p = positive(&f);
            let square = p.compose(s, p).unwrap();
            let loss = square.compose(s, &square).unwrap().tr(s).unwrap();
            let first = s.jvp(&loss, &x, delta)?;
            let second = s.jvp(&first, &x, delta)?;
            let third = s.jvp(&second, &x, delta)?;
            let hessian = s.grad(&second, &x)?;
            Ok::<_, Error>([
                s.value(&third)?.re,
                tk_inner(delta, &s.value(&hessian)?, &fixture.dim).re,
            ])
        })
        .unwrap();
    let terms = a.dense_data().unwrap().len();
    assert_close_scaled("jvp(jvp(jvp))", forward, want, terms, 64.0);
    assert_close_scaled("grad(jvp(jvp))", reverse, want, terms, 64.0);
}

/// A tracked op of several inputs, read through `L = Re inner(C, Y) + ½
/// inner(Y, Y)` of its output `Y`: the inputs, per parameter `t_k` a
/// direction for every input, the constant `C` on `Y`'s space, and
/// TensorKit's `dim(c)`.
pub(super) struct Operator<'a, R: TypedSectorAdmission, D> {
    pub(super) inputs: Vec<&'a TensorMap<R, D>>,
    pub(super) dirs: Vec<Vec<&'a TensorMap<R, D>>>,
    pub(super) c: &'a TensorMap<R, D>,
    pub(super) dim: fn(&R::Sector) -> f64,
}

/// The tracked op of an [`Operator`], on its tracked inputs.
pub(super) type TrackedOp<'a, R, D> = &'a dyn Fn(
    &mut AdSession<'_>,
    &[TensorMap<R, D, Tracked>],
) -> Result<TensorMap<R, D, Tracked>, Error>;

/// The independent oracle of an [`Operator`]'s op, on untracked inputs.
pub(super) type OracleOp<'a, R, D> = &'a dyn Fn(&[TensorMap<R, D>]) -> TensorMap<R, D>;

impl<R, D> Operator<'_, R, D>
where
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + Numeric,
{
    /// The inputs moved by `t` along the directions.
    fn at(&self, engine: &mut CpuEngine, t: &[f64]) -> Vec<TensorMap<R, D>> {
        let one = D::from_real(1.0);
        (0..self.inputs.len())
            .map(|input| {
                self.dirs
                    .iter()
                    .zip(t)
                    .fold(self.inputs[input].clone(), |moved, (dirs, &t)| {
                        moved
                            .axpby(engine, one, dirs[input], D::from_real(t))
                            .unwrap()
                    })
            })
            .collect()
    }

    /// `L` of the oracle at `t`.
    fn loss(&self, engine: &mut CpuEngine, oracle: OracleOp<'_, R, D>, t: &[f64]) -> Complex64 {
        let y = oracle(&self.at(engine, t));
        tk_inner(self.c, &y, &self.dim) + tk_inner(&y, &y, &self.dim) * 0.5
    }

    /// `L` along `t₁`: its first derivative (`jvp`, `grad`) and its second
    /// (`jvp ∘ jvp`, `jvp ∘ grad`, `grad ∘ grad`) against central
    /// differences of the oracle, and with a second parameter the mixed
    /// `∂²L/∂t₁∂t₂` both ways against them and against each other: the
    /// Hessian is symmetric.
    pub(super) fn check_derivatives(
        &self,
        engine: &mut CpuEngine,
        what: &str,
        tracked: TrackedOp<'_, R, D>,
        oracle: OracleOp<'_, R, D>,
    ) where
        D: AdTangent<AdScalar>,
    {
        let (zero, one) = (D::from_real(0.0), D::from_real(1.0));
        let params = self.dirs.len();
        let (first, second, mixed) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let t = (0..params)
                    .map(|_| s.scalar_variable(zero))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut moved = self
                    .inputs
                    .iter()
                    .map(|input| s.constant(input))
                    .collect::<Result<Vec<_>, _>>()?;
                for (param, dirs) in t.iter().zip(&self.dirs) {
                    for (input, dir) in moved.iter_mut().zip(dirs) {
                        let step = s.constant(dir)?.scale(s, param).unwrap();
                        *input = input.axpby(s, one, &step, one).unwrap();
                    }
                }
                let y = tracked(s, &moved)?;
                let c = s.constant(self.c)?;
                let half = y.inner(s, &y).unwrap().mul(s, 0.5)?;
                let l = c.inner(s, &y).unwrap().add(s, &half)?;
                let forward = s.jvp(&l, &t[0], &one)?;
                let reverse = t
                    .iter()
                    .map(|param| s.grad(&l, param))
                    .collect::<Result<Vec<_>, _>>()?;
                let second = [
                    s.jvp(&forward, &t[0], &one)?,
                    s.jvp(&reverse[0], &t[0], &one)?,
                    s.grad(&reverse[0], &t[0])?,
                ];
                let mixed = if params > 1 {
                    vec![
                        s.jvp(&reverse[0], &t[1], &one)?,
                        s.jvp(&reverse[1], &t[0], &one)?,
                    ]
                } else {
                    Vec::new()
                };
                let read = |s: &AdSession<'_>, v: &AdScalar| s.value(v).unwrap().re;
                Ok::<_, Error>((
                    [read(s, &forward), read(s, &reverse[0])],
                    second.map(|v| read(s, &v)),
                    mixed.iter().map(|v| read(s, v)).collect::<Vec<_>>(),
                ))
            })
            .unwrap();
        let point = |first: f64, second: f64| {
            let mut t = vec![0.0; params];
            t[0] = first;
            if params > 1 {
                t[1] = second;
            }
            t
        };
        let terms = self.inputs[0].dense_data().unwrap().len();
        let magnitude = self.loss(engine, oracle, &point(0.0, 0.0)).norm().max(1.0);
        let want = richardson(|h| self.loss(engine, oracle, &point(h, 0.0))).re;
        for got in first {
            assert_close_scaled(what, got, want, terms, magnitude * 2.0 / STEP);
        }
        let nested = 4.0 * magnitude / (STEP * STEP);
        let want = richardson(|h| richardson(|k| self.loss(engine, oracle, &point(h + k, 0.0)))).re;
        for got in second {
            assert_close_scaled(what, got, want, terms, nested);
        }
        if let [one_way, other_way] = mixed[..] {
            let want = richardson(|h| richardson(|k| self.loss(engine, oracle, &point(k, h)))).re;
            for got in [one_way, other_way] {
                assert_close_scaled(what, got, want, terms, nested);
            }
            assert_close_scaled(what, one_way, other_way, terms, nested);
        }
    }

    /// The dot-product test toward each of the first `inputs` inputs: `Re
    /// inner(C, J δ) = Re inner(Jᵀ C, δ)` for `jvp` and `vjp`, `δ` the
    /// input's direction of `t₁`.
    pub(super) fn check_transpose(
        &self,
        engine: &mut CpuEngine,
        what: &str,
        inputs: usize,
        tracked: TrackedOp<'_, R, D>,
    ) {
        let pairs = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let variables = self
                    .inputs
                    .iter()
                    .map(|input| s.variable(input))
                    .collect::<Result<Vec<_>, _>>()?;
                let y = tracked(s, &variables)?;
                let mut pairs = Vec::new();
                for (input, wrt) in variables.iter().enumerate().take(inputs) {
                    let along = s.jvp(&y, wrt, self.dirs[0][input])?;
                    let back = s.vjp(&y, wrt, self.c)?;
                    pairs.push((input, s.value(&along)?, s.value(&back)?));
                }
                Ok::<_, Error>(pairs)
            })
            .unwrap();
        let terms = self.inputs[0].dense_data().unwrap().len();
        for (input, along, back) in pairs {
            let lhs = tk_inner(self.c, &along, &self.dim).re;
            let rhs = tk_inner(&back, self.dirs[0][input], &self.dim).re;
            assert_close_scaled(&format!("{what} input {input}"), lhs, rhs, terms, 4.0);
        }
    }
}

/// The tracked factors are the untracked ones bit for bit.
pub(super) fn check_values<F, R, D>(engine: &mut CpuEngine, fixture: &FactorFixture<R, D, F>)
where
    F: Factorization,
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let untracked = F::untracked(engine, &fixture.a).unwrap();
    let tracked = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let a = s.variable(&fixture.a)?;
            let f = F::tracked(s, &a).unwrap();
            F::parts(&f)
                .into_iter()
                .map(|t| s.value(t))
                .collect::<Result<Vec<_>, _>>()
        })
        .unwrap();
    for (tracked, untracked) in tracked.iter().zip(F::parts(&untracked)) {
        assert_eq!(
            tracked.dense_data().unwrap(),
            untracked.dense_data().unwrap()
        );
    }
}

#[test]
fn factor_values_match_untracked() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let eigh = factor_fixture::<EighOp, _, Complex64>(engine, &leg, (2, 2), su2_dim, None);
    check_values(engine, &eigh);
    let svd = factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    check_values(engine, &svd);
    let qr = factor_fixture::<QrOp<false>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_values(engine, &qr);
    let lq = factor_fixture::<QrOp<true>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_values(engine, &lq);
    let left = factor_fixture::<PolarOp<false>, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    check_values(engine, &left);
    let right = factor_fixture::<PolarOp<true>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_values(engine, &right);
}

/// `bad`, an input outside `F`'s domain, is refused by the tracked
/// factorization with the untracked kernel's error.
pub(super) fn check_bad_input<F, R, D>(engine: &mut CpuEngine, bad: &TensorMap<R, D>)
where
    F: Factorization,
    R: TensorRule<D> + Send + Sync + std::fmt::Debug,
    D: FactorizationScalar + SpectrumMagnitude,
    FacadeError<R>: PartialEq,
{
    let untracked = F::untracked(engine, bad).err();
    assert!(
        untracked.is_some(),
        "the untracked kernel accepted the input"
    );
    let tracked = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let bad = s.variable(bad)?;
            Ok::<_, Error>(F::tracked(s, &bad).err())
        })
        .unwrap();
    assert_eq!(tracked, untracked);
}

/// A non-Hermitian input to `eigh_full`, a nonfinite one to `svd_compact`
/// and `left_polar`, a wide one to `left_polar` and a tall one to
/// `right_polar`.
#[test]
fn factor_bad_input_refused() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let eigh = factor_fixture::<EighOp, _, Complex64>(engine, &leg, (2, 2), su2_dim, None);
    let skewed = eigh
        .a
        .axpby(engine, Complex64::ONE, &eigh.delta, Complex64::i())
        .unwrap();
    check_bad_input::<EighOp, _, _>(engine, &skewed);
    let svd = factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    let mut data = svd.a.dense_data().unwrap().to_vec();
    data[0] = Complex64::new(f64::NAN, 0.0);
    check_bad_input::<SvdOp, _, _>(engine, &svd.a.with_data(data));
    let wide = factor_fixture::<PolarOp<true>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_bad_input::<PolarOp<false>, _, _>(engine, &wide.a);
    let tall = factor_fixture::<PolarOp<false>, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    check_bad_input::<PolarOp<true>, _, _>(engine, &tall.a);
    let mut data = tall.a.dense_data().unwrap().to_vec();
    data[0] = Complex64::new(f64::NAN, 0.0);
    check_bad_input::<PolarOp<false>, _, _>(engine, &tall.a.with_data(data));
}

/// A tracked factorization needs the session's tolerances.
#[test]
fn tolerance_required() {
    let engine = &mut CpuEngine::serial();
    let fixture = factor_fixture::<EighOp, _, f64>(engine, &u1_leg_2_3_2(), (1, 1), |_| 1.0, None);
    let refused = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let a = s.variable(&fixture.a)?;
            Ok::<_, Error>(EighOp::tracked(s, &a).unwrap_err())
        })
        .unwrap();
    assert!(
        matches!(&refused, Error::InvalidArgument(reason) if reason.contains("set_factorization_tol")),
        "{refused:?}"
    );
}

#[test]
fn malformed_tolerance_refused() {
    let refused = AdRuntime::new()
        .unwrap()
        .session(&mut CpuEngine::serial(), |s| {
            Ok::<_, Error>(s.set_factorization_tol(broadened(0.0)).unwrap_err())
        })
        .unwrap();
    assert!(
        matches!(&refused, Error::InvalidArgument(reason) if reason.contains("epsilon")),
        "{refused:?}"
    );
}

/// A gauge-dependent loss of a degenerate spectrum, refused under `Strict`
/// and cautioned under `Broadened` ([`FactorFixture::check_gauge_refusal`]).
#[test]
fn degenerate_gauge_refused() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2) = (u1_leg_2_3_2(), su2_leg_2_2_1());
    let some: Option<&dyn Fn(usize) -> Vec<f64>> = Some(&degenerate);
    let f = factor_fixture::<EighOp, _, Complex64>(engine, &u1, (2, 2), |_| 1.0, some);
    f.check_gauge(engine);
    let f = factor_fixture::<EighOp, _, f64>(engine, &su2, (2, 2), su2_dim, some);
    f.check_gauge(engine);
    let f = factor_fixture::<SvdOp, _, Complex64>(engine, &u1, (2, 1), |_| 1.0, some);
    f.check_gauge(engine);
    let f = factor_fixture::<SvdOp, _, f64>(engine, &su2, (1, 2), su2_dim, some);
    f.check_gauge(engine);
}

/// `Broadened` with `ε` far below every squared gap is the exact rule: the
/// losses pass central differences and nothing is cautioned.
#[test]
fn broadened_small_epsilon_exact() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let tol = broadened(1e-12);
    let separated: Option<&dyn Fn(usize) -> Vec<f64>> = Some(&super::eigh::separated);
    let f = factor_fixture::<EighOp, _, Complex64>(engine, &leg, (2, 2), su2_dim, separated);
    super::eigh::check(engine, &f, tol);
    let f = factor_fixture::<SvdOp, _, Complex64>(engine, &leg, (2, 1), su2_dim, Some(&descending));
    super::svd::check(engine, &f, tol);
}
