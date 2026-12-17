//! Tracked `eigh_full`: MatrixAlgebraKit's pullback on every coupled sector,
//! against central differences of gauge-invariant losses of the untracked
//! decomposition, and the degeneracy policies on exactly degenerate spectra.
//!
//! A fixture is `A = W Λ W†` with `W` the eigenvectors of a random
//! Hermitian tensor and `Λ` a chosen diagonal on its bond, so the spectrum
//! (and every gap) is set by hand; perturbations are random Hermitian
//! tensors, so `A ± hδ` stays in `eigh_full`'s domain.

use super::*;

/// The tolerances of every nondegenerate check: a degenerate pair would
/// have a gap below `1e-10`, a zero singular value or pivot would be below
/// `1e-10`; a gauge-invariant loss has a gauge part at rounding level.
pub(super) const STRICT: FactorizationAdTol = FactorizationAdTol {
    degeneracy_atol: 1e-10,
    rank_atol: 1e-10,
    gauge_atol: 1e-8,
    policy: DegeneracyPolicy::Strict,
};

const EPSILON: f64 = 1e-6;

struct Spectral<R: TypedSectorAdmission, D> {
    a: TensorMap<R, D>,
    delta: TensorMap<R, D>,
    /// A Hermitian constant on `A`'s space.
    c: TensorMap<R, D>,
    dim: fn(&R::Sector) -> f64,
}

fn hermitian<R, D>(engine: &mut CpuEngine, x: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    let adjoint = x.adjoint(engine).unwrap().materialize(engine).unwrap();
    x.axpby(engine, D::from_real(0.5), &adjoint, D::from_real(0.5))
        .unwrap()
}

/// The untracked decomposition with a dense `d`, as a tracked one returns
/// it.
fn eigh<R, D>(engine: &mut CpuEngine, a: &TensorMap<R, D>) -> Eigh<TensorMap<R, D>>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let (rows, cols) = roles(a);
    let Eigh { d, v } = a
        .eigh_full(engine, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();
    Eigh {
        d: d.materialize(engine).unwrap(),
        v,
    }
}

pub(super) fn roles<R, D, S: TensorStorage<D>>(a: &TensorMap<R, D, S>) -> (Vec<usize>, Vec<usize>) {
    let nout = a.codomain_rank();
    ((0..nout).collect(), (nout..a.rank()).collect())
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

/// `legs.0 ← legs.0` copies of `leg`, with spectrum `values(n)` in every
/// coupled sector of order `n`.
fn spectral<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    legs: usize,
    dim: fn(&R::Sector) -> f64,
    values: &dyn Fn(usize) -> Vec<f64>,
) -> Spectral<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
{
    let runtime = Runtime::new();
    let mut rand = |seed| {
        let x = TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; legs],
            vec![leg; legs],
            seed,
        )
        .unwrap();
        hermitian(engine, &x)
    };
    let (w, delta, c) = (rand(1), rand(3), rand(2));
    let Eigh { d, v: w } = eigh(engine, &w);
    let lambda = with_diagonal(&d, values);
    let w_adjoint = w.adjoint(engine).unwrap();
    let a = w
        .compose(engine, &lambda)
        .unwrap()
        .compose(engine, &w_adjoint)
        .unwrap();
    Spectral {
        a: hermitian(engine, &a),
        delta,
        c,
        dim,
    }
}

/// Gaps of at least `0.75` in every sector.
fn separated(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.75 * i as f64 + 0.1).collect()
}

/// One loss of the decomposition, tracked and untracked.
type TrackedLoss<R, D> =
    fn(&mut AdSession<'_>, &Eigh<TensorMap<R, D, Tracked>>, &TensorMap<R, D>) -> AdScalar;
type Loss<R, D> = fn(&mut CpuEngine, &Eigh<TensorMap<R, D>>, &TensorMap<R, D>) -> Complex64;

/// `Re tr(D³) = Σ_c dim(c) Σ λ³`: the cotangent reaches `D` alone.
fn spectral_sum<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Eigh<TensorMap<R, D, S>>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    f.d.compose(&mut *cx, &f.d)
        .unwrap()
        .compose(&mut *cx, &f.d)
        .unwrap()
}

/// `V D² V†`: gauge-invariant, with cotangents on both factors.
fn rebuilt_square<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Eigh<TensorMap<R, D, S>>,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let v_adjoint = f.v.adjoint(&mut *cx).unwrap();
    f.v.compose(&mut *cx, &f.d)
        .unwrap()
        .compose(&mut *cx, &f.d)
        .unwrap()
        .compose(&mut *cx, &v_adjoint)
        .unwrap()
}

/// `P = V₀ V₀†`, the projector onto the lowest eigenvector of every
/// sector: invariant under the eigenvectors' phases, and not a polynomial
/// in `A`.
fn projector<R, D, S>(cx: &mut impl ExecContext, f: &Eigh<TensorMap<R, D, S>>) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    lowest_projector(cx, f, 1)
}

/// The projector onto the lowest `count` eigenvectors of every sector
/// (all of a smaller one).
fn lowest_projector<R, D, S>(
    cx: &mut impl ExecContext,
    f: &Eigh<TensorMap<R, D, S>>,
    count: usize,
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    let bond = f.v.domain()[0].clone();
    let lowest = LegSelection::try_new(
        &bond,
        bond.sectors()
            .unwrap()
            .into_iter()
            .zip(bond.degeneracies().iter().copied())
            .map(|(sector, n)| (sector, 0..count.min(n))),
    )
    .unwrap();
    let kept =
        f.v.restrict_leg(&mut *cx, &[(f.v.codomain_rank(), &lowest)])
            .unwrap();
    let adjoint = kept.adjoint(&mut *cx).unwrap();
    kept.compose(&mut *cx, &adjoint).unwrap()
}

/// The three losses: `Re tr(D³)`, `Re inner(C, V D² V†)` and
/// `Re inner(C, V₀ V₀†)`.
fn losses<R, D>() -> [(TrackedLoss<R, D>, Loss<R, D>); 3]
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar,
{
    [
        (
            |s, f, _| spectral_sum(s, f).tr(s).unwrap(),
            |e, f, _| spectral_sum(e, f).tr(e).unwrap().widen_complex(),
        ),
        (
            |s, f, c| {
                let c = s.constant(c).unwrap();
                let y = rebuilt_square(s, f);
                c.inner(s, &y).unwrap()
            },
            |e, f, c| {
                let y = rebuilt_square(e, f);
                c.inner(e, &y).unwrap().widen_complex()
            },
        ),
        (
            |s, f, c| {
                let c = s.constant(c).unwrap();
                let y = projector(s, f);
                c.inner(s, &y).unwrap()
            },
            |e, f, c| {
                let y = projector(e, f);
                c.inner(e, &y).unwrap().widen_complex()
            },
        ),
    ]
}

impl<R, D> Spectral<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    /// The gradient of `tracked` under `tol`, and the session's cautions.
    fn grad(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<R, D>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        self.grad_on(&AdRuntime::new().unwrap(), engine, tol, tracked)
    }

    /// [`Self::grad`] in a new session of `ad`.
    fn grad_on(
        &self,
        ad: &AdRuntime,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<R, D>,
    ) -> Result<(TensorMap<R, D>, Vec<Caution>), Error> {
        ad.session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let a = s.variable(&self.a)?;
            let (rows, cols) = roles(&a);
            let f = a.eigh_full(s, &rows, &cols, HermitianTol::DEFAULT).unwrap();
            let loss = tracked(s, &f, &self.c);
            let grad = s.grad(&loss, &a)?;
            Ok((grad, s.cautions()))
        })
    }

    /// `(L(A + hδ) − L(A − hδ)) / 2h`, extrapolated from `h` and `h/2`.
    fn central(&self, engine: &mut CpuEngine, loss: Loss<R, D>) -> f64 {
        let at = |engine: &mut CpuEngine, step: f64| {
            let mut value = |step: f64| {
                let a = self
                    .a
                    .axpby(engine, D::from_real(1.0), &self.delta, D::from_real(step))
                    .unwrap();
                let f = eigh(engine, &a);
                loss(engine, &f, &self.c).re
            };
            (value(step) - value(-step)) / (2.0 * step)
        };
        let (full, half) = (at(engine, STEP), at(engine, STEP / 2.0));
        (4.0 * half - full) / 3.0
    }

    /// Every loss: `Re inner(grad, δ)` in TensorKit's metric equals the
    /// central difference, and no caution is recorded. Returns the
    /// gradient of `Re inner(C, V D² V†)`.
    fn check(&self, engine: &mut CpuEngine) -> TensorMap<R, D> {
        self.check_under(engine, STRICT)
    }

    /// [`Self::check`] under `tol`.
    fn check_under(&self, engine: &mut CpuEngine, tol: FactorizationAdTol) -> TensorMap<R, D> {
        let mut rebuilt = None;
        for (index, (tracked, loss)) in losses::<R, D>().into_iter().enumerate() {
            let grad = self.check_loss(engine, tol, tracked, loss);
            if index == 1 {
                rebuilt = Some(grad);
            }
        }
        rebuilt.unwrap()
    }

    /// The gradient of one loss under `tol` against its central difference,
    /// with no caution recorded.
    fn check_loss(
        &self,
        engine: &mut CpuEngine,
        tol: FactorizationAdTol,
        tracked: TrackedLoss<R, D>,
        loss: Loss<R, D>,
    ) -> TensorMap<R, D> {
        let (grad, cautions) = self.grad(engine, tol, tracked).unwrap();
        assert!(cautions.is_empty(), "{cautions:?}");
        let expected = self.central(engine, loss);
        let got = tk_inner(&grad, &self.delta, &self.dim).re;
        let terms = self.a.dense_data().unwrap().len();
        assert_close_scaled("grad", got, expected, terms, 2.0 / STEP);
        grad
    }
}

#[test]
fn eigh_derivatives_u1() {
    let engine = &mut CpuEngine::serial();
    spectral::<_, f64>(engine, &u1_leg(), 2, |_| 1.0, &separated).check(engine);
    spectral::<_, Complex64>(engine, &u1_leg(), 2, |_| 1.0, &separated).check(engine);
}

/// `V ⊗ V ← V ⊗ V` couples to spin 0 through 2 with blocks of several
/// fusion trees each, so `dim(c)` reaches 5.
#[test]
fn eigh_derivatives_su2() {
    let engine = &mut CpuEngine::serial();
    spectral::<_, f64>(engine, &su2_leg(), 2, su2_dim, &separated).check(engine);
    spectral::<_, Complex64>(engine, &su2_leg(), 2, su2_dim, &separated).check(engine);
}

#[test]
fn eigh_derivatives_fermionic() {
    let engine = &mut CpuEngine::serial();
    spectral::<_, f64>(engine, &fermion_leg(), 2, |_| 1.0, &separated).check(engine);
    spectral::<_, Complex64>(engine, &fermion_leg(), 2, |_| 1.0, &separated).check(engine);
}

/// SU(3) through checked Generic fusion: the factor spaces are staged by
/// the checked mode's own compact-factor plan.
#[cfg(feature = "cgc-gen")]
#[test]
fn eigh_derivatives_su3() {
    let engine = &mut CpuEngine::serial();
    let (leg, dim) = su3_leg();
    spectral::<_, f64>(engine, &leg, 1, dim, &separated).check(engine);
    spectral::<_, Complex64>(engine, &leg, 1, dim, &separated).check(engine);
}

/// Negative control: the flat-metric gradient of `Re inner(C, V D² V†)`
/// fails the TensorKit-metric oracle on SU(2), though the TensorKit one
/// passes it (`eigh_derivatives_su2`).
#[test]
fn flat_metric_eigh_fails_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, f64>(engine, &su2_leg(), 2, su2_dim, &separated);
    let flat = flat_metric(&fixture.check(engine), su2_dim);
    let expected = fixture.central(engine, losses()[1].1);
    let got = tk_inner(&flat, &fixture.delta, &su2_dim).re;
    assert!(
        (got - expected).abs() > 1e-3 * expected.abs(),
        "the flat-metric gradient {got} passed the oracle {expected}"
    );
}

/// The tracked factors are the untracked ones bit for bit (`d` dense), and
/// a non-Hermitian input is refused with the untracked error.
#[test]
fn tracked_eigh_runs_the_untracked_kernel() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, Complex64>(engine, &su2_leg(), 2, su2_dim, &separated);
    let skewed = fixture
        .a
        .axpby(
            engine,
            Complex64::ONE,
            &fixture.delta,
            Complex64::new(0.0, 1.0),
        )
        .unwrap();
    let (rows, cols) = roles(&skewed);
    let untracked_error = skewed
        .eigh_full(engine, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap_err();
    let untracked = eigh(engine, &fixture.a);
    let ad = AdRuntime::new().unwrap();
    let (d, v, error) = ad
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let a = s.variable(&fixture.a)?;
            let f = a.eigh_full(s, &rows, &cols, HermitianTol::DEFAULT)?;
            let skewed = s.variable(&skewed)?;
            let error = skewed
                .eigh_full(s, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap_err();
            Ok::<_, Error>((s.value(&f.d)?, s.value(&f.v)?, error))
        })
        .unwrap();
    assert_eq!(d.dense_data().unwrap(), untracked.d.dense_data().unwrap());
    assert_eq!(v.dense_data().unwrap(), untracked.v.dense_data().unwrap());
    assert_eq!(error, untracked_error);
}

/// A tracked factorization needs the session's tolerances; malformed ones
/// are refused; and forward mode through `eigh_full` is refused.
#[test]
fn tracked_eigh_refusals() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, f64>(engine, &u1_leg(), 1, |_| 1.0, &separated);
    let ad = AdRuntime::new().unwrap();
    let (unset, malformed, forward) = ad
        .session(engine, |s| {
            let a = s.variable(&fixture.a)?;
            let (rows, cols) = roles(&a);
            let unset = a
                .eigh_full(s, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap_err();
            let malformed = s
                .set_factorization_tol(FactorizationAdTol {
                    policy: DegeneracyPolicy::Broadened { epsilon: 0.0 },
                    ..STRICT
                })
                .unwrap_err();
            s.set_factorization_tol(STRICT)?;
            let f = a.eigh_full(s, &rows, &cols, HermitianTol::DEFAULT)?;
            let forward = s.jvp(&f.v, &a, &fixture.delta).unwrap_err();
            Ok::<_, Error>((unset, malformed, forward))
        })
        .unwrap();
    assert!(
        matches!(&unset, Error::InvalidArgument(reason) if reason.contains("set_factorization_tol")),
        "{unset:?}"
    );
    assert!(
        matches!(&malformed, Error::InvalidArgument(reason) if reason.contains("epsilon")),
        "{malformed:?}"
    );
    assert_eq!(
        forward,
        Error::UnsupportedAutodiff {
            operation: "eigh_full in forward mode"
        }
    );
}

/// Every eigenvalue `2`: each sector is one degenerate subspace.
fn degenerate(n: usize) -> Vec<f64> {
    vec![2.0; n]
}

/// `Re inner(C_V, V)` with the constant [`c_on_v`]: it changes with the
/// basis chosen in a degenerate subspace.
fn gauge_dependent<R, D>() -> TrackedLoss<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar,
{
    |s, f, _| {
        let v = s.value(&f.v).unwrap();
        let c = s.constant(&c_on_v(&v)).unwrap();
        c.inner(s, &f.v).unwrap()
    }
}

/// A fixed dense tensor on `v`'s space, `sin(0.7 k) + i cos(1.3 k)` at
/// payload index `k` (its real part for a real payload).
fn c_on_v<R, D: TensorScalar>(v: &TensorMap<R, D>) -> TensorMap<R, D> {
    let data = (0..v.dense_data().unwrap().len())
        .map(|k| {
            let k = k as f64;
            <D as FactorScalar>::from_complex64(Complex64::new((0.7 * k).sin(), (1.3 * k).cos()))
        })
        .collect();
    v.with_data(data)
}

/// The gauge residual MatrixAlgebraKit's `eigh_pullback!` measures
/// (`src/pullbacks/eigh.jl:25-27`), written out per sector from the
/// untracked factors for a loss whose `V` cotangent is `C_V`: the largest
/// `|(X − X†)/2|_ij` with `X = V†C_V` over pairs closer than the
/// degeneracy tolerance, the diagonal included.
fn gauge_residuals<R, D>(
    engine: &mut CpuEngine,
    f: &Eigh<TensorMap<R, D>>,
    c_v: &TensorMap<R, D>,
) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TensorRule<D>,
    D: FactorizationScalar,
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

/// A gauge-dependent loss of a degenerate spectrum: `Strict` refuses it
/// with the first sector over `gauge_atol` and its residual; `Broadened`
/// returns a finite gradient and records one caution per such sector, with
/// the residual, `ε` and a gap below the degeneracy tolerance.
fn check_degenerate<R, D>(engine: &mut CpuEngine, fixture: &Spectral<R, D>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    let tracked = gauge_dependent::<R, D>();
    let f = eigh(engine, &fixture.a);
    let c_v = c_on_v(&f.v);
    let over: Vec<_> = gauge_residuals(engine, &f, &c_v)
        .into_iter()
        .filter(|&(_, residual)| residual > STRICT.gauge_atol)
        .collect();
    assert!(!over.is_empty(), "no sector is gauge-dependent");
    let terms = fixture.a.dense_data().unwrap().len();

    let refused = fixture.grad(engine, STRICT, tracked).unwrap_err();
    let Error::GaugeDependentCotangent {
        operation,
        sector,
        magnitude,
    } = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!((operation, sector), ("eigh_full", over[0].0));
    assert_close_scaled("magnitude", magnitude, over[0].1, terms, 1.0);

    let broadened = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: EPSILON },
        ..STRICT
    };
    let (grad, cautions) = fixture.grad(engine, broadened, tracked).unwrap();
    assert!(grad
        .dense_data()
        .unwrap()
        .iter()
        .all(|value| value.widen_complex().is_finite()));
    assert_eq!(cautions.len(), over.len());
    for (caution, &(sector, residual)) in cautions.iter().zip(&over) {
        assert_eq!(
            (caution.operation, caution.sector, caution.epsilon),
            ("eigh_full", sector, EPSILON)
        );
        assert!(
            caution.smallest_gap < STRICT.degeneracy_atol || caution.smallest_gap.is_infinite()
        );
        assert_close_scaled("residual", caution.gauge_residual, residual, terms, 1.0);
    }
}

#[test]
fn degenerate_gauge_dependent_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, Complex64>(engine, &u1_leg(), 2, |_| 1.0, &degenerate);
    check_degenerate(engine, &fixture);
}

#[test]
fn degenerate_gauge_dependent_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, f64>(engine, &su2_leg(), 2, su2_dim, &degenerate);
    check_degenerate(engine, &fixture);
}

/// A gauge-invariant loss of a degenerate spectrum passes `Strict`:
/// `Re tr(V D² V†) = tr(A²)`, whose TensorKit gradient is `2A`.
#[test]
fn degenerate_gauge_invariant_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, Complex64>(engine, &su2_leg(), 2, su2_dim, &|n| {
        (0..n).map(|i| if i < 2 { 1.0 } else { 2.0 }).collect()
    });
    let (grad, cautions) = fixture
        .grad(engine, STRICT, |s, f, _| {
            rebuilt_square(s, f).tr(s).unwrap()
        })
        .unwrap();
    assert!(cautions.is_empty());
    let expected = fixture.a.scale(engine, Complex64::new(2.0, 0.0)).unwrap();
    let data = expected.dense_data().unwrap();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), data, data.len(), 8.0);
}

/// `Broadened` with `ε` far below every squared gap is the exact rule: the
/// losses pass central differences and nothing is cautioned.
#[test]
fn broadened_separated_matches_differences_su2() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, Complex64>(engine, &su2_leg(), 2, su2_dim, &separated);
    let tol = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: 1e-12 },
        ..STRICT
    };
    fixture.check_under(engine, tol);
}

/// `ε` comparable to the squared gaps changes the factors by more than one
/// part in a million, so every sector with a present off-diagonal term is
/// cautioned, with its smallest gap.
#[test]
fn broadened_material_change_cautioned_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, f64>(engine, &u1_leg(), 2, |_| 1.0, &separated);
    let tol = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: 0.1 },
        ..STRICT
    };
    let (_, cautions) = fixture.grad(engine, tol, losses()[2].0).unwrap();
    assert!(!cautions.is_empty());
    for caution in &cautions {
        assert_eq!((caution.operation, caution.epsilon), ("eigh_full", 0.1));
        assert_close_scaled("gap", caution.smallest_gap, 0.75, 8, 1.0);
    }
}

/// Strict on a degenerate spectrum through the projector onto a whole
/// degenerate subspace (the two lowest, equal, eigenvalues of each sector):
/// the gauge part vanishes, the factors between the subspace and the rest
/// are exact, and the gradient passes central differences.
#[test]
fn degenerate_subspace_projector_su2() {
    let engine = &mut CpuEngine::serial();
    check_subspace_projector::<f64>(engine);
    check_subspace_projector::<Complex64>(engine);
}

fn check_subspace_projector<D: FactorizationScalar + Numeric>(engine: &mut CpuEngine) {
    let values = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| if i < 2 { 0.5 } else { 0.75 * i as f64 })
            .collect()
    };
    let fixture = spectral::<_, D>(engine, &su2_leg(), 2, su2_dim, &values);
    fixture.check_loss(
        engine,
        STRICT,
        |s, f, c| {
            let c = s.constant(c).unwrap();
            let y = lowest_projector(s, f, 2);
            c.inner(s, &y).unwrap()
        },
        |e, f, c| {
            let y = lowest_projector(e, f, 2);
            c.inner(e, &y).unwrap().widen_complex()
        },
    );
}

/// Sessions of one `AdRuntime` share its cached derivative programs, and
/// each still gets its own record: `Broadened` cautions and `Strict`
/// refusals reach every session, not only the first.
#[test]
fn every_session_gets_its_record_u1() {
    let engine = &mut CpuEngine::serial();
    let fixture = spectral::<_, Complex64>(engine, &u1_leg(), 2, |_| 1.0, &degenerate);
    let broadened = FactorizationAdTol {
        policy: DegeneracyPolicy::Broadened { epsilon: EPSILON },
        ..STRICT
    };
    let ad = AdRuntime::new().unwrap();
    for _ in 0..3 {
        let (_, cautions) = fixture
            .grad_on(&ad, engine, broadened, gauge_dependent())
            .unwrap();
        assert!(!cautions.is_empty());
    }
    for _ in 0..3 {
        let refused = fixture
            .grad_on(&ad, engine, STRICT, gauge_dependent())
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
fn milder_caution_keeps_the_worst() {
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
