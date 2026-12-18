//! Tracked `eigh_full`: MatrixAlgebraKit's pullback on every coupled sector,
//! against central differences of gauge-invariant losses of the untracked
//! decomposition, and the degeneracy policies on exactly degenerate spectra.

use super::factor::*;
use super::*;

type Fixture<R, D> = FactorFixture<R, D, EighOp>;

/// Ascending, gaps of `0.75`, the smallest `0.1`.
pub(super) fn separated(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.75 * i as f64 + 0.1).collect()
}

/// `D³`, whose trace is `Σ_c dim(c) Σ λ³`: the cotangent reaches `D` alone.
fn cube<R, D, S>(cx: &mut impl ExecContext, f: &Eigh<TensorMap<R, D, S>>) -> TensorMap<R, D, S>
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

/// The three losses `Re tr(D³)`, `Re inner(C, V D² V†)` and `Re inner(P,
/// V₀ V₀†)` against central differences under `tol`, with no caution.
pub(super) fn check<R, D>(engine: &mut CpuEngine, fixture: &Fixture<R, D>, tol: FactorizationAdTol)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    fixture.check_loss(engine, tol, &|s, f| cube(s, f).tr(s).unwrap(), &|e, f| {
        cube(e, f).tr(e).unwrap().widen_complex()
    });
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
    fixture.check_projector(engine, tol, 1);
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
        .grad(engine, STRICT, &|s, f| rebuilt_square(s, f).tr(s).unwrap())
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
