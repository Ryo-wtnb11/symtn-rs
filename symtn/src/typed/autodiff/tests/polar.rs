//! Tracked `left_polar` and `right_polar`: the regrouped MatrixAlgebraKit
//! pushforward and pullback per coupled sector against central differences
//! of the untracked factors and against closed forms (`Re tr P` is the
//! nuclear norm, `Re tr P²` is `inner(A, A)`, `W P` is `A`), the rank cut
//! and its checks on rank-deficient sectors, and [`SylvesterOp`] against a
//! dense per-sector solve of its equation.

use super::super::polar::{sylvester, Solve};
use super::factor::*;
use super::*;

type Fixture<R, D, const RIGHT: bool> = FactorFixture<R, D, PolarOp<RIGHT>>;

/// The isometry: `w`, or `wh` for right polar.
fn isometry<T, const RIGHT: bool>(f: &[T; 2]) -> &T {
    &f[usize::from(RIGHT)]
}

/// The positive factor `p`.
fn positive<T, const RIGHT: bool>(f: &[T; 2]) -> &T {
    &f[usize::from(!RIGHT)]
}

/// `W P` (`P Wᴴ` for right polar), which is `A`.
fn rebuilt<R, D, S, const RIGHT: bool>(
    cx: &mut impl ExecContext,
    f: &[TensorMap<R, D, S>; 2],
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D>,
{
    f[0].compose(&mut *cx, &f[1]).unwrap()
}

/// `W Wᴴ` (`Wᴴᴴ Wᴴ` for right polar): the projector onto `W`'s range,
/// the identity on a square block.
fn projector<R, D, S, const RIGHT: bool>(
    cx: &mut impl ExecContext,
    f: &[TensorMap<R, D, S>; 2],
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    let w = isometry::<_, RIGHT>(f);
    let adjoint = w.adjoint(&mut *cx).unwrap();
    if RIGHT {
        adjoint.compose(&mut *cx, w).unwrap()
    } else {
        w.compose(&mut *cx, &adjoint).unwrap()
    }
}

/// `Re inner(C, W)`, `Re inner(C, P)` and `Re inner(C, W Wᴴ)` against
/// central differences, by `grad` and by `jvp`, with no caution.
fn check_first<R, D, const RIGHT: bool>(engine: &mut CpuEngine, f: &Fixture<R, D, RIGHT>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let w: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| against_c(s, isometry::<_, RIGHT>(f));
    let w_loss: Loss<'_, R, D, PolarOp<RIGHT>> = &|e, f| {
        let w = isometry::<_, RIGHT>(f);
        c_on(w).inner(e, w).unwrap().widen_complex()
    };
    let p: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| against_c(s, positive::<_, RIGHT>(f));
    let p_loss: Loss<'_, R, D, PolarOp<RIGHT>> = &|e, f| {
        let p = positive::<_, RIGHT>(f);
        c_on(p).inner(e, p).unwrap().widen_complex()
    };
    let projected: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| {
        let y = projector::<_, _, _, RIGHT>(s, f);
        against_c(s, &y)
    };
    let projected_loss: Loss<'_, R, D, PolarOp<RIGHT>> = &|e, f| {
        let y = projector::<_, _, _, RIGHT>(e, f);
        c_on(&y).inner(e, &y).unwrap().widen_complex()
    };
    for (tracked, loss) in [(w, w_loss), (p, p_loss), (projected, projected_loss)] {
        f.check_loss(engine, STRICT, tracked, loss);
        f.check_jvp(engine, STRICT, tracked, loss);
    }
}

/// [`check_first`] on every fixture: left polar on tall (`V ⊗ V ← V`) and
/// square blocks, right polar on wide and square ones, SU(2) also on its
/// multi-tree `V ⊗ V ← V ⊗ V`; U(1), SU(2) (a dropped `dim(c)` shows as a
/// wrong weight), fℤ₂ ⊠ U(1) and SU(3) through checked Generic fusion; real
/// and complex; [`descending`] values and [`degenerate`] ones, where every
/// singular value is equal (the isometry up to scale) and an SVD-based rule
/// would be wrong.
#[test]
fn polar_first_order() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let spectra: [&dyn Fn(usize) -> Vec<f64>; 2] = [&descending, &degenerate];
    macro_rules! run {
        ($leg:expr, $dim:expr, $($scalar:ty),*) => {$(
            for values in spectra {
                for shape in [(2, 1), (1, 1)] {
                    let f = factor_fixture::<PolarOp<false>, _, $scalar>(
                        engine, $leg, shape, $dim, Some(values),
                    );
                    check_first(engine, &f);
                    let f = factor_fixture::<PolarOp<true>, _, $scalar>(
                        engine, $leg, (shape.1, shape.0), $dim, Some(values),
                    );
                    check_first(engine, &f);
                }
            }
        )*};
    }
    run!(&u1, |_| 1.0, f64, Complex64);
    run!(&su2, su2_dim, f64, Complex64);
    run!(&fermion, |_| 1.0, f64, Complex64);
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &su2,
        (2, 2),
        su2_dim,
        Some(&descending),
    );
    check_first(engine, &f);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        let f = factor_fixture::<PolarOp<false>, _, Complex64>(
            engine,
            &leg,
            (1, 1),
            su3_dim,
            Some(&descending),
        );
        check_first(engine, &f);
        let f = factor_fixture::<PolarOp<true>, _, f64>(
            engine,
            &leg,
            (1, 1),
            su3_dim,
            Some(&descending),
        );
        check_first(engine, &f);
    }
}

/// `d² ‖A + tδ‖_* / dt²` at `t = 0` for a full-rank `A` with at least as
/// many rows as columns in every sector, from its compact SVD `U Σ Vᴴ`:
/// `Σ_c dim(c) [Σ_ij |K_ij − conj(K_ji)|² / (2(σ_i + σ_j)) + Σ_j ‖X_j‖² /
/// σ_j]` with `K = Uᴴ δ V` and `X = (1 − UUᴴ) δ V`, the sum weighted by
/// `dim(c)` through `tr`.
fn nuclear_second<R, D>(engine: &mut CpuEngine, a: &TensorMap<R, D>, delta: &TensorMap<R, D>) -> f64
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let Svd { u, s, vh } = SvdOp::untracked(engine, a).unwrap();
    let v = vh.adjoint(engine).unwrap();
    let dv = delta.compose(engine, &v).unwrap();
    let k = u.adjoint(engine).unwrap().compose(engine, &dv).unwrap();
    let uk = u.compose(engine, &k).unwrap();
    let x = dv
        .axpby(engine, D::from_real(1.0), &uk, D::from_real(-1.0))
        .unwrap();
    let (s_data, k_data, x_data) = (
        s.dense_data().unwrap(),
        k.dense_data().unwrap(),
        x.dense_data().unwrap(),
    );
    let x_blocks = blocks(&x);
    let mut terms = vec![D::from_real(0.0); s_data.len()];
    for (sector, start, n, _) in blocks(&s) {
        let at = |i: usize, j: usize| k_data[start + i + j * n].widen_complex();
        let sigma = |i: usize| s_data[start + i * (n + 1)].widen_complex().re;
        let &(_, x_start, rows, _) = x_blocks.iter().find(|b| b.0 == sector).unwrap();
        let mut value = 0.0;
        for j in 0..n {
            for i in 0..n {
                value += (at(i, j) - at(j, i).conj()).norm_sqr() / (2.0 * (sigma(i) + sigma(j)));
            }
            let column: f64 = (0..rows)
                .map(|row| x_data[x_start + row + j * rows].widen_complex().norm_sqr())
                .sum();
            value += column / sigma(j);
        }
        terms[start] = D::from_real(value);
    }
    s.with_data(terms).tr(engine).unwrap().widen_complex().re
}

/// Each coupled sector's `(sector, start, rows, cols)` of a dense payload.
fn blocks<R, D>(t: &TensorMap<R, D>) -> Vec<(crate::sector::SectorId, usize, usize, usize)>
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

/// `t`'s adjoint, materialized.
fn adjoint<R, D>(engine: &mut CpuEngine, t: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    t.adjoint(engine).unwrap().materialize(engine).unwrap()
}

/// The second derivatives along `δ`, every composition of `jvp` and `grad`
/// and the Hessian's symmetry ([`FactorFixture::check_second`]): `Re tr P`
/// against the nuclear norm's closed form ([`nuclear_second`], on the
/// adjoints for right polar) and against central differences of the AD
/// first derivative; `Re tr P² = inner(A, A)` against `2 inner(δ, δ)`;
/// `Re inner(C, W P) = Re inner(C, A)` against `0`, its gradient exactly
/// `C`; `Re inner(C, W)` and `Re inner(C, P)` against central differences
/// of their AD first derivatives.
fn check_second<R, D, const RIGHT: bool>(engine: &mut CpuEngine, f: &Fixture<R, D, RIGHT>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let trace: TrackedLoss<'_, R, D, PolarOp<RIGHT>> =
        &|s, f| positive::<_, RIGHT>(f).tr(s).unwrap();
    let want = if RIGHT {
        let (a, delta) = (adjoint(engine, &f.a), adjoint(engine, &f.delta));
        nuclear_second(engine, &a, &delta)
    } else {
        nuclear_second(engine, &f.a, &f.delta)
    };
    let central = f.central_second(engine, STRICT, trace);
    let terms = f.a.dense_data().unwrap().len();
    assert_oracle("oracle", want, central, terms, 4.0 / STEP);
    f.check_second(engine, STRICT, trace, want, Reverse::Full);

    let square: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| {
        let p = positive::<_, RIGHT>(f);
        p.compose(s, p).unwrap().tr(s).unwrap()
    };
    let want = 2.0 * tk_inner(&f.delta, &f.delta, &f.dim).re;
    f.check_second(engine, STRICT, square, want, Reverse::Full);

    let product: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, factors| {
        let c = s.constant(&f.c).unwrap();
        let y = rebuilt::<_, _, _, RIGHT>(s, factors);
        c.inner(s, &y).unwrap()
    };
    let (grad, cautions) = f.grad(engine, STRICT, product).unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");
    assert_slices_close_scaled(
        "grad = C",
        grad.dense_data().unwrap(),
        f.c.dense_data().unwrap(),
        terms,
        8.0,
    );
    f.check_second(engine, STRICT, product, 0.0, Reverse::Full);

    let w: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| against_c(s, isometry::<_, RIGHT>(f));
    let p: TrackedLoss<'_, R, D, PolarOp<RIGHT>> = &|s, f| against_c(s, positive::<_, RIGHT>(f));
    for loss in [w, p] {
        let want = f.central_second(engine, STRICT, loss);
        f.check_second(engine, STRICT, loss, want, Reverse::Full);
    }
}

/// [`check_second`] on left polar (tall and square blocks) and right polar
/// (wide and square), U(1), SU(2), fℤ₂ ⊠ U(1) and SU(3) through checked
/// Generic fusion, real and complex, and on a U(1) tensor with a tall and a
/// square sector ([`mixed_fixture`]).
#[test]
fn polar_second_order() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    macro_rules! run {
        ($leg:expr, $dim:expr, $($scalar:ty),*) => {$(
            for shape in [(2, 1), (1, 1)] {
                let f = factor_fixture::<PolarOp<false>, _, $scalar>(
                    engine, $leg, shape, $dim, Some(&descending),
                );
                check_second(engine, &f);
                let f = factor_fixture::<PolarOp<true>, _, $scalar>(
                    engine, $leg, (shape.1, shape.0), $dim, Some(&descending),
                );
                check_second(engine, &f);
            }
        )*};
    }
    run!(&u1, |_| 1.0, f64, Complex64);
    run!(&su2, su2_dim, f64, Complex64);
    run!(&fermion, |_| 1.0, f64, Complex64);
    let f = mixed_fixture::<f64, false>(engine);
    check_second(engine, &f);
    let f = mixed_fixture::<Complex64, true>(engine);
    check_second(engine, &f);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        let f = factor_fixture::<PolarOp<false>, _, Complex64>(
            engine,
            &leg,
            (1, 1),
            su3_dim,
            Some(&descending),
        );
        check_second(engine, &f);
    }
}

/// `A` on `a ← b` with U(1) legs `a` (charges 0, 1 of degeneracy 3, 2) and
/// `b` (2, 2): the charge-0 block is tall (`3 × 2`) and the charge-1 block
/// square; for right polar the adjoint shapes. [`descending`] values.
fn mixed_fixture<D, const RIGHT: bool>(
    engine: &mut CpuEngine,
) -> Fixture<crate::sector::U1FusionRule, D, RIGHT>
where
    D: FactorizationScalar + SpectrumMagnitude,
{
    let (a, b) = (
        crate::legs::u1_leg(&[(0, 3), (1, 2)]),
        crate::legs::u1_leg(&[(0, 2), (1, 2)]),
    );
    let (codomain, domain) = if RIGHT { (&b, &a) } else { (&a, &b) };
    let runtime = Runtime::new();
    let mut rand = |codomain: &GradedSpace<_>, domain: &GradedSpace<_>, seed| {
        TensorMap::<_, D>::rand_with_seed(engine, &runtime, [codomain], [domain], seed).unwrap()
    };
    let (x, c, delta, p) = (
        rand(codomain, domain, 1),
        rand(codomain, domain, 2),
        rand(codomain, domain, 3),
        rand(codomain, codomain, 4),
    );
    let delta = delta
        .scale(engine, D::from_real(PolarOp::<RIGHT>::DELTA))
        .unwrap();
    FactorFixture {
        a: PolarOp::<RIGHT>::with_spectrum(engine, &x, &descending),
        delta,
        c,
        p,
        dim: |_| 1.0,
        op: std::marker::PhantomData,
    }
}

/// `jvp ∘ jvp ∘ jvp` and `grad` of `jvp ∘ jvp` of `Re tr P⁴ = tr((AᴴA)²)`
/// against `12 tr(B₁ B₂)`, `B₁ = Aᴴδ + δᴴA`, `B₂ = δᴴδ`: the third
/// derivative runs the rules of every derived Sylvester solve toward `P`.
fn check_third<R, D, const RIGHT: bool>(engine: &mut CpuEngine, fixture: &Fixture<R, D, RIGHT>)
where
    R: TensorRule<D> + Send + Sync,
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
            let f = PolarOp::<RIGHT>::tracked(s, &x).unwrap();
            let p = positive::<_, RIGHT>(&f);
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

#[test]
fn polar_third_order() {
    let engine = &mut CpuEngine::serial();
    let f = factor_fixture::<PolarOp<false>, _, f64>(
        engine,
        &u1_leg_2_3_2(),
        (2, 1),
        |_| 1.0,
        Some(&descending),
    );
    check_third(engine, &f);
    let f = factor_fixture::<PolarOp<true>, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (1, 2),
        su2_dim,
        Some(&descending),
    );
    check_third(engine, &f);
}

/// The tracked factors are the untracked kernel's bit for bit (one kernel
/// computes both, with `P`'s eigenbasis for the tracked one).
#[test]
fn polar_values_match_untracked() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    check_values(engine, &f);
    let f = factor_fixture::<PolarOp<true>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_values(engine, &f);
}

/// A wide input to `left_polar`, a tall one to `right_polar` and a
/// nonfinite one are refused with the untracked kernel's errors.
#[test]
fn polar_bad_input_refused() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let wide = factor_fixture::<PolarOp<true>, _, Complex64>(engine, &leg, (1, 2), su2_dim, None);
    check_bad_input::<PolarOp<false>, _, _>(engine, &wide.a);
    let tall = factor_fixture::<PolarOp<false>, _, Complex64>(engine, &leg, (2, 1), su2_dim, None);
    check_bad_input::<PolarOp<true>, _, _>(engine, &tall.a);
    let mut data = tall.a.dense_data().unwrap().to_vec();
    data[0] = Complex64::new(f64::NAN, 0.0);
    check_bad_input::<PolarOp<false>, _, _>(engine, &tall.a.with_data(data));
}

/// Per sector of `t`'s payload (`rows × cols` blocks), the largest modulus
/// in its last column: the column past the rank of a [`deficient`] sector.
fn last_columns<R, D>(t: &TensorMap<R, D>) -> Vec<(crate::sector::SectorId, f64)>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    let data = t.dense_data().unwrap();
    blocks(t)
        .into_iter()
        .filter(|&(_, _, _, cols)| cols > 1)
        .map(|(sector, start, rows, cols)| {
            let column = &data[start + rows * (cols - 1)..start + rows * cols];
            let largest = column
                .iter()
                .map(|value| value.widen_complex().norm())
                .fold(0.0, f64::max);
            (sector, largest)
        })
        .collect()
}

/// `V`, the right singular vectors of `a` (`U` for right polar: the
/// eigenvectors of `P`), its last column past the rank of a [`deficient`]
/// sector, unique up to phase there.
fn eigenvectors<R, D, const RIGHT: bool>(
    engine: &mut CpuEngine,
    a: &TensorMap<R, D>,
) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let Svd { u, vh, .. } = SvdOp::untracked(engine, a).unwrap();
    if RIGHT {
        u
    } else {
        vh.adjoint(engine).unwrap().materialize(engine).unwrap()
    }
}

/// At a rank-deficient point the gauge-invariant `Re tr P² = inner(A, A)`
/// has its exact gradient `2A` with no caution, and its second derivative
/// `2 inner(δ, δ)` along a rank-preserving `δ = Q A` (a random `δ` raises
/// the rank, along which `P` is not differentiable, and is cautioned).
#[test]
fn rank_deficient_invariant() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &leg,
        (2, 1),
        su2_dim,
        Some(&deficient),
    );
    let square: TrackedLoss<'_, _, Complex64, PolarOp<false>> = &|s, f| {
        let p = positive::<_, false>(f);
        p.compose(s, p).unwrap().tr(s).unwrap()
    };
    let (grad, cautions) = f.grad(engine, STRICT, square).unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");
    let expected = f.a.scale(engine, Complex64::new(2.0, 0.0)).unwrap();
    let terms = f.a.dense_data().unwrap().len();
    assert_slices_close_scaled(
        "grad",
        grad.dense_data().unwrap(),
        expected.dense_data().unwrap(),
        terms,
        8.0,
    );
    let preserving = FactorFixture {
        delta: f
            .p
            .compose(engine, &f.a)
            .unwrap()
            .scale(engine, Complex64::new(PolarOp::<false>::DELTA, 0.0))
            .unwrap(),
        ..f
    };
    let want = 2.0 * tk_inner(&preserving.delta, &preserving.delta, &su2_dim).re;
    preserving.check_second(engine, STRICT, square, want, Reverse::None);
}

/// `δ` moved onto the rank-`r` manifold of `A`'s rank-deficient sectors
/// with motion of `P`'s kernel: `A Q` (left polar: `A`'s row space and so
/// `P`'s kernel move) or `Q A` (right polar), `Q = Cᴴ δ` (`δ Cᴴ`).
fn kernel_moving<R, D, const RIGHT: bool>(
    engine: &mut CpuEngine,
    f: &Fixture<R, D, RIGHT>,
) -> Fixture<R, D, RIGHT>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let c_adjoint = adjoint(engine, &f.c);
    let delta = if RIGHT {
        let q = f.delta.compose(engine, &c_adjoint).unwrap();
        q.compose(engine, &f.a).unwrap()
    } else {
        let q = c_adjoint.compose(engine, &f.delta).unwrap();
        f.a.compose(engine, &q).unwrap()
    };
    FactorFixture {
        a: f.a.clone(),
        delta: delta
            .scale(engine, D::from_real(PolarOp::<RIGHT>::DELTA))
            .unwrap(),
        c: f.c.clone(),
        p: f.p.clone(),
        dim: f.dim,
        op: std::marker::PhantomData,
    }
}

/// At `a`, along `δ` under `tol`: `jvp ∘ jvp`, `Re inner(δ, grad ∘ jvp)`
/// in TensorKit's metric, `jvp ∘ jvp ∘ jvp`, and the session's cautions.
fn along_twice<R, D, const RIGHT: bool>(
    engine: &mut CpuEngine,
    f: &Fixture<R, D, RIGHT>,
    a: &TensorMap<R, D>,
    tol: FactorizationAdTol,
    loss: TrackedLoss<'_, R, D, PolarOp<RIGHT>>,
) -> ([f64; 3], Vec<Caution>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(tol)?;
            let x = s.variable(a)?;
            let factors = PolarOp::<RIGHT>::tracked(s, &x).unwrap();
            let l = loss(s, &factors);
            let first = s.jvp(&l, &x, &f.delta)?;
            let second = s.jvp(&first, &x, &f.delta)?;
            let third = s.jvp(&second, &x, &f.delta)?;
            let reverse = s.grad(&first, &x)?;
            Ok::<_, Error>((
                [
                    s.value(&second)?.re,
                    tk_inner(&f.delta, &s.value(&reverse)?, &f.dim).re,
                    s.value(&third)?.re,
                ],
                s.cautions(),
            ))
        })
        .unwrap()
}

/// Along a rank-preserving `δ` that moves `P`'s kernel, `P`'s block on its
/// kernel changes at second order although it stays zero at first (for
/// `A = diag(1, 0)`, `δ = A [[0, −1], [1, 0]]`, `P_nn(t) = t²/√(1 + t²)`):
/// the second derivatives of `Re tr P`, which reads that block, and of `Re
/// inner(C, P)` equal the central differences of their AD first
/// derivatives, with no caution. Left polar on square and tall blocks,
/// right polar on wide and square ones, real and complex. In reverse mode,
/// `Re inner(δ, grad(jvp))` equals `jvp(jvp)`: for `Re tr P` under
/// `Strict` with no refusal and no caution (left square and tall, right
/// wide), for `Re inner(C, P)` under `Broadened`.
#[test]
fn rank_deficient_second_order() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    macro_rules! run {
        ($right:expr, $shape:expr, $($scalar:ty),*) => {$(
            let f = factor_fixture::<PolarOp<$right>, _, $scalar>(
                engine, &leg, $shape, su2_dim, Some(&deficient),
            );
            let f = kernel_moving(engine, &f);
            let trace: TrackedLoss<'_, _, $scalar, PolarOp<$right>> =
                &|s, f| positive::<_, $right>(f).tr(s).unwrap();
            let on_p: TrackedLoss<'_, _, $scalar, PolarOp<$right>> =
                &|s, f| against_c(s, positive::<_, $right>(f));
            for loss in [trace, on_p] {
                let want = f.central_second(engine, STRICT, loss);
                f.check_second(engine, STRICT, loss, want, Reverse::None);
            }
            let terms = f.a.dense_data().unwrap().len();
            for (loss, tol) in [(trace, STRICT), (on_p, broadened(1e-6))] {
                if tol == STRICT && $shape == (1, 1) && $right {
                    continue;
                }
                let ([forward, reverse, _], cautions) = along_twice(engine, &f, &f.a, tol, loss);
                if tol == STRICT {
                    assert!(cautions.is_empty(), "{cautions:?}");
                }
                assert_close_scaled("grad(jvp)", reverse, forward, terms, 64.0);
            }
        )*};
    }
    run!(false, (1, 1), f64, Complex64);
    run!(false, (2, 1), f64, Complex64);
    run!(true, (1, 2), f64, Complex64);
    run!(true, (1, 1), f64, Complex64);
}

/// The third derivative of `Re tr P` along a rank-preserving `δ` that moves
/// `P`'s kernel equals the central difference of its AD second derivative
/// (`A + tδ` keeps the rank), with no caution: the rules toward `P` of the
/// rules toward `P` re-enter on a rank-deficient sector.
#[test]
fn rank_deficient_third_order() {
    let engine = &mut CpuEngine::serial();
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (1, 1),
        su2_dim,
        Some(&deficient),
    );
    let f = kernel_moving(engine, &f);
    let trace: TrackedLoss<'_, _, Complex64, PolarOp<false>> =
        &|s, f| positive::<_, false>(f).tr(s).unwrap();
    let ([_, _, third], cautions) = along_twice(engine, &f, &f.a, STRICT, trace);
    assert!(cautions.is_empty(), "{cautions:?}");
    let want = Oracle::central(richardson_scaled(|t| {
        let a =
            f.a.axpby(engine, Complex64::ONE, &f.delta, Complex64::new(t, 0.0))
                .unwrap();
        Complex64::from(along_twice(engine, &f, &a, STRICT, trace).0[0])
    }));
    let terms = f.a.dense_data().unwrap().len();
    assert_oracle("jvp(jvp(jvp))", third, want, terms, 4.0 / STEP);
}

/// An anti-Hermitian cotangent on `P`'s block past the rank is normal to
/// `P = Pᴴ`, not gauge-dependent: `Re inner(C, P)` with `C = i v_n v_nᴴ`
/// (`v_n` each deficient sector's kernel vector) is zero for every
/// Hermitian `P`, so under `Strict` its gradient is zero, with no refusal
/// and no caution; only the Hermitian part of that block is judged.
#[test]
fn anti_hermitian_kernel_cotangent_accepted() {
    let engine = &mut CpuEngine::serial();
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (1, 1),
        su2_dim,
        Some(&deficient),
    );
    let Svd { s, vh, .. } = SvdOp::untracked(engine, &f.a).unwrap();
    let mut data = vec![Complex64::ZERO; s.dense_data().unwrap().len()];
    for (_, start, n, _) in blocks(&s) {
        if n > 1 {
            data[start + n * n - 1] = Complex64::i();
        }
    }
    let v = adjoint(engine, &vh);
    let c = v
        .compose(engine, &s.with_data(data))
        .unwrap()
        .compose(engine, &vh)
        .unwrap();
    let loss: TrackedLoss<'_, _, Complex64, PolarOp<false>> = &|s, f| {
        let c = s.constant(&c).unwrap();
        c.inner(s, positive::<_, false>(f)).unwrap()
    };
    let (grad, cautions) = f.grad(engine, STRICT, loss).unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");
    let zero = vec![Complex64::ZERO; grad.dense_data().unwrap().len()];
    let terms = zero.len();
    assert_slices_close_scaled("grad", grad.dense_data().unwrap(), &zero, terms, 8.0);
}

/// At a rank-deficient point, `Re tr P` (the nuclear norm, not
/// differentiable there) puts the cotangent `h(Vᴴ 1 V) = 1` on `P`'s block
/// past the rank, and `Re inner(C, W)` the cotangent `C V` on `W`'s column
/// past it: `Strict` refuses each with the operation and sector of the
/// first, `Broadened` cautions every deficient sector with its residual
/// ([`FactorFixture::check_gauge_refusal`]).
#[test]
fn rank_deficient_refused() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    macro_rules! run {
        ($right:expr, $shape:expr) => {{
            let f = factor_fixture::<PolarOp<$right>, _, Complex64>(
                engine,
                &leg,
                $shape,
                su2_dim,
                Some(&deficient),
            );
            let v = eigenvectors::<_, _, $right>(engine, &f.a);
            let trace: TrackedLoss<'_, _, Complex64, PolarOp<$right>> =
                &|s, f| positive::<_, $right>(f).tr(s).unwrap();
            let over: Vec<_> = last_columns(&v)
                .into_iter()
                .map(|(s, _)| (s, 1.0))
                .collect();
            f.check_gauge_refusal(engine, trace, over[0], &over);
            let on_w: TrackedLoss<'_, _, Complex64, PolarOp<$right>> =
                &|s, f| against_c(s, isometry::<_, $right>(f));
            let w =
                isometry::<_, $right>(&PolarOp::<$right>::untracked(engine, &f.a).unwrap()).clone();
            let c = c_on(&w);
            // The problem's `ΔW V`: `C V`, or `Cᴴ U` for right polar.
            let cv = if $right {
                adjoint(engine, &c).compose(engine, &v).unwrap()
            } else {
                c.compose(engine, &v).unwrap()
            };
            let over = last_columns(&cv);
            f.check_gauge_refusal(engine, on_w, over[0], &over);
        }};
    }
    run!(false, (2, 1));
    run!(false, (1, 1));
    run!(true, (1, 2));
}

/// A tangent that raises the rank is cautioned, never refused: on square
/// blocks, `Re inner(C, P)` along a random `δ` records the block of `K' =
/// Vᴴ Wᴴ δ V` past the rank on both sides, `|v_nᴴ Wᴴ δ v_n|`; on tall
/// blocks along a `δ = (1 − WWᴴ) Z` outside `W`'s range, `Re inner(C, W)`
/// records the column `δ v_n` that `W`'s tangent drops, while `Re inner(C,
/// P)` records nothing: `P`'s tangent reads `Wᴴ δ = 0` alone, the
/// documented blind spot. A rank-preserving `δ = Q A` records nothing and
/// matches central differences.
#[test]
fn rank_deficient_forward_cautioned() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let positive_loss: TrackedLoss<'_, _, Complex64, PolarOp<false>> =
        &|s, f| against_c(s, positive::<_, false>(f));
    let isometry_loss: TrackedLoss<'_, _, Complex64, PolarOp<false>> =
        &|s, f| against_c(s, isometry::<_, false>(f));
    let terms = |f: &Fixture<_, Complex64, false>| f.a.dense_data().unwrap().len();
    let check = |cautions: Vec<Caution>, want: Vec<(crate::sector::SectorId, f64)>, terms| {
        assert_eq!(cautions.len(), want.len(), "{cautions:?}");
        for (caution, (sector, residual)) in cautions.iter().zip(want) {
            assert_eq!((caution.operation, caution.sector), ("left_polar", sector));
            assert_close_scaled("residual", caution.gauge_residual, residual, terms, 4.0);
        }
    };

    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &leg,
        (1, 1),
        su2_dim,
        Some(&deficient),
    );
    let v = eigenvectors::<_, _, false>(engine, &f.a);
    let [w, _] = PolarOp::<false>::untracked(engine, &f.a).unwrap();
    let w_adjoint = adjoint(engine, &w);
    let k = adjoint(engine, &v)
        .compose(engine, &w_adjoint)
        .unwrap()
        .compose(engine, &f.delta)
        .unwrap()
        .compose(engine, &v)
        .unwrap();
    let data = k.dense_data().unwrap();
    let want = blocks(&k)
        .into_iter()
        .filter(|&(_, _, n, _)| n > 1)
        .map(|(sector, start, n, _)| (sector, data[start + n * n - 1].norm()))
        .collect();
    let (_, cautions) = f.jvp_at(engine, &f.a, STRICT, positive_loss).unwrap();
    check(cautions, want, terms(&f));

    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &leg,
        (2, 1),
        su2_dim,
        Some(&deficient),
    );
    let v = eigenvectors::<_, _, false>(engine, &f.a);
    let [w, _] = PolarOp::<false>::untracked(engine, &f.a).unwrap();
    let w_adjoint = adjoint(engine, &w);
    let projected = w
        .compose(engine, &w_adjoint)
        .unwrap()
        .compose(engine, &f.delta)
        .unwrap();
    let outside = FactorFixture {
        delta: f
            .delta
            .axpby(engine, Complex64::ONE, &projected, -Complex64::ONE)
            .unwrap(),
        ..f
    };
    let want = last_columns(&outside.delta.compose(engine, &v).unwrap());
    let (_, cautions) = outside
        .jvp_at(engine, &outside.a, STRICT, isometry_loss)
        .unwrap();
    check(cautions, want, terms(&outside));
    let (_, cautions) = outside
        .jvp_at(engine, &outside.a, STRICT, positive_loss)
        .unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");

    let preserving = FactorFixture {
        delta: outside
            .p
            .compose(engine, &outside.a)
            .unwrap()
            .scale(engine, Complex64::new(PolarOp::<false>::DELTA, 0.0))
            .unwrap(),
        ..outside
    };
    preserving.check_jvp(engine, STRICT, positive_loss, &|e, f| {
        let p = positive::<_, false>(f);
        c_on(p).inner(e, p).unwrap().widen_complex()
    });
}

/// The rank is set by `rank_atol`, both values of a pair past it to cut
/// it: each sector's smallest value `6e-6` is inside the rank at `rank_atol
/// = 1e-6`, where `Re tr P` has its exact gradient `W`, and past it at
/// `rank_atol = 1e-5`, where `Strict` refuses its cotangent on `P`'s block
/// past the rank, although `σ_n + σ_n = 1.2e-5` is above the cut.
#[test]
fn polar_rank_atol_sets_rank() {
    let engine = &mut CpuEngine::serial();
    let small = |k: usize| {
        let mut values = descending(k);
        values[k - 1] = 6e-6;
        values
    };
    let f = factor_fixture::<PolarOp<false>, _, Complex64>(
        engine,
        &su2_leg_2_2_1(),
        (2, 1),
        su2_dim,
        Some(&small),
    );
    let trace: TrackedLoss<'_, _, Complex64, PolarOp<false>> =
        &|s, f| positive::<_, false>(f).tr(s).unwrap();
    let inside = FactorizationAdTol {
        rank_atol: 1e-6,
        ..STRICT
    };
    let (grad, _) = f.grad(engine, inside, trace).unwrap();
    let [w, _] = PolarOp::<false>::untracked(engine, &f.a).unwrap();
    let terms = f.a.dense_data().unwrap().len();
    assert_slices_close_scaled(
        "grad",
        grad.dense_data().unwrap(),
        w.dense_data().unwrap(),
        terms,
        8.0,
    );
    let past = FactorizationAdTol {
        rank_atol: 1e-5,
        ..STRICT
    };
    let refused = f.grad(engine, past, trace).unwrap_err();
    assert!(
        matches!(
            refused,
            Error::GaugeDependentCotangent {
                operation: "left_polar",
                ..
            }
        ),
        "{refused:?}"
    );
}

/// Contraction-seam calls of a `jvp` (`forward`) or `grad` of a loss that
/// reads `P`, and `W` too when `w`.
fn contractions<R, D, const RIGHT: bool>(
    engine: &mut CpuEngine,
    fixture: &Fixture<R, D, RIGHT>,
    w: bool,
    forward: bool,
) -> usize
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let a = s.variable(&fixture.a)?;
            let f = PolarOp::<RIGHT>::tracked(s, &a).unwrap();
            let mut loss = against_c(s, positive::<_, RIGHT>(&f));
            if w {
                let term = against_c(s, isometry::<_, RIGHT>(&f));
                loss = loss.add(s, &term)?;
            }
            let calls = crate::typed::probe::record();
            if forward {
                s.jvp(&loss, &a, &fixture.delta)?;
            } else {
                s.grad(&loss, &a)?;
            }
            Ok::<_, Error>(calls.get(crate::typed::probe::Event::ContractSeamCall))
        })
        .unwrap()
}

/// The rules run their products and no more, each one contraction over
/// every coupled sector at once (the solves in `P`'s eigenbasis run inside
/// [`SylvesterOp`]): forward `Wᴴ δA` and, for `W`'s tangent, `W δP`;
/// reverse `W G` and, with a cotangent on `W`, `Wᴴ R`. Left and right
/// polar, square and rectangular blocks, real and complex.
#[test]
fn polar_contractions() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    for forward in [true, false] {
        for (w, want) in [(true, 2), (false, 1)] {
            for shape in [(2, 1), (1, 1)] {
                let f = factor_fixture::<PolarOp<false>, _, f64>(
                    engine,
                    &leg,
                    shape,
                    su2_dim,
                    Some(&descending),
                );
                assert_eq!(contractions(engine, &f, w, forward), want, "left {shape:?}");
                let f = factor_fixture::<PolarOp<true>, _, Complex64>(
                    engine,
                    &leg,
                    (shape.1, shape.0),
                    su2_dim,
                    Some(&descending),
                );
                assert_eq!(
                    contractions(engine, &f, w, forward),
                    want,
                    "right {shape:?}"
                );
            }
        }
    }
}

/// One coupled sector's dense solve of `solve`'s equation, column-major,
/// by Gaussian elimination on its Kronecker form: `P Y + Y P = C` (`C = X`,
/// `P X + Xᴴ P` or `P (X + Xᴴ)`) on `n × n` blocks, `Y P = X` on `rows × n`
/// ones. Independent of `P`'s eigenbasis, which the op solves in.
fn dense_solve(
    solve: Solve,
    x: &[Complex64],
    p: &[Complex64],
    rows: usize,
    n: usize,
) -> Vec<Complex64> {
    let at = |m: &[Complex64], i: usize, j: usize, ld: usize| m[i + j * ld];
    let len = rows * n;
    let mut matrix = vec![Complex64::ZERO; len * len];
    let mut rhs = vec![Complex64::ZERO; len];
    for j in 0..n {
        for i in 0..rows {
            let row = i + j * rows;
            if solve == Solve::Inverse {
                // `Σ_k Y_ik P_kj = X_ij`.
                for k in 0..n {
                    matrix[row + (i + k * rows) * len] += at(p, k, j, n);
                }
                rhs[row] = at(x, i, j, rows);
                continue;
            }
            // `Σ_k P_ik Y_kj + Σ_k Y_ik P_kj`.
            for k in 0..n {
                matrix[row + (k + j * n) * len] += at(p, i, k, n);
                matrix[row + (i + k * n) * len] += at(p, k, j, n);
            }
            let px = |i: usize, j: usize| -> Complex64 {
                (0..n).map(|k| at(p, i, k, n) * at(x, k, j, n)).sum()
            };
            let xhp = |i: usize, j: usize| {
                (0..n)
                    .map(|k| at(x, k, i, n).conj() * at(p, k, j, n))
                    .sum::<Complex64>()
            };
            let pxh = |i: usize, j: usize| {
                (0..n)
                    .map(|k| at(p, i, k, n) * at(x, j, k, n).conj())
                    .sum::<Complex64>()
            };
            rhs[row] = match solve {
                Solve::Plain => at(x, i, j, n),
                Solve::Gram => px(i, j) + xhp(i, j),
                _ => px(i, j) + pxh(i, j),
            };
        }
    }
    for column in 0..len {
        let pivot = (column..len)
            .max_by(|&a, &b| {
                let (a, b) = (
                    matrix[a + column * len].norm(),
                    matrix[b + column * len].norm(),
                );
                a.total_cmp(&b)
            })
            .unwrap();
        for k in 0..len {
            matrix.swap(column + k * len, pivot + k * len);
        }
        rhs.swap(column, pivot);
        let diagonal = matrix[column + column * len];
        for row in column + 1..len {
            let factor = matrix[row + column * len] / diagonal;
            for k in column..len {
                let value = matrix[column + k * len];
                matrix[row + k * len] -= factor * value;
            }
            let value = rhs[column];
            rhs[row] -= factor * value;
        }
    }
    for column in (0..len).rev() {
        let tail: Complex64 = (column + 1..len)
            .map(|k| matrix[column + k * len] * rhs[k])
            .sum();
        rhs[column] = (rhs[column] - tail) / matrix[column + column * len];
    }
    rhs
}

/// [`dense_solve`] per coupled sector of `x`, `P`'s block from `p`.
fn sylvester_oracle<R, D>(solve: Solve, x: &TensorMap<R, D>, p: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    D: FactorizationScalar,
{
    let (xs, ps) = (x.dense_data().unwrap(), p.dense_data().unwrap());
    let p_blocks = blocks(p);
    let mut out = xs.to_vec();
    for (sector, start, rows, n) in blocks(x) {
        let &(_, p_start, ..) = p_blocks.iter().find(|b| b.0 == sector).unwrap();
        let widen = |data: &[D]| data.iter().map(|v| v.widen_complex()).collect::<Vec<_>>();
        let y = dense_solve(
            solve,
            &widen(&xs[start..start + rows * n]),
            &widen(&ps[p_start..p_start + n * n]),
            rows,
            n,
        );
        for (slot, value) in out[start..start + rows * n].iter_mut().zip(y) {
            *slot = <D as FactorScalar>::from_complex64(value);
        }
    }
    x.with_data(out)
}

/// A positive definite `P` on `legs` copies of the leg (codomain and
/// domain) with `values` as its spectrum, its eigendecomposition `(Vᴴ, S)`
/// from the polar kernel, `X` on `P`'s space (or, for `Inverse` on one leg,
/// on two codomain legs), a constant `C` on `X`'s space, and per parameter
/// `t₁`, `t₂` a direction `[δX, δP]`, `δP` Hermitian and scaled by `0.1`.
struct SylvesterFixture<R: TypedSectorAdmission, D> {
    solve: Solve,
    x: TensorMap<R, D>,
    p: TensorMap<R, D>,
    vh: TensorMap<R, D>,
    s: TensorMap<R, D>,
    c: TensorMap<R, D>,
    dirs: [[TensorMap<R, D>; 2]; 2],
    dim: fn(&R::Sector) -> f64,
}

fn sylvester_fixture<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    legs: usize,
    solve: Solve,
    values: &dyn Fn(usize) -> Vec<f64>,
    dim: fn(&R::Sector) -> f64,
) -> SylvesterFixture<R, D>
where
    R: TensorRule<D>,
    D: FactorizationScalar + SpectrumMagnitude,
{
    let runtime = Runtime::new();
    let rand = |engine: &mut CpuEngine, seed, codomain: usize| {
        TensorMap::<R, D>::rand_with_seed(
            engine,
            &runtime,
            vec![leg; codomain],
            vec![leg; legs],
            seed,
        )
        .unwrap()
    };
    let a = rand(engine, 1, legs);
    let a = PolarOp::<false>::with_spectrum(engine, &a, values);
    let [_, p, vh, s] = a.polar_eigenbasis(&mut engine.engines(), false).unwrap();
    // A rectangular `X` on one leg; on two legs `X` stays square, where the
    // dense oracle's Kronecker form stays small.
    let rows = if matches!(solve, Solve::Inverse | Solve::Kernel) && legs == 1 {
        2
    } else {
        legs
    };
    let small = D::from_real(0.1);
    let on_p = |engine: &mut CpuEngine, seed| {
        let t = rand(engine, seed, legs);
        hermitian(engine, &t).scale(engine, small).unwrap()
    };
    let (dp1, dp2) = (on_p(engine, 5), on_p(engine, 7));
    SylvesterFixture {
        solve,
        x: rand(engine, 2, rows),
        p,
        vh,
        s,
        c: rand(engine, 3, rows),
        dirs: [[rand(engine, 4, rows), dp1], [rand(engine, 6, rows), dp2]],
        dim,
    }
}

impl<R, D> SylvesterFixture<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    /// The op on tracked `x` and `p`, with `(Vᴴ, S)` constants of the
    /// session.
    fn tracked(
        &self,
        s: &mut AdSession<'_>,
        x: &TensorMap<R, D, Tracked>,
        p: &TensorMap<R, D, Tracked>,
    ) -> Result<TensorMap<R, D, Tracked>, Error> {
        let (vh, values) = (s.constant(&self.vh)?, s.constant(&self.s)?);
        sylvester(&mut s.engines(), [x, p, &vh, &values], self.solve, STRICT)
    }

    /// `(x, p)` moved by `t₁` and `t₂` along their directions.
    fn at(&self, engine: &mut CpuEngine, t: [f64; 2]) -> [TensorMap<R, D>; 2] {
        let one = D::from_real(1.0);
        [0, 1].map(|input| {
            let base = if input == 0 { &self.x } else { &self.p };
            base.axpby(engine, one, &self.dirs[0][input], D::from_real(t[0]))
                .unwrap()
                .axpby(engine, one, &self.dirs[1][input], D::from_real(t[1]))
                .unwrap()
        })
    }

    /// `L = Re inner(C, Y) + ½ inner(Y, Y)` of the oracle at `t`.
    fn loss(&self, engine: &mut CpuEngine, t: [f64; 2]) -> Complex64 {
        let [x, p] = self.at(engine, t);
        let y = sylvester_oracle(self.solve, &x, &p);
        tk_inner(&self.c, &y, &self.dim) + tk_inner(&y, &y, &self.dim) * 0.5
    }

    /// The tracked value equals the oracle's.
    fn check_value(&self, engine: &mut CpuEngine) {
        let got = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, p) = (s.constant(&self.x)?, s.constant(&self.p)?);
                let y = self.tracked(s, &x, &p)?;
                s.value(&y)
            })
            .unwrap();
        let want = sylvester_oracle(self.solve, &self.x, &self.p);
        assert_slices_close_scaled(
            &format!("{:?}", self.solve),
            got.dense_data().unwrap(),
            want.dense_data().unwrap(),
            16,
            4.0,
        );
    }

    /// `L` along `t₁`: its first derivative (`jvp`, `grad`) and second
    /// (`jvp ∘ jvp`, `jvp ∘ grad`, `grad ∘ grad`), and the mixed `∂²L/∂t₁∂t₂`
    /// both ways, against central differences of the oracle: the tangents
    /// and transposes toward `X` and `P` at orders 1 and 2.
    fn check_derivatives(&self, engine: &mut CpuEngine)
    where
        D: AdTangent<AdScalar>,
    {
        let (zero, one) = (D::from_real(0.0), D::from_real(1.0));
        let (first, second, mixed) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let t = [s.scalar_variable(zero)?, s.scalar_variable(zero)?];
                let mut moved = [s.constant(&self.x)?, s.constant(&self.p)?];
                for (param, dirs) in t.iter().zip(&self.dirs) {
                    for (input, dir) in moved.iter_mut().zip(dirs) {
                        let step = s.constant(dir)?.scale(s, param).unwrap();
                        *input = input.axpby(s, one, &step, one).unwrap();
                    }
                }
                let y = self.tracked(s, &moved[0], &moved[1])?;
                let c = s.constant(&self.c)?;
                let half = y.inner(s, &y).unwrap().mul(s, 0.5)?;
                let l = c.inner(s, &y).unwrap().add(s, &half)?;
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
        let what = format!("{:?}", self.solve);
        let terms = self.x.dense_data().unwrap().len();
        let magnitude = self.loss(engine, [0.0, 0.0]).norm().max(1.0);
        let want = richardson(|h| self.loss(engine, [h, 0.0])).re;
        for got in first {
            assert_close_scaled(&what, got, want, terms, magnitude * 2.0 / STEP);
        }
        let nested = 4.0 * magnitude / (STEP * STEP);
        let want = richardson(|h| richardson(|k| self.loss(engine, [h + k, 0.0]))).re;
        for got in second {
            assert_close_scaled(&what, got, want, terms, nested);
        }
        let want = richardson(|h| richardson(|k| self.loss(engine, [k, h]))).re;
        for got in mixed {
            assert_close_scaled(&what, got, want, terms, nested);
        }
    }

    /// The dot-product test toward `X` and `P`: `Re inner(C, J δ) = Re
    /// inner(Jᵀ C, δ)` for `jvp` and `vjp`.
    fn check_transpose(&self, engine: &mut CpuEngine) {
        let pairs = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, p) = (s.variable(&self.x)?, s.variable(&self.p)?);
                let y = self.tracked(s, &x, &p)?;
                let mut pairs = Vec::new();
                for (input, wrt) in [&x, &p].into_iter().enumerate() {
                    let along = s.jvp(&y, wrt, &self.dirs[0][input])?;
                    let back = s.vjp(&y, wrt, &self.c)?;
                    pairs.push((input, s.value(&along)?, s.value(&back)?));
                }
                Ok::<_, Error>(pairs)
            })
            .unwrap();
        let terms = self.x.dense_data().unwrap().len();
        for (input, along, back) in pairs {
            let lhs = tk_inner(&self.c, &along, &self.dim).re;
            let rhs = tk_inner(&back, &self.dirs[0][input], &self.dim).re;
            assert_close_scaled(
                &format!("{:?} input {input}", self.solve),
                lhs,
                rhs,
                terms,
                4.0,
            );
        }
    }

    /// The op's value at `x` and `p`, with `p`'s own eigenbasis from the
    /// polar kernel.
    fn value_at(&self, engine: &mut CpuEngine, p: &TensorMap<R, D>) -> TensorMap<R, D> {
        let [_, _, vh, values] = p.polar_eigenbasis(&mut engine.engines(), false).unwrap();
        AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, p) = (s.constant(&self.x)?, s.constant(p)?);
                let (vh, values) = (s.constant(&vh)?, s.constant(&values)?);
                let y = sylvester(&mut s.engines(), [&x, &p, &vh, &values], self.solve, STRICT)?;
                s.value(&y)
            })
            .unwrap()
    }

    /// On a rank-deficient `P`, the tangent toward `P` along `δP = Mᴴ P + P
    /// M`, the tangent of the rank-preserving curve `P(t) = (1 + tM)ᴴ P (1
    /// + tM)` (`M = δX` on `P`'s space), against the central difference of
    /// `Re inner(C, Y)` along that curve, each point solved in its own
    /// eigenbasis: the kernel of `P(t)` moves, and with it the cut block.
    fn check_on_rank(&self, engine: &mut CpuEngine) {
        let one = D::from_real(1.0);
        let m = &self.dirs[1][1];
        let m_adjoint = adjoint(engine, m);
        let curve = |engine: &mut CpuEngine, t: f64| {
            let moved = m.scale(engine, D::from_real(t)).unwrap();
            let moved_adjoint = m_adjoint.scale(engine, D::from_real(t)).unwrap();
            let left = moved_adjoint.compose(engine, &self.p).unwrap();
            let right = self.p.compose(engine, &moved).unwrap();
            let both = moved_adjoint.compose(engine, &right).unwrap();
            self.p
                .axpby(engine, one, &left, one)
                .unwrap()
                .axpby(engine, one, &right, one)
                .unwrap()
                .axpby(engine, one, &both, one)
                .unwrap()
        };
        let dp = {
            let left = m_adjoint.compose(engine, &self.p).unwrap();
            let right = self.p.compose(engine, m).unwrap();
            left.axpby(engine, one, &right, one).unwrap()
        };
        let got = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, p) = (s.constant(&self.x)?, s.variable(&self.p)?);
                let y = self.tracked(s, &x, &p)?;
                let l = s.constant(&self.c)?.inner(s, &y).unwrap();
                let dl = s.jvp(&l, &p, &dp)?;
                Ok::<_, Error>(s.value(&dl)?.re)
            })
            .unwrap();
        let (want, scale) = richardson_scaled(|t| {
            let p = curve(engine, t);
            let y = self.value_at(engine, &p);
            tk_inner(&self.c, &y, &self.dim)
        });
        let terms = self.x.dense_data().unwrap().len();
        assert_close_scaled(
            &format!("{:?} on the rank", self.solve),
            got,
            want.re,
            terms,
            scale.max(1.0) * 2.0 / STEP,
        );
    }

    /// A tangent of the eigenbasis is an invariant violation, returned as
    /// [`Error::Internal`].
    fn check_eigenbasis_refused(&self, engine: &mut CpuEngine) {
        let refused = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let (x, p) = (s.constant(&self.x)?, s.constant(&self.p)?);
                let vh = s.variable(&self.vh)?;
                let values = s.constant(&self.s)?;
                let y = sylvester(&mut s.engines(), [&x, &p, &vh, &values], self.solve, STRICT)?;
                let l = y.inner(s, &y).unwrap();
                Ok::<_, Error>(s.jvp(&l, &vh, &self.vh).unwrap_err())
            })
            .unwrap();
        assert!(matches!(refused, Error::Internal(_)), "{refused:?}");
    }
}

/// [`SylvesterOp`]'s four solves against the dense solve of their
/// equations ([`dense_solve`]): values, first and second derivatives toward
/// `X` and `P`, and their transposes, on SU(2) (one leg, and two legs whose
/// blocks stack several fusion trees) and fℤ₂ ⊠ U(1), real and complex,
/// with [`descending`] and with [`degenerate`] spectra (equal eigenvalues,
/// where the solve is smooth); a tangent of the eigenbasis is refused.
#[test]
fn sylvester_against_dense_solve() {
    let engine = &mut CpuEngine::serial();
    let (su2, fermion) = (su2_leg_2_2_1(), fz2_u1_legs().0);
    let spectra: [&dyn Fn(usize) -> Vec<f64>; 2] = [&descending, &degenerate];
    for solve in [Solve::Plain, Solve::Gram, Solve::GramT, Solve::Inverse] {
        for values in spectra {
            macro_rules! run {
                ($leg:expr, $legs:expr, $dim:expr, $($scalar:ty),*) => {$(
                    let f = sylvester_fixture::<_, $scalar>(engine, $leg, $legs, solve, values, $dim);
                    f.check_value(engine);
                    f.check_derivatives(engine);
                    f.check_transpose(engine);
                )*};
            }
            run!(&su2, 1, su2_dim, f64, Complex64);
            run!(&fermion, 1, |_| 1.0, f64, Complex64);
        }
        let f = sylvester_fixture::<_, Complex64>(engine, &su2, 2, solve, &descending, su2_dim);
        f.check_value(engine);
        f.check_derivatives(engine);
        f.check_eigenbasis_refused(engine);
    }
}

/// On a rank-deficient `P` ([`deficient`]), every solve, `Kernel` (`X Π`,
/// which only the rules toward `P` emit) included: the tangent toward `P`
/// along a rank-preserving curve, on which `P`'s kernel and with it the
/// cut block move, against central differences of the op itself solved in
/// each point's own eigenbasis; and the transposes toward `X` and `P` by
/// the dot-product identity. SU(2) and fℤ₂ ⊠ U(1), real and complex.
#[test]
fn sylvester_on_the_rank() {
    let engine = &mut CpuEngine::serial();
    let (su2, fermion) = (su2_leg_2_2_1(), fz2_u1_legs().0);
    for solve in [
        Solve::Plain,
        Solve::Gram,
        Solve::GramT,
        Solve::Inverse,
        Solve::Kernel,
    ] {
        macro_rules! run {
            ($leg:expr, $dim:expr, $($scalar:ty),*) => {$(
                let f = sylvester_fixture::<_, $scalar>(engine, $leg, 1, solve, &deficient, $dim);
                f.check_on_rank(engine);
                f.check_transpose(engine);
            )*};
        }
        run!(&su2, su2_dim, f64, Complex64);
        run!(&fermion, |_| 1.0, f64, Complex64);
    }
}
