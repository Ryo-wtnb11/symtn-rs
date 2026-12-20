//! Tracked `qr_compact` and `lq_compact`: MatrixAlgebraKit's pullbacks and
//! pushforwards on every coupled sector, against central differences of
//! losses of the untracked factorization, the exact gradient of `Re
//! inner(C, Q R)`, second derivatives against closed forms and central
//! differences of the first, the gauge refusal of a rank-deficient block in
//! reverse mode and its caution in forward mode; and `TriangularSolveOp`,
//! the solve their rules are made of, against its defining equation and
//! central differences of its values.
//!
//! symtn's compact QR (LQ) has a real non-negative diagonal of `R` (`L`),
//! MatrixAlgebraKit's `positive = true`, so the factors are unique for a
//! full-rank block and every loss of them is differentiable there.

use super::factor::*;
use super::*;
use crate::typed::autodiff::triangular::triangular_solve;

/// The projector onto the first column of `Q` (`Q†` for LQ) in every
/// sector: the part of a rank-deficient factorization that does not depend
/// on the gauge.
fn leading<R, D, S, const LQ: bool>(
    cx: &mut impl ExecContext,
    [left, right]: &[TensorMap<R, D, S>; 2],
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D> + RestrictExec<R, D>,
{
    if LQ {
        let q = right.adjoint(&mut *cx).unwrap();
        bond_projector(cx, &q, 1)
    } else {
        bond_projector(cx, left, 1)
    }
}

type Fixture<R, D, const LQ: bool> = FactorFixture<R, D, QrOp<LQ>>;

/// `Re inner(C, Q R)`.
fn product<R, D, const LQ: bool>(
    fixture: &Fixture<R, D, LQ>,
) -> impl Fn(&mut AdSession<'_>, &[TensorMap<R, D, Tracked>; 2]) -> AdScalar + '_
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude,
{
    |s, [left, right]| {
        let c = s.constant(&fixture.c).unwrap();
        let y = left.compose(s, right).unwrap();
        c.inner(s, &y).unwrap()
    }
}

/// `Re inner(C, left · right) = Re inner(C, A)` has the exact gradient
/// `C`; `Re inner(C_k, factor_k)` of each factor alone passes central
/// differences (for the triangular factor, `C_k` is dense, so its entries
/// off the triangle must not reach the gradient).
fn check<R, D, const LQ: bool>(engine: &mut CpuEngine, fixture: &Fixture<R, D, LQ>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (grad, cautions) = fixture.grad(engine, STRICT, &product(fixture)).unwrap();
    assert!(cautions.is_empty(), "{cautions:?}");
    let expected = fixture.c.dense_data().unwrap();
    assert_slices_close_scaled(
        "grad",
        grad.dense_data().unwrap(),
        expected,
        expected.len(),
        8.0,
    );
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    for (index, constant) in [c_on(&f[0]), c_on(&f[1])].iter().enumerate() {
        fixture.check_loss(
            engine,
            STRICT,
            &|s, f| {
                let c = s.constant(constant).unwrap();
                c.inner(s, &f[index]).unwrap()
            },
            &|e, f| constant.inner(e, &f[index]).unwrap().widen_complex(),
        );
    }
}

/// [`check`] for QR and LQ on `shape`.
fn check_both<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let qr = factor_fixture::<QrOp<false>, _, D>(engine, leg, shape, dim, None);
    check(engine, &qr);
    let lq = factor_fixture::<QrOp<true>, _, D>(engine, leg, shape, dim, None);
    check(engine, &lq);
}

/// Tall blocks (`V ⊗ V ← V`: `Q` has a complement, `L` a lower block
/// `L₂₁`) and wide ones (`V ← V ⊗ V`: `R` has a right block `R₁₂`, `Q` a
/// complement).
#[test]
fn qr_lq_derivatives() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    for shape in [(2, 1), (1, 2)] {
        check_both::<_, f64>(engine, &u1, shape, |_| 1.0);
        check_both::<_, Complex64>(engine, &u1, shape, |_| 1.0);
        check_both::<_, f64>(engine, &su2, shape, su2_dim);
        check_both::<_, Complex64>(engine, &su2, shape, su2_dim);
    }
    check_both::<_, f64>(engine, &fermion, (2, 1), |_| 1.0);
    check_both::<_, Complex64>(engine, &fermion, (2, 1), |_| 1.0);
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        check_both::<_, f64>(engine, &leg, (1, 1), su3_dim);
        check_both::<_, Complex64>(engine, &leg, (1, 1), su3_dim);
    }
}

/// A rank-deficient block ([`deficient`]): the projector onto the leading
/// column of `Q` (row of `Q` for LQ), a smooth function of `A` there, passes central
/// differences under `Strict`; `Re inner(C, Q R)` puts cotangent on the
/// trailing triangle past the rank, which MatrixAlgebraKit counts as
/// gauge-dependent (`src/pullbacks/qr.jl:34-44`, `lq.jl:35-45`): `Strict`
/// refuses it and `Broadened` records a caution for it, with no gap.
fn check_rank_deficient<R, D, const LQ: bool>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let fixture = factor_fixture::<QrOp<LQ>, _, D>(engine, leg, shape, dim, Some(&deficient));
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    let constant = c_on(&leading::<_, _, _, LQ>(engine, &f));
    fixture.check_loss(
        engine,
        STRICT,
        &|s, f| {
            let c = s.constant(&constant).unwrap();
            let y = leading::<_, _, _, LQ>(s, f);
            c.inner(s, &y).unwrap()
        },
        &|e, f| {
            let y = leading::<_, _, _, LQ>(e, f);
            constant.inner(e, &y).unwrap().widen_complex()
        },
    );
    let loss = product(&fixture);
    let operation = QrOp::<LQ>::NAME;
    let refused = fixture.grad(engine, STRICT, &loss).unwrap_err();
    assert!(
        matches!(refused, Error::GaugeDependentCotangent { operation: o, .. } if o == operation),
        "{refused:?}"
    );
    let (_, cautions) = fixture.grad(engine, broadened(1e-6), &loss).unwrap();
    assert!(!cautions.is_empty());
    for caution in &cautions {
        assert_eq!(caution.operation, operation);
        assert!(caution.smallest_gap.is_infinite() && caution.gauge_residual > STRICT.gauge_atol);
    }
}

#[test]
fn rank_deficient_qr_lq() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    check_rank_deficient::<_, Complex64, false>(engine, &leg, (2, 1), su2_dim);
    check_rank_deficient::<_, Complex64, true>(engine, &leg, (1, 2), su2_dim);
}

/// The Gram matrix of the triangular factor, `RᴴR = AᴴA` (`L Lᴴ = A Aᴴ`
/// for LQ): a function of `A` alone, read from that factor.
fn gram<R, D, S, const LQ: bool>(
    cx: &mut impl ExecContext,
    [left, right]: &[TensorMap<R, D, S>; 2],
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    if LQ {
        let adjoint = left.adjoint(&mut *cx).unwrap();
        left.compose(&mut *cx, &adjoint).unwrap()
    } else {
        right
            .adjoint(&mut *cx)
            .unwrap()
            .compose(&mut *cx, right)
            .unwrap()
    }
}

/// The projector onto the span of the orthonormal factor, `QQᴴ` (`QᴴQ`
/// for LQ): a function of `A` alone, read from that factor.
fn span<R, D, S, const LQ: bool>(
    cx: &mut impl ExecContext,
    [left, right]: &[TensorMap<R, D, S>; 2],
) -> TensorMap<R, D, S>
where
    R: TensorRule<D>,
    D: TensorScalar,
    S: ContractExec<R, D> + TransformExec<R, D>,
{
    if LQ {
        right
            .adjoint(&mut *cx)
            .unwrap()
            .compose(&mut *cx, right)
            .unwrap()
    } else {
        let adjoint = left.adjoint(&mut *cx).unwrap();
        left.compose(&mut *cx, &adjoint).unwrap()
    }
}

/// `jvp` along `δ` against central differences of the untracked
/// factorization, with no caution: `Re inner(C, Q R)`, each factor against
/// a dense constant (whose entries off the triangle must not reach the
/// tangent, and on which a complex tangent that left the positive-diagonal
/// gauge fails), the projector onto the orthonormal factor's span, and the
/// triangular factor's Gram matrix.
fn check_forward<R, D, const LQ: bool>(engine: &mut CpuEngine, fixture: &Fixture<R, D, LQ>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    fixture.check_jvp(engine, STRICT, &product(fixture), &|e, [left, right]| {
        let y = left.compose(e, right).unwrap();
        fixture.c.inner(e, &y).unwrap().widen_complex()
    });
    for index in 0..2 {
        fixture.check_jvp(engine, STRICT, &|s, f| against_c(s, &f[index]), &|e, f| {
            c_on(&f[index]).inner(e, &f[index]).unwrap().widen_complex()
        });
    }
    fixture.check_jvp(
        engine,
        STRICT,
        &|s, f| {
            let y = span::<_, _, _, LQ>(s, f);
            against_c(s, &y)
        },
        &|e, f| {
            let y = span::<_, _, _, LQ>(e, f);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
    );
    fixture.check_jvp(
        engine,
        STRICT,
        &|s, f| {
            let y = gram::<_, _, _, LQ>(s, f);
            against_c(s, &y)
        },
        &|e, f| {
            let y = gram::<_, _, _, LQ>(e, f);
            c_on(&y).inner(e, &y).unwrap().widen_complex()
        },
    );
}

/// Second derivatives along `δ`, by `jvp` of `jvp`, `jvp` and `grad` of
/// `grad` and `grad` of `jvp`, with the Hessian's symmetry
/// ([`FactorFixture::check_second`]): `Re tr(G²)` for the Gram matrix `G =
/// BᴴB` of `A`'s factor, `B = A` (QR) or `Aᴴ` (LQ), has the closed form `2
/// Re tr(G'²) + 4 Re tr(G δ_Bᴴδ_B)`, `G' = δ_BᴴB + Bᴴδ_B`; `Re inner(C, Q
/// R)` is linear in `A` (zero); each factor against a dense constant and the
/// span projector against central differences of the AD first derivative
/// (the factors are unique at full rank, so every cotangent is
/// gauge-invariant).
fn check_second<R, D, const LQ: bool>(engine: &mut CpuEngine, fixture: &Fixture<R, D, LQ>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let (mut b, mut delta) = (fixture.a.clone(), fixture.delta.clone());
    if LQ {
        b = b.adjoint(engine).unwrap().materialize(engine).unwrap();
        delta = delta.adjoint(engine).unwrap().materialize(engine).unwrap();
    }
    let (b_adjoint, delta_adjoint) = (b.adjoint(engine).unwrap(), delta.adjoint(engine).unwrap());
    let g = b_adjoint.compose(engine, &b).unwrap();
    let b_delta = b_adjoint.compose(engine, &delta).unwrap();
    let g_prime = delta_adjoint
        .compose(engine, &b)
        .unwrap()
        .axpby(engine, D::from_real(1.0), &b_delta, D::from_real(1.0))
        .unwrap();
    let trace = |engine: &mut CpuEngine, x: &TensorMap<R, D>, y: &TensorMap<R, D>| {
        x.compose(engine, y)
            .unwrap()
            .tr(engine)
            .unwrap()
            .widen_complex()
            .re
    };
    let delta_square = delta_adjoint.compose(engine, &delta).unwrap();
    let want = 2.0 * trace(engine, &g_prime, &g_prime) + 4.0 * trace(engine, &g, &delta_square);
    let quartic: TrackedLoss<'_, R, D, QrOp<LQ>> = &|s, f| {
        let g = gram::<_, _, _, LQ>(s, f);
        g.compose(s, &g).unwrap().tr(s).unwrap()
    };
    fixture.check_second(engine, STRICT, quartic, want, Reverse::Full);
    fixture.check_second(engine, STRICT, &product(fixture), 0.0, Reverse::Full);
    let losses: [TrackedLoss<'_, R, D, QrOp<LQ>>; 3] = [
        &|s, f| against_c(s, &f[0]),
        &|s, f| against_c(s, &f[1]),
        &|s, f| {
            let y = span::<_, _, _, LQ>(s, f);
            against_c(s, &y)
        },
    ];
    for loss in losses {
        let want = fixture.central_second(engine, STRICT, loss);
        fixture.check_second(engine, STRICT, loss, want, Reverse::Full);
    }
}

/// [`check_forward`] and [`check_second`] for QR and LQ on tall blocks (`V ⊗
/// V ← V`: `Q` has a complement, `L` a lower block `L₂₁`) and wide ones (`V
/// ← V ⊗ V`: `R` has a right block `R₁₂`), on U(1), SU(2) (a dropped
/// `dim(c)` shows as a wrong weight), fℤ₂ ⊠ U(1) and SU(3) through checked
/// Generic fusion, real and complex.
#[test]
fn qr_lq_forward_and_second_order() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    macro_rules! run {
        ($leg:expr, $shape:expr, $dim:expr, $($scalar:ty),*) => {$(
            let f = factor_fixture::<QrOp<false>, _, $scalar>(engine, $leg, $shape, $dim, None);
            check_forward(engine, &f);
            check_second(engine, &f);
            let f = factor_fixture::<QrOp<true>, _, $scalar>(engine, $leg, $shape, $dim, None);
            check_forward(engine, &f);
            check_second(engine, &f);
        )*};
    }
    for shape in [(2, 1), (1, 2)] {
        run!(&u1, shape, |_| 1.0, f64, Complex64);
        run!(&su2, shape, su2_dim, f64, Complex64);
        run!(&fermion, shape, |_| 1.0, f64, Complex64);
    }
    #[cfg(feature = "cgc-gen")]
    {
        let leg = su3_leg(SU3_SECTORS);
        run!(&leg, (1, 1), su3_dim, f64, Complex64);
    }
}

/// Forward mode through a rank-deficient block ([`deficient`]) never
/// refuses: under `Strict` and `Broadened` alike the tangent of `Re
/// inner(C, Q R)` is finite and the rank-deficient sectors record a caution
/// with the policy's `ε`, no gap, and a residual over `gauge_atol` (the
/// rank-raising part of the tangent, where the factors are not
/// differentiable); the leading projector, smooth there, still matches
/// central differences.
fn check_deficient_forward<R, D, const LQ: bool>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let fixture = factor_fixture::<QrOp<LQ>, _, D>(engine, leg, shape, dim, Some(&deficient));
    for (tol, epsilon) in [(STRICT, 0.0), (broadened(1e-6), 1e-6)] {
        let (value, cautions) = fixture
            .jvp_at(engine, &fixture.a, tol, &product(&fixture))
            .unwrap();
        assert!(value.is_finite());
        assert!(!cautions.is_empty());
        for caution in &cautions {
            assert_eq!(
                (caution.operation, caution.epsilon),
                (QrOp::<LQ>::NAME, epsilon)
            );
            assert!(caution.smallest_gap.is_infinite(), "{caution:?}");
            assert!(caution.gauge_residual > STRICT.gauge_atol, "{caution:?}");
        }
    }
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    let constant = c_on(&leading::<_, _, _, LQ>(engine, &f));
    let (got, _) = fixture
        .jvp_at(engine, &fixture.a, STRICT, &|s, f| {
            let c = s.constant(&constant).unwrap();
            let y = leading::<_, _, _, LQ>(s, f);
            c.inner(s, &y).unwrap()
        })
        .unwrap();
    let expected = fixture.central(engine, &|e, f| {
        let y = leading::<_, _, _, LQ>(e, f);
        constant.inner(e, &y).unwrap().widen_complex()
    });
    let terms = fixture.a.dense_data().unwrap().len();
    assert_oracle("jvp", got, expected, terms, 2.0 / STEP);
}

/// The rank-raising tangent outside the span of the orthonormal factor: on
/// a rank-deficient tall QR (wide LQ) block, `δ ← (1 − QQᴴ) δ` (`δ (1 −
/// QᴴQ)` for LQ) has no part along `Q` at all, so a check that read only
/// `Qᴴ 𝒴` would see nothing. The pushforward drops it (MatrixAlgebraKit's
/// rule, whose `Q R` tangent misses it), and under `Strict` and `Broadened`
/// alike the sectors record a caution over `gauge_atol`.
fn check_out_of_span<R, D, const LQ: bool>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let fixture = factor_fixture::<QrOp<LQ>, _, D>(engine, leg, shape, dim, Some(&deficient));
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    let (one, minus) = (D::from_real(1.0), D::from_real(-1.0));
    let along = if LQ {
        let q = &f[1];
        let q_adjoint = q.adjoint(engine).unwrap();
        let rows = fixture.delta.compose(engine, &q_adjoint).unwrap();
        rows.compose(engine, q).unwrap()
    } else {
        let q = &f[0];
        let q_adjoint = q.adjoint(engine).unwrap();
        let columns = q_adjoint.compose(engine, &fixture.delta).unwrap();
        q.compose(engine, &columns).unwrap()
    };
    let outside = FactorFixture {
        delta: fixture.delta.axpby(engine, one, &along, minus).unwrap(),
        ..fixture.along(engine, 1.0)
    };
    for tol in [STRICT, broadened(1e-6)] {
        let (value, cautions) = outside
            .jvp_at(engine, &outside.a, tol, &product(&outside))
            .unwrap();
        assert!(value.is_finite());
        assert!(!cautions.is_empty(), "{tol:?}");
        for caution in &cautions {
            assert_eq!(caution.operation, QrOp::<LQ>::NAME);
            assert!(caution.gauge_residual > STRICT.gauge_atol, "{caution:?}");
        }
    }
}

/// The other part on a rank-deficient QR block whose `Q` is square (`V ←
/// V ⊗ V`, `V ⊗ V ← V ⊗ V`): `δ = P A` keeps `𝒴`'s columns past the rank at
/// zero, so only `Q₂ᴴ δQ₁` is left; the pushforward sets `δQ₂` to zero
/// against it, and `QQᴴ`, the identity there, gets a nonzero tangent. Under
/// `Strict` and `Broadened` alike the sectors record a caution.
fn check_along_past_rank<R, D>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let fixture = factor_fixture::<QrOp<false>, _, D>(engine, leg, shape, dim, Some(&deficient));
    let rotated = FactorFixture {
        delta: fixture.p.compose(engine, &fixture.a).unwrap(),
        ..fixture.along(engine, 1.0)
    };
    let loss: TrackedLoss<'_, R, D, QrOp<false>> = &|s, f| {
        let y = span::<_, _, _, false>(s, f);
        against_c(s, &y)
    };
    for tol in [STRICT, broadened(1e-6)] {
        let (value, cautions) = rotated.jvp_at(engine, &rotated.a, tol, loss).unwrap();
        assert!(value.is_finite());
        assert!(!cautions.is_empty(), "{tol:?}");
        for caution in &cautions {
            assert_eq!(caution.operation, "qr_compact");
            assert!(caution.gauge_residual > STRICT.gauge_atol, "{caution:?}");
        }
    }
}

/// A tangent the factors follow records no caution, however large: on a
/// rank-deficient QR block, `δ = t Q₁Q₁ᴴ δ₀` (`Q₁` the columns of `Q`
/// inside each sector's rank), on an LQ block `δ = t δ₀ Q₁ᴴQ₁` (`Q₁` the rows
/// inside it), keeps `𝒴` in `span Q₁` and its part along `Q₂` zero, so both
/// checked parts vanish exactly, and their rounding, formed directly, stays
/// under `gauge_atol` at `t = 3` and `t = 30`. LQ reads `Q` as the adjoint of
/// the factor it returns, so a wrong conjugation or index there shows as a
/// caution.
fn check_in_span<R, D, const LQ: bool>(
    engine: &mut CpuEngine,
    leg: &GradedSpace<R>,
    shape: (usize, usize),
    dim: fn(&R::Sector) -> f64,
) where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let fixture = factor_fixture::<QrOp<LQ>, _, D>(engine, leg, shape, dim, Some(&deficient));
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    // The bond: `Q`'s last leg for QR, its first for LQ.
    let (q, axis) = if LQ {
        (&f[1], 0)
    } else {
        (&f[0], f[0].codomain_rank())
    };
    let bond = if LQ {
        q.codomain()[0].clone()
    } else {
        q.domain()[0].clone()
    };
    // [`deficient`] zeroes one value of every sector of order at least 2.
    let inside = LegSelection::try_new(
        &bond,
        bond.sectors()
            .unwrap()
            .into_iter()
            .zip(bond.degeneracies().iter().copied())
            .map(|(sector, n)| (sector, 0..if n > 1 { n - 1 } else { n })),
    )
    .unwrap();
    let q1 = q.restrict_leg(engine, &[(axis, &inside)]).unwrap();
    let q1_adjoint = q1.adjoint(engine).unwrap();
    let projected = if LQ {
        let coefficients = fixture.delta.compose(engine, &q1_adjoint).unwrap();
        coefficients.compose(engine, &q1).unwrap()
    } else {
        let coefficients = q1_adjoint.compose(engine, &fixture.delta).unwrap();
        q1.compose(engine, &coefficients).unwrap()
    };
    for scale in [3.0, 30.0] {
        let along = FactorFixture {
            delta: projected.scale(engine, D::from_real(scale)).unwrap(),
            ..fixture.along(engine, 1.0)
        };
        let (_, cautions) = along
            .jvp_at(engine, &along.a, STRICT, &product(&along))
            .unwrap();
        assert!(cautions.is_empty(), "scale {scale}: {cautions:?}");
    }
}

#[test]
fn rank_deficient_forward_cautioned() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    for shape in [(2, 1), (1, 2), (2, 2)] {
        check_deficient_forward::<_, Complex64, false>(engine, &leg, shape, su2_dim);
        check_deficient_forward::<_, Complex64, true>(engine, &leg, shape, su2_dim);
    }
    check_deficient_forward::<_, f64, false>(engine, &leg, (2, 1), su2_dim);
    check_out_of_span::<_, f64, false>(engine, &leg, (2, 1), su2_dim);
    check_out_of_span::<_, Complex64, false>(engine, &leg, (2, 1), su2_dim);
    check_out_of_span::<_, Complex64, true>(engine, &leg, (1, 2), su2_dim);
    for shape in [(1, 2), (2, 2)] {
        check_along_past_rank::<_, f64>(engine, &leg, shape, su2_dim);
        check_along_past_rank::<_, Complex64>(engine, &leg, shape, su2_dim);
    }
    for shape in [(2, 1), (1, 2), (2, 2)] {
        check_in_span::<_, f64, false>(engine, &leg, shape, su2_dim);
        check_in_span::<_, Complex64, false>(engine, &leg, shape, su2_dim);
        check_in_span::<_, Complex64, true>(engine, &leg, shape, su2_dim);
    }
}

/// Each sector's block of `R` and its rank `p` under [`STRICT`]: one past
/// the last diagonal entry of modulus at least `rank_atol`.
fn ranks<R, D: TensorScalar>(r: &TensorMap<R, D>) -> Vec<(symtn_core::CoupledSectorRegion, usize)> {
    let space = r.logical_space().space();
    let data = r.dense_data().unwrap();
    crate::typed::numeric::sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
        .map(|block| {
            let p = (0..block.rows().min(block.cols()))
                .rev()
                .find(|&i| {
                    let at = block.range().start + i * (block.rows() + 1);
                    data[at].widen_complex().norm() >= STRICT.rank_atol
                })
                .map_or(0, |i| i + 1);
            (block.clone(), p)
        })
        .collect()
}

/// A [`TriangularSolveOp`] case from the QR of a fixture's `A`: `R`, the
/// input `X` on `A`'s space, for the adjoint solve the addend `C` on `Q`'s,
/// the directions `[δX, δR, δC]` (`δR` dense: the solve reads only the upper
/// triangle of `R`'s first rows, so a rule that read more fails), and a
/// constant `c` on `A`'s space.
struct Solve<R: TypedSectorAdmission, D> {
    inputs: Vec<TensorMap<R, D>>,
    dirs: Vec<TensorMap<R, D>>,
    c: TensorMap<R, D>,
    /// `Q`, whose space is the addend's.
    q: TensorMap<R, D>,
    adjoint: bool,
    dim: fn(&R::Sector) -> f64,
}

impl<R, D> Solve<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric + AdTangent<AdScalar>,
{
    fn new(engine: &mut CpuEngine, fixture: &Fixture<R, D, false>, adjoint: bool) -> Self {
        let [q, r] = QrOp::<false>::untracked(engine, &fixture.a).unwrap();
        let small = D::from_real(0.1);
        // `δR` keeps the rows past each sector's rank at zero, so the rank,
        // set by the diagonal there, stays put along it.
        let delta_r = wave(&r, 0.6, 1.7).scale(engine, small).unwrap();
        let mut delta_r_data = delta_r.dense_data().unwrap().to_vec();
        for (block, p) in ranks(&r) {
            for j in 0..block.cols() {
                for i in p..block.rows() {
                    delta_r_data[block.range().start + i + j * block.rows()] = D::from_real(0.0);
                }
            }
        }
        let mut inputs = vec![fixture.c.clone(), r.clone()];
        let mut dirs = vec![fixture.delta.clone(), r.with_data(delta_r_data)];
        if adjoint {
            inputs.push(wave(&q, 0.5, 1.1));
            dirs.push(wave(&q, 0.9, 0.4).scale(engine, small).unwrap());
        }
        Self {
            inputs,
            dirs,
            c: wave(&fixture.a, 0.3, 0.9),
            q,
            adjoint,
            dim: fixture.dim,
        }
    }

    /// The tracked solve of `inputs`.
    fn tracked(
        &self,
        s: &mut AdSession<'_>,
        inputs: &[TensorMap<R, D, Tracked>],
    ) -> Result<TensorMap<R, D, Tracked>, Error> {
        triangular_solve(
            &mut s.engines(),
            [&inputs[0], &inputs[1]],
            inputs.get(2),
            self.q.logical_space(),
            self.adjoint,
            STRICT,
        )
    }

    /// The inputs moved by `t` along the directions.
    fn at(&self, engine: &mut CpuEngine, t: f64) -> Vec<TensorMap<R, D>> {
        let one = D::from_real(1.0);
        self.inputs
            .iter()
            .zip(&self.dirs)
            .map(|(base, dir)| base.axpby(engine, one, dir, D::from_real(t)).unwrap())
            .collect()
    }

    /// The tracked solve's value at `inputs`.
    fn value(&self, engine: &mut CpuEngine, inputs: &[TensorMap<R, D>]) -> TensorMap<R, D> {
        AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let inputs = inputs
                    .iter()
                    .map(|t| s.constant(t))
                    .collect::<Result<Vec<_>, _>>()?;
                let y = self.tracked(s, &inputs)?;
                s.value(&y)
            })
            .unwrap()
    }

    /// `L = Re inner(C, Y) + ½ inner(Y, Y)` of the value at `t`.
    fn loss(&self, engine: &mut CpuEngine, t: f64) -> Complex64 {
        let inputs = self.at(engine, t);
        let y = self.value(engine, &inputs);
        tk_inner(&self.c, &y, &self.dim) + tk_inner(&y, &y, &self.dim) * 0.5
    }

    /// The defining equation at each sector's rank `p`, written out per
    /// sector from the blocks: `Y R̂ = X` for the plain solve, column `j` of
    /// `Y R̂` being `Σ_{l<p} Y_l R_lj`, plus `Y_j` for `j ≥ p`; and `Y R̂ᴴ =
    /// X + [C₁ 0]` for the adjoint one, column `j < p` of `Y R̂ᴴ` being `Σ_l
    /// Y_l conj(R_jl)` and column `j ≥ p` being `Y_j`.
    fn check_values(&self, engine: &mut CpuEngine) {
        let y = self.value(engine, &self.inputs);
        let regions = |t: &TensorMap<R, D>| {
            let space = t.logical_space().space();
            crate::typed::numeric::sector_regions(space.structure(), space.nout()).unwrap()
        };
        let (x, r) = (&self.inputs[0], &self.inputs[1]);
        let (y_data, x_data, r_data) = (
            y.dense_data().unwrap(),
            x.dense_data().unwrap(),
            r.dense_data().unwrap(),
        );
        let (y_regions, q_regions) = (regions(&y), regions(&self.q));
        let ranked = ranks(r);
        let c_data = self.inputs.get(2).map(|c| c.dense_data().unwrap());
        let terms = x_data.len();
        for block in y_regions.iter() {
            let find = |regions: &[symtn_core::CoupledSectorRegion]| {
                regions
                    .iter()
                    .find(|b| b.coupled() == block.coupled())
                    .unwrap()
                    .clone()
            };
            let (rb, p) = ranked
                .iter()
                .find(|(b, _)| b.coupled() == block.coupled())
                .cloned()
                .unwrap();
            let qb = find(&q_regions);
            let (m, n) = (block.rows(), block.cols());
            let at = |data: &[D], b: &symtn_core::CoupledSectorRegion, i: usize, j: usize| {
                data[b.range().start + i + j * b.rows()].widen_complex()
            };
            for j in 0..n {
                for i in 0..m {
                    let mut got = if j >= p {
                        at(y_data, block, i, j)
                    } else {
                        Complex64::ZERO
                    };
                    let mut want = at(x_data, block, i, j);
                    if self.adjoint {
                        if j < p {
                            got = (0..n)
                                .map(|l| at(y_data, block, i, l) * at(r_data, &rb, j, l).conj())
                                .sum();
                            want += at(c_data.unwrap(), &qb, i, j);
                        }
                    } else {
                        got += (0..p)
                            .map(|l| at(y_data, block, i, l) * at(r_data, &rb, l, j))
                            .sum::<Complex64>();
                    }
                    assert_close_scaled("re", got.re, want.re, terms, 8.0);
                    assert_close_scaled("im", got.im, want.im, terms, 8.0);
                }
            }
        }
    }

    /// `L` along `t`: `jvp` and `grad`, and `jvp ∘ jvp`, `jvp ∘ grad` and
    /// `grad ∘ grad`, against central differences of the values.
    fn check_derivatives(&self, engine: &mut CpuEngine) {
        let (zero, one) = (D::from_real(0.0), D::from_real(1.0));
        let (first, second) = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let t = s.scalar_variable(zero)?;
                let mut moved = Vec::new();
                for (input, dir) in self.inputs.iter().zip(&self.dirs) {
                    let step = s.constant(dir)?.scale(s, &t).unwrap();
                    let input = s.constant(input)?;
                    moved.push(input.axpby(s, one, &step, one).unwrap());
                }
                let y = self.tracked(s, &moved)?;
                let c = s.constant(&self.c)?;
                let half = y.inner(s, &y).unwrap().mul(s, 0.5)?;
                let l = c.inner(s, &y).unwrap().add(s, &half)?;
                let forward = s.jvp(&l, &t, &one)?;
                let reverse = s.grad(&l, &t)?;
                let second = [
                    s.jvp(&forward, &t, &one)?,
                    s.jvp(&reverse, &t, &one)?,
                    s.grad(&reverse, &t)?,
                ];
                let read = |s: &AdSession<'_>, v: &AdScalar| s.value(v).unwrap().re;
                Ok::<_, Error>((
                    [read(s, &forward), read(s, &reverse)],
                    second.map(|v| read(s, &v)),
                ))
            })
            .unwrap();
        let terms = self.inputs[0].dense_data().unwrap().len();
        let magnitude = self.loss(engine, 0.0).norm().max(1.0);
        let want = richardson(|h| self.loss(engine, h)).re;
        for got in first {
            assert_close_scaled("first", got, want, terms, magnitude * 2.0 / STEP);
        }
        let want = richardson(|h| richardson(|k| self.loss(engine, h + k))).re;
        for got in second {
            assert_close_scaled("second", got, want, terms, 4.0 * magnitude / (STEP * STEP));
        }
    }

    /// The dot-product test toward each input: `Re inner(C, J δ) = Re
    /// inner(Jᵀ C, δ)` for `jvp` and `vjp`.
    fn check_transpose(&self, engine: &mut CpuEngine) {
        let pairs = AdRuntime::new()
            .unwrap()
            .session(engine, |s| {
                let inputs = self
                    .inputs
                    .iter()
                    .map(|t| s.variable(t))
                    .collect::<Result<Vec<_>, _>>()?;
                let y = self.tracked(s, &inputs)?;
                let mut pairs = Vec::new();
                for (index, wrt) in inputs.iter().enumerate() {
                    let along = s.jvp(&y, wrt, &self.dirs[index])?;
                    let back = s.vjp(&y, wrt, &self.c)?;
                    pairs.push((index, s.value(&along)?, s.value(&back)?));
                }
                Ok::<_, Error>(pairs)
            })
            .unwrap();
        let terms = self.inputs[0].dense_data().unwrap().len();
        for (index, along, back) in pairs {
            let lhs = tk_inner(&self.c, &along, &self.dim).re;
            let rhs = tk_inner(&back, &self.dirs[index], &self.dim).re;
            assert_close_scaled(&format!("input {index}"), lhs, rhs, terms, 4.0);
        }
    }
}

/// `TriangularSolveOp`, plain and adjoint with an addend, on tall blocks
/// (`R` square) and wide ones (`R` has a right block `R₁₂`), U(1) and SU(2),
/// real and complex, and on rank-deficient ones ([`deficient`], `p < k`):
/// its defining equation written out from the blocks, its derivatives of
/// the first and second order toward every input against central
/// differences of its values, and the dot-product test.
#[test]
fn triangular_solve_op() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2) = (u1_leg_2_3_2(), su2_leg_2_2_1());
    macro_rules! run {
        ($leg:expr, $dim:expr, $($scalar:ty),*) => {$(
            for shape in [(2, 1), (1, 2)] {
                let f = factor_fixture::<QrOp<false>, _, $scalar>(engine, $leg, shape, $dim, None);
                for adjoint in [false, true] {
                    let solve = Solve::new(engine, &f, adjoint);
                    solve.check_values(engine);
                    solve.check_derivatives(engine);
                    solve.check_transpose(engine);
                }
            }
        )*};
    }
    run!(&u1, |_| 1.0, f64, Complex64);
    run!(&su2, su2_dim, f64, Complex64);
    for shape in [(2, 1), (1, 2), (2, 2)] {
        let some: Option<&dyn Fn(usize) -> Vec<f64>> = Some(&deficient);
        let f = factor_fixture::<QrOp<false>, _, Complex64>(engine, &su2, shape, su2_dim, some);
        assert!(ranks(&QrOp::<false>::untracked(engine, &f.a).unwrap()[1])
            .iter()
            .any(|(block, p)| *p < block.rows()));
        for adjoint in [false, true] {
            let solve = Solve::new(engine, &f, adjoint);
            solve.check_values(engine);
            solve.check_derivatives(engine);
            solve.check_transpose(engine);
        }
    }
}

/// Contraction-seam calls of a `jvp` and of a `grad` of a loss that reads
/// both factors through `inner` alone.
fn products<R, D, const LQ: bool>(engine: &mut CpuEngine, fixture: &Fixture<R, D, LQ>) -> [usize; 2]
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + SpectrumMagnitude + Numeric,
{
    let f = QrOp::<LQ>::untracked(engine, &fixture.a).unwrap();
    let constants = [c_on(&f[0]), c_on(&f[1])];
    AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let a = s.variable(&fixture.a)?;
            let f = QrOp::<LQ>::tracked(s, &a).unwrap();
            let mut loss = s.constant(&constants[0])?.inner(s, &f[0]).unwrap();
            let term = s.constant(&constants[1])?.inner(s, &f[1]).unwrap();
            loss = loss.add(s, &term)?;
            let calls = crate::typed::probe::record();
            s.jvp(&loss, &a, &fixture.delta)?;
            let forward = calls.get(crate::typed::probe::Event::ContractSeamCall);
            let calls = crate::typed::probe::record();
            s.grad(&loss, &a)?;
            let reverse = calls.get(crate::typed::probe::Event::ContractSeamCall);
            Ok::<_, Error>([forward, reverse])
        })
        .unwrap()
}

/// Both rules run three products, each one contraction over every coupled
/// sector at once, tall or wide, QR or LQ, real or complex: `Qᴴ 𝒴`, `M·R`
/// and `Q·M` forward, `P·Rᴴ`, `Qᴴ ΔQ` and `Q·Z` in reverse, as
/// MatrixAlgebraKit's three; the products with `R₁₂` it adds on wide blocks
/// run inside the solve.
#[test]
fn qr_lq_three_products() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    for shape in [(2, 1), (1, 2)] {
        let f = factor_fixture::<QrOp<false>, _, f64>(engine, &leg, shape, su2_dim, None);
        assert_eq!(products(engine, &f), [3, 3], "qr {shape:?} f64");
        let f = factor_fixture::<QrOp<false>, _, Complex64>(engine, &leg, shape, su2_dim, None);
        assert_eq!(products(engine, &f), [3, 3], "qr {shape:?} c64");
        let f = factor_fixture::<QrOp<true>, _, Complex64>(engine, &leg, shape, su2_dim, None);
        assert_eq!(products(engine, &f), [3, 3], "lq {shape:?} c64");
    }
}
