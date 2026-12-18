//! Tracked `qr_compact` and `lq_compact`: MatrixAlgebraKit's pullbacks on
//! every coupled sector, against central differences of losses of the
//! untracked factorization, the exact gradient of `Re inner(C, Q R)`, and
//! the gauge refusal of a rank-deficient block.
//!
//! symtn's compact QR (LQ) has a real non-negative diagonal of `R` (`L`),
//! MatrixAlgebraKit's `positive = true`, so the factors are unique for a
//! full-rank block and every loss of them is differentiable there.

use super::factor::*;
use super::*;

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

/// `Re inner(C, left · right) = Re inner(C, A)` has the exact gradient
/// `C`; `Re inner(C_k, factor_k)` of each factor alone passes central
/// differences (for the triangular factor, `C_k` is dense, so its entries
/// off the triangle must not reach the gradient).
fn check<R, D, const LQ: bool>(engine: &mut CpuEngine, fixture: &FactorFixture<R, D, QrOp<LQ>>)
where
    R: TensorRule<D> + Send + Sync,
    D: FactorizationScalar + Numeric,
{
    let (grad, cautions) = fixture
        .grad(engine, STRICT, &|s, [left, right]| {
            let c = s.constant(&fixture.c).unwrap();
            let y = left.compose(s, right).unwrap();
            c.inner(s, &y).unwrap()
        })
        .unwrap();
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
    D: FactorizationScalar + Numeric,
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
    D: FactorizationScalar + Numeric,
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
    let product: TrackedLoss<'_, R, D, QrOp<LQ>> = &|s, [left, right]| {
        let c = s.constant(&fixture.c).unwrap();
        let y = left.compose(s, right).unwrap();
        c.inner(s, &y).unwrap()
    };
    let operation = QrOp::<LQ>::NAME;
    let refused = fixture.grad(engine, STRICT, product).unwrap_err();
    assert!(
        matches!(refused, Error::GaugeDependentCotangent { operation: o, .. } if o == operation),
        "{refused:?}"
    );
    let (_, cautions) = fixture.grad(engine, broadened(1e-6), product).unwrap();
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
