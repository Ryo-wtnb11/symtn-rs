//! Nested derivatives: a derivative is tracked, so it differentiates again.

use super::*;

/// Rules run only on the active path: a factorization of another variable
/// `y` does not block second derivatives with respect to `x`. `L =
/// inner(x, x) · norm(d)`, `d` the eigenvalues of `y`, has `Hδ = 2 norm(d)
/// δ`.
#[test]
fn inactive_factorization_nests() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let fixture = case(engine, leg.clone(), REAL_ALPHA, vec![1.0], su2_dim);
    let square = factor_fixture::<EighOp, _, f64>(engine, &leg, (1, 1), su2_dim, None);
    let norm_d = EighOp::untracked(engine, &square.a)
        .unwrap()
        .d
        .norm(engine, 2.0)
        .unwrap();
    let [forward, reverse] = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let (x, y) = (s.variable(&fixture.x)?, s.variable(&square.a)?);
            let n = EighOp::tracked(s, &y).unwrap().d.norm(s, 2.0).unwrap();
            let loss = x.inner(s, &x).unwrap().mul(s, &n)?;
            let g = s.grad(&loss, &x)?;
            let forward = s.jvp(&g, &x, &fixture.delta)?;
            let delta = s.constant(&fixture.delta)?;
            let projected = delta.inner(s, &g).unwrap();
            let reverse = s.grad(&projected, &x)?;
            Ok::<_, Error>([s.value(&forward)?, s.value(&reverse)?])
        })
        .unwrap();
    let want = fixture.delta.scale(engine, 2.0 * norm_d).unwrap();
    let want = want.dense_data().unwrap();
    for got in [forward, reverse] {
        assert_slices_close_scaled("Hδ", got.dense_data().unwrap(), want, want.len(), 1.0);
    }
}

/// A scalar parameter differentiated twice: the open 1D Ising chain of four
/// spins (three bonds, coupling `J`) has `Z = Σ_s e^{βJ Σ s_i s_{i+1}} =
/// 2 (2 cosh βJ)³`, so `d² ln Z / dβ² = 3 J² sech²(βJ)`. Here `Z = tr(T³ E)`
/// on a Z2 leg `even ⊕ odd`, where the transfer matrix is `T = e^{βJ} 1 +
/// e^{−βJ} P` (`P = ±1` on even and odd, so `T` is `2 cosh βJ`, `2 sinh βJ`)
/// and `E = 2` on even, 0 on odd, the uniform boundary vectors: `ln`,
/// `exp`, the scalar-scaled payload, `axpby`, `compose` and `tr` under
/// `jvp_scalar` of `jvp_scalar`.
#[test]
fn ising_specific_heat() {
    use crate::sector::{ZNFusionRule, ZNIrrep};
    let (j, beta) = (0.8_f64, 0.6_f64);
    let engine = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let even = ZNIrrep::new(0, 2).unwrap();
    let leg = GradedSpace::try_new(
        Arc::new(ZNFusionRule::new(2).unwrap()),
        [(even, 1), (ZNIrrep::new(1, 2).unwrap(), 1)],
    )
    .unwrap();
    let mut diagonal = |even_value: f64, odd_value: f64| {
        TensorMap::<_, f64>::from_subblock_fn(engine, &runtime, [&leg], [&leg], |trees, _| {
            if *trees.coupled() == even {
                even_value
            } else {
                odd_value
            }
        })
        .unwrap()
    };
    let (one, parity, boundary) = (diagonal(1.0, 1.0), diagonal(1.0, -1.0), diagonal(2.0, 0.0));
    let second = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let b = s.scalar_variable(beta)?;
            let up = b.mul(s, j)?.exp(s)?;
            let down = b.mul(s, -j)?.exp(s)?;
            let (one, parity, boundary) = (
                s.constant(&one)?,
                s.constant(&parity)?,
                s.constant(&boundary)?,
            );
            let even_part = scaled_by(&mut s.engines(), &one, &up)?;
            let odd_part = scaled_by(&mut s.engines(), &parity, &down)?;
            let t = even_part.axpby(s, 1.0, &odd_part, 1.0)?;
            let z = t
                .compose(s, &t)?
                .compose(s, &t)?
                .compose(s, &boundary)?
                .tr(s)?;
            let ln_z = z.ln(s)?;
            let first = s.jvp_scalar(&ln_z, &b, &1.0)?;
            let second = s.jvp_scalar(&first, &b, &1.0)?;
            s.scalar_value(&second)
        })
        .unwrap();
    let want = 3.0 * (j / (beta * j).cosh()).powi(2);
    assert_close_scaled("d² ln Z / dβ²", second.re, want, 8, 1.0);
}
