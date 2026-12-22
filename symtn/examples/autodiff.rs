//! Automatic differentiation of tracked tensors: a gradient, a
//! forward-mode `jvp`, a Hessian-vector product as `jvp` of `grad`, and the
//! gradient of `tr(S^(1/2))` through `svd_trunc` and `diagonal_pow`.
//!
//! Run with `cargo run -p symtn --features autodiff --example autodiff`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{AdRuntime, CpuEngine, DegeneracyPolicy, Error, FactorizationAdTol};
use symtn::typed::{GradedSpace, Runtime, SectorSpectrum, Svd, TensorMap, Truncation};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    let x = T::rand_with_seed(engine, &rt, [&v], [&v], 1)?;
    let delta = T::rand_with_seed(engine, &rt, [&v], [&v], 2)?;
    // The map with spectrum `d0` on charge 0 and `d1` on charge 1.
    let diag = |engine: &mut CpuEngine, d0: Vec<f64>, d1: Vec<f64>| {
        let spectra = [(0, d0), (1, d1)].map(|(c, values)| SectorSpectrum {
            sector: q(c),
            values,
        });
        T::diagonal(engine, &rt, &v, spectra)?.materialize(engine)
    };
    let a = diag(engine, vec![3.0, 1.0], vec![0.5])?;

    let ad = AdRuntime::new()?;
    let ((grad, slope, hessian_delta), svd_grad) = ad.session(engine, |s| {
        // L(x) = <x, x>: grad L = 2x, dL along delta = 2 <x, delta>, H delta = 2 delta.
        let xt = s.variable(&x)?;
        let loss = xt.inner(s, &xt)?;
        let grad = s.grad(&loss, &xt)?; // tracked, so it differentiates again
        let slope = s.jvp(&loss, &xt, &delta)?;
        let hessian_delta = s.jvp(&grad, &xt, &delta)?;

        // tr(S^(1/2)) over the two kept singular values of a: sqrt 3 + 1.
        s.set_factorization_tol(FactorizationAdTol {
            degeneracy_atol: 1e-12,
            rank_atol: 1e-12,
            gauge_atol: 1e-10,
            policy: DegeneracyPolicy::Strict,
        })?;
        let at = s.variable(&a)?;
        let (Svd { s: sv, .. }, _) = at.svd_trunc(s, &[0], &[1], &Truncation::rank(2))?;
        let root_sum = sv.diagonal_pow(s, 0.5)?.tr(s)?;
        let svd_grad = s.grad(&root_sum, &at)?;
        assert!(s.cautions().is_empty()); // no near-degenerate pair was met
        let values = (s.value(&grad)?, s.value(&slope)?, s.value(&hessian_delta)?);
        Ok::<_, Error>((values, s.value(&svd_grad)?))
    })?;

    assert!(distance(&grad, &x.scale(engine, 2.0)?, engine)? < 1e-12);
    assert!((slope.re - 2.0 * x.inner(engine, &delta)?).abs() < 1e-12);
    assert!(distance(&hessian_delta, &delta.scale(engine, 2.0)?, engine)? < 1e-12);
    // d tr(S^(1/2)) / dA = sum over kept i of u_i v_i^T / (2 sqrt(s_i)); 0.5 was cut.
    let want = diag(engine, vec![0.5 / 3f64.sqrt(), 0.5], vec![0.0])?;
    assert!(distance(&svd_grad, &want, engine)? < 1e-12);

    println!("d tr(S^(1/2)) / dA = {:?}", svd_grad.diagview(engine)?);
    println!("autodiff: assertions passed");
    Ok(())
}
