//! Functions of a map `a = diag(1, 4 | 9)`: `exp`, a square root as
//! `map_diagonal(f64::sqrt)` on its `eigh_full` spectrum, `inv`, `pinv` and
//! `solve`.
//!
//! Run with `cargo run -p symtn --example matrix_functions`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, Eigh, Error, GradedSpace, HermitianTol, Runtime, TensorMap};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    // The diagonal map with entries f(1), f(4) on charge 0 and f(9) on charge 1.
    let diag = |engine: &mut CpuEngine, f: fn(f64) -> f64| {
        T::from_subblock_fn(engine, &rt, [&v], [&v], |trees, ij| {
            match (trees.coupled().charge(), ij[0] == ij[1]) {
                (0, true) => f([1.0, 4.0][ij[0]]),
                (_, true) => f(9.0),
                _ => 0.0,
            }
        })
    };
    let a = diag(engine, |x| x)?;

    let exp = a.exp(engine, &[0], &[1])?;
    assert!(distance(&exp, &diag(engine, f64::exp)?, engine)? < 1e-9);

    let Eigh { d, v: u } = a.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    let (sqrt_d, uh) = (d.map_diagonal(engine, f64::sqrt)?, u.adjoint(engine)?);
    let root = u.compose(engine, &sqrt_d)?.compose(engine, &uh)?;
    assert!(distance(&root.compose(engine, &root)?, &a, engine)? < 1e-12);

    let inv = a.inv(engine, &[0], &[1])?;
    assert!(distance(&inv, &diag(engine, f64::recip)?, engine)? < 1e-12);
    let pinv = a.pinv(engine, &[0], &[1], 1e-12)?;
    assert!(distance(&pinv, &inv, engine)? < 1e-12);

    // solve finds x with a x = b; here b = a, so x is the identity.
    let x = a.solve(engine, &[0], &[1], &a, &[0], &[1])?;
    let id = T::isomorphism(engine, &rt, [&v], [&v])?;
    assert!(distance(&x, &id, engine)? < 1e-12);

    println!("exp(a) spectrum: {:?}", exp.diagview(engine)?);
    println!("matrix_functions: assertions passed");
    Ok(())
}
