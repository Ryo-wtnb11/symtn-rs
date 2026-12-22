//! Pairwise contraction and the linear operations: `contract` with a
//! `ContractSpec`, `compose`, `otimes`, `contract_into` with a `Dest`,
//! `trace_pairs`, `tr`, `inner`, `norm`, `scale` and `axpby`.
//!
//! Run with `cargo run -p symtn --example contract`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{ContractSpec, CpuEngine, Dest, Error, GradedSpace, Runtime, TensorMap};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v, &v], [&v], 1)?; // V V <- V
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v], [&v], 2)?; // V <- V

    // Contract a's domain leg (axis 2) with b's codomain leg (axis 0). Open
    // legs are numbered a's first, then b's: the result is V V <- V.
    let spec = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 1],
        domain: &[2],
    };
    let ab = a.contract(engine, &b, &spec)?;
    let composed = a.compose(engine, &b)?;
    assert!(ab.axpby(engine, 1.0, &composed, -1.0)?.norm(engine, 2.0)? < 1e-12);

    // `_into` writes into an existing tensor: here twice, accumulating.
    let mut c = ab.zeros_like(engine)?;
    a.contract_into(engine, &b, &spec, Dest::overwrite(&mut c))?;
    a.contract_into(engine, &b, &spec, Dest::accumulate(&mut c))?;
    let twice = ab.scale(engine, 2.0)?;
    assert!(c.axpby(engine, 1.0, &twice, -1.0)?.norm(engine, 2.0)? < 1e-12);

    // The tensor product multiplies norms.
    let ab_norm = a.otimes(engine, &b)?.norm(engine, 2.0)?;
    assert!((ab_norm - a.norm(engine, 2.0)? * b.norm(engine, 2.0)?).abs() < 1e-12);

    // Trace and inner product of the identity on V both give dim V = 3.
    let id = TensorMap::<_, f64>::isomorphism(engine, &rt, [&v], [&v])?;
    let traced = id.trace_pairs(engine, &[(0, 1)])?.scalar(engine)?;
    assert!((traced - 3.0).abs() < 1e-12 && (id.tr(engine)? - 3.0).abs() < 1e-12);
    assert!((id.inner(engine, &id)? - 3.0).abs() < 1e-12);
    assert!((a.norm(engine, 2.0)?.powi(2) - a.inner(engine, &a)?).abs() < 1e-12);

    println!("|a b| = {}, tr(1_V) = {traced}", ab.norm(engine, 2.0)?);
    println!("contract: assertions passed");
    Ok(())
}
