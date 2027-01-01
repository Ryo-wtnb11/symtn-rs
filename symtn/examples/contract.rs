//! Pairwise contraction and the linear operations: `contract` with a
//! `ContractSpec`, `compose`, `otimes`, `contract_into` with a `Dest`,
//! `trace_pairs`, `tr`, `inner`, `norm`, `scale`, `sub` and `axpby`; then
//! `planar_contract`, the contraction for anyons.
//!
//! Run with `cargo run -p symtn --example contract`.

use symtn::sector::{
    charge, CategoryRule, EnumeratedCodec, MultiplicityFreeFusion, SectorCodec, SectorId,
    TableCategory, U1,
};
use symtn::{Complex64, ContractSpec, CpuEngine, Dest, Error, GradedSpace, Tensor};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    let a = Tensor::<_, f64>::rand_with_seed(engine, [&v, &v], [&v], 1)?; // V V <- V
    let b = Tensor::<_, f64>::rand_with_seed(engine, [&v], [&v], 2)?; // V <- V

    // Contract a's domain leg (axis 2) with b's codomain leg (axis 0). Open
    // legs are numbered a's first, then b's: the result is V V <- V.
    let spec = ContractSpec::new(&[2], &[0], &[0, 1], &[2]);
    let ab = a.contract(engine, &b, spec)?;
    let composed = a.compose(engine, &b)?;
    assert!(ab.sub(engine, &composed)?.norm(engine)? < 1e-12);

    // `_into` writes into an existing tensor: here twice, accumulating.
    let mut c = ab.zeros_like(engine)?;
    a.contract_into(engine, &b, spec, Dest::overwrite(&mut c))?;
    a.contract_into(engine, &b, spec, Dest::accumulate(&mut c))?;
    let twice = ab.scale(engine, 2.0)?;
    assert!(c.sub(engine, &twice)?.norm(engine)? < 1e-12);
    // `axpby` is a sum with a coefficient on each tensor: here 1 c - 2 ab.
    assert!(c.axpby(engine, 1.0, &ab, -2.0)?.norm(engine)? < 1e-12);

    // The tensor product multiplies norms.
    let ab_norm = a.otimes(engine, &b)?.norm(engine)?;
    assert!((ab_norm - a.norm(engine)? * b.norm(engine)?).abs() < 1e-12);

    // Trace and inner product of the identity on V both give dim V = 3.
    let id = Tensor::<_, f64>::isomorphism(engine, [&v], [&v])?;
    let traced = id.trace_pairs(engine, &[(0, 1)])?.scalar(engine)?;
    assert!((traced - 3.0).abs() < 1e-12 && (id.tr(engine)? - 3.0).abs() < 1e-12);
    assert!((id.inner(engine, &id)? - 3.0).abs() < 1e-12);
    assert!((a.norm(engine)?.powi(2) - a.inner(engine, &a)?).abs() < 1e-12);

    // Anyons braid, so a contraction that may cross legs has no single
    // meaning: `contract` refuses them and `planar_contract` takes a spec
    // without crossings. Their coefficients are complex, hence `Complex64`.
    let codec = EnumeratedCodec::<MultiplicityFreeFusion>::new();
    let fib = CategoryRule::try_new(TableCategory::fibonacci(), codec)?;
    let tau = fib.decode_sector(SectorId::new(1))?;
    let t = GradedSpace::new(fib, [(tau, 2)])?;
    let x = Tensor::<_, Complex64>::rand_with_seed(engine, [&t, &t], [&t], 3)?;
    let y = Tensor::<_, Complex64>::rand_with_seed(engine, [&t], [&t], 4)?;
    println!("contract: {}", x.contract(engine, &y, spec).unwrap_err());
    let xy = x.planar_contract(engine, &y, spec)?;
    let composed = x.compose(engine, &y)?;
    assert!(xy.sub(engine, &composed)?.norm(engine)? < 1e-12);
    // Exchanging the two open codomain legs is a crossing.
    let crossed = ContractSpec::new(&[2], &[0], &[1, 0], &[2]);
    let refused = x.planar_contract(engine, &y, crossed).unwrap_err();
    println!("planar_contract: {refused}");

    println!("|a b| = {}, tr(1_V) = {traced}", ab.norm(engine)?);
    println!("contract: assertions passed");
    Ok(())
}
