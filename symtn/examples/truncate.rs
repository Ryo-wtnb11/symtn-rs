//! Truncated SVD of a map with singular values 3, 1 (charge 0) and 0.5
//! (charge 1): `svd_trunc` under a rank, a relative-error and a combined
//! policy, the same cut as `find_truncated` + `restrict_leg`, and
//! `embed_leg` back onto the full bond.
//!
//! Run with `cargo run -p symtn --example truncate`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, Error, GradedSpace, Runtime, Svd, TensorMap, Truncation};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    let a = TensorMap::<_, f64>::from_subblock_fn(engine, &rt, [&v], [&v], |trees, ij| {
        match (trees.coupled().charge(), ij[0] == ij[1]) {
            (0, true) => [3.0, 1.0][ij[0]],
            (1, true) => 0.5,
            _ => 0.0,
        }
    })?;

    // Keep the two largest values; the error is the discarded norm, 0.5.
    let (Svd { s, .. }, kept) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    assert_eq!(s.domain()[0].dim()?, 2.0);
    assert!((kept.error - 0.5).abs() < 1e-12);

    // Discard at most 20% of the norm, and keep at most two values.
    let policy = Truncation::relative_error(0.2)?.and(Truncation::rank(2));
    let (_, cut) = a.svd_trunc(engine, &[0], &[1], &policy)?;
    assert!(cut.error <= 0.2 * a.norm(engine, 2.0)?);

    // The same rank-1 cut, composed: choose from the spectrum, then restrict.
    let Svd { u, s, vh } = a.svd_compact(engine, &[0], &[1])?;
    let found = s.domain()[0].find_truncated(&s.diagview(engine)?, &Truncation::rank(1))?;
    let pick = &found.selection;
    let u1 = u.restrict_leg(engine, &[(1, pick)])?;
    let s1 = s.restrict_leg(engine, &[(0, pick), (1, pick)])?;
    let vh1 = vh.restrict_leg(engine, &[(0, pick)])?;
    let approx = u1.compose(engine, &s1)?.compose(engine, &vh1)?;
    let residual = a.axpby(engine, 1.0, &approx, -1.0)?.norm(engine, 2.0)?;
    assert!((residual - found.error).abs() < 1e-12);
    let (Svd { s: one, .. }, _) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(1))?;
    assert_eq!(one.diagview(engine)?, s1.diagview(engine)?);

    // `embed_leg` puts the kept columns back on the full bond, zeros elsewhere.
    let u_full = u1.embed_leg(engine, 1, pick)?;
    assert_eq!(u_full.domain(), u.domain());
    assert!((u_full.norm(engine, 2.0)? - 1.0).abs() < 1e-12);

    println!("rank-1 error {}, policy error {}", found.error, cut.error);
    println!("truncate: assertions passed");
    Ok(())
}
