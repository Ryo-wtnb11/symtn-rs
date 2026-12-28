//! Truncated SVD of a map with singular values 3, 1 (charge 0) and 0.5
//! (charge 1): `svd_trunc` under a rank, a relative-error and a combined
//! policy, the same cut as `find_truncated` + `restrict_leg`, and
//! `embed_leg` back onto the full bond.
//!
//! Run with `cargo run -p symtn --example truncate`.

use symtn::sector::{charge, U1};
use symtn::{CpuEngine, Error, GradedSpace, Svd, TensorMap, Truncation};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    let spectrum = [(charge(0), vec![3.0, 1.0]), (charge(1), vec![0.5])];
    let a = TensorMap::<_, f64>::diagonal(engine, &v, spectrum)?.materialize(engine)?;

    // Keep the two largest values: a is close to u s vh, and `info.error` is
    // the norm of the difference, here the discarded value 0.5.
    let (svd, info) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    assert_eq!(svd.s.domain()[0].dim()?, 2.0);
    let usv = svd.u.compose(engine, &svd.s)?.compose(engine, &svd.vh)?;
    assert!((a.sub(engine, &usv)?.norm(engine)? - info.error).abs() < 1e-12);
    assert!((info.error - 0.5).abs() < 1e-12);

    // Discard at most 20% of the norm, and keep at most two values.
    let policy = Truncation::relative_error(0.2).and(Truncation::rank(2));
    let (_, cut) = a.svd_trunc(engine, &[0], &[1], &policy)?;
    assert!(cut.error <= 0.2 * a.norm(engine)?);

    // The same rank-1 cut, composed: choose from the spectrum, then restrict.
    // This pattern unpacks the fields of the result by name.
    let Svd { u, s, vh } = a.svd_compact(engine, &[0], &[1])?;
    let found = s.domain()[0].find_truncated(&s.diagview(engine)?, &Truncation::rank(1))?;
    let pick = &found.selection;
    let u1 = u.restrict_leg(engine, &[(1, pick)])?;
    let s1 = s.restrict_leg(engine, &[(0, pick), (1, pick)])?;
    let vh1 = vh.restrict_leg(engine, &[(0, pick)])?;
    let approx = u1.compose(engine, &s1)?.compose(engine, &vh1)?;
    let residual = a.sub(engine, &approx)?.norm(engine)?;
    assert!((residual - found.error).abs() < 1e-12);
    let (one, _) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(1))?;
    assert_eq!(one.s.diagview(engine)?, s1.diagview(engine)?);

    // `embed_leg` puts the kept columns back on the full bond, zeros elsewhere.
    let u_full = u1.embed_leg(engine, &[(1, pick)])?;
    assert_eq!(u_full.domain(), u.domain());
    assert!((u_full.norm(engine)? - 1.0).abs() < 1e-12);

    println!("rank-1 error {}, policy error {}", found.error, cut.error);
    println!("truncate: assertions passed");
    Ok(())
}
