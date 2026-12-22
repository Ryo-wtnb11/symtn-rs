//! Factorizations of a map `V (x) V <- V`, each checked by reconstruction:
//! `qr_compact`, `lq_compact`, `svd_compact`, `left_polar`, `left_null`,
//! then `eigh_full` of a Hermitian map and `eig_full` of a general one.
//!
//! Run with `cargo run -p symtn --example factorize`.

use std::sync::Arc;
use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{Complex64, CpuEngine, Eig, Eigh, Error, GradedSpace, HermitianTol};
use symtn::typed::{LeftPolar, Lq, Qr, Runtime, Svd, TensorMap};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    let a = T::rand_with_seed(engine, &rt, [&v, &v], [&v], 5)?;
    let (rows, cols): (&[usize], &[usize]) = (&[0, 1], &[2]);

    let Qr { q, r } = a.qr_compact(engine, rows, cols)?;
    assert!(distance(&q.compose(engine, &r)?, &a, engine)? < 1e-12);
    let Lq { l, q } = a.lq_compact(engine, rows, cols)?;
    assert!(distance(&l.compose(engine, &q)?, &a, engine)? < 1e-12);
    let Svd { u, s, vh } = a.svd_compact(engine, rows, cols)?;
    assert!(distance(&u.compose(engine, &s)?.compose(engine, &vh)?, &a, engine)? < 1e-12);
    let LeftPolar { w, p } = a.left_polar(engine, rows, cols)?;
    assert!(distance(&w.compose(engine, &p)?, &a, engine)? < 1e-12);

    // The left null space spans what `a`'s image misses: N^dagger a = 0.
    let n = a.left_null(engine, rows, cols)?;
    assert!(n.adjoint(engine)?.compose(engine, &a)?.norm(engine, 2.0)? < 1e-12);
    assert_eq!(n.domain()[0].dim()? + a.domain()[0].dim()?, 9.0); // dim (V (x) V)

    // h = a^dagger a is Hermitian: h = V D V^dagger.
    let h = a.adjoint(engine)?.compose(engine, &a)?;
    let Eigh { d, v: vecs } = h.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    let vh = vecs.adjoint(engine)?;
    let vdv = vecs.compose(engine, &d)?.compose(engine, &vh)?;
    assert!(distance(&vdv, &h, engine)? < 1e-12);

    // A general square map: g V = V D, with complex V and D.
    let g = T::rand_with_seed(engine, &rt, [&v], [&v], 6)?;
    let Eig { d, v: vecs } = g.eig_full(engine, &[0], &[1])?;
    let gv = g.convert::<Complex64>(engine)?.compose(engine, &vecs)?;
    let vd = vecs.compose(engine, &d)?;
    assert!(
        gv.axpby(engine, 1.0.into(), &vd, (-1.0).into())?
            .norm(engine, 2.0)?
            < 1e-12
    );

    for spectrum in h.eigh_vals(engine, &[0], &[1], HermitianTol::DEFAULT)? {
        println!(
            "eigenvalues of a^dagger a in {:?}: {:?}",
            spectrum.sector, spectrum.values
        );
    }
    println!("factorize: assertions passed");
    Ok(())
}
