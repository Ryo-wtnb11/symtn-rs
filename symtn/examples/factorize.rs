//! Factorizations of a map `V (x) V <- V`, each checked by reconstruction:
//! `qr_compact`, `lq_compact`, `svd_compact`, `left_polar`, `left_null`,
//! then `eigh_full` of a Hermitian map and `eig_full` of a general one.
//!
//! Run with `cargo run -p symtn --example factorize`.

use symtn::sector::{charge, U1};
use symtn::{
    Complex64, CpuEngine, Eig, Eigh, Error, GradedSpace, HermitianTol, LeftPolar, Lq, Qr, TensorMap,
};

type T = TensorMap<U1, f64>;

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    let a = T::rand_with_seed(engine, [&v, &v], [&v], 5)?;
    let (rows, cols): (&[usize], &[usize]) = (&[0, 1], &[2]);

    // Each result is a struct with named fields. A pattern such as `Qr { q, r }`
    // unpacks them; `svd` below is kept whole and read as `svd.u`.
    let Qr { q, r } = a.qr_compact(engine, rows, cols)?;
    assert!(q.compose(engine, &r)?.sub(engine, &a)?.norm(engine)? < 1e-12);
    let Lq { l, q } = a.lq_compact(engine, rows, cols)?;
    assert!(l.compose(engine, &q)?.sub(engine, &a)?.norm(engine)? < 1e-12);
    let svd = a.svd_compact(engine, rows, cols)?;
    let usv = svd.u.compose(engine, &svd.s)?.compose(engine, &svd.vh)?;
    assert!(usv.sub(engine, &a)?.norm(engine)? < 1e-12);
    let LeftPolar { w, p } = a.left_polar(engine, rows, cols)?;
    assert!(w.compose(engine, &p)?.sub(engine, &a)?.norm(engine)? < 1e-12);

    // The left null space spans what `a`'s image misses: N^dagger a = 0.
    let n = a.left_null(engine, rows, cols)?;
    assert!(n.adjoint(engine)?.compose(engine, &a)?.norm(engine)? < 1e-12);
    assert_eq!(n.domain()[0].dim()? + a.domain()[0].dim()?, 9.0); // dim (V (x) V)

    // h = a^dagger a is Hermitian: h = V D V^dagger.
    let h = a.adjoint(engine)?.compose(engine, &a)?;
    let Eigh { d, v: vecs } = h.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    let vh = vecs.adjoint(engine)?;
    let vdv = vecs.compose(engine, &d)?.compose(engine, &vh)?;
    assert!(vdv.sub(engine, &h)?.norm(engine)? < 1e-12);

    // A general square map: g V = V D, with complex V and D.
    let g = T::rand_with_seed(engine, [&v], [&v], 6)?;
    let Eig { d, v: vecs } = g.eig_full(engine, &[0], &[1])?;
    let gv = g.convert::<Complex64>(engine)?.compose(engine, &vecs)?;
    let vd = vecs.compose(engine, &d)?;
    let residual = gv.sub(engine, &vd)?;
    assert!(residual.norm(engine)? < 1e-12);

    for spectrum in h.eigh_vals(engine, &[0], &[1], HermitianTol::DEFAULT)? {
        println!(
            "eigenvalues of a^dagger a in {:?}: {:?}",
            spectrum.sector, spectrum.values
        );
    }
    println!("factorize: assertions passed");
    Ok(())
}
