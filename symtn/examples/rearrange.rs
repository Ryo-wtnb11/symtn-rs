//! Rearrange legs: `permute`, planar `transpose` and `repartition`,
//! `adjoint` and `flip` on U(1), then the fermionic signs of `permute`,
//! `braid` and `twist` on odd-parity legs.
//!
//! Run with `cargo run -p symtn --example rearrange`.

use symtn::sector::{charge, FermionParity, FermionParityIrrep, U1};
use symtn::{CpuEngine, Direction, Error, GradedSpace, TensorMap};

type T = TensorMap<U1, f64>;

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    let t = T::rand_with_seed(engine, [&v, &v], [&v], 3)?; // V (x) V <- V

    let swapped = t.permute(engine, &[1, 0], &[2])?;
    let back = swapped.permute(engine, &[1, 0], &[2])?;
    assert!(back.sub(engine, &t)?.norm(engine)? < 1e-12);

    // Planar moves bend legs across the boundary, which dualizes them.
    let rotated = t.transpose(engine, &[2], &[1, 0])?; // TensorKit `transpose(t)`
    assert_eq!(rotated.codomain(), [v.dual()?]);
    let back = rotated.transpose(engine, &[2, 1], &[0])?;
    assert!(back.sub(engine, &t)?.norm(engine)? < 1e-12);
    let state = t.repartition(engine, 3)?; // V (x) V (x) V* <- ()
    assert_eq!(state.codomain()[2], v.dual()?);
    let back = state.repartition(engine, 2)?;
    assert!(back.sub(engine, &t)?.norm(engine)? < 1e-12);

    let dagger = t.adjoint(engine)?; // V <- V (x) V
    assert_eq!((dagger.codomain_rank(), dagger.domain_rank()), (1, 2));
    assert!(dagger.adjoint(engine)?.sub(engine, &t)?.norm(engine)? < 1e-12);

    let flipped = t.flip(engine, &[0], Direction::Forward)?;
    assert!(flipped.codomain()[0].is_dual());
    let unflipped = flipped.flip(engine, &[0], Direction::Inverse)?;
    assert!(unflipped.sub(engine, &t)?.norm(engine)? < 1e-12);

    // Two odd fermions: exchanging them, or twisting one, gives a minus sign.
    let f = GradedSpace::new(FermionParity, [(FermionParityIrrep::ODD, 1)])?;
    let pair = TensorMap::<_, f64>::from_subblock_fn(engine, [&f, &f], [], |_, _| 1.0)?;
    let permuted = pair.permute(engine, &[1, 0], &[])?;
    let braided = pair.braid(engine, &[1, 0], &[], &[0, 1])?;
    let twisted = pair.twist(engine, &[0], Direction::Forward)?;
    for result in [permuted, braided, twisted] {
        assert_eq!(result.dense_data()?, [-1.0]);
    }
    println!("rearrange: assertions passed");
    Ok(())
}
