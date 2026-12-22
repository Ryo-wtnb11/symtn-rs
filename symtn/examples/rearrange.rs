//! Rearrange legs: `permute`, planar `transpose` and `repartition`,
//! `adjoint` and `flip` on U(1), then the fermionic signs of `permute`,
//! `braid` and `twist` on odd-parity legs.
//!
//! Run with `cargo run -p symtn --example rearrange`.

use std::sync::Arc;
use symtn::sector::{FermionParityFusionRule, FermionParityIrrep, U1FusionRule, U1Irrep};
use symtn::typed::{CpuEngine, Direction, Error, GradedSpace, Runtime, TensorMap};

type T = TensorMap<U1FusionRule, f64>;

fn distance(a: &T, b: &T, engine: &mut CpuEngine) -> Result<f64, Error> {
    a.axpby(engine, 1.0, b, -1.0)?.norm(engine, 2.0)
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    let t = T::rand_with_seed(engine, &rt, [&v, &v], [&v], 3)?; // V (x) V <- V

    let swapped = t.permute(engine, &[1, 0], &[2])?;
    assert!(distance(&swapped.permute(engine, &[1, 0], &[2])?, &t, engine)? < 1e-12);

    // Planar moves bend legs across the boundary, which dualizes them.
    let rotated = t.transpose(engine, &[2], &[1, 0])?; // TensorKit `transpose(t)`
    assert_eq!(rotated.codomain(), [v.dual()?]);
    assert!(distance(&rotated.transpose(engine, &[2, 1], &[0])?, &t, engine)? < 1e-12);
    let state = t.repartition(engine, 3)?; // V (x) V (x) V* <- ()
    assert_eq!(state.codomain()[2], v.dual()?);
    assert!(distance(&state.repartition(engine, 2)?, &t, engine)? < 1e-12);

    let dagger = t.adjoint(engine)?; // V <- V (x) V
    assert_eq!((dagger.codomain_rank(), dagger.domain_rank()), (1, 2));
    assert!(distance(&dagger.adjoint(engine)?, &t, engine)? < 1e-12);

    let flipped = t.flip(engine, &[0], Direction::Forward)?;
    assert!(flipped.codomain()[0].is_dual());
    let unflipped = flipped.flip(engine, &[0], Direction::Inverse)?;
    assert!(distance(&unflipped, &t, engine)? < 1e-12);

    // Two odd fermions: exchanging them, or twisting one, gives a minus sign.
    let odd = FermionParityIrrep::ODD;
    let f = GradedSpace::try_new(Arc::new(FermionParityFusionRule::new()), [(odd, 1)])?;
    let pair = TensorMap::<_, f64>::from_subblock_fn(engine, &rt, [&f, &f], [], |_, _| 1.0)?;
    let permuted = pair.permute(engine, &[1, 0], &[])?;
    let braided = pair.braid(engine, &[1, 0], &[], &[0, 1])?;
    let twisted = pair.twist(engine, &[0], Direction::Forward)?;
    for result in [permuted, braided, twisted] {
        assert_eq!(result.dense_data()?, [-1.0]);
    }
    println!("rearrange: assertions passed");
    Ok(())
}
