//! Construct tensors (`zeros`, `rand_with_seed`, `from_subblock_fn`,
//! `isomorphism`, `isometry`), read their blocks and fusion trees, convert the
//! scalar type, and expand a tensor without symmetry and the SU(2) Heisenberg
//! operator into the physical dense basis.
//!
//! Run with `cargo run -p symtn --example tensors`.

use symtn::sector::{charge, spin, IntoSector, Lie, Trivial, U1};
use symtn::{Complex64, CpuEngine, Error, GradedSpace, TensorMap};

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;

    let zero = TensorMap::<_, f64>::zeros(engine, [&v], [&v])?;
    assert_eq!(zero.norm(engine)?, 0.0);
    let a = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v], 7)?;
    let b = TensorMap::<_, f64>::rand_with_seed(engine, [&v, &v], [&v], 7)?;
    assert_eq!(a.dense_data()?, b.dense_data()?); // same seed, same values

    // `from_subblock_fn` fills each reduced block from its fusion trees and
    // entry indices: here entry (i, j) is 10 i + j. Blocks are column-major.
    let t = TensorMap::<_, f64>::from_subblock_fn(engine, [&v], [&v], |_, ij| {
        (10 * ij[0] + ij[1]) as f64
    })?;
    assert_eq!(t.dense_data()?, [0.0, 10.0, 1.0, 11.0, 0.0]);
    for (sector, block) in t.blocks()? {
        println!("{sector:?}: {} x {} block", block.rows(), block.cols());
    }
    // One subblock per fusion-tree pair, each labelled by its trees.
    assert_eq!(a.subblocks()?.len(), a.subblock_count());
    for (trees, view) in a.subblocks()? {
        assert!(v.sectors()?.contains(trees.coupled()));
        assert_eq!(view.shape().len(), 3);
    }

    // An isometry W <- V into a larger space satisfies W^dagger W = 1.
    let big = v.oplus(&v)?;
    let w = TensorMap::<_, f64>::isometry(engine, [&big], [&v])?;
    let id = TensorMap::<_, f64>::isomorphism(engine, [&v], [&v])?;
    let wdw = w.adjoint(engine)?.compose(engine, &w)?;
    assert!(wdw.sub(engine, &id)?.norm(engine)? < 1e-12);

    let complex = a.convert::<Complex64>(engine)?;
    assert!((complex.norm(engine)? - a.norm(engine)?).abs() < 1e-12);

    // No symmetry: the physical array of a ℂ^2 <- ℂ^3 map is its one block.
    let c = |n: usize| GradedSpace::new(Trivial, n);
    let m = TensorMap::<_, f64>::from_subblock_fn(engine, [&c(2)?], [&c(3)?], |_, ij| {
        (10 * ij[0] + ij[1]) as f64
    })?;
    let dense = m.to_physical_dense(engine)?;
    assert_eq!(dense.shape, [2, 3]);
    assert_eq!(dense.data, [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]); // column-major
    assert_eq!(
        m.project_physical_dense(engine, &dense)?.dense_data()?,
        m.dense_data()?
    );

    // SU(2): the Heisenberg coupling S1.S2 of two spins 1/2 has one number per
    // total spin S, (S(S+1) - 3/2) / 2: -3/4 on the singlet, 1/4 on the triplet.
    let su2 = Lie::su2();
    let singlet = spin(0).into_sector(&su2)?;
    let half = GradedSpace::new(su2, [(spin(1) / 2, 1)])?;
    let pair = [&half, &half];
    let h = TensorMap::<_, f64>::from_subblock_fn(engine, pair, pair, |trees, _| {
        if *trees.coupled() == singlet {
            -0.75
        } else {
            0.25
        }
    })?;
    assert_eq!(h.block(spin(1))?.get(0, 0), Some(0.25));

    // In the basis uu, du, ud, dd it is the matrix Sz Sz + (S+ S- + S- S+) / 2,
    // the same for either order of the two sites.
    let dense = h.to_physical_dense(engine)?;
    assert_eq!(dense.shape, [2, 2, 2, 2]);
    #[rustfmt::skip]
    let by_hand = [
        0.25,  0.0,   0.0,  0.0,
        0.0,  -0.25,  0.5,  0.0,
        0.0,   0.5,  -0.25, 0.0,
        0.0,   0.0,   0.0,  0.25,
    ];
    for (got, want) in dense.data.iter().zip(by_hand) {
        assert!((got - want).abs() < 1e-12);
    }
    let back = h.project_physical_dense(engine, &dense)?;
    assert!(back.sub(engine, &h)?.norm(engine)? < 1e-12);
    println!("tensors: assertions passed");
    Ok(())
}
