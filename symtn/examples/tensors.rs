//! Construct tensors (`zeros`, `rand_with_seed`, `from_subblock_fn`,
//! `isomorphism`, `isometry`), read their blocks and fusion trees, convert the
//! scalar type, and expand a tensor without symmetry and an SU(2) tensor into
//! the physical dense basis.
//!
//! Run with `cargo run -p symtn --example tensors`.

use std::sync::Arc;
use symtn::sector::{GroupId, LieGroupFusionRule, MultiplicityFreeAdmissionMode};
use symtn::sector::{TrivialFusionRule, TrivialIrrep, U1FusionRule, U1Irrep};
use symtn::typed::{Complex64, CpuEngine, GradedSpace, Runtime, TensorMap};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = &mut CpuEngine::serial();
    let rt = Runtime::new();
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;

    let zero = TensorMap::<_, f64>::zeros(engine, &rt, [&v], [&v])?;
    assert_eq!(zero.norm(engine, 2.0)?, 0.0);
    let a = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v, &v], [&v], 7)?;
    let b = TensorMap::<_, f64>::rand_with_seed(engine, &rt, [&v, &v], [&v], 7)?;
    assert_eq!(a.dense_data()?, b.dense_data()?); // same seed, same values

    // `from_subblock_fn` fills each reduced block from its fusion trees and
    // entry indices: here entry (i, j) is 10 i + j. Blocks are column-major.
    let t = TensorMap::<_, f64>::from_subblock_fn(engine, &rt, [&v], [&v], |_, ij| {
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
    let w = TensorMap::<_, f64>::isometry(engine, &rt, [&big], [&v])?;
    let id = TensorMap::<_, f64>::isomorphism(engine, &rt, [&v], [&v])?;
    let wdw = w.adjoint(engine)?.compose(engine, &w)?;
    assert!(wdw.axpby(engine, 1.0, &id, -1.0)?.norm(engine, 2.0)? < 1e-12);

    let complex = a.convert::<Complex64>(engine)?;
    assert!((complex.norm(engine, 2.0)? - a.norm(engine, 2.0)?).abs() < 1e-12);

    // No symmetry: the physical array of a ℂ^2 <- ℂ^3 map is its one block.
    let c = |n| GradedSpace::try_new(Arc::new(TrivialFusionRule::new()), [(TrivialIrrep, n)]);
    let m = TensorMap::<_, f64>::from_subblock_fn(engine, &rt, [&c(2)?], [&c(3)?], |_, ij| {
        (10 * ij[0] + ij[1]) as f64
    })?;
    let dense = m.to_physical_dense(engine)?;
    assert_eq!(dense.shape, [2, 3]);
    assert_eq!(dense.data, [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]); // column-major
    assert_eq!(
        m.project_physical_dense(engine, &dense)?.dense_data()?,
        m.dense_data()?
    );

    // SU(2): the identity on spin 1/2 expands to the 2 x 2 identity and back.
    let su2 = LieGroupFusionRule::<MultiplicityFreeAdmissionMode>::new(GroupId::su(2)?)?;
    let half = su2.category().irrep(&[1])?;
    let s = GradedSpace::try_new(Arc::new(su2), [(half, 1)])?;
    let one = TensorMap::<_, f64>::isomorphism(engine, &rt, [&s], [&s])?;
    let dense = one.to_physical_dense(engine)?;
    assert_eq!(dense.shape, [2, 2]);
    assert_eq!(dense.data, [1.0, 0.0, 0.0, 1.0]);
    let back = one.project_physical_dense(engine, &dense)?;
    assert!(back.axpby(engine, 1.0, &one, -1.0)?.norm(engine, 2.0)? < 1e-12);
    println!("tensors: assertions passed");
    Ok(())
}
