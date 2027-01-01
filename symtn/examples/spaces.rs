//! Graded spaces under each built-in symmetry: none (`ℂ^n`), U(1), Z_3,
//! fermion parity, SU(2), CU(1), a product and Fibonacci anyons, with `dual`,
//! `fuse`, `oplus`, `unitspace`, `dim`, `degeneracy` and `sectors`.
//!
//! Run with `cargo run -p symtn --example spaces`.

use symtn::sector::{
    charge, spin, CategoryRule, EnumeratedCodec, FermionParity, FermionParityIrrep, Lie,
    MultiplicityFreeFusion, Product, SectorCodec, SectorId, TableCategory, Trivial, TrivialIrrep,
    CU1, U1, ZN,
};
use symtn::{Error, GradedSpace};

fn main() -> Result<(), Error> {
    // No symmetry: TensorKit's ℂ^3, one sector of degeneracy 3.
    let c3 = GradedSpace::new(Trivial, 3)?;
    assert_eq!(c3.dim()?, 3.0);
    assert_ne!(c3.dual()?, c3); // ℂ^3 and its dual are distinct, as in TensorKit
    assert_eq!(c3.fuse(&c3)?.degeneracy(TrivialIrrep)?, 9);

    // U(1): charge 0 twice, charge 1 once. TensorKit's U1Space(0 => 2, 1 => 1).
    let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    assert_eq!(v.dim()?, 3.0);
    assert_eq!(v.dual()?.degeneracy(charge(-1))?, 1);
    assert_eq!(v.fuse(&v)?.degeneracy(charge(1))?, 4); // 0 x 1 and 1 x 0
    assert_eq!(v.oplus(&v)?.degeneracy(charge(0))?, 4);
    assert_eq!(v.unitspace()?.degeneracy(charge(0))?, 1);

    // Z_3: the dual of charge 1 is charge 2.
    let z3 = GradedSpace::new(ZN::new(3)?, [(charge(1), 1)])?;
    assert_eq!(z3.dual()?.degeneracy(charge(2))?, 1);

    // Fermion parity: odd x odd is even.
    let f = GradedSpace::new(FermionParity, [(FermionParityIrrep::ODD, 1)])?;
    assert_eq!(f.fuse(&f)?.sectors()?, [FermionParityIrrep::EVEN]);

    // SU(2): spin 0 plus spin 1/2 has dimension 1 + 2.
    let s = GradedSpace::new(Lie::su2(), [(spin(0), 1), (spin(1) / 2, 1)])?;
    assert_eq!(s.dim()?, 3.0);
    assert_eq!(s.fuse(&s)?.degeneracy(spin(0))?, 2); // 0 x 0 and 1/2 x 1/2

    // CU(1): a nonzero charge is a two-dimensional irrep.
    let cu1 = GradedSpace::new(CU1, [((spin(1) / 2, 2), 1)])?;
    assert_eq!(cu1.dim()?, 2.0);

    // fZ2 x U(1): a product rule is a rule; its labels are pairs.
    let rule = Product::new(FermionParity, U1)?;
    let p = GradedSpace::new(rule, [((FermionParityIrrep::ODD, charge(1)), 1)])?;
    let pp = p.fuse(&p)?;
    assert_eq!(pp.degeneracy((FermionParityIrrep::EVEN, charge(2)))?, 1);

    // Fibonacci anyons: a category from a table becomes a rule through
    // `CategoryRule`. Ids number its objects: 0 is the unit, 1 is tau.
    let codec = EnumeratedCodec::<MultiplicityFreeFusion>::new();
    let fib = CategoryRule::try_new(TableCategory::fibonacci(), codec)?;
    let tau = fib.decode_sector(SectorId::new(1))?;
    let t = GradedSpace::new(fib, [(tau, 1)])?;
    assert!((t.dim()? - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-12); // golden ratio
    assert_eq!(t.fuse(&t)?.sectors()?.len(), 2); // tau x tau = 1 + tau

    println!("U(1) sectors {:?}, dim {}", v.sectors()?, v.dim()?);
    println!("SU(2) sectors {:?}, dim {}", s.sectors()?, s.dim()?);
    println!("spaces: assertions passed");
    Ok(())
}
