//! Graded spaces under each built-in symmetry: none (`ℂ^n`), U(1), Z_3,
//! fermion parity, SU(2), CU(1) and a product, with `dual`, `fuse`, `oplus`, `unitspace`,
//! `dim`, `degeneracy` and `sectors`.
//!
//! Run with `cargo run -p symtn --example spaces`.

use std::sync::Arc;
use symtn::sector::{
    CU1FusionRule, CU1Irrep, FermionParityFusionRule, FermionParityIrrep, GroupId, HalfInt,
    LieGroupFusionRule, MultiplicityFreeAdmissionMode, ProductFusionRule, ProductSector,
    TrivialFusionRule, TrivialIrrep, U1FusionRule, U1Irrep, ZNFusionRule, ZNIrrep,
};
use symtn::typed::GradedSpace;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // No symmetry: TensorKit's ℂ^3, one sector of degeneracy 3.
    let c3 = GradedSpace::try_new(Arc::new(TrivialFusionRule::new()), [(TrivialIrrep, 3)])?;
    assert_eq!(c3.dim()?, 3.0);
    assert_ne!(c3.dual()?, c3); // ℂ^3 and its dual are distinct, as in TensorKit
    assert_eq!(c3.fuse(&c3)?.degeneracy(&TrivialIrrep)?, 9);

    // U(1): charge 0 twice, charge 1 once.
    let q = |c| U1Irrep::new(c).unwrap();
    let v = GradedSpace::try_new(Arc::new(U1FusionRule), [(q(0), 2), (q(1), 1)])?;
    assert_eq!(v.dim()?, 3.0);
    assert_eq!(v.dual()?.degeneracy(&q(-1))?, 1);
    assert_eq!(v.fuse(&v)?.degeneracy(&q(1))?, 4); // 0 x 1 and 1 x 0
    assert_eq!(v.oplus(&v)?.degeneracy(&q(0))?, 4);
    assert_eq!(v.unitspace()?.sectors()?, [q(0)]);

    // Z_3: the dual of charge 1 is charge 2.
    let z3 = GradedSpace::try_new(Arc::new(ZNFusionRule::new(3)?), [(ZNIrrep::new(1, 3)?, 1)])?;
    assert_eq!(z3.dual()?.sectors()?, [ZNIrrep::new(2, 3)?]);

    // Fermion parity: odd x odd is even.
    let odd = FermionParityIrrep::ODD;
    let f = GradedSpace::try_new(Arc::new(FermionParityFusionRule::new()), [(odd, 1)])?;
    assert_eq!(f.fuse(&f)?.sectors()?, [FermionParityIrrep::EVEN]);

    // SU(2): spin 0 plus spin 1/2 has dimension 1 + 2.
    let su2 = Arc::new(LieGroupFusionRule::<MultiplicityFreeAdmissionMode>::new(
        GroupId::su(2)?,
    )?);
    let (j0, j_half) = (su2.category().irrep(&[0])?, su2.category().irrep(&[1])?);
    let spin = GradedSpace::try_new(Arc::clone(&su2), [(j0.clone(), 1), (j_half, 1)])?;
    assert_eq!(spin.dim()?, 3.0);
    assert_eq!(spin.fuse(&spin)?.degeneracy(&j0)?, 2); // 0 x 0 and 1/2 x 1/2

    // CU(1): a nonzero charge is a two-dimensional irrep.
    let half = CU1Irrep::new(HalfInt::new(1, 2)?, 2)?;
    let cu1 = GradedSpace::try_new(Arc::new(CU1FusionRule::new()), [(half, 1)])?;
    assert_eq!(cu1.dim()?, 2.0);

    // fZ2 x U(1): a product rule is a rule, labelled by `ProductSector`.
    let rule = ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule)?;
    let electron = ProductSector::new(odd, q(1));
    let p = GradedSpace::try_new(Arc::new(rule), [(electron, 1)])?;
    assert_eq!(
        p.fuse(&p)?.sectors()?,
        [ProductSector::new(FermionParityIrrep::EVEN, q(2))]
    );

    println!("U(1) sectors {:?}, dim {}", v.sectors()?, v.dim()?);
    println!("SU(2) sectors {:?}, dim {}", spin.sectors()?, spin.dim()?);
    println!("spaces: assertions passed");
    Ok(())
}
