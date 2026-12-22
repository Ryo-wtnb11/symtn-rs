use fusion_symbols::fermion::FermionParityIrrep;
use fusion_symbols::finite::ZNIrrep;
use fusion_symbols::lie::{CU1Irrep, GroupId, HalfInt, LieIrrep, U1Irrep};

use crate::{
    charge, CU1FusionRule, FermionParityFusionRule, FusionAlgebraError, IntoSector,
    LieGroupFusionRule, LieGroupFusionRuleError, MultiplicityFreeAdmissionMode, ProductFusionRule,
    ProductSector, U1FusionRule, ZNFusionRule,
};

fn u1(charge: i32) -> U1Irrep {
    U1Irrep::new(charge).unwrap()
}

fn rejected_label(error: FusionAlgebraError) -> String {
    match error {
        FusionAlgebraError::UnrepresentableSectorLabel { label, .. } => label,
        other => panic!("expected UnrepresentableSectorLabel, got {other:?}"),
    }
}

fn su2() -> LieGroupFusionRule<MultiplicityFreeAdmissionMode> {
    LieGroupFusionRule::multiplicity_free(GroupId::su(2).unwrap()).unwrap()
}

/// A typed label passes through unchanged.
#[test]
fn typed_label_is_identity() {
    assert_eq!(u1(-4).into_sector(&U1FusionRule), Ok(u1(-4)));
    let odd = FermionParityIrrep::ODD;
    assert_eq!(odd.into_sector(&FermionParityFusionRule), Ok(odd));
}

/// `charge(q)` is the U(1) charge; `i32::MIN` has no label and is named.
#[test]
fn u1_charge() {
    assert_eq!(charge(-3).into_sector(&U1FusionRule), Ok(u1(-3)));
    let error = charge(i32::MIN.into())
        .into_sector(&U1FusionRule)
        .unwrap_err();
    assert_eq!(rejected_label(error), "-2147483648");
}

/// A charge outside the `i32` range is no U(1) label.
#[test]
fn u1_charge_beyond_i32_rejected() {
    let error = charge(1 << 40).into_sector(&U1FusionRule).unwrap_err();
    assert_eq!(rejected_label(error), "1099511627776");
}

/// `charge(q)` is reduced modulo the rule's `N`. fusion-symbols rejects only a
/// zero modulus, which the rule excludes, so no charge is an error.
#[test]
fn zn_charge_reduced_by_rule_modulus() {
    let z3 = ZNFusionRule::new(3).unwrap();
    assert_eq!(charge(-1).into_sector(&z3), Ok(ZNIrrep::new(2, 3).unwrap()));
    assert_eq!(charge(7).into_sector(&z3), Ok(ZNIrrep::new(1, 3).unwrap()));
}

/// `(j, s)` is the CU(1) label; `s = 2` at charge zero is not one.
#[test]
fn cu1_pair() {
    let rule = CU1FusionRule;
    let half = HalfInt::from_doubled(1);
    assert_eq!(
        (half, 2).into_sector(&rule),
        Ok(CU1Irrep::new(half, 2).unwrap())
    );
    let error = (HalfInt::from_doubled(0), 2)
        .into_sector(&rule)
        .unwrap_err();
    assert!(rejected_label(error).contains(", 2)"));
}

/// A `HalfInt` is the spin of SU(2); SO(3) has no half-integer spin.
#[test]
fn lie_spin() {
    let rule = su2();
    let half = rule.category().irrep(&[1]).unwrap();
    assert_eq!(HalfInt::from_doubled(1).into_sector(&rule), Ok(half));
    let so3 = LieGroupFusionRule::multiplicity_free(GroupId::so(3).unwrap()).unwrap();
    let error = HalfInt::from_doubled(1).into_sector(&so3).unwrap_err();
    assert_eq!(rejected_label(error), "[1]");
}

/// An array is the Dynkin labels; a wrong length is rejected and named.
#[test]
fn lie_dynkin() {
    let rule = su2();
    let spin_one = rule.category().irrep(&[2]).unwrap();
    assert_eq!([2].into_sector(&rule), Ok(spin_one));
    let error = [1, 0].into_sector(&rule).unwrap_err();
    assert_eq!(rejected_label(error), "[1, 0]");
}

/// `(dynkin, charges)` for a group with a torus, in checked Generic mode,
/// whose error names the labels in its own vocabulary.
#[test]
fn lie_dynkin_with_charges() {
    let u2 = LieGroupFusionRule::generic(GroupId::u(2).unwrap()).unwrap();
    let fundamental = u2.category().irrep_with_charges(&[1], &[1]).unwrap();
    assert_eq!(([1], [1]).into_sector(&u2).unwrap(), fundamental);
    match ([1], [0]).into_sector(&u2) {
        Err(LieGroupFusionRuleError::UnrepresentableLabel { labels }) => {
            assert_eq!(labels, [1, 0]);
        }
        other => panic!("expected UnrepresentableLabel, got {other:?}"),
    }
}

/// A borrowed irrep is cloned; the conversion itself cannot fail (the
/// space entry's encode rejects a foreign irrep).
#[test]
fn lie_borrowed_irrep() {
    let rule = su2();
    let half: LieIrrep = rule.category().irrep(&[1]).unwrap();
    assert_eq!((&half).into_sector(&rule), Ok(half.clone()));
}

/// A pair converts each factor through its own rule, in order, and nests;
/// a factor's error is the product's.
#[test]
fn product_pair() {
    let u1_u1 = ProductFusionRule::new(U1FusionRule, U1FusionRule).unwrap();
    assert_eq!(
        (charge(1), charge(2)).into_sector(&u1_u1),
        Ok(ProductSector::new(u1(1), u1(2)))
    );

    let z2 = ZNFusionRule::new(2).unwrap();
    let inner = ProductFusionRule::new(U1FusionRule, z2).unwrap();
    let nested = ProductFusionRule::new(inner, U1FusionRule).unwrap();
    assert_eq!(
        ((charge(1), charge(3)), charge(-1)).into_sector(&nested),
        Ok(ProductSector::new(
            ProductSector::new(u1(1), ZNIrrep::new(1, 2).unwrap()),
            u1(-1)
        ))
    );

    let fermion_u1 = ProductFusionRule::new(FermionParityFusionRule, U1FusionRule).unwrap();
    let odd = FermionParityIrrep::ODD;
    assert_eq!(
        (odd, charge(1)).into_sector(&fermion_u1),
        Ok(ProductSector::new(odd, u1(1)))
    );
    let error = (odd, charge(i32::MIN.into()))
        .into_sector(&fermion_u1)
        .unwrap_err();
    assert_eq!(rejected_label(error), "-2147483648");
}
