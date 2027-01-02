use fusion_symbols::fermion::FermionParityIrrep;
use fusion_symbols::finite::ZNIrrep;
use fusion_symbols::lie::{spin, CU1Irrep, GroupId, LieIrrep, U1Irrep};

use crate::{
    charge, object, Anyon, FermionParity, FusionAlgebraError, FusionCategory, IntoSector, Lie,
    LieRuleError, MultiplicityFreeFusion, Product, ProductSector, SectorId, CU1, U1, ZN,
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

fn su2() -> Lie<MultiplicityFreeFusion> {
    Lie::multiplicity_free(GroupId::su(2).unwrap()).unwrap()
}

/// A typed label passes through unchanged.
#[test]
fn typed_label_is_identity() {
    assert_eq!(u1(-4).into_sector(&U1), Ok(u1(-4)));
    let odd = FermionParityIrrep::ODD;
    assert_eq!(odd.into_sector(&FermionParity), Ok(odd));
}

/// `charge(q)` is the U(1) charge; `i32::MIN` has no label and is named.
#[test]
fn u1_charge() {
    assert_eq!(charge(-3).into_sector(&U1), Ok(u1(-3)));
    let error = charge(i32::MIN.into()).into_sector(&U1).unwrap_err();
    assert_eq!(rejected_label(error), "-2147483648");
}

/// A charge outside the `i32` range is no U(1) label.
#[test]
fn u1_charge_beyond_i32_rejected() {
    let error = charge(1 << 40).into_sector(&U1).unwrap_err();
    assert_eq!(rejected_label(error), "1099511627776");
}

/// `charge(q)` is reduced modulo the rule's `N`. fusion-symbols rejects only a
/// zero modulus, which the rule excludes, so no charge is an error.
#[test]
fn zn_charge_reduced_by_rule_modulus() {
    let z3 = ZN::new(3).unwrap();
    assert_eq!(charge(-1).into_sector(&z3), Ok(ZNIrrep::new(2, 3).unwrap()));
    assert_eq!(charge(7).into_sector(&z3), Ok(ZNIrrep::new(1, 3).unwrap()));
}

/// `(j, s)` is the CU(1) label; `s = 2` at charge zero is not one.
#[test]
fn cu1_pair() {
    let rule = CU1;
    assert_eq!(
        (spin(1) / 2, 2).into_sector(&rule),
        Ok(CU1Irrep::new(spin(1) / 2, 2).unwrap())
    );
    let error = (spin(0), 2).into_sector(&rule).unwrap_err();
    assert!(rejected_label(error).contains(", 2)"));
}

/// A `HalfInt` is the spin of SU(2); SO(3) has no half-integer spin.
#[test]
fn lie_spin() {
    let rule = su2();
    let half = rule.category().irrep(&[1]).unwrap();
    assert_eq!((spin(1) / 2).into_sector(&rule), Ok(half));
    let so3 = Lie::multiplicity_free(GroupId::so(3).unwrap()).unwrap();
    let error = (spin(1) / 2).into_sector(&so3).unwrap_err();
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
    let u2 = Lie::generic(GroupId::u(2).unwrap()).unwrap();
    let fundamental = u2.category().irrep_with_charges(&[1], &[1]).unwrap();
    assert_eq!(([1], [1]).into_sector(&u2).unwrap(), fundamental);
    match ([1], [0]).into_sector(&u2) {
        Err(LieRuleError::UnrepresentableLabel { labels }) => {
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
    let u1_u1 = Product::new(U1, U1).unwrap();
    assert_eq!(
        (charge(1), charge(2)).into_sector(&u1_u1),
        Ok(ProductSector::new(u1(1), u1(2)))
    );

    let z2 = ZN::new(2).unwrap();
    let inner = Product::new(U1, z2).unwrap();
    let nested = Product::new(inner, U1).unwrap();
    assert_eq!(
        ((charge(1), charge(3)), charge(-1)).into_sector(&nested),
        Ok(ProductSector::new(
            ProductSector::new(u1(1), ZNIrrep::new(1, 2).unwrap()),
            u1(-1)
        ))
    );

    let fermion_u1 = Product::new(FermionParity, U1).unwrap();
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

/// `object(i)` is the table's `i`-th object, `0` the unit: Ising lists the
/// fermion `ψ` (dimension 1) before `σ` (dimension √2).
#[test]
fn anyon_object() {
    let dims = |rule: &Anyon, count: usize| -> Vec<f64> {
        (0..count)
            .map(|index| {
                let label = object(index).into_sector(rule).unwrap();
                rule.category().dim(&label)
            })
            .collect()
    };
    let golden = (1.0 + 5f64.sqrt()) / 2.0;
    for (got, want) in [
        (dims(&Anyon::fibonacci(), 2), vec![1.0, golden]),
        (dims(&Anyon::ising(), 3), vec![1.0, 1.0, 2f64.sqrt()]),
    ] {
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(&want) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
    }
}

/// An index past the last object of the rule's own table is rejected.
#[test]
fn anyon_object_out_of_range_rejected() {
    for (rule, index) in [
        (Anyon::fibonacci(), 2),
        (Anyon::ising(), 3),
        (Anyon::ising(), usize::MAX),
    ] {
        assert_eq!(
            object(index).into_sector(&rule),
            Err(FusionAlgebraError::InvalidSector {
                sector: SectorId::new(index)
            })
        );
    }
}
