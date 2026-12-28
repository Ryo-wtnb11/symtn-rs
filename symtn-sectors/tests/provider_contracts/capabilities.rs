//! Capability classification: styles, associator certificate, unit markers,
//! admission mode, and coefficient scalar.
//!
//! Already pinned elsewhere: table styles and the semion's uncertified
//! associator gauge (`tests/table_categories.rs`
//! `styles_follow_the_braiding_and_the_exact_fusion_table`); SU(3) styles
//! (`src/lie.rs` `su3_octet_self_fusion_has_dynkin_ordered_channels_and_multiplicities`).

use crate::su2::su2_rule;
use crate::tables::*;

use num_complex::Complex64;
use symtn_sectors::*;

use BraidingStyleKind::{Anyonic, Bosonic, Fermionic, NoBraiding};
use FusionStyleKind::{Simple, Unique};

fn styles<R: FusionRule>(rule: &R) -> (FusionStyleKind, BraidingStyleKind) {
    (rule.fusion_style(), rule.braiding_style())
}

#[test]
fn multiplicity_free_rule_styles() {
    let rep_s3 = table_by_uuid("37fa4e9c-97c6-11f1-8ce9-19309dfc597c");
    assert_eq!(styles(&ZN::new(2).unwrap()), (Unique, Bosonic));
    assert_eq!(styles(&ZN::new(7).unwrap()), (Unique, Bosonic));
    assert_eq!(styles(&FermionParity), (Unique, Fermionic));
    assert_eq!(styles(&U1), (Unique, Bosonic));
    assert_eq!(styles(&CU1), (Simple, Bosonic));
    assert_eq!(styles(&su2_rule()), (Simple, Bosonic));
    assert_eq!(styles(&table_fibonacci()), (Simple, Anyonic));
    assert_eq!(styles(&rep_s3), (Simple, NoBraiding));

    assert_eq!(
        styles(&symtn_sectors::Product::new(ZN::new(2).unwrap(), U1).unwrap()),
        (Unique, Bosonic)
    );
    assert_eq!(
        styles(&symtn_sectors::Product::new(FermionParity, su2_rule()).unwrap()),
        (Simple, Fermionic)
    );
    assert_eq!(
        styles(&symtn_sectors::Product::new(table_fibonacci(), FermionParity).unwrap()),
        (Simple, Anyonic)
    );
    assert_eq!(
        styles(&symtn_sectors::Product::new(rep_s3, ZN::new(2).unwrap()).unwrap()),
        (Simple, NoBraiding)
    );
    assert_eq!(
        styles(
            &symtn_sectors::Product::new(
                symtn_sectors::Product::new(U1, FermionParity).unwrap(),
                ZN::new(2).unwrap()
            )
            .unwrap()
        ),
        (Unique, Fermionic)
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn lie_group_reports_generic_bosonic_for_every_rank_including_two() {
    for n in [2, 3, 4] {
        let rule = Lie::generic(fusion_symbols::lie::GroupId::su(n).unwrap()).unwrap();
        assert_eq!(rule.fusion_style(), FusionStyleKind::Generic, "SU({n})");
        assert_eq!(rule.braiding_style(), Bosonic, "SU({n})");
        assert_eq!(rule.vacuum(), SectorId::new(0));
    }
}

/// Multiplicity-free admission reports fusion-symbols' own style.
#[test]
fn multiplicity_free_lie_rule_styles() {
    use fusion_symbols::lie::GroupId;
    let mf = |group| Lie::multiplicity_free(group).unwrap();
    assert_eq!(styles(&mf(GroupId::su(2).unwrap())), (Simple, Bosonic));
    assert_eq!(styles(&mf(GroupId::so(3).unwrap())), (Simple, Bosonic));
    assert_eq!(styles(&mf(GroupId::u(1).unwrap())), (Unique, Bosonic));
    assert_eq!(styles(&mf(GroupId::torus(2).unwrap())), (Unique, Bosonic));
    assert_eq!(styles(&mf(GroupId::u(2).unwrap())), (Simple, Bosonic));
    assert_eq!(styles(&mf(GroupId::spin(4).unwrap())), (Simple, Bosonic));
}

/// A group whose fusion has multiplicity has no multiplicity-free rule.
#[cfg(feature = "cgc-gen")]
#[test]
fn multiplicity_free_lie_rule_refuses_generic_fusion() {
    use fusion_symbols::{category::FusionStyle, lie::GroupId};
    for group in [GroupId::su(3).unwrap(), GroupId::so(5).unwrap()] {
        assert!(matches!(
            Lie::multiplicity_free(group.clone()),
            Err(LieRuleError::IncompatibleFusionStyle {
                actual: FusionStyle::Generic
            })
        ));
        assert!(Lie::generic(group).is_ok());
    }
}

/// Each constructor fixes the admission mode without a turbofish, and
/// `Product::new` takes the default codec.
#[test]
fn constructors_fix_mode() {
    use std::any::TypeId;
    fn mode<R: TypedSectorAdmission>(_: &R) -> TypeId {
        TypeId::of::<R::Mode>()
    }
    let su2 = GroupId::su(2).unwrap();
    let mf = Lie::multiplicity_free(su2.clone()).unwrap();
    let generic = Lie::generic(su2).unwrap();
    let product = Product::new(FermionParity, U1).unwrap();
    let _: &Product<_, _, TensorKitProductCodec> = &product;
    assert_eq!(mode(&mf), TypeId::of::<MultiplicityFreeFusion>());
    assert_eq!(mode(&generic), TypeId::of::<GenericFusion>());
    assert_eq!(mode(&product), TypeId::of::<MultiplicityFreeFusion>());
}

#[test]
fn trivial_associator_gauge_is_certified_only_by_the_abelian_group_rules() {
    assert!(ZN::new(2).unwrap().has_trivial_associator_gauge());
    assert!(ZN::new(7).unwrap().has_trivial_associator_gauge());
    assert!(FermionParity.has_trivial_associator_gauge());
    assert!(U1.has_trivial_associator_gauge());
    assert!(!CU1.has_trivial_associator_gauge());
    assert!(!su2_rule().has_trivial_associator_gauge());
    assert!(!table_fibonacci().has_trivial_associator_gauge());
    // Products: conjunction of the factors.
    assert!(symtn_sectors::Product::new(ZN::new(2).unwrap(), U1)
        .unwrap()
        .has_trivial_associator_gauge());
    assert!(
        !symtn_sectors::Product::new(ZN::new(2).unwrap(), su2_rule())
            .unwrap()
            .has_trivial_associator_gauge()
    );
    assert!(!symtn_sectors::Product::new(CU1, U1)
        .unwrap()
        .has_trivial_associator_gauge());
}

fn canonical_unit<R: CanonicalUnitFusionRule>(_: &R) {}
fn multiplicity_free<R: MultiplicityFreeRigidSymbols>(_: &R) {}
fn mf_admission<R: TypedSectorAdmission<Mode = MultiplicityFreeFusion>>(_: &R) {}
fn scalar<S, R: MultiplicityFreeFusionSymbols<Scalar = S>>(_: &R) {}
fn physical<R: PhysicalFusionBasis>(_: &R) {}

/// Compile-time capability matrix of the multiplicity-free providers.
#[test]
fn multiplicity_free_providers_carry_their_markers() {
    macro_rules! mf {
        ($scalar:ty: $($rule:expr),+ $(,)?) => {$(
            let rule = $rule;
            canonical_unit(&rule);
            multiplicity_free(&rule);
            mf_admission(&rule);
            scalar::<$scalar, _>(&rule);
        )+};
    }
    mf!(f64:
        ZN::new(2).unwrap(),
        ZN::new(3).unwrap(),
        FermionParity,
        U1,
        CU1,
        su2_rule(),
        symtn_sectors::Product::new(U1, Lie::multiplicity_free(fusion_symbols::lie::GroupId::u(2).unwrap()).unwrap()).unwrap(),
        symtn_sectors::Product::new(ZN::new(2).unwrap(), su2_rule()).unwrap(),
        symtn_sectors::Product::new(symtn_sectors::Product::new(U1, ZN::new(2).unwrap()).unwrap(), su2_rule()).unwrap(),
    );
    mf!(Complex64:
        table_fibonacci(),
        symtn_sectors::Product::new(table_fibonacci(), ZN::new(2).unwrap()).unwrap(),
        symtn_sectors::Product::new(ZN::new(2).unwrap(), table_ising()).unwrap(),
    );
    physical(&U1);
    physical(&su2_rule());
}

#[cfg(feature = "cgc-gen")]
#[test]
fn lie_group_carries_the_checked_generic_markers_for_every_rank() {
    fn checked_canonical_unit<R: CheckedCanonicalUnitFusionRule>(_: &R) {}
    fn generic_admission<R: TypedSectorAdmission<Mode = GenericFusion>>(_: &R) {}
    fn checked_pivotal<R: CheckedGenericPivotal + CheckedGenericRigidSymbols<Scalar = f64>>(_: &R) {
    }
    for n in [2, 3] {
        let rule = Lie::generic(fusion_symbols::lie::GroupId::su(n).unwrap()).unwrap();
        checked_canonical_unit(&rule);
        generic_admission(&rule);
        checked_pivotal(&rule);
    }
}
