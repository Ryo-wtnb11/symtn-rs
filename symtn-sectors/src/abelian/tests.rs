use super::{u1_charge_from_zigzag_u32, u1_charge_to_zigzag_u32, u1_irrep, U1FusionRule, U1Irrep};
use crate::{
    CanonicalUnitFusionRule, CheckedFusionAlgebra, FusionAlgebraError, FusionRule,
    MultiplicityFreeFusionSymbols, PhysicalBasisError, PhysicalFusionBasis, SectorCodec, SectorId,
};
use crate::{FermionParityFusionRule, FermionParityIrrep, ZNFusionRule};

fn assert_canonical_unit<R>(rule: &R, sector: SectorId)
where
    R: CanonicalUnitFusionRule + MultiplicityFreeFusionSymbols<Scalar = f64>,
{
    let vacuum = rule.vacuum();
    let fused = rule.fusion_channels(sector, sector)[0];
    assert_eq!(rule.dual(vacuum), vacuum);
    assert_eq!(rule.fusion_channels(vacuum, sector).as_slice(), &[sector]);
    assert_eq!(rule.fusion_channels(sector, vacuum).as_slice(), &[sector]);
    assert_eq!(rule.nsymbol(vacuum, sector, sector), 1);
    assert_eq!(rule.nsymbol(sector, vacuum, sector), 1);
    assert_eq!(rule.nsymbol(vacuum, sector, vacuum), 0);
    assert_eq!(
        rule.f_symbol_scalar(vacuum, sector, sector, fused, sector, fused),
        1.0
    );
    assert_eq!(
        rule.f_symbol_scalar(sector, vacuum, sector, fused, sector, sector),
        1.0
    );
    assert_eq!(
        rule.f_symbol_scalar(sector, sector, vacuum, fused, fused, sector),
        1.0
    );
}

#[test]
fn abelian_providers_have_canonical_unit_channels_and_associators() {
    // What: certified abelian providers keep the vacuum as a unique,
    // self-dual identity with an exact unit F-symbol.
    assert_canonical_unit(&ZNFusionRule::new(2).unwrap(), SectorId::new(1));
    assert_canonical_unit(
        &FermionParityFusionRule::new(),
        FermionParityIrrep::ODD.into(),
    );
    assert_canonical_unit(&U1FusionRule, U1Irrep::new(-17).unwrap().into());
    let u1_boundary: SectorId = U1Irrep::new(i32::MAX).unwrap().into();
    let u1_vacuum = U1FusionRule.vacuum();
    assert_eq!(
        U1FusionRule
            .fusion_channels(u1_vacuum, u1_boundary)
            .as_slice(),
        &[u1_boundary]
    );
    assert_eq!(
        U1FusionRule
            .fusion_channels(u1_boundary, u1_vacuum)
            .as_slice(),
        &[u1_boundary]
    );
}

#[test]
fn u1_zigzag_encoding_is_unchanged_at_32_bit_extremes() {
    // What: rejecting one label does not change the packed zigzag layout.
    for (charge, encoded) in [
        (i32::MIN, u32::MAX),
        (-1, 1),
        (0, 0),
        (1, 2),
        (i32::MAX, u32::MAX - 1),
    ] {
        assert_eq!(u1_charge_to_zigzag_u32(charge), encoded);
        assert_eq!(u1_charge_from_zigzag_u32(encoded), charge);
        if let Ok(irrep) = U1Irrep::new(charge) {
            let sector = SectorId::from(irrep);
            assert_eq!(sector.id(), encoded as usize);
            assert_eq!(u1_irrep(sector), Some(irrep));
        }
    }
}

#[test]
fn u1_label_boundary_rejects_only_i32_min() {
    // What: i32::MIN has no label, while both adjacent representable
    // extremes encode, decode, and dualize normally.
    let invalid = SectorId::new(u32::MAX as usize);
    assert!(U1Irrep::new(i32::MIN).is_err());
    assert_eq!(u1_irrep(invalid), None);
    assert_eq!(
        U1FusionRule.decode_sector(invalid),
        Err(FusionAlgebraError::InvalidSector { sector: invalid })
    );

    for charge in [i32::MIN + 1, i32::MAX] {
        let irrep = U1Irrep::new(charge).unwrap();
        let sector = SectorId::from(irrep);
        assert_eq!(U1FusionRule.encode_sector(&irrep), Ok(sector));
        assert_eq!(u1_irrep(sector), Some(irrep));
        assert_eq!(
            U1FusionRule
                .try_dual_sector(sector)
                .and_then(|dual| U1FusionRule.try_dual_sector(dual)),
            Ok(sector)
        );
    }
}

#[test]
fn u1_physical_basis_is_the_checked_one_dimensional_embedding() {
    // What: U(1) exposes exactly one carrier state and one unit CGC for an
    // allowed charge sum, while invalid physical indices remain typed.
    let rule = U1FusionRule;
    let left: SectorId = U1Irrep::new(2).unwrap().into();
    let right: SectorId = U1Irrep::new(-1).unwrap().into();
    let coupled: SectorId = U1Irrep::new(1).unwrap().into();
    assert_eq!(rule.try_carrier_dimension(left), Ok(1));
    assert_eq!(
        rule.try_fusion_tensor_element(left, right, coupled, 0, 0, 0, 0),
        Ok(1.0)
    );
    assert_eq!(
        rule.try_fusion_tensor_element(left, right, coupled, 1, 0, 0, 0),
        Err(PhysicalBasisError::CarrierIndexOutOfBounds {
            sector: left,
            index: 1,
            dimension: 1,
        })
    );
    let absent: SectorId = U1Irrep::new(0).unwrap().into();
    assert_eq!(
        rule.try_fusion_tensor_element(left, right, absent, 0, 0, 0, 0),
        Err(PhysicalBasisError::FusionMultiplicityOutOfBounds {
            left,
            right,
            coupled: absent,
            multiplicity: 0,
            dimension: 0,
        })
    );
}

#[test]
fn u1_physical_coefficient_is_the_fusion_symbols_cgc() {
    // What: the one-dimensional U(1) coefficient comes from
    // fusion-symbols' group representations, after symtn's validation.
    use fusion_symbols::{category::GroupRepresentations, lie};
    let fs = |charge| lie::U1Irrep::new(charge).unwrap();
    for (left, right) in [
        (0, 0),
        (2, -1),
        (-7, 3),
        (i32::MAX, 0),
        (i32::MIN + 1, i32::MAX),
    ] {
        let coupled = left + right;
        let expected = lie::U1.cgc(&fs(left), &fs(right), &fs(coupled)).unwrap();
        assert_eq!(expected, 1.0);
        assert_eq!(
            U1FusionRule.try_fusion_tensor_element(
                U1Irrep::new(left).unwrap().into(),
                U1Irrep::new(right).unwrap().into(),
                U1Irrep::new(coupled).unwrap().into(),
                0,
                0,
                0,
                0,
            ),
            Ok(expected)
        );
    }
}
