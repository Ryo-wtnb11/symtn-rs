use fusion_symbols::finite::ZNIrrep;

use super::ZNFusionRule;
use crate::{
    CheckedFusionAlgebra, FusionAlgebraError, FusionRule, MultiplicityFreeFusionSymbols,
    SectorCodec, SectorId,
};

#[test]
fn zn_identity_contains_the_modulus_and_zero_is_rejected() {
    let three = || ZNFusionRule::new(3).unwrap();
    assert_ne!(
        three().rule_identity(),
        ZNFusionRule::new(4).unwrap().rule_identity()
    );
    assert_eq!(three().rule_identity(), three().rule_identity());
    assert!(matches!(
        ZNFusionRule::new(0),
        Err(FusionAlgebraError::UnrepresentableSectorLabel { .. })
    ));
}

#[test]
fn zn_rejects_an_id_past_the_modulus_and_a_foreign_label() {
    let rule = ZNFusionRule::new(3).unwrap();
    assert_eq!(
        rule.try_dual_sector(SectorId::new(3)),
        Err(FusionAlgebraError::InvalidSector {
            sector: SectorId::new(3)
        })
    );
    assert!(matches!(
        rule.encode_sector(&ZNIrrep::new(1, 4).unwrap()),
        Err(FusionAlgebraError::UnrepresentableSectorLabel { .. })
    ));
}

#[test]
fn zn_ids_round_trip_and_fuse_at_the_u32_boundary() {
    for modulus in [1, 2, 3, 17, u32::MAX] {
        let rule = ZNFusionRule::new(modulus).unwrap();
        let label = |charge: i64| ZNIrrep::new(charge, modulus).unwrap();
        for charge in [i64::MIN, -1, 0, 1, i64::MAX] {
            let sector = SectorId::from(label(charge));
            assert_eq!(rule.encode_sector(&label(charge)), Ok(sector));
            assert_eq!(rule.decode_sector(sector), Ok(label(charge)));
            assert_eq!(
                rule.try_dual_sector(rule.try_dual_sector(sector).unwrap()),
                Ok(sector)
            );
        }
        let a = SectorId::from(label(u32::MAX.into()));
        let b = SectorId::from(label(1));
        let fused = rule.try_fusion_channels(a, b).unwrap()[0];
        assert_eq!(fused, label(i64::from(u32::MAX) + 1).into());
        assert_eq!(
            rule.f_symbol_scalar(a, b, rule.vacuum(), fused, fused, b),
            1.0
        );
        assert_eq!(rule.r_symbol_scalar(a, b, fused), 1.0);
    }
}
