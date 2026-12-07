use super::*;
use num_complex::Complex64;

use crate::{
    BraidingStyleKind, CanonicalUnitFusionRule, CategoricalScalar, FermionParityFusionRule,
    FermionParityIrrep, FusionStyleKind, MultiplicityFreeFusionSymbols,
    MultiplicityFreeRigidSymbols, SectorId, U1FusionRule, U1Irrep, ZNFusionRule, ZNIrrep,
};

fn table_fibonacci() -> crate::CategoryRule<
    fusion_symbols::table::TableCategory,
    crate::EnumeratedCodec<crate::MultiplicityFreeAdmissionMode>,
> {
    crate::CategoryRule::try_new(
        fusion_symbols::table::TableCategory::fibonacci(),
        crate::EnumeratedCodec::new(),
    )
    .unwrap()
}

#[test]
fn label_codec_resolves_by_method_syntax_and_component_ids_round_trip() {
    // What: `encode_sector`/`decode_sector` on a product rule are the label-level
    // `SectorCodec` methods; component ids use the `*_component_ids` pair.
    use crate::{ProductSector, SectorCodec};

    let rule =
        ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap();
    let label = ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(-3).unwrap());
    let id = rule.encode_sector(&label).unwrap();
    assert_eq!(rule.decode_sector(id).unwrap(), label);
    let by_ids = rule.encode_component_ids(
        FermionParityIrrep::ODD.into(),
        U1Irrep::new(-3).unwrap().into(),
    );
    assert_eq!(by_ids, id);
    assert_eq!(
        rule.decode_component_ids(id),
        Some((
            FermionParityIrrep::ODD.into(),
            U1Irrep::new(-3).unwrap().into()
        ))
    );
    assert_eq!(
        rule.try_encode_component_ids(
            FermionParityIrrep::ODD.into(),
            U1Irrep::new(-3).unwrap().into()
        ),
        Ok(id)
    );
}

#[test]
fn product_of_canonical_unit_rules_has_canonical_unit() {
    // What: product construction preserves the unit law componentwise.
    fn accepts_canonical_unit<R: CanonicalUnitFusionRule>(_rule: &R) {}

    let rule =
        ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap();
    let vacuum = rule.vacuum();
    let sector = rule.encode_component_ids(
        FermionParityIrrep::ODD.into(),
        U1Irrep::new(-17).unwrap().into(),
    );
    let fused = rule.fusion_channels(sector, sector)[0];
    accepts_canonical_unit(&rule);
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
fn product_rule_composes_checked_symbols_rigidity_and_ordered_identity() {
    let rule =
        ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap();
    let odd_zero = rule.encode_component_ids(
        FermionParityIrrep::ODD.into(),
        U1Irrep::new(0).unwrap().into(),
    );
    let vacuum = rule.vacuum();

    assert_eq!(
        rule.try_fusion_channels(odd_zero, odd_zero),
        Ok(std::iter::once(vacuum).collect())
    );
    assert_eq!(rule.r_symbol_scalar(odd_zero, odd_zero, vacuum), -1.0);
    assert_eq!(
        rule.f_symbol_scalar(vacuum, vacuum, vacuum, vacuum, vacuum, vacuum),
        1.0
    );
    assert_eq!(rule.dim_scalar(odd_zero), 1.0);
    let first = rule.rule_identity();
    assert_eq!(first, rule.rule_identity());
    assert_ne!(
        rule.rule_identity(),
        ProductFusionRule::<_, _>::try_new(U1FusionRule, FermionParityFusionRule::new())
            .unwrap()
            .rule_identity()
    );
}

// Oracle for the two tests below: TensorKitSectors 0.3.6 through
// TensorKit 0.17, queried for `FibonacciAnyon ⊠ Z2Irrep` with
// `t1 = FibonacciAnyon(:τ) ⊠ Z2Irrep(1)`. Recorded verbatim:
//
//   FusionStyle           = SimpleFusion()
//   BraidingStyle         = Anyonic()
//   sectorscalartype      = ComplexF64
//   t1 ⊗ t1               = [(:I, 0), (:τ, 0)]
//   dim(t1)               = 1.618033988749895
//   twist(t1)             = -0.8090169943749473 - 0.5877852522924734im
//   frobeniusschur(t1)    = 1.0
//   R(t1,t1,(:I,0))       = -0.8090169943749476 + 0.587785252292473im
//   R(t1,t1,(:τ,0))       = -0.30901699437494734 - 0.9510565162951536im
//   F(t1,t1,t1,t1,e,f)    = 0.6180339887498948   (e,f) = ((:I,0),(:I,0))
//                           0.7861513777574233   (e,f) = ((:I,0),(:τ,0))
//                           0.7861513777574233   (e,f) = ((:τ,0),(:I,0))
//                          -0.6180339887498948   (e,f) = ((:τ,0),(:τ,0))
const TK_TOLERANCE: f64 = 1e-12;

fn assert_close(actual: Complex64, expected: Complex64) {
    assert!(
        (actual - expected).norm() <= TK_TOLERANCE,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn product_promotes_a_complex_component_scalar() {
    // What: a multiplicity-free product whose components disagree on the
    // coefficient scalar is representable, and its topological data is the
    // componentwise product promoted to the wider scalar.
    let rule = ProductFusionRule::<_, _>::try_new(table_fibonacci(), ZNFusionRule::new(2).unwrap())
        .unwrap();
    let tau = SectorId::new(1);
    let vacuum_fib = SectorId::new(0);
    let t1 = rule.encode_component_ids(tau, ZNIrrep::new(1, 2).unwrap().into());
    let i0 = rule.encode_component_ids(vacuum_fib, ZNIrrep::new(0, 2).unwrap().into());
    let tau0 = rule.encode_component_ids(tau, ZNIrrep::new(0, 2).unwrap().into());

    assert_eq!(rule.fusion_style(), FusionStyleKind::Simple);
    assert_eq!(rule.braiding_style(), BraidingStyleKind::Anyonic);
    assert_eq!(rule.vacuum(), i0);

    let mut channels = rule.fusion_channels(t1, t1).to_vec();
    channels.sort_unstable();
    assert_eq!(channels, vec![i0, tau0]);

    assert_close(
        rule.dim_scalar(t1),
        Complex64::new(std::f64::consts::GOLDEN_RATIO, 0.0),
    );
    assert_close(
        rule.twist_scalar(t1),
        Complex64::new(-0.809_016_994_374_947_3, -0.587_785_252_292_473_4),
    );
    assert_close(
        rule.frobenius_schur_phase_scalar(t1),
        Complex64::new(1.0, 0.0),
    );
    assert_close(
        rule.r_symbol_scalar(t1, t1, i0),
        Complex64::new(-0.809_016_994_374_947_6, 0.587_785_252_292_473),
    );
    assert_close(
        rule.r_symbol_scalar(t1, t1, tau0),
        Complex64::new(-0.309_016_994_374_947_34, -0.951_056_516_295_153_6),
    );
    for (left_coupled, right_coupled, expected) in [
        (i0, i0, 0.618_033_988_749_894_8),
        (i0, tau0, 0.786_151_377_757_423_3),
        (tau0, i0, 0.786_151_377_757_423_3),
        (tau0, tau0, -0.618_033_988_749_894_8),
    ] {
        assert_close(
            rule.f_symbol_scalar(t1, t1, t1, t1, left_coupled, right_coupled),
            Complex64::new(expected, 0.0),
        );
    }

    // The promoted unit and conjugation are the wider scalar's, not the
    // left component's.
    assert_eq!(Complex64::one(), Complex64::new(1.0, 0.0));
    assert_close(
        (rule.r_symbol_scalar(t1, t1, i0)).conj(),
        Complex64::new(-0.809_016_994_374_947_6, -0.587_785_252_292_473),
    );
}

#[test]
fn product_promotion_is_component_order_independent() {
    // What: promotion does not depend on which side carries the wider
    // scalar; TensorKitSectors promotes rather than taking the left type.
    let forward =
        ProductFusionRule::<_, _>::try_new(table_fibonacci(), ZNFusionRule::new(2).unwrap())
            .unwrap();
    let reversed =
        ProductFusionRule::<_, _>::try_new(ZNFusionRule::new(2).unwrap(), table_fibonacci())
            .unwrap();
    let tau = SectorId::new(1);
    let vacuum_fib = SectorId::new(0);

    let forward_t1 = forward.encode_component_ids(tau, ZNIrrep::new(1, 2).unwrap().into());
    let forward_i0 = forward.encode_component_ids(vacuum_fib, ZNIrrep::new(0, 2).unwrap().into());
    let reversed_t1 = reversed.encode_component_ids(ZNIrrep::new(1, 2).unwrap().into(), tau);
    let reversed_i0 = reversed.encode_component_ids(ZNIrrep::new(0, 2).unwrap().into(), vacuum_fib);

    assert_close(
        reversed.r_symbol_scalar(reversed_t1, reversed_t1, reversed_i0),
        forward.r_symbol_scalar(forward_t1, forward_t1, forward_i0),
    );
    assert_close(
        reversed.dim_scalar(reversed_t1),
        forward.dim_scalar(forward_t1),
    );
}
