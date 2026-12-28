//! `Lie` exists in every build; `cgc-gen` decides which groups
//! fusion-symbols can execute.

use fusion_symbols::lie::GroupId;
use symtn_sectors::TypedSectorAdmission;
use symtn_sectors::{CheckedGenericFusion, FusionRule, GenericFusion, Lie, LieRuleError};

/// A rule that serves `dynkin`/`charges` round-trips the label and finds the
/// vacuum in the label fused with its dual.
fn assert_serves(rule: &Lie<GenericFusion>, dynkin: &[i64], charges: &[i64]) {
    let a = rule.encode_irrep_with_charges(dynkin, charges).unwrap();
    assert_eq!(
        rule.try_decode_label(a)
            .map(|label| (
                label.dynkin().collect::<Vec<_>>(),
                label.charges().collect::<Vec<_>>()
            ))
            .unwrap(),
        (dynkin.to_vec(), charges.to_vec())
    );
    let channels = rule
        .try_fusion_channels(a, rule.try_dual(a).unwrap())
        .unwrap();
    assert!(channels.contains(&rule.vacuum()));
}

#[test]
fn featureless_groups_build_and_fuse_in_every_build() {
    for (group, dynkin, charges) in [
        (GroupId::su(2), &[1][..], &[][..]),
        (GroupId::sp(2), &[1], &[]),
        (GroupId::so(3), &[2], &[]),
        (GroupId::spin(4), &[1, 1], &[]),
        (GroupId::u(2), &[1], &[1]),
        (GroupId::torus(2), &[], &[1, -2]),
    ] {
        assert_serves(&Lie::generic(group.unwrap()).unwrap(), dynkin, charges);
    }
}

#[test]
fn rank_two_simple_factors_follow_the_cgc_gen_feature() {
    for (group, dynkin, charges) in [
        (GroupId::su(3), &[1, 0][..], &[][..]),
        (GroupId::u(3), &[1, 0], &[1]),
        (GroupId::sp(4), &[1, 0], &[]),
    ] {
        let rule = Lie::generic(group.unwrap());
        #[cfg(not(feature = "cgc-gen"))]
        {
            let _ = (dynkin, charges);
            assert!(matches!(
                rule,
                Err(LieRuleError::MissingFeature { feature: "cgc-gen" })
            ));
        }
        #[cfg(feature = "cgc-gen")]
        assert_serves(&rule.unwrap(), dynkin, charges);
    }
}

#[test]
fn su2_is_the_multiplicity_free_rule() {
    let named = Lie::su2();
    let by_group = Lie::multiplicity_free(GroupId::su(2).unwrap()).unwrap();
    assert_eq!(named.rule_identity(), by_group.rule_identity());
}

#[test]
fn su_of_two_names_su2() {
    assert!(matches!(
        Lie::su(2),
        Err(LieRuleError::Su2IsMultiplicityFree)
    ));
}

#[test]
fn su_below_two_is_the_group_error() {
    for n in [0, 1] {
        assert!(
            matches!(Lie::su(n), Err(LieRuleError::Group(error)) if error == GroupId::su(n).unwrap_err())
        );
    }
}

#[cfg(feature = "cgc-gen")]
#[test]
fn su_is_the_generic_rule() {
    let named = Lie::su(3).unwrap();
    let by_group = Lie::generic(GroupId::su(3).unwrap()).unwrap();
    assert_eq!(named.rule_identity(), by_group.rule_identity());
}
