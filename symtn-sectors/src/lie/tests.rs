use super::*;
#[cfg(feature = "cgc-gen")]
use fusion_symbols::lie::RootSystem;

#[test]
fn past_capacity_misses_still_admit_through_fusion_symbols() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::u(2).unwrap()).unwrap();
    let mut id = 0;
    while rule
        .codec
        .irreps
        .as_ref()
        .unwrap()
        .0
        .read()
        .unwrap()
        .by_id
        .len()
        < IRREP_TABLE_CAPACITY
    {
        let _ = rule.try_decode_label(SectorId::new(id));
        id += 1;
    }
    // Full table: these labels are never interned and run fusion-symbols per call.
    for _ in 0..2 {
        let sector = rule.encode_irrep_with_charges(&[1], &[1001]).unwrap();
        assert_eq!(rule.codec.irreps.as_ref().unwrap().by_id(sector), None);
        let label = rule.try_decode_label(sector).unwrap();
        assert_eq!(label.dynkin().collect::<Vec<_>>(), [1]);
        assert_eq!(label.charges().collect::<Vec<_>>(), [1001]);
        assert!(matches!(
            rule.encode_irrep_with_charges(&[1], &[1000]),
            Err(LieGroupFusionRuleError::Provider(LieError::NotAdmissible))
        ));
    }
}

#[test]
fn dual_interner_keeps_both_directions_within_capacity() {
    let table = IrrepTable::default();
    for id in 0..IRREP_TABLE_CAPACITY - 1 {
        table.insert_dual(SectorId::new(id), SectorId::new(id));
    }
    let last = SectorId::new(IRREP_TABLE_CAPACITY - 1);
    let extra = SectorId::new(IRREP_TABLE_CAPACITY);
    table.insert_dual(last, extra);
    assert_eq!(table.dual(last), None);
    assert_eq!(table.dual(extra), None);
    table.insert_dual(last, last);
    assert_eq!(table.dual(last), Some(last));
    assert_eq!(table.0.read().unwrap().duals.len(), IRREP_TABLE_CAPACITY);
}

#[cfg(feature = "cgc-gen")]
#[test]
fn vertex_admission_rejects_an_unencodable_dual() {
    if usize::BITS != 64 {
        return;
    }
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let unit = rule.vacuum();
    let sector = SectorId::new(usize::MAX);
    for (operation, ids) in [
        (crate::CategoryOperation::A, [sector, unit, unit]),
        (crate::CategoryOperation::B, [unit, sector, unit]),
    ] {
        for _ in 0..2 {
            assert!(matches!(
                crate::CategoryProvider::admit(&rule, operation, ids),
                Err(LieGroupFusionRuleError::UnrepresentableLabel { labels })
                    if labels == [3_327_948_884, 2_746_052_115]
            ));
        }
    }
}

#[cfg(feature = "cgc-gen")]
#[test]
fn malformed_symbol_axes_map_without_a_source() {
    use std::error::Error as _;
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let error = rule.codec.map_error(
        &[],
        CategoryAdapterError::MalformedSymbolAxes {
            expected: vec![2, 2],
            actual: vec![1, 4],
        },
    );
    assert!(
        matches!(&error, LieGroupFusionRuleError::MalformedSymbolAxes { expected, actual } if expected == &[2, 2] && actual == &[1, 4])
    );
    assert_eq!(
        error.to_string(),
        "provider symbol axes [1, 4] disagree with the fusion multiplicities [2, 2]"
    );
    assert!(error.source().is_none());
}

/// The codec's dual is Dynkin reversal and the twist is exactly one; a
/// complex SU(4) irrep keeps its non-trivial FS phase.
#[cfg(feature = "cgc-gen")]
#[test]
fn dual_is_dynkin_reversal_and_twist_is_unit() {
    for (n, max_total) in [(2, 6), (3, 3), (4, 2)] {
        let rule = LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(n).unwrap())
            .unwrap();
        let mut swept = 0;
        for id in 0.. {
            let sector = SectorId::new(id);
            let mut labels = rule
                .try_decode_label(sector)
                .unwrap()
                .dynkin()
                .collect::<Vec<_>>();
            if labels.iter().sum::<i64>() > max_total {
                break;
            }
            labels.reverse();
            assert_eq!(
                rule.try_dual(sector).unwrap(),
                rule.encode_irrep_with_charges(&labels, &[]).unwrap()
            );
            assert_eq!(
                rule.try_twist_scalar(sector).unwrap().to_bits(),
                1.0f64.to_bits()
            );
            swept += 1;
        }
        assert!(swept > n);
    }
    // A complex irrep whose phase is not +1 in this gauge.
    let su4 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(4).unwrap()).unwrap();
    let fundamental = su4.encode_irrep_with_charges(&[1, 0, 0], &[]).unwrap();
    assert_eq!(
        su4.try_frobenius_schur_phase_scalar(fundamental).unwrap(),
        -1.0
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn codec_is_graded_lexicographic_and_roundtrips() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let labels = [[0, 0], [0, 1], [1, 0], [0, 2], [1, 1], [2, 0]];
    for (id, label) in labels.into_iter().enumerate() {
        assert_eq!(
            rule.encode_irrep_with_charges(&label, &[]).unwrap(),
            SectorId::new(id)
        );
        assert_eq!(
            rule.try_decode_label(SectorId::new(id))
                .unwrap()
                .dynkin()
                .collect::<Vec<_>>(),
            label
        );
    }
    let su2 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(2).unwrap()).unwrap();
    let edge = [i64::from(u32::MAX)];
    let id = su2.encode_irrep_with_charges(&edge, &[]).unwrap();
    assert_eq!(id, SectorId::new(u32::MAX as usize));
    assert_eq!(
        su2.try_decode_label(id)
            .unwrap()
            .dynkin()
            .collect::<Vec<_>>(),
        edge
    );
}

#[test]
fn checked_rigid_dimension_accepts_the_largest_su2_dynkin_label() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(2).unwrap()).unwrap();
    let sector = rule
        .encode_irrep_with_charges(&[i64::from(u32::MAX)], &[])
        .unwrap();
    let expected_dimension = 2.0_f64.powi(32);
    let sqrt_dimension = rule.try_sqrt_dim_scalar(sector).unwrap();
    assert_eq!(sqrt_dimension, expected_dimension.sqrt());
    assert_eq!(
        rule.try_inv_sqrt_dim_scalar(sector).unwrap(),
        sqrt_dimension.recip()
    );
    assert_eq!(rule.try_dim_scalar(sector).unwrap(), expected_dimension);
    for label in [i64::from(u32::MAX) + 1, i64::MAX] {
        assert!(matches!(
            rule.encode_irrep_with_charges(&[label], &[]),
            Err(LieGroupFusionRuleError::UnrepresentableLabel { .. })
        ));
        assert!(matches!(
            rule.try_decode_label(SectorId::new(label as usize)),
            Err(LieGroupFusionRuleError::UnrepresentableLabel { .. })
        ));
        assert!(matches!(
            rule.try_dim_scalar(SectorId::new(label as usize)),
            Err(LieGroupFusionRuleError::UnrepresentableLabel { .. })
        ));
    }
}

#[cfg(feature = "cgc-gen")]
#[test]
fn checked_rigid_dimension_is_the_exact_weyl_dimension() {
    // What: `dim` is not `sqrt(dim)^2`, which is off by one rounding for
    // 3, 6 and 8 (`sqrt(8)^2 = 8.000000000000002`).
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    for p in 0..6_i64 {
        for q in 0..6_i64 {
            let sector = rule.encode_irrep_with_charges(&[p, q], &[]).unwrap();
            let weyl = (p + 1) * (q + 1) * (p + q + 2) / 2;
            assert_eq!(rule.try_dim_scalar(sector).unwrap(), weyl as f64);
        }
    }
}

#[cfg(feature = "cgc-gen")]
#[test]
fn codec_handles_bounded_binomial_cancellation() {
    if usize::BITS != 64 {
        return;
    }
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(39).unwrap()).unwrap();
    let sector = SectorId::new(usize::try_from(17_876_288_714_431_443_296u64).unwrap());
    let mut expected = vec![0; 38];
    expected[37] = 31;
    assert_eq!(
        rule.try_decode_label(sector)
            .unwrap()
            .dynkin()
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        rule.encode_irrep_with_charges(&expected, &[]).unwrap(),
        sector
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn validation_and_identity_are_typed_and_stable() {
    assert!(GroupId::su(1).is_err());
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    assert!(matches!(
        rule.encode_irrep_with_charges(&[1], &[]),
        Err(LieGroupFusionRuleError::LabelLength { .. })
    ));
    assert!(matches!(
        rule.encode_irrep_with_charges(&[-1, 0], &[]),
        Err(LieGroupFusionRuleError::NegativeLabel { .. })
    ));
    assert!(matches!(
        rule.encode_irrep_with_charges(&[i64::MAX, i64::MAX], &[]),
        Err(LieGroupFusionRuleError::UnrepresentableLabel { .. })
    ));
    let too_large = GroupId::cover(
        &[RootSystem::A(isize::MAX as usize / size_of::<i64>() + 1)],
        0,
    )
    .unwrap();
    assert!(matches!(
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(too_large.clone()),
        Err(LieGroupFusionRuleError::RankNotRepresentable { .. })
    ));
    // Exercise the codec's fallible allocation independently: production
    // rejects this rank before constructing eager provider state.
    let semisimple_rank = too_large.semisimple_rank();
    let codec = LieCodec::<CheckedGenericAdmissionMode> {
        group: too_large,
        irreps: Some(Arc::default()),
        semisimple_rank,
        coordinate_count: semisimple_rank,
        mode: PhantomData,
    };
    assert!(matches!(
        codec.decode_coordinates(SectorId::new(0)),
        Err(LieGroupFusionRuleError::LabelAllocation { .. })
    ));
    for n in [3, 4] {
        let rule = LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(n).unwrap())
            .unwrap();
        let labels = rule
            .try_decode_label(SectorId::new(usize::MAX))
            .unwrap()
            .dynkin()
            .collect::<Vec<_>>();
        assert_eq!(
            rule.encode_irrep_with_charges(&labels, &[]).unwrap(),
            SectorId::new(usize::MAX)
        );
    }
    assert!(matches!(
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(2).unwrap())
            .unwrap()
            .try_decode_label(SectorId::new(usize::MAX)),
        Err(LieGroupFusionRuleError::DecodeOverflow { .. })
    ));
    // Identity follows `GroupId` equality, not the constructor. The rules
    // stay alive: an identity whose rules are all dropped equals nothing
    // but its clones.
    let quotient =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su_quotient(3, 1).unwrap())
            .unwrap();
    assert_eq!(rule.rule_identity(), quotient.rule_identity());
    let psu3 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su_quotient(3, 3).unwrap())
            .unwrap();
    assert_ne!(psu3.rule_identity(), rule.rule_identity());
}

#[cfg(feature = "cgc-gen")]
#[test]
fn stored_identity_is_shared_and_distinguishes_rank() {
    let su3 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let su4 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(4).unwrap()).unwrap();
    assert_eq!(su3.rule_identity(), su3.clone().rule_identity());
    assert_ne!(su3.rule_identity(), su4.rule_identity());
    let hash = |rule: &LieGroupFusionRule| {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        rule.rule_identity().hash(&mut hasher);
        hasher.finish()
    };
    assert_ne!(hash(&su3), hash(&su4));
}

#[cfg(feature = "cgc-gen")]
#[test]
fn irreps_and_duals_are_interned_once_per_sector() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let three = rule.encode_irrep_with_charges(&[1, 0], &[]).unwrap();
    let eight = rule.encode_irrep_with_charges(&[1, 1], &[]).unwrap();
    let table = rule.codec.irreps.as_ref().unwrap();
    let interned = || table.0.read().unwrap().by_id.len();
    let first = rule.codec.irrep(rule.category(), three).unwrap();
    let before = interned();
    assert_eq!(rule.codec.irrep(rule.category(), three).unwrap(), first);
    let cloned_rule = rule.clone();
    assert!(Arc::ptr_eq(
        table,
        cloned_rule.codec.irreps.as_ref().unwrap()
    ));
    assert_eq!(
        cloned_rule
            .codec
            .irrep(cloned_rule.category(), three)
            .unwrap(),
        first
    );
    assert_eq!(interned(), before);
    assert_eq!(first, rule.category().irrep(&[1, 0]).unwrap());
    assert_ne!(rule.codec.irrep(rule.category(), eight).unwrap(), first);
    assert_eq!(
        rule.codec
            .sector(rule.category(), Cow::Borrowed(&first))
            .unwrap(),
        three
    );

    let anti_three = rule.encode_irrep_with_charges(&[0, 1], &[]).unwrap();
    assert_eq!(table.dual(three), None);
    assert_eq!(rule.try_dual(three).unwrap(), anti_three);
    assert_eq!(table.dual(three), Some(anti_three));
    assert_eq!(table.dual(anti_three), Some(three));

    // Failed conversions are not interned.
    let su2 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(2).unwrap()).unwrap();
    let su4 =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(4).unwrap()).unwrap();
    let wide = su4.codec.irrep(su4.category(), three).unwrap();
    assert!(su2
        .codec
        .sector(su2.category(), Cow::Borrowed(&wide))
        .is_err());
    assert!(su2
        .codec
        .sector(su2.category(), Cow::Borrowed(&wide))
        .is_err());
}

#[cfg(feature = "cgc-gen")]
#[test]
fn su3_octet_self_fusion_has_dynkin_ordered_channels_and_multiplicities() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let eight = rule.encode_irrep_with_charges(&[1, 1], &[]).unwrap();
    assert_eq!(rule.fusion_style(), FusionStyleKind::Generic);
    assert_eq!(rule.braiding_style(), BraidingStyleKind::Bosonic);
    assert_eq!(rule.try_nsymbol(eight, eight, eight).unwrap(), 2);
    assert_eq!(
        rule.try_dual(rule.encode_irrep_with_charges(&[2, 1], &[]).unwrap())
            .unwrap(),
        rule.encode_irrep_with_charges(&[1, 2], &[]).unwrap()
    );
    let channels = rule.try_fusion_channels(eight, eight).unwrap();
    assert_eq!(
        channels
            .iter()
            .map(|sector| sector.id())
            .collect::<Vec<_>>(),
        [0, 4, 6, 9, 12]
    );
    assert_eq!(
        channels
            .iter()
            .map(|&sector| rule
                .try_decode_label(sector)
                .unwrap()
                .dynkin()
                .collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        [[0, 0], [1, 1], [0, 3], [3, 0], [2, 2]]
    );
    assert_eq!(
        rule.try_fusion_channels_in_table(eight, eight).unwrap(),
        channels
    );
    for (labels, multiplicity) in [
        ([0, 0], 1),
        ([1, 1], 2),
        ([0, 3], 1),
        ([3, 0], 1),
        ([2, 2], 1),
    ] {
        assert_eq!(
            rule.try_nsymbol(
                eight,
                eight,
                rule.encode_irrep_with_charges(&labels, &[]).unwrap()
            )
            .unwrap(),
            multiplicity
        );
    }
    assert_eq!(
        rule.try_nsymbol(
            eight,
            eight,
            rule.encode_irrep_with_charges(&[1, 0], &[]).unwrap()
        )
        .unwrap(),
        0
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn su3_rigid_symbols_match_sunrepresentations_fixtures() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let three = rule.encode_irrep_with_charges(&[1, 0], &[]).unwrap();
    let anti_three = rule.encode_irrep_with_charges(&[0, 1], &[]).unwrap();
    let eight = rule.encode_irrep_with_charges(&[1, 1], &[]).unwrap();

    for (sector, dimension) in [(three, 3.0), (anti_three, 3.0), (eight, 8.0)] {
        let sqrt = rule.try_sqrt_dim_scalar(sector).unwrap();
        assert!((sqrt * sqrt - dimension).abs() < 1e-12);
        assert!((sqrt * rule.try_inv_sqrt_dim_scalar(sector).unwrap() - 1.0).abs() < 1e-12);
        assert_ne!(rule.try_frobenius_schur_phase_scalar(sector).unwrap(), 0.0);
        assert_eq!(rule.try_twist_scalar(sector).unwrap(), 1.0);
    }

    let f = rule
        .try_f_symbol_generic(eight, eight, eight, eight, eight, eight)
        .unwrap();
    assert_eq!(f.shape(), (2, 2, 2, 2));
    for (index, expected) in [
        ((0, 0, 0, 0), 0.857_142_857_142_856),
        ((0, 0, 1, 1), -0.142_857_142_857_142_63),
        ((0, 1, 1, 1), -0.383_325_938_999_963_37),
        ((1, 1, 1, 1), 0.628_571_428_571_427_4),
    ] {
        let (mu, nu, kappa, lambda) = index;
        assert!((*f.get(mu, nu, kappa, lambda) - expected).abs() < 1e-12);
    }

    let twenty_seven = rule.encode_irrep_with_charges(&[2, 2], &[]).unwrap();
    let asymmetric = rule
        .try_f_symbol_generic(
            twenty_seven,
            twenty_seven,
            anti_three,
            anti_three,
            eight,
            rule.encode_irrep_with_charges(&[3, 1], &[]).unwrap(),
        )
        .unwrap();
    assert_eq!(asymmetric.shape(), (2, 1, 1, 1));
    assert!((*asymmetric.get(1, 0, 0, 0) - 0.797_724_035_217_465_4).abs() < 1e-12);

    let r = rule.try_r_symbol_generic(eight, eight, eight).unwrap();
    assert_eq!(r.shape(), (2, 2));
    for (index, expected) in [
        ((0, 0), -0.285_714_285_714_285_3),
        ((0, 1), 0.958_314_847_499_908_8),
        ((1, 0), 0.958_314_847_499_908_9),
        ((1, 1), 0.285_714_285_714_285_53),
    ] {
        assert!((*r.get(index.0, index.1) - expected).abs() < 1e-12);
    }

    let left = rule.encode_irrep_with_charges(&[2, 2], &[]).unwrap();
    let right = rule.encode_irrep_with_charges(&[2, 3], &[]).unwrap();
    let asymmetric_r = rule.try_r_symbol_generic(left, right, right).unwrap();
    assert_eq!(asymmetric_r.shape(), (3, 3));
    for (index, expected) in [
        ((0, 1), -0.439_764_978_446_187_45),
        ((1, 0), -0.374_954_863_181_616_1),
        ((0, 2), 0.887_615_402_640_999_9),
        ((2, 0), 0.916_876_867_332_670_7),
    ] {
        assert!((*asymmetric_r.get(index.0, index.1) - expected).abs() < 1e-12);
    }
}

#[test]
fn su2_fundamental_pivotal_phase_matches_f_gauge() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(2).unwrap()).unwrap();
    let fundamental = rule.encode_irrep_with_charges(&[1], &[]).unwrap();
    assert_eq!(
        rule.try_frobenius_schur_phase_scalar(fundamental).unwrap(),
        -1.0
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn su4_adjoint_rigid_shape_smoke() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(4).unwrap()).unwrap();
    let adjoint = rule.encode_irrep_with_charges(&[1, 0, 1], &[]).unwrap();
    assert_eq!(rule.try_dim_scalar(adjoint).unwrap(), 15.0);
    assert_eq!(
        rule.try_f_symbol_generic(adjoint, adjoint, adjoint, adjoint, adjoint, adjoint)
            .unwrap()
            .shape(),
        (2, 2, 2, 2)
    );
    assert_eq!(
        rule.try_r_symbol_generic(adjoint, adjoint, adjoint)
            .unwrap()
            .shape(),
        (2, 2)
    );
}

#[cfg(feature = "cgc-gen")]
#[test]
fn rigid_failures_remain_typed() {
    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(3).unwrap()).unwrap();
    let three = rule.encode_irrep_with_charges(&[1, 0], &[]).unwrap();
    let eight = rule.encode_irrep_with_charges(&[1, 1], &[]).unwrap();
    let r = rule.try_r_symbol_generic(three, three, eight).unwrap();
    assert_eq!(r.shape(), (0, 0));
    assert!(r.data().is_empty());
    let f = rule
        .try_f_symbol_generic(three, three, three, three, eight, three)
        .unwrap();
    assert_eq!(f.shape(), (0, 1, 0, 0));
    assert!(f.data().is_empty());

    let rule =
        LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(GroupId::su(78).unwrap()).unwrap();
    let mut labels = vec![0; 77];
    labels[36] = 19;
    let sector = rule.encode_irrep_with_charges(&labels, &[]).unwrap();
    assert!(matches!(
        rule.try_dim_scalar(sector),
        Err(LieGroupFusionRuleError::DimensionNotRepresentable { .. })
    ));
}
