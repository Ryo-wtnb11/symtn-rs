use super::*;
#[cfg(test)]
use crate::su2::su2_rule;

#[test]
fn tensorcontract_fusion_into_absorbs_source_tree_transform_terms() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = ZNFusionRule::new(2).unwrap();
    let leg = |is_dual| SectorLeg::new([(SectorId::new(0), 1)], is_dual);
    let src_space = DynamicFusionMapSpace::from_final_homspace(
        &rule,
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg(false)]),
            FusionProductSpace::new([leg(false)]),
        ),
    )
    .unwrap();
    let dst_space = DynamicFusionMapSpace::from_final_homspace(
        &rule,
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg(true)]),
            FusionProductSpace::new([leg(true)]),
        ),
    )
    .unwrap();
    let lhs = TestTensor::<f64>::from_vec_with_fusion_space(vec![2.0], src_space.clone()).unwrap();
    let rhs = TestTensor::<f64>::from_vec_with_fusion_space(vec![5.0], src_space).unwrap();
    let mut dst = TestTensor::<f64>::from_vec_with_fusion_space(vec![7.0], dst_space).unwrap();

    fusion_contract_into(
        engine,
        &rule,
        &mut dst,
        &lhs,
        &rhs,
        TensorContractSpec::with_default_output_order(&[0], &[1]),
        (false, false),
        3.0,
        11.0,
    )
    .unwrap();

    assert_eq!(dst.data(), &[107.0]);
}

#[test]
fn tensorcontract_fusion_output_recoupling_uses_su2_coefficients() {
    // What: swapping the middle legs of the four-spin-half invariant maps the
    // source tree with inner lines (0, 1/2) onto both output trees with the
    // SU(2) coefficients 1/2 and sqrt(3)/2 (hand values), and contraction
    // with a scalar applies them.
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = su2_rule();
    let homspace = FusionTreeHomSpace::from_sector_ids([(1, 1), (1, 1), (1, 1), (1, 1)], []);
    let space = DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap();
    let scalar = DynamicFusionMapSpace::from_final_homspace(
        &rule,
        FusionTreeHomSpace::from_sector_ids([], []),
    )
    .unwrap();
    let block_with_inner = |inner: usize| {
        (0..space.structure().block_count())
            .find(|&index| {
                expect_tree_key(space.structure().block(index).unwrap().key())
                    .codomain_tree()
                    .innerlines()
                    == [SectorId::new(inner), SectorId::new(1)]
            })
            .unwrap()
    };
    let (source, recoupled) = (block_with_inner(0), block_with_inner(2));
    let offset = |block: usize| space.structure().block(block).unwrap().offset();
    let (source_at, recoupled_at) = (offset(source), offset(recoupled));
    let mut lhs_data = vec![0.0; space.required_len()];
    lhs_data[source_at] = 10.0;
    let mut dst_data = vec![0.0; space.required_len()];
    dst_data[source_at] = 1.0;
    dst_data[recoupled_at] = 2.0;
    let lhs = TestTensor::<f64>::from_vec_with_fusion_space(lhs_data, space.clone()).unwrap();
    let rhs = TestTensor::<f64>::from_vec_with_fusion_space(vec![5.0], scalar).unwrap();
    let mut dst = TestTensor::<f64>::from_vec_with_fusion_space(dst_data, space).unwrap();
    let axes = TensorContractSpec::new(&[], &[], OutputAxisOrder::from_axes(&[0, 2, 1, 3]));

    fusion_contract_into(
        engine,
        &rule,
        &mut dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        2.0,
        3.0,
    )
    .unwrap();

    assert!((dst.data()[source_at] - 53.0).abs() < 1.0e-12);
    assert!((dst.data()[recoupled_at] - 92.602_540_378_443_86).abs() < 1.0e-12);
}

#[test]
fn tensorcontract_fusion_su2_keeps_contracted_tree_basis_with_degeneracy() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = su2_rule();
    let lhs_hom = FusionTreeHomSpace::from_sector_ids([(1, 2)], [(1, 2), (1, 2), (1, 2)]);
    let rhs_hom = FusionTreeHomSpace::from_sector_ids([(1, 2), (1, 2), (1, 2)], [(1, 2)]);
    let lhs_keys = lhs_hom.fusion_tree_keys(&rule);
    let rhs_keys = rhs_hom.fusion_tree_keys(&rule);
    assert_eq!(lhs_keys.len(), 2);
    assert_eq!(rhs_keys.len(), 2);
    assert_ne!(
        lhs_keys[0].domain_tree().innerlines()[0],
        lhs_keys[1].domain_tree().innerlines()[0]
    );
    let lhs_space = DynamicFusionMapSpace::from_final_homspace(&rule, lhs_hom).unwrap();
    let rhs_space = DynamicFusionMapSpace::from_final_homspace(&rule, rhs_hom).unwrap();
    let dst_hom = FusionTreeHomSpace::from_sector_ids([(1, 2)], [(1, 2)]);
    let dst_space = DynamicFusionMapSpace::from_final_homspace(&rule, dst_hom).unwrap();
    let lhs_data = (0..32).map(|index| 0.25 + index as f64).collect::<Vec<_>>();
    let rhs_data = (0..32)
        .map(|index| 10.0 - 0.5 * index as f64)
        .collect::<Vec<_>>();
    let initial_dst = vec![1.0, -2.0, 3.0, -4.0];
    let lhs = TestTensor::<f64>::from_vec_with_fusion_space(lhs_data, lhs_space).unwrap();
    let rhs = TestTensor::<f64>::from_vec_with_fusion_space(rhs_data, rhs_space).unwrap();
    let mut dst =
        TestTensor::<f64>::from_vec_with_fusion_space(initial_dst.clone(), dst_space).unwrap();
    let axes = TensorContractSpec::with_default_output_order(&[1, 2, 3], &[0, 1, 2]);
    // Composition pairs each lhs block only with the rhs block whose
    // contracted tree is the same basis tree (no cross-contraction), with
    // unit coefficient.
    let tree = |tensor: &TestTensor<f64>, index: usize| match tensor
        .structure()
        .block(index)
        .unwrap()
        .key()
    {
        BlockKey::FusionTree(key) => key.clone(),
        _ => panic!("expected a fusion-tree block"),
    };
    let pairs = (0..lhs.structure().block_count())
        .flat_map(|l| (0..rhs.structure().block_count()).map(move |r| (l, r)))
        .filter(|&(l, r)| {
            tree(&lhs, l).domain_tree().innerlines()[0]
                == tree(&rhs, r).codomain_tree().innerlines()[0]
        })
        .collect::<Vec<_>>();
    assert_eq!(pairs.len(), 2);

    let alpha = 1.25;
    let beta = -0.5;
    let mut expected = initial_dst
        .into_iter()
        .map(|value| beta * value)
        .collect::<Vec<_>>();
    for &(l, r) in &pairs {
        let lhs_block = lhs.structure().block(l).unwrap();
        let rhs_block = rhs.structure().block(r).unwrap();
        let at = |offset: usize, strides: &[usize], indices: [usize; 4]| {
            offset
                + indices
                    .iter()
                    .zip(strides)
                    .map(|(index, stride)| index * stride)
                    .sum::<usize>()
        };
        for lhs_open in 0..2 {
            for rhs_open in 0..2 {
                let mut sum = 0.0;
                for a in 0..2 {
                    for b in 0..2 {
                        for c in 0..2 {
                            let lhs_index =
                                at(lhs_block.offset(), lhs_block.strides(), [lhs_open, a, b, c]);
                            let rhs_index =
                                at(rhs_block.offset(), rhs_block.strides(), [a, b, c, rhs_open]);
                            sum += lhs.data()[lhs_index] * rhs.data()[rhs_index];
                        }
                    }
                }
                expected[lhs_open + 2 * rhs_open] += alpha * sum;
            }
        }
    }

    fusion_contract_into(
        engine,
        &rule,
        &mut dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();

    for (&actual, expected) in dst.data().iter().zip(expected) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }
}

#[test]
fn tensorcontract_fusion_non_core_form_su2_absorbs_explicit_transform_sequence() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: exact cache counters describe one uninterrupted cache generation.
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rule = su2_rule();
    let lhs_hom = FusionTreeHomSpace::from_sector_ids([(1, 2), (1, 2), (1, 2)], [(1, 2)]);
    let rhs_hom = FusionTreeHomSpace::from_sector_ids([(1, 2)], [(1, 2), (1, 2), (1, 2)]);
    let axes = TensorContractSpec::with_default_output_order(&[0, 1, 2], &[1, 2, 3]);
    let output_axes = [0, 1];
    let lhs_core_hom = lhs_hom
        .permute(&rule, &[3], &[0, 1, 2])
        .expect("valid lhs core tree-pair transform");
    let rhs_core_hom = rhs_hom
        .permute(&rule, &[1, 2, 3], &[0])
        .expect("valid rhs core tree-pair transform");
    let dst_hom = FusionTreeHomSpace::tensorcontract_homspace(
        &rule,
        &lhs_hom,
        &rhs_hom,
        axes.lhs_contracting_axes(),
        axes.rhs_contracting_axes(),
        &output_axes,
        1,
    )
    .unwrap();

    let lhs_space = DynamicFusionMapSpace::from_final_homspace(&rule, lhs_hom).unwrap();
    let rhs_space = DynamicFusionMapSpace::from_final_homspace(&rule, rhs_hom).unwrap();
    let lhs_core_space = DynamicFusionMapSpace::from_final_homspace(&rule, lhs_core_hom).unwrap();
    let rhs_core_space = DynamicFusionMapSpace::from_final_homspace(&rule, rhs_core_hom).unwrap();
    let dst_space = DynamicFusionMapSpace::from_final_homspace(&rule, dst_hom).unwrap();
    let lhs_data = (0..32)
        .map(|index| 1.0 + 0.125 * index as f64)
        .collect::<Vec<_>>();
    let rhs_data = (0..32)
        .map(|index| -3.0 + 0.25 * index as f64)
        .collect::<Vec<_>>();
    let initial_dst = vec![2.0, -1.0, 4.0, -3.0];
    let initial_dst_for_explicit = initial_dst.clone();
    let initial_dst_for_context = initial_dst.clone();
    let initial_dst_for_context_replay = initial_dst.clone();
    let lhs = TestTensor::<f64>::from_vec_with_fusion_space(lhs_data, lhs_space).unwrap();
    let rhs = TestTensor::<f64>::from_vec_with_fusion_space(rhs_data, rhs_space).unwrap();
    let mut direct_dst =
        TestTensor::<f64>::from_vec_with_fusion_space(initial_dst.clone(), dst_space.clone())
            .unwrap();
    let mut expected_dst =
        TestTensor::<f64>::from_vec_with_fusion_space(initial_dst, dst_space.clone()).unwrap();
    let mut lhs_core = TestTensor::<f64>::from_vec_with_fusion_space(
        vec![0.0; lhs_core_space.required_len()],
        lhs_core_space.clone(),
    )
    .unwrap();
    let mut rhs_core = TestTensor::<f64>::from_vec_with_fusion_space(
        vec![0.0; rhs_core_space.required_len()],
        rhs_core_space.clone(),
    )
    .unwrap();
    let plan = fixture_contract_plan(
        &rule,
        direct_dst.fusion_space().unwrap(),
        lhs.fusion_space().unwrap(),
        rhs.fusion_space().unwrap(),
        axes,
    )
    .unwrap();

    eager_tree_transform_into(
        &rule,
        TreeTransformOperation::permute([3], [0, 1, 2]),
        &mut lhs_core,
        &lhs,
        1.0,
        0.0,
    )
    .unwrap();
    eager_tree_transform_into(
        &rule,
        TreeTransformOperation::permute([1, 2, 3], [0]),
        &mut rhs_core,
        &rhs,
        1.0,
        0.0,
    )
    .unwrap();

    let alpha = -1.5;
    let beta = 0.25;
    fusion_contract_into(
        engine,
        &rule,
        &mut direct_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    fusion_contract_into(
        engine,
        &rule,
        &mut expected_dst,
        &lhs_core,
        &rhs_core,
        TensorContractSpec::with_default_output_order(&[1, 2, 3], &[0, 1, 2]),
        (false, false),
        alpha,
        beta,
    )
    .unwrap();

    for (&actual, &expected) in direct_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }

    let mut explicit_dst =
        TestTensor::<f64>::from_vec_with_fusion_space(initial_dst_for_explicit, dst_space.clone())
            .unwrap();
    plan_contract_into(&rule, &plan, &mut explicit_dst, &lhs, &rhs, alpha, beta).unwrap();
    for (&actual, &expected) in explicit_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }

    let mut context_dst =
        TestTensor::<f64>::from_vec_with_fusion_space(initial_dst_for_context, dst_space).unwrap();
    let mut context = TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
    context_contract_into(
        engine,
        &mut context,
        &rule,
        &mut context_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    for (&actual, &expected) in context_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }
    let pinned =
        fixture_prepare_contract(&mut context, &rule, &context_dst, &lhs, &rhs, axes).unwrap();
    crate::probe::take_completed_transformer_activity();
    for _ in 0..2 {
        context_dst
            .data_mut()
            .copy_from_slice(&initial_dst_for_context_replay);
        fixture_execute_prepared(
            &mut context,
            &pinned,
            &mut context_dst,
            &lhs,
            &rhs,
            alpha,
            beta,
        )
        .unwrap();
        for (&actual, &expected) in context_dst.data().iter().zip(expected_dst.data()) {
            assert!((actual - expected).abs() < 1.0e-10);
        }
        // What: a prepared dynamic contraction owns the complete artifact;
        // replay does not consult the completed-transformer cache.
        assert_eq!(
            crate::probe::take_completed_transformer_activity(),
            Default::default()
        );
    }

    let mut automatic_context_dst = TestTensor::<f64>::from_vec_with_dynamic_space(
        initial_dst_for_context_replay.clone(),
        context_dst.dims().to_vec(),
        context_dst.fusion_space().unwrap().as_ref().clone(),
    )
    .unwrap();
    let mut automatic_context =
        TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
    context_contract_into(
        engine,
        &mut automatic_context,
        &rule,
        &mut automatic_context_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    for (&actual, &expected) in automatic_context_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }
    let cached_contract_bits = automatic_context_dst.data().to_vec();

    let mut no_cache_dst = TestTensor::<f64>::from_vec_with_dynamic_space(
        initial_dst_for_context_replay.clone(),
        context_dst.dims().to_vec(),
        context_dst.fusion_space().unwrap().as_ref().clone(),
    )
    .unwrap();
    let mut no_cache_context = TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
    for _ in 0..2 {
        context_contract_into(
            engine,
            &mut no_cache_context,
            &rule,
            &mut no_cache_dst,
            &lhs,
            &rhs,
            axes,
            (false, false),
            alpha,
            beta,
        )
        .unwrap();
        for (&actual, &expected) in no_cache_dst.data().iter().zip(expected_dst.data()) {
            assert!(
                (actual - expected).abs() < 1.0e-10,
                "actual {actual} expected {expected}"
            );
        }
        // What: an independent context changes reuse only, not the
        // destination reduced-block values or floating-point operation order.
        assert_f64_bits_eq(
            "first vs independent-context SU2 non-core contraction",
            no_cache_dst.data(),
            &cached_contract_bits,
        );
        no_cache_dst
            .data_mut()
            .copy_from_slice(&initial_dst_for_context_replay);
    }

    let mut warm_policy_dst = TestTensor::<f64>::from_vec_with_dynamic_space(
        initial_dst_for_context_replay.clone(),
        context_dst.dims().to_vec(),
        context_dst.fusion_space().unwrap().as_ref().clone(),
    )
    .unwrap();
    let mut warm_policy_context =
        TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
    context_contract_into(
        engine,
        &mut warm_policy_context,
        &rule,
        &mut warm_policy_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();

    let mut lru_dst = TestTensor::<f64>::from_vec_with_dynamic_space(
        initial_dst_for_context_replay.clone(),
        context_dst.dims().to_vec(),
        context_dst.fusion_space().unwrap().as_ref().clone(),
    )
    .unwrap();
    let mut lru_context = TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
    context_contract_into(
        engine,
        &mut lru_context,
        &rule,
        &mut lru_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    for (&actual, &expected) in lru_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }

    crate::probe::take_completed_transformer_activity();
    automatic_context_dst
        .data_mut()
        .copy_from_slice(&initial_dst_for_context_replay);
    context_contract_into(
        engine,
        &mut automatic_context,
        &rule,
        &mut automatic_context_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    for (&actual, &expected) in automatic_context_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }
    // What: the warm call plans its route again, as TensorKit's `contract!`
    // does; its output permute is one completed-transformer hit, no build.
    let warm = crate::probe::take_completed_transformer_activity();
    assert_eq!((warm.builds, warm.hits), (0, 1));

    automatic_context_dst
        .data_mut()
        .copy_from_slice(&initial_dst_for_context_replay);
    context_contract_into(
        engine,
        &mut automatic_context,
        &rule,
        &mut automatic_context_dst,
        &lhs,
        &rhs,
        axes,
        (false, false),
        alpha,
        beta,
    )
    .unwrap();
    for (&actual, &expected) in automatic_context_dst.data().iter().zip(expected_dst.data()) {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "actual {actual} expected {expected}"
        );
    }
    // What: the eager route is TensorKit's copyC: a core into the
    // temporary, then one output permute.
    assert!(!automatic_context.last_resolution_is_core());
    assert!(automatic_context.last_resolution_orientation().is_none());
}
