use super::*;
use symtn_core::{
    FermionParityFusionRule, FusionProductSpace, FusionTreeHomSpace, ProductFusionRule, SectorId,
    SectorLeg, U1FusionRule, U1Irrep,
};

fn single_sector_matrix_space<R>(
    rule: &R,
    sector: SectorId,
    codomain_dual: bool,
    domain_dual: bool,
) -> DynamicFusionMapSpace
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64>,
{
    let hom = FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new([(sector, 1)], codomain_dual)]),
        FusionProductSpace::new([SectorLeg::new([(sector, 1)], domain_dual)]),
    );
    DynamicFusionMapSpace::from_final_homspace(rule, hom).unwrap()
}

#[test]
fn rhs_twist_requirement_uses_external_domain_dual_and_product_parity() {
    let fermion = FermionParityFusionRule::new();
    let odd = SectorId::new(1);
    let cases = [
        (false, false, 0, false),
        (true, false, 0, true),
        (false, false, 1, true),
        (false, true, 1, false),
    ];
    for (codomain_dual, domain_dual, rhs_axis, expected) in cases {
        let rhs = single_sector_matrix_space(&fermion, odd, codomain_dual, domain_dual);
        let rhs_axes = [rhs_axis];
        let axes = TensorContractSpec::with_default_output_order(&[0], &rhs_axes);
        // What: codomain uses its stored dual flag, while domain external
        // duality is the inverse of its stored flag.
        assert_eq!(
            rhs_contract_requires_twist(&fermion, &rhs, axes).unwrap(),
            expected
        );
    }

    let fp_u1 =
        ProductFusionRule::<_, _>::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap();
    let odd_charge = fp_u1.encode_component_ids(odd, SectorId::from(U1Irrep::new(0).unwrap()));
    let product = ProductFusionRule::<_, _>::try_new(fp_u1, su2_rule()).unwrap();
    let odd_product = product.encode_component_ids(odd_charge, symtn_core::SectorId::new(0));
    let rhs = single_sector_matrix_space(&product, odd_product, true, false);
    // What: a bosonic U(1) x SU(2) component does not erase the odd fZ2
    // twist on an externally dual product-sector axis.
    assert!(rhs_contract_requires_twist(
        &product,
        &rhs,
        TensorContractSpec::with_default_output_order(&[0], &[0]),
    )
    .unwrap());
}

#[test]
fn storage_core_route_derives_geometry_once() {
    let rule = std::sync::Arc::new(U1FusionRule);
    let zero = SectorId::from(U1Irrep::new(0).unwrap());
    let space = |space| {
        crate::BoundDynamicFusionMapSpace::bind_multiplicity_free(space, rule.clone()).unwrap()
    };
    let lhs = space(single_sector_matrix_space(&*rule, zero, false, false));
    let rhs = space(single_sector_matrix_space(&*rule, zero, false, false));
    let dst = space(single_sector_matrix_space(&*rule, zero, false, false));
    let core_rec = crate::probe::record();

    let route = crate::try_compile_storage_contract_core_route::<_>(
        &dst,
        FusionOperand::direct(lhs.space()),
        FusionOperand::direct(rhs.space()),
        TensorContractSpec::with_default_output_order(&[1], &[0]),
    )
    .unwrap();

    // What: the core rung's one candidate derives each geometry once.
    assert!(route.hit().is_some_and(|core| !core.is_dynamic_tree()));
    assert_eq!(
        (
            core_rec.get(crate::probe::Event::ContractAxisPlanCompile),
            core_rec.get(crate::probe::Event::CoreHomspaceDerivation),
        ),
        (1, 1)
    );
}

mod warm_compile_counts {
    use std::sync::Arc;

    use symtn_core::{
        FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg, U1FusionRule, U1Irrep,
    };
    use symtn_operations::{OutputAxisOrder, TensorContractSpec};

    use crate::contract::{BoundDynamicFusionMapSpace, FusionOperand};
    use crate::probe::{self, Event};
    use crate::{ContractDestinationInit, RuleIdentity, TensorContractFusionExecutionContext};

    type Space = BoundDynamicFusionMapSpace<U1FusionRule>;

    fn space(provider: &Arc<U1FusionRule>, codomain: usize, domain: usize) -> Space {
        let leg = || {
            SectorLeg::new(
                [
                    (SectorId::from(U1Irrep::new(-1).unwrap()), 2),
                    (SectorId::from(U1Irrep::new(0).unwrap()), 3),
                    (SectorId::from(U1Irrep::new(1).unwrap()), 1),
                ],
                false,
            )
        };
        Space::from_final_homspace_multiplicity_free_checked(
            Arc::clone(provider),
            FusionTreeHomSpace::new(
                FusionProductSpace::new((0..codomain).map(|_| leg())),
                FusionProductSpace::new((0..domain).map(|_| leg())),
            ),
        )
        .unwrap()
    }

    /// What one contraction compile did: core preflights, core
    /// destination checks, and permuted or contracted HomSpaces built.
    #[derive(Debug, Eq, PartialEq)]
    struct ContractCompileCounts {
        preflights: usize,
        core_destination_checks: usize,
        derived_homspace_builds: usize,
    }

    /// Counts of the third of three identical calls.
    fn warm_counts(mut call: impl FnMut()) -> ContractCompileCounts {
        call();
        call();
        let rec = probe::record();
        call();
        ContractCompileCounts {
            preflights: rec.get(Event::CoreContractPreflight),
            core_destination_checks: rec.get(Event::CoreHomspaceDerivation),
            derived_homspace_builds: rec.get(Event::DerivedHomspaceBuild),
        }
    }

    #[test]
    fn warm_contract_compile_runs_one_preflight_and_rebuilds_no_homspace() {
        let engine = &mut symtn_dense::CpuEngine::serial();
        // Isolated: the warm counts rely on each transformed source's
        // destination memo staying resident across the three calls, and a
        // concurrent test's cache clear would drop it mid-measurement.
        if crate::test_support::run_isolated_or_return(
            "SYMTN_WARM_COMPILE_COUNTS_ISOLATED",
            "contract::resolution::tests::warm_compile_counts::warm_contract_compile_runs_one_preflight_and_rebuilds_no_homspace",
        ) {
            return;
        }
        let provider = Arc::new(U1FusionRule);
        let lhs = space(&provider, 2, 1);
        let matrix = space(&provider, 1, 1);
        let mut context = TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
        let lhs_data = vec![1.0; lhs.space().required_len().unwrap()];
        let matrix_data = vec![0.5; matrix.space().required_len().unwrap()];
        for output in [[0usize, 1, 2], [1, 0, 2]] {
            let axes = TensorContractSpec::new(&[0], &[1], OutputAxisOrder::from_axes(&output));
            let dst = Space::contracted_multiplicity_free_ordered(
                &lhs,
                &matrix,
                &[0],
                &[1],
                OutputAxisOrder::from_axes(&output),
            )
            .unwrap();
            let mut dst_data = vec![0.0; dst.space().required_len().unwrap()];
            let host = warm_counts(|| {
                context
                    .tensorcontract_prelowered_into(
                        engine,
                        &dst,
                        &mut dst_data,
                        crate::FusionOperand::direct(lhs.space()),
                        &lhs_data,
                        crate::FusionOperand::direct(matrix.space()),
                        &matrix_data,
                        axes,
                        1.0,
                        ContractDestinationInit::Axpby(0.0),
                    )
                    .unwrap();
            });
            let mut core_dst = false;
            let storage = warm_counts(|| {
                let resolution = context
                    .compile_storage_contract_resolution(
                        engine,
                        &dst,
                        FusionOperand::direct(lhs.space()),
                        FusionOperand::direct(matrix.space()),
                        axes,
                    )
                    .unwrap();
                assert!(resolution.is_dynamic_tree());
                core_dst = resolution.direct_destination_inactive_blocks().is_none();
            });
            // What: no core preflight (Host and device share the planner,
            // which rejects every candidate on axes alone), no core
            // destination check
            // for a non-core request, and fewer HomSpaces than TensorKit
            // forms: each transformed source's permuted HomSpace comes
            // from its source's destination memo, so only the core
            // destination is built, when the output transform is not
            // the identity. The fixture covers both output forms.
            assert_eq!(core_dst, output != [0, 1, 2]);
            let core_dst = usize::from(core_dst);
            let expected = ContractCompileCounts {
                preflights: 0,
                core_destination_checks: 0,
                derived_homspace_builds: core_dst,
            };
            assert_eq!(host, expected, "host output order {output:?}");
            assert_eq!(storage, expected, "storage output order {output:?}");
        }
    }

    #[test]
    fn warm_core_compile_checks_the_destination_once_without_building_it() {
        let engine = &mut symtn_dense::CpuEngine::serial();
        let provider = Arc::new(U1FusionRule);
        let lhs = space(&provider, 2, 2);
        let square = space(&provider, 2, 2);
        let dst = Space::contracted_multiplicity_free_ordered(
            &lhs,
            &square,
            &[2, 3],
            &[0, 1],
            OutputAxisOrder::identity(),
        )
        .unwrap();
        let axes = TensorContractSpec::with_default_output_order(&[2, 3], &[0, 1]);
        let mut context = TensorContractFusionExecutionContext::<f64, RuleIdentity>::default();
        let lhs_data = vec![1.0; lhs.space().required_len().unwrap()];
        let square_data = vec![0.5; square.space().required_len().unwrap()];
        let mut dst_data = vec![0.0; dst.space().required_len().unwrap()];
        let counts = warm_counts(|| {
            context
                .tensorcontract_prelowered_into(
                    engine,
                    &dst,
                    &mut dst_data,
                    crate::FusionOperand::direct(lhs.space()),
                    &lhs_data,
                    crate::FusionOperand::direct(square.space()),
                    &square_data,
                    axes,
                    1.0,
                    ContractDestinationInit::Zeroed,
                )
                .unwrap();
        });
        assert_eq!(
            counts,
            ContractCompileCounts {
                preflights: 1,
                core_destination_checks: 1,
                derived_homspace_builds: 0,
            }
        );
    }
}
