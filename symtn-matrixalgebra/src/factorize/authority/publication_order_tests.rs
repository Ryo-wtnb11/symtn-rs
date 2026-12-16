use super::*;

#[test]
fn checked_factor_pre_commit_error_precedes_publication() {
    const FILTER: &str = "factorize::authority::publication_order_tests::checked_factor_pre_commit_error_precedes_publication";
    if crate::isolation::run_isolated_or_return("SYMTN_FACTOR_PUBLICATION_ORDER", FILTER) {
        return;
    }
    symtn_core::clear_structure_caches();
    let entries = || {
        symtn_core::structure_cache_info(symtn_core::StructureCacheKind::DegeneracyStructure)
            .entries()
    };
    let hom = FusionTreeHomSpace::from_sector_ids([(1, 2)], [(1, 3)]);
    let rule = crate::tests::FactorGenericRule;
    let provider = Arc::new(symtn_core::InfallibleGeneric::new(&rule));
    let authority = CheckedAuthority(&provider);
    let stage = authority.stage(hom.clone()).unwrap();
    let sentinel = OperationError::InvalidArgument {
        message: "placement sentinel",
    };
    let error = authority
        .commit(stage, |_| Err(sentinel.clone()))
        .unwrap_err();
    assert!(
        matches!(error, CheckedGenericFactorPlanError::Operation(ref actual) if actual == &sentinel)
    );
    assert_eq!(entries(), 0);

    let rule = su2_rule();
    let provider = Arc::new(symtn_core::InfallibleGeneric::new(&rule));
    let error = CheckedAuthority(&provider).stage(hom).err().unwrap();
    assert!(matches!(
        error,
        CheckedGenericFactorPlanError::Operation(OperationError::Core(
            CoreError::UnsupportedFusionStyle { .. }
        ))
    ));
    assert_eq!(entries(), 0);
}
