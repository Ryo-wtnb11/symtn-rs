use crate::su2::su2_rule;
use std::sync::Arc;
use symtn_core::{
    BraidingStyleKind, CoreError, FusionRule, FusionStyleKind, FusionTreeHomSpace,
    MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols, MultiplicityFreeRigidSymbols,
    RuleIdentity, SectorId, SectorVec, U1FusionRule, ZNFusionRule,
};
use symtn_tensors::{
    BoundDynamicFusionMapSpace, ContractDestinationInit, FusionOperand,
    TensorContractFusionExecutionContext, TensorContractSpec, TreeTransformRuleCacheKey,
};
use symtn_tensors::{OperationError, ValidatedDynamicFusionLayout};

#[derive(Clone)]
struct SymbolOnlyRule {
    identity: RuleIdentity,
    symbol: f64,
}

#[test]
fn su2_tree_transform_key_contains_the_rule_identity() {
    let rule = su2_rule();
    assert_eq!(rule.tree_transform_rule_cache_key(), rule.rule_identity());
}

impl SymbolOnlyRule {
    fn new(symbol: f64) -> Self {
        Self {
            identity: RuleIdentity::new_unique::<Self>(),
            symbol,
        }
    }
}

impl symtn_core::testing::Provider for SymbolOnlyRule {}

impl FusionRule for SymbolOnlyRule {
    fn rule_identity(&self) -> RuleIdentity {
        self.identity.clone()
    }
    fn fusion_style(&self) -> FusionStyleKind {
        FusionStyleKind::Unique
    }
    fn braiding_style(&self) -> BraidingStyleKind {
        BraidingStyleKind::Bosonic
    }
    fn vacuum(&self) -> SectorId {
        SectorId::new(0)
    }
    fn fusion_channels(&self, _: SectorId, _: SectorId) -> SectorVec {
        [SectorId::new(0)].into_iter().collect()
    }
}

impl MultiplicityFreeFusionRule for SymbolOnlyRule {}

impl MultiplicityFreeFusionSymbols for SymbolOnlyRule {
    type Scalar = f64;
    fn f_symbol_scalar(
        &self,
        _: SectorId,
        _: SectorId,
        _: SectorId,
        _: SectorId,
        _: SectorId,
        _: SectorId,
    ) -> f64 {
        self.symbol
    }
    fn r_symbol_scalar(&self, _: SectorId, _: SectorId, _: SectorId) -> f64 {
        self.symbol
    }
}

impl MultiplicityFreeRigidSymbols for SymbolOnlyRule {
    fn dim_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
    fn inv_dim_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
    fn sqrt_dim_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
    fn inv_sqrt_dim_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
    fn twist_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
    fn frobenius_schur_phase_scalar(&self, _: SectorId) -> f64 {
        1.0
    }
}

fn scalar_binding<R>(rule: &R) -> Result<BoundDynamicFusionMapSpace<R>, OperationError>
where
    R: MultiplicityFreeRigidSymbols + Clone,
{
    BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(rule.clone()),
        FusionTreeHomSpace::from_sector_ids([], []),
    )
}

fn bound_scalar_space<R>(rule: &R) -> ValidatedDynamicFusionLayout
where
    R: MultiplicityFreeRigidSymbols + Clone,
{
    scalar_binding(rule).unwrap().validated_layout()
}

/// Rebinds a cached scalar layout to `rule` at the dynamic ingress, the one
/// place a contraction's provider meets its spaces.
fn bind<R>(
    rule: &R,
    layout: &ValidatedDynamicFusionLayout,
) -> Result<BoundDynamicFusionMapSpace<R>, OperationError>
where
    R: MultiplicityFreeRigidSymbols + Clone,
{
    scalar_binding(rule)?.rebind_validated(layout)
}

/// The scalar contraction `dst = 1 * lhs * rhs` with every space bound to
/// `rule`: the error of the first rejected binding, else of the contraction.
fn scalar_contract_error<R>(
    rule: &R,
    dst_space: ValidatedDynamicFusionLayout,
    lhs_space: ValidatedDynamicFusionLayout,
    rhs_space: ValidatedDynamicFusionLayout,
    axes: TensorContractSpec<'_>,
) -> OperationError
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64> + TreeTransformRuleCacheKey + Clone,
    R::Key: 'static + Clone + Eq + std::hash::Hash + Send + Sync,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    let bound = (|| {
        Ok::<_, OperationError>((
            bind(rule, &dst_space)?,
            bind(rule, &lhs_space)?,
            bind(rule, &rhs_space)?,
        ))
    })();
    let (dst, lhs, rhs) = match bound {
        Ok(bound) => bound,
        Err(error) => return error,
    };
    TensorContractFusionExecutionContext::<f64, R::Key>::default()
        .plan_contract(
            engine,
            &dst,
            FusionOperand::direct(lhs.space()),
            FusionOperand::direct(rhs.space()),
            axes.lhs_contracting_axes(),
            axes.rhs_contracting_axes(),
            &[],
        )
        .map(drop)
        .unwrap_err()
}

fn assert_rule_mismatch(error: OperationError) {
    assert!(matches!(
        error,
        OperationError::Core(CoreError::FusionRuleMismatch { .. })
    ));
}

#[test]
fn fusion_contract_rejects_z2_spaces_with_u1_despite_overlapping_sector_ids() {
    let z2 = ZNFusionRule::new(2).unwrap();
    let error = scalar_contract_error(
        &U1FusionRule,
        bound_scalar_space(&z2),
        bound_scalar_space(&z2),
        bound_scalar_space(&z2),
        TensorContractSpec::with_default_output_order(&[], &[]),
    );

    assert_rule_mismatch(error);
}

#[test]
fn fusion_contract_rejects_same_type_rule_with_distinct_identity() {
    let first = SymbolOnlyRule::new(1.0);
    let second = SymbolOnlyRule::new(-1.0);
    let error = scalar_contract_error(
        &second,
        bound_scalar_space(&first),
        bound_scalar_space(&first),
        bound_scalar_space(&first),
        TensorContractSpec::with_default_output_order(&[], &[]),
    );

    assert_rule_mismatch(error);
}

#[test]
fn fusion_contract_bound_same_rule_matches_on_direct_and_fallback_routes() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = ZNFusionRule::new(2).unwrap();
    let space = || bind(&rule, &bound_scalar_space(&rule)).unwrap();
    let (dst_space, lhs, rhs) = (space(), space(), space());
    for lhs_operand in [
        FusionOperand::direct(lhs.space()),
        FusionOperand::adjoint(lhs.space()),
    ] {
        let mut dst = [7.0];
        let rhs_operand = FusionOperand::direct(rhs.space());
        let mut context = TensorContractFusionExecutionContext::<f64, _>::default();
        let resolution = context
            .plan_contract(engine, &dst_space, lhs_operand, rhs_operand, &[], &[], &[])
            .unwrap();
        context
            .execute_contract_resolution_host(
                engine,
                &resolution,
                (dst_space.space().structure(), &mut dst),
                (lhs_operand.storage_space().structure(), &[2.0]),
                (rhs_operand.storage_space().structure(), &[5.0]),
                2.0,
                ContractDestinationInit::Axpby(3.0),
            )
            .unwrap();

        assert_eq!(dst, [41.0]);
    }
}

/// Binds a space built with a since-dropped rule to an equal, independently
/// constructed rule, and rejects a rule over a different category.
fn binds_after_its_producer_drops<R>(make: impl Fn() -> R, other: R)
where
    R: MultiplicityFreeRigidSymbols + Clone,
{
    let space = bound_scalar_space(&make());
    bind(&make(), &space).unwrap();
    assert_rule_mismatch(bind(&other, &space).unwrap_err());
}

#[test]
fn a_space_binds_to_an_equal_rule_after_its_producer_drops() {
    use crate::tables::*;
    use fusion_symbols::table::TableCategory;
    use symtn_core::{
        CategoryRule, EnumeratedCodec, GroupId, LieGroupFusionRule, MultiplicityFreeAdmissionMode,
    };
    type Mf = MultiplicityFreeAdmissionMode;
    let table = |category: TableCategory| {
        CategoryRule::try_new(category, EnumeratedCodec::<Mf>::new()).unwrap()
    };
    binds_after_its_producer_drops(
        || table(TableCategory::fibonacci()),
        table(TableCategory::ising()),
    );
    let lie = |group| LieGroupFusionRule::<Mf>::new(group).unwrap();
    binds_after_its_producer_drops(
        || lie(GroupId::su(2).unwrap()),
        lie(GroupId::so(3).unwrap()),
    );
    binds_after_its_producer_drops(
        || ZNFusionRule::new(3).unwrap(),
        ZNFusionRule::new(4).unwrap(),
    );
    binds_after_its_producer_drops(table_fibonacci, table_ising());
}

#[test]
fn a_validated_layout_rebinds_to_an_equal_rule_after_its_binding_drops() {
    use symtn_core::{CheckedGenericAdmissionMode, GroupId, LieGroupFusionRule};
    let bound = |group| {
        BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(
            Arc::new(LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(group).unwrap()),
            FusionTreeHomSpace::from_sector_ids([], []),
        )
        .unwrap()
    };
    let layout = bound(GroupId::su(2).unwrap()).validated_layout();
    bound(GroupId::su(2).unwrap())
        .rebind_validated(&layout)
        .unwrap();
    assert_rule_mismatch(
        bound(GroupId::so(3).unwrap())
            .rebind_validated(&layout)
            .unwrap_err(),
    );
}
