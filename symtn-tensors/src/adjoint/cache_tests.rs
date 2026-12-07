use super::*;
use num_complex::Complex64;
use std::cell::Cell;
use std::ops::{Add, Mul};
use symtn_core::{
    FermionParityFusionRule, FermionParityIrrep, FusionProductSpace, ProductFusionRule,
    ProductSectorCodec, SectorId, SectorLeg, TensorKitProductCodec, U1FusionRule, U1Irrep,
};

type Fz2U1Rule = ProductFusionRule<FermionParityFusionRule, U1FusionRule>;
type TripleRule = ProductFusionRule<Fz2U1Rule, Su2Rule>;

thread_local! {
    static LOWERED_PRIMER_CALLS: Cell<usize> = const { Cell::new(0) };
    static OUTPUT_ZERO_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OutputObservedValue(f64);

impl Add for OutputObservedValue {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl num_traits::Zero for OutputObservedValue {
    fn zero() -> Self {
        OUTPUT_ZERO_CALLS.with(|calls| calls.set(calls.get() + 1));
        Self(0.0)
    }

    fn is_zero(&self) -> bool {
        self.0 == 0.0
    }
}

impl Mul for OutputObservedValue {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0)
    }
}

impl num_traits::One for OutputObservedValue {
    fn one() -> Self {
        Self(1.0)
    }
}

impl strided_kernel::ElementOpApply for OutputObservedValue {}

impl ConjugateValue for OutputObservedValue {
    fn maybe_conj(self, _conjugate: bool) -> Self {
        self
    }
}

use super::generic_toy_fusion::ToyGenericRule;
use crate::tests::TestTensor;

fn triple_rule() -> TripleRule {
    TripleRule::try_new(
        Fz2U1Rule::try_new(FermionParityFusionRule::new(), U1FusionRule).unwrap(),
        su2_rule(),
    )
    .unwrap()
}

fn triple_sector(parity: u8, charge: i32, twice_spin: usize) -> SectorId {
    TensorKitProductCodec::encode(
        TensorKitProductCodec::encode(
            SectorId::from(if parity == 1 {
                FermionParityIrrep::ODD
            } else {
                FermionParityIrrep::EVEN
            }),
            SectorId::from(U1Irrep::new(charge).unwrap()),
        ),
        symtn_core::SectorId::new(twice_spin),
    )
}

fn triple_source(rule: &TripleRule) -> DynamicFusionMapSpace {
    let vacuum = triple_sector(0, 0, 0);
    let charged = triple_sector(1, 1, 1);
    let leg = |dual| SectorLeg::new([(vacuum, 1), (charged, 1)], dual);
    let hom = FusionTreeHomSpace::new(
        FusionProductSpace::new([leg(false), leg(true)]),
        FusionProductSpace::new([leg(true), leg(false)]),
    );
    checked_layout_primer(rule, &hom).unwrap();
    DynamicFusionMapSpace::from_final_homspace(rule, hom).unwrap()
}

fn counting_primer(
    rule: &TripleRule,
    request: MetadataRequest<'_>,
) -> Result<MetadataOutput, OperationError> {
    LOWERED_PRIMER_CALLS.with(|calls| calls.set(calls.get() + 1));
    checked_metadata_dispatcher(rule, request)
}

// Single-charge U(1) source: one coupled sector, block shape [deg, deg].
fn u1_source(charge: i32, deg: usize) -> DynamicFusionMapSpace {
    let rule = U1FusionRule;
    let sid = SectorId::from(U1Irrep::new(charge).unwrap());
    let leg = || FusionProductSpace::new([SectorLeg::new([(sid, deg)], false)]);
    let hom = FusionTreeHomSpace::new(leg(), leg());
    DynamicFusionMapSpace::from_final_homspace(&rule, hom).unwrap()
}

fn toy_generic_bound<const ID: u8>() -> BoundDynamicFusionMapSpace<ToyGenericRule<ID>> {
    let one = SectorId::new(1);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([
            SectorLeg::new([(one, 2)], false),
            SectorLeg::new([(one, 3)], false),
        ]),
        FusionProductSpace::new([SectorLeg::new([(one, 5)], false)]),
    );
    let provider = Arc::new(ToyGenericRule::<ID>);
    let count = homspace
        .fusion_tree_keys_generic(provider.as_ref())
        .unwrap()
        .len();
    assert_eq!(count, 2);
    BoundDynamicFusionMapSpace::from_final_homspace_generic(provider, homspace).unwrap()
}

fn u1_tensor() -> TestTensor<OutputObservedValue> {
    let rule = U1FusionRule;
    let one = SectorId::from(U1Irrep::new(1).unwrap());
    let leg = || FusionProductSpace::new([SectorLeg::new([(one, 2)], false)]);
    let homspace = FusionTreeHomSpace::new(leg(), leg());
    let space = DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap();
    let len = space.required_len().unwrap();
    TestTensor::from_vec_with_fusion_space(vec![OutputObservedValue(1.0); len], space).unwrap()
}

fn canonical_dynamic_source<R>(rule: &R, homspace: FusionTreeHomSpace) -> DynamicFusionMapSpace
where
    R: MultiplicityFreeRigidSymbols,
{
    DynamicFusionMapSpace::from_final_homspace(rule, homspace).unwrap()
}

fn assert_complete_structure_eq(actual: &BlockStructure, expected: &BlockStructure) {
    assert_eq!(actual, expected);
    assert_eq!(actual.rank(), expected.rank());
    assert_eq!(actual.block_count(), expected.block_count());
    assert_eq!(
        actual.required_len().unwrap(),
        expected.required_len().unwrap()
    );
    for index in 0..expected.block_count() {
        let actual = actual.block(index).unwrap();
        let expected = expected.block(index).unwrap();
        assert_eq!(actual.key(), expected.key());
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.strides(), expected.strides());
        assert_eq!(actual.offset(), expected.offset());
    }
}

fn adjoint_data_oracle(
    source: &DynamicFusionMapSpace,
    target: &BlockStructure,
    data: &[Complex64],
) -> Vec<Complex64> {
    let nout = source.nout();
    let nin = source.nin();
    let mut result = vec![Complex64::new(0.0, 0.0); target.required_len().unwrap()];
    for index in 0..target.block_count() {
        let target_block = target.block(index).unwrap();
        let BlockKey::FusionTree(target_key) = target_block.key() else {
            panic!("adjoint oracle requires fusion-tree blocks");
        };
        let source_key = FusionTreePairKey::pair(
            target_key.domain_tree().clone(),
            target_key.codomain_tree().clone(),
        );
        let source_index = source
            .structure()
            .find_block_index_by_fusion_tree_pair(&source_key)
            .unwrap();
        let source_block = source.structure().block(source_index).unwrap();
        let mut indices = vec![0usize; target_block.shape().len()];
        let count = target_block.shape().iter().product::<usize>();
        for _ in 0..count {
            let target_position = target_block.offset()
                + indices
                    .iter()
                    .zip(target_block.strides())
                    .map(|(&axis, &stride)| axis * stride)
                    .sum::<usize>();
            let source_position = source_block.offset()
                + indices[nin..]
                    .iter()
                    .zip(&source_block.strides()[..nout])
                    .map(|(&axis, &stride)| axis * stride)
                    .sum::<usize>()
                + indices[..nin]
                    .iter()
                    .zip(&source_block.strides()[nout..])
                    .map(|(&axis, &stride)| axis * stride)
                    .sum::<usize>();
            result[target_position] = data[source_position].conj();
            for (axis, index) in indices.iter_mut().enumerate() {
                *index += 1;
                if *index < target_block.shape()[axis] {
                    break;
                }
                *index = 0;
            }
        }
    }
    result
}

fn assert_rank_one_final_layout<R>(
    rule: &R,
    sector: SectorId,
    codomain_degeneracy: usize,
    domain_degeneracy: usize,
    codomain_dual: bool,
    domain_dual: bool,
) where
    R: MultiplicityFreeRigidSymbols,
{
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new(
            [(sector, codomain_degeneracy)],
            codomain_dual,
        )]),
        FusionProductSpace::new([SectorLeg::new([(sector, domain_degeneracy)], domain_dual)]),
    );
    let source = canonical_dynamic_source(rule, homspace.clone());
    let data = (0..source.required_len().unwrap())
        .map(|index| Complex64::new(index as f64 + 1.0, index as f64 + 0.25))
        .collect::<Vec<_>>();
    let (stepwise_homspace, stepwise) =
        build_adjoint_space_dyn_stepwise_oracle(rule, &source, encoded_layout_primer::<R>).unwrap();
    let expected_data = adjoint_data_oracle(&source, &stepwise, &data);

    let (dynamic, dynamic_data) = adjoint_dyn(rule, &source, &data).unwrap();
    assert_complete_structure_eq(dynamic.structure(), &stepwise);
    assert_eq!(dynamic.nout(), 1);
    assert_eq!(dynamic.nin(), 1);
    assert_eq!(dynamic.homspace(), &stepwise_homspace);
    assert_eq!(dynamic_data, expected_data);
}

#[test]
fn final_homspace_is_the_adjoint_layout_authority_for_rank_one_rules() {
    let su2_provider_rule = su2_rule();
    // What: asymmetric U(1), half-integer SU(2), and odd fZ2 typed and
    // dynamic daggers preserve the complete layout and conjugate
    // transpose numbers without a pivotal or fermionic phase.
    assert_rank_one_final_layout(
        &U1FusionRule,
        SectorId::from(U1Irrep::new(1).unwrap()),
        2,
        3,
        false,
        false,
    );
    assert_rank_one_final_layout(
        &su2_provider_rule,
        symtn_core::SectorId::new(1),
        3,
        2,
        false,
        true,
    );
    assert_rank_one_final_layout(
        &FermionParityFusionRule::new(),
        SectorId::from(FermionParityIrrep::ODD),
        2,
        3,
        true,
        false,
    );
}

#[test]
fn final_homspace_is_the_adjoint_layout_authority_for_product_rule() {
    // What: a mixed-duality fZ2 x U(1) x SU(2) tensor keeps every ordered
    // block key, shape, stride, offset, and number from the independent
    // source-shape oracle, with no extra categorical phase.
    let rule = triple_rule();
    let vacuum = triple_sector(0, 0, 0);
    let charged = triple_sector(1, 1, 1);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([
            SectorLeg::new([(vacuum, 1), (charged, 2)], false),
            SectorLeg::new([(vacuum, 2), (charged, 1)], true),
        ]),
        FusionProductSpace::new([
            SectorLeg::new([(vacuum, 1), (charged, 3)], true),
            SectorLeg::new([(vacuum, 2), (charged, 2)], false),
        ]),
    );
    let source = canonical_dynamic_source(&rule, homspace.clone());
    assert!(source.structure().block_count() > 1);
    let data = (0..source.required_len().unwrap())
        .map(|index| Complex64::new(index as f64 + 0.5, index as f64 + 0.125))
        .collect::<Vec<_>>();
    let (stepwise_homspace, stepwise) = build_adjoint_space_dyn_stepwise_oracle(
        &rule,
        &source,
        encoded_layout_primer::<TripleRule>,
    )
    .unwrap();
    let expected_data = adjoint_data_oracle(&source, &stepwise, &data);

    let (dynamic, dynamic_data) = adjoint_dyn(&rule, &source, &data).unwrap();
    assert_complete_structure_eq(dynamic.structure(), &stepwise);
    assert_eq!(dynamic.nout(), 2);
    assert_eq!(dynamic.nin(), 2);
    assert_eq!(dynamic.homspace(), &stepwise_homspace);
    assert_eq!(dynamic_data, expected_data);
}

#[test]
fn eager_adjoint_rejects_inexact_storage_before_target_work() {
    // What: short and oversized ordinary storage fail before target
    // preparation, layout publication, or output zero-fill.
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    symtn_core::clear_structure_caches();
    symtn_core::clear_structure_caches();
    let rule = triple_rule();
    let source =
        BoundDynamicFusionMapSpace::bind_multiplicity_free(triple_source(&rule), Arc::new(rule))
            .unwrap()
            .with_test_layout_primer(counting_primer);
    let expected = source.space().required_len().unwrap();

    for actual in [expected - 1, expected + 1] {
        LOWERED_PRIMER_CALLS.with(|calls| calls.set(0));
        OUTPUT_ZERO_CALLS.with(|calls| calls.set(0));
        let data = vec![OutputObservedValue(1.0); actual];

        let error = adjoint_bound_dyn(&source, &data).unwrap_err();

        assert_eq!(
            error,
            OperationError::ElementCountMismatch { expected, actual }
        );
        assert_eq!(LOWERED_PRIMER_CALLS.with(Cell::get), 0);
        assert_eq!(OUTPUT_ZERO_CALLS.with(Cell::get), 0);
    }
}

#[test]
fn eager_adjoint_keeps_rule_mismatch_precedence_over_extent() {
    let su2_provider_rule = su2_rule();
    // What: source rule validation remains the first eager-adjoint error
    // even when raw storage is also short.
    let source = u1_source(1, 2);
    let error = adjoint_dyn(&su2_provider_rule, &source, &[] as &[f64]).unwrap_err();
    assert!(matches!(
        error,
        OperationError::Core(CoreError::FusionRuleMismatch { .. })
    ));
}

#[test]
fn generic_eager_adjoint_enforces_the_same_extent_boundary() {
    // What: a genuinely outer-multiplicity dynamic space accepts exact
    // storage and rejects short/oversized storage before output zero-fill.
    let source = toy_generic_bound::<1>();
    let expected = source.space().required_len().unwrap();
    let (_, exact) =
        adjoint_bound_dyn_generic(&source, &vec![OutputObservedValue(1.0); expected]).unwrap();
    assert_eq!(exact.len(), expected);

    for actual in [expected - 1, expected + 1] {
        OUTPUT_ZERO_CALLS.with(|calls| calls.set(0));
        let data = vec![OutputObservedValue(1.0); actual];
        let error = adjoint_bound_dyn_generic(&source, &data).unwrap_err();
        assert_eq!(
            error,
            OperationError::ElementCountMismatch { expected, actual }
        );
        assert_eq!(OUTPUT_ZERO_CALLS.with(Cell::get), 0);
    }

    let wrong_rule = ToyGenericRule::<2>;
    let error = adjoint_dyn_generic(&wrong_rule, source.space(), &[] as &[OutputObservedValue])
        .unwrap_err();
    assert!(matches!(
        error,
        OperationError::Core(CoreError::FusionRuleMismatch { .. })
    ));
}

#[test]
fn generic_adjoint_final_homspace_matches_reconstructed_layout() {
    // What: a genuine outer-multiplicity adjoint keeps the reconstructed tree
    // order, shapes, strides, offsets, and storage length when its target
    // layout is derived directly from the swapped final HomSpace.
    let source = toy_generic_bound::<1>();
    let source_space = source.space();
    let homspace = source_space.homspace();
    let adjoint_hom =
        FusionTreeHomSpace::new(homspace.domain().clone(), homspace.codomain().clone());
    let reconstructed =
        DynamicFusionMapSpace::from_final_homspace_generic(source.provider(), adjoint_hom).unwrap();

    let canonical = adjoint_space_dyn_generic(source.provider(), source_space).unwrap();

    assert_complete_structure_eq(canonical.structure(), reconstructed.structure());
    assert_eq!(canonical.homspace(), reconstructed.homspace());
}

#[test]
fn eager_adjoint_accepts_exact_storage() {
    // What: the eager adjoint keeps its ordinary exact-storage path.
    let exact = u1_tensor();
    let expected = exact.structure().required_len().unwrap();
    OUTPUT_ZERO_CALLS.with(|calls| calls.set(0));
    let output = exact.adjoint(&U1FusionRule).unwrap();
    assert_eq!(output.data().len(), expected);
    // The canonical output tiles its storage, so no element is
    // zero-filled before its block overwrites it.
    assert_eq!(OUTPUT_ZERO_CALLS.with(Cell::get), 0);
}

#[test]
fn repeated_metadata_calls_ignore_global_operation_cache_reset() {
    // What: repeated eager metadata builds retain the complete structural
    // result before and after an unrelated global operation-cache reset.
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rule = U1FusionRule;
    let src = u1_source(1, 2);
    let first = adjoint_space_dyn(&rule, &src).unwrap();
    let second = adjoint_space_dyn(&rule, &src).unwrap();
    symtn_core::clear_structure_caches();
    let after_reset = adjoint_space_dyn(&rule, &src).unwrap();

    assert_eq!(first.homspace(), second.homspace());
    assert_eq!(first.homspace(), after_reset.homspace());
    assert_complete_structure_eq(first.structure(), second.structure());
    assert_complete_structure_eq(first.structure(), after_reset.structure());
}

#[test]
fn lowered_adjoint_metadata_and_eager_data_match_encoded() {
    // What: one lowered eager metadata build and eager materialization
    // preserve the encoded oracle's layout and data.
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    symtn_core::clear_structure_caches();
    symtn_core::clear_structure_caches();
    let rule = triple_rule();
    let source = triple_source(&rule);

    LOWERED_PRIMER_CALLS.with(|calls| calls.set(0));
    let lowered = adjoint_space_dyn_with_primer(&rule, &source, counting_primer).unwrap();
    assert_eq!(LOWERED_PRIMER_CALLS.with(Cell::get), 1);
    symtn_core::clear_structure_caches();
    symtn_core::clear_structure_caches();
    let encoded_lazy = adjoint_space_dyn(&rule, &source).unwrap();
    assert_eq!(lowered, encoded_lazy);

    let data = (0..source.required_len().unwrap())
        .map(|index| index as f64 + 0.25)
        .collect::<Vec<_>>();
    symtn_core::clear_structure_caches();
    symtn_core::clear_structure_caches();
    let (lowered_space, lowered_data) = adjoint_dyn_with_primer(
        &rule,
        &source,
        &data,
        checked_metadata_dispatcher::<TripleRule>,
    )
    .unwrap();
    symtn_core::clear_structure_caches();
    symtn_core::clear_structure_caches();
    let (encoded_space, encoded_data) = adjoint_dyn(&rule, &source, &data).unwrap();
    assert_eq!(lowered_space, encoded_space);
    assert_eq!(lowered_data, encoded_data);
}

/// Generic dynamic-rank adjoint that retains the exact provider allocation of
/// its checked source space.
pub fn adjoint_bound_dyn_generic<R, D>(
    space: &BoundDynamicFusionMapSpace<R>,
    data: &[D],
) -> Result<(BoundDynamicFusionMapSpace<R>, Vec<D>), OperationError>
where
    R: FusionRule,
    D: AdjointScalar,
{
    let (output, data) = adjoint_dyn_generic(space.provider(), space.space(), data)?;
    let output =
        BoundDynamicFusionMapSpace::from_derived(Arc::clone(space.provider_arc()), output)?;
    Ok((output, data))
}

/// The adjoint hom space and its layout, each block shape read from the
/// source storage.
fn build_adjoint_space_dyn_stepwise_oracle<R>(
    rule: &R,
    space: &DynamicFusionMapSpace,
    primer: LayoutKeyBuilder<R>,
) -> Result<(FusionTreeHomSpace, BlockStructure), OperationError>
where
    R: MultiplicityFreeRigidSymbols,
{
    let nout = space.nout();
    let homspace = space.homspace();
    let adjoint_hom =
        FusionTreeHomSpace::new(homspace.domain().clone(), homspace.codomain().clone());
    let structure = Arc::clone(space.structure());
    let prepared = dispatch_prepare(primer, rule, &adjoint_hom)?;
    let keys = prepared.keys(rule, &adjoint_hom);
    let blocks = keys
        .iter()
        .map(|key| {
            let source_key = BlockKey::FusionTree(FusionTreePairKey::pair(
                key.domain_tree().clone(),
                key.codomain_tree().clone(),
            ));
            let index = structure
                .find_block_index_by_key(&source_key)
                .ok_or_else(|| OperationError::MissingBlockKey {
                    key: Box::new(source_key.clone()),
                })?;
            let source_shape = structure
                .block(index)
                .map_err(OperationError::from_core_preserving_context)?
                .shape();
            let mut shape = source_shape[nout..].to_vec();
            shape.extend_from_slice(&source_shape[..nout]);
            Ok((key.clone(), shape))
        })
        .collect::<Result<Vec<_>, OperationError>>()?;
    // Why not the final-HomSpace builder: this oracle derives each adjoint
    // block shape from the source storage, independently of the adjoint legs.
    let adjoint_structure = BlockStructure::coupled_sector_matrix_with_keys(
        rule,
        adjoint_hom.codomain().len(),
        adjoint_hom.rank(),
        blocks,
    )
    .map_err(OperationError::from_core_preserving_context)?;
    Ok((adjoint_hom, adjoint_structure))
}
