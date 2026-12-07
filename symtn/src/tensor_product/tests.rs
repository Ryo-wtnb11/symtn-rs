use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use symtn_dense::Engine;

use crate::typed::ContractSpec;
use symtn_matrixalgebra::SectorSpectrum;

use symtn_core::{
    BlockKey, BlockSpec, BlockStructure, BraidingStyleKind, CheckedGenericFusion,
    CheckedGenericRigidSymbols, CoreError, FusionProductSpace, FusionRule, FusionStyleKind,
    FusionTreeHomSpace, FusionTreeKey, FusionTreePairKey, GenericFArray, GenericRMatrix,
    MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols, MultiplicityFreeRigidSymbols,
    RuleIdentity, SectorId, SectorLeg, SectorVec, ZNFusionRule,
};
use symtn_tensors::{
    BoundDynamicFusionMapSpace, FusionOperand, OutputAxisOrder, TreeTransformOperation,
};

use super::{scatter_tensor_product_block, tensorproduct_owned_checked_generic};
use crate::runtime::Ctx;
use crate::typed::probe::{self, Event, Fault};

struct CheckedTensorProductSpy {
    algebra_queries: AtomicUsize,
    f_queries: AtomicUsize,
}

impl CheckedTensorProductSpy {
    fn reset(&self) {
        self.algebra_queries.store(0, Ordering::Relaxed);
        self.f_queries.store(0, Ordering::Relaxed);
    }
}

impl symtn_core::testing::Provider for CheckedTensorProductSpy {}

impl CheckedGenericFusion for CheckedTensorProductSpy {
    type Error = Infallible;

    fn rule_identity(&self) -> RuleIdentity {
        RuleIdentity::of_type::<Self>()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        FusionStyleKind::Generic
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        BraidingStyleKind::Bosonic
    }

    fn vacuum(&self) -> SectorId {
        SectorId::new(0)
    }

    fn try_dual(&self, sector: SectorId) -> Result<SectorId, Self::Error> {
        self.algebra_queries.fetch_add(1, Ordering::Relaxed);
        Ok(sector)
    }

    fn try_fusion_channels(
        &self,
        _left: SectorId,
        _right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        self.algebra_queries.fetch_add(1, Ordering::Relaxed);
        Ok([SectorId::new(0)].into_iter().collect())
    }

    fn try_fusion_channels_in_table(
        &self,
        left: SectorId,
        right: SectorId,
    ) -> Result<SectorVec, Self::Error> {
        self.try_fusion_channels(left, right)
    }

    fn try_nsymbol(
        &self,
        _left: SectorId,
        _right: SectorId,
        _coupled: SectorId,
    ) -> Result<usize, Self::Error> {
        self.algebra_queries.fetch_add(1, Ordering::Relaxed);
        Ok(1)
    }
}

impl CheckedGenericRigidSymbols for CheckedTensorProductSpy {
    type Scalar = f64;

    fn try_sqrt_dim_scalar(&self, _sector: SectorId) -> Result<f64, Self::Error> {
        Ok(1.0)
    }

    fn try_inv_sqrt_dim_scalar(&self, _sector: SectorId) -> Result<f64, Self::Error> {
        Ok(1.0)
    }

    fn try_frobenius_schur_phase_scalar(&self, _sector: SectorId) -> Result<f64, Self::Error> {
        Ok(1.0)
    }

    fn try_f_symbol_generic(
        &self,
        _a: SectorId,
        _b: SectorId,
        _c: SectorId,
        _d: SectorId,
        _e: SectorId,
        _f: SectorId,
    ) -> Result<GenericFArray<f64>, Self::Error> {
        self.f_queries.fetch_add(1, Ordering::Relaxed);
        Ok(GenericFArray::new(vec![1.0], (1, 1, 1, 1)))
    }

    fn try_r_symbol_generic(
        &self,
        _a: SectorId,
        _b: SectorId,
        _c: SectorId,
    ) -> Result<GenericRMatrix<f64>, Self::Error> {
        Ok(GenericRMatrix::new(vec![1.0], 1, 1))
    }
}

fn checked_tensor_product_source(
    provider: Arc<CheckedTensorProductSpy>,
) -> (
    BoundDynamicFusionMapSpace<CheckedTensorProductSpy>,
    Vec<f64>,
) {
    let leg = || SectorLeg::new([(SectorId::new(0), 1)], false);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([leg(), leg()]),
        FusionProductSpace::new([leg(), leg()]),
    );
    let space = BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(provider, homspace)
        .unwrap();
    let data = vec![1.0; space.space().required_len().unwrap()];
    (space, data)
}

#[test]
fn tensor_product_source_validator_rejects_a_later_malformed_key() {
    let sector = SectorId::new(0);
    let tree = FusionTreeKey::try_new_for_rule(
        &ZNFusionRule::new(2).unwrap(),
        [sector],
        sector,
        [false],
        [],
        [],
    )
    .unwrap();
    let valid = BlockSpec::column_major_with_key(
        BlockKey::FusionTree(FusionTreePairKey::pair(tree.clone(), tree)),
        vec![1, 1],
        0,
    )
    .unwrap();
    let rank_zero =
        FusionTreeKey::try_new_for_rule(&ZNFusionRule::new(2).unwrap(), [], sector, [], [], [])
            .unwrap();
    let malformed = BlockSpec::column_major_with_key(
        BlockKey::FusionTree(FusionTreePairKey::pair(rank_zero.clone(), rank_zero)),
        vec![1, 1],
        1,
    )
    .unwrap();
    let structure = BlockStructure::from_blocks(vec![valid, malformed]).unwrap();

    let error = super::validate_tensor_product_source_structure::<Infallible>("rhs", &structure)
        .unwrap_err();

    assert!(matches!(
        error,
        super::CheckedGenericTensorProductError::Core(CoreError::StructureRankMismatch {
            expected: 2,
            actual: 0
        })
    ));
}

#[test]
fn checked_tensor_product_late_scatter_failure_precedes_publication() {
    let provider = Arc::new(CheckedTensorProductSpy {
        algebra_queries: AtomicUsize::new(0),
        f_queries: AtomicUsize::new(0),
    });
    let (source, data) = checked_tensor_product_source(Arc::clone(&provider));
    provider.reset();
    let commits = probe::record();
    probe::arm(Fault::TensorProductScatter, 1);

    let error = tensorproduct_owned_checked_generic(&source, &data, &source, &data).unwrap_err();

    assert!(matches!(
        error,
        super::CheckedGenericTensorProductError::Operation(_)
    ));
    assert!(provider.algebra_queries.load(Ordering::Relaxed) > 0);
    assert!(provider.f_queries.load(Ordering::Relaxed) > 0);
    assert_eq!(commits.get(Event::TensorProductCommit), 0);
}

#[test]
fn tensor_product_scatter_accumulates_asymmetric_strided_blocks() {
    // What: two contributions to one destination add rather than
    // overwrite. The gapped source layouts make a contiguous-slice
    // shortcut fail, and the unequal shapes pin the external order.
    let lhs_structure = BlockStructure::from_blocks(vec![BlockSpec::with_key(
        BlockKey::trivial(),
        vec![2, 3],
        vec![2, 5],
        0,
    )
    .unwrap()])
    .unwrap();
    let rhs_structure = BlockStructure::from_blocks(vec![BlockSpec::with_key(
        BlockKey::trivial(),
        vec![4, 2],
        vec![1, 7],
        0,
    )
    .unwrap()])
    .unwrap();
    let destination_structure = BlockStructure::trivial(&[2, 4, 3, 2]).unwrap();
    let lhs_block = lhs_structure.only_block().unwrap();
    let rhs_block = rhs_structure.only_block().unwrap();
    let destination_block = destination_structure.only_block().unwrap();
    let mut lhs = vec![f64::NAN; 13];
    let mut rhs = vec![f64::NAN; 11];
    for j in 0..3 {
        for i in 0..2 {
            lhs[i * 2 + j * 5] = (1 + i + 10 * j) as f64;
        }
    }
    for j in 0..2 {
        for i in 0..4 {
            rhs[i + j * 7] = (2 + i + 10 * j) as f64;
        }
    }
    let mut actual = vec![0.0; 48];
    for _ in 0..2 {
        scatter_tensor_product_block(
            &lhs,
            lhs_block,
            1,
            &rhs,
            rhs_block,
            1,
            &mut actual,
            destination_block,
            0.5,
        )
        .unwrap();
    }

    let mut expected = vec![0.0; 48];
    for rhs_domain in 0..2 {
        for lhs_domain in 0..3 {
            for rhs_codomain in 0..4 {
                for lhs_codomain in 0..2 {
                    let position =
                        lhs_codomain + 2 * rhs_codomain + 8 * lhs_domain + 24 * rhs_domain;
                    expected[position] = (1 + lhs_codomain + 10 * lhs_domain) as f64
                        * (2 + rhs_codomain + 10 * rhs_domain) as f64;
                }
            }
        }
    }
    assert_eq!(actual, expected);
}

/// Deliberately outside the user-layer rule enum: this exercises the typed
/// core with a provider an application can define without `LoweredMultiplicityFreeAlgebra`.
struct ExternalZ2<const R_SCALE: u8>;

impl<const R_SCALE: u8> symtn_core::testing::Provider for ExternalZ2<R_SCALE> {}

impl<const R_SCALE: u8> FusionRule for ExternalZ2<R_SCALE> {
    fn rule_identity(&self) -> RuleIdentity {
        RuleIdentity::of_type::<Self>()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        ZNFusionRule::new(2).unwrap().fusion_style()
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        ZNFusionRule::new(2).unwrap().braiding_style()
    }

    fn vacuum(&self) -> SectorId {
        ZNFusionRule::new(2).unwrap().vacuum()
    }

    fn dual(&self, sector: SectorId) -> SectorId {
        ZNFusionRule::new(2).unwrap().dual(sector)
    }

    fn fusion_channels(&self, left: SectorId, right: SectorId) -> SectorVec {
        ZNFusionRule::new(2).unwrap().fusion_channels(left, right)
    }
}

impl<const R_SCALE: u8> MultiplicityFreeFusionRule for ExternalZ2<R_SCALE> {}

impl<const R_SCALE: u8> MultiplicityFreeFusionSymbols for ExternalZ2<R_SCALE> {
    type Scalar = f64;

    fn has_trivial_associator_gauge(&self) -> bool {
        ZNFusionRule::new(2).unwrap().has_trivial_associator_gauge()
    }

    fn f_symbol_scalar(
        &self,
        left: SectorId,
        middle: SectorId,
        right: SectorId,
        coupled: SectorId,
        left_coupled: SectorId,
        right_coupled: SectorId,
    ) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().f_symbol_scalar(
            left,
            middle,
            right,
            coupled,
            left_coupled,
            right_coupled,
        )
    }

    fn r_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2)
            .unwrap()
            .r_symbol_scalar(left, right, coupled)
            * match R_SCALE {
                1 => 1e-100,
                2 => 1e100,
                _ => 1.0,
            }
    }
}

impl<const R_SCALE: u8> MultiplicityFreeRigidSymbols for ExternalZ2<R_SCALE> {
    fn dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().dim_scalar(sector)
    }

    fn inv_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().inv_dim_scalar(sector)
    }

    fn sqrt_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().sqrt_dim_scalar(sector)
    }

    fn inv_sqrt_dim_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().inv_sqrt_dim_scalar(sector)
    }

    fn twist_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2).unwrap().twist_scalar(sector)
    }

    fn frobenius_schur_phase_scalar(&self, sector: SectorId) -> Self::Scalar {
        ZNFusionRule::new(2)
            .unwrap()
            .frobenius_schur_phase_scalar(sector)
    }
}

/// Compiles the rank-one braid of a two-sector bond with each source
/// block sent to the destination block of its shape (the degeneracies
/// differ, so the shape names the braided sector), runs the compact
/// route, and checks value i of each spectrum entry at offset +
/// i * (row stride + column stride) of that destination block. Returns
/// whether some destination sits at another ordinal than its source.
/// The compact braid's dense result: [`super::bond_spectrum`] with
/// representability required, densified on the destination.
fn braid_bond_data<D: crate::typed::ScalarOps>(
    source: &symtn_tensors::DynamicFusionMapSpace,
    destination: &symtn_tensors::DynamicFusionMapSpace,
    compiled: &symtn_tensors::TreeTransformStructure<f64>,
    spectrum: &[SectorSpectrum<D>],
) -> Option<Vec<D>> {
    let carried = super::bond_spectrum(
        source.structure(),
        destination.structure(),
        compiled,
        spectrum,
        true,
    )?;
    Some(symtn_matrixalgebra::seam::diagonal_bond_data(destination, &carried, &|v| v).unwrap())
}

macro_rules! check_compact_braid_diagonal {
    ($provider:expr, $sectors:expr) => {{
        let provider = Arc::new($provider);
        let sectors: [(SectorId, usize); 2] = $sectors;
        let leg = SectorLeg::new(sectors, false);
        let source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
            Arc::clone(&provider),
            symtn_core::FusionTreeHomSpace::new(
                FusionProductSpace::new([leg.clone()]),
                FusionProductSpace::new([leg]),
            ),
        )
        .unwrap();
        let operation = TreeTransformOperation::braid([1], [0], [0], [1]);
        let destination = source.transformed_multiplicity_free(&operation).unwrap();
        let sources = source.space().structure();
        let destinations = destination.space().structure();
        let spectrum = sectors.map(|(sector, n)| SectorSpectrum {
            sector,
            values: (0..n).map(|i| 1.0 + i as f64).collect::<Vec<f64>>(),
        });
        let coefficients = [2.0, -0.5];
        let targets = (0..2)
            .map(|index| {
                (0..2)
                    .find(|&target| {
                        destinations.block(target).unwrap().shape()
                            == sources.block(index).unwrap().shape()
                    })
                    .unwrap()
            })
            .collect::<Vec<_>>();
        // Reverse spec order, so the source lookup leaves the paired
        // ordinal too.
        let specs = [1, 0].map(|index| {
            symtn_operations::TreeTransformBlockSpec::single(
                targets[index],
                index,
                coefficients[index],
            )
            .with_source_axes([1, 0])
        });
        let compiled = symtn_tensors::TreeTransformStructure::compile_structures(
            destinations,
            sources,
            &specs,
        )
        .unwrap();

        let actual =
            braid_bond_data::<f64>(source.space(), destination.space(), &compiled, &spectrum)
                .expect("a square diagonal braid takes the compact route");

        let mut expected = vec![0.0; destinations.required_len().unwrap()];
        for (index, entry) in spectrum.iter().enumerate() {
            let block = destinations.block(targets[index]).unwrap();
            for (i, value) in entry.values.iter().enumerate() {
                let offset = block.offset() + i * block.strides()[0] + i * block.strides()[1];
                expected[offset] = coefficients[index] * value;
            }
        }
        assert_eq!(actual, expected);
        targets
            .iter()
            .enumerate()
            .any(|(index, &target)| index != target)
    }};
}

#[test]
fn compact_braid_steps_along_each_destination_block_diagonal() {
    // What: the compact braid writes each spectrum along its destination
    // block's diagonal for a 1x1 block (whose compiled role is a single
    // unit axis with no second stride to index) and a 3x3 block. Z2 is
    // self-dual, so each destination keeps its source's ordinal; U(1)
    // charges ±1 swap under the braid, so the destination is found by
    // its offset in the ordered structure.
    let self_dual = check_compact_braid_diagonal!(
        ExternalZ2::<0>,
        [(SectorId::new(0), 1), (SectorId::new(1), 3)]
    );
    assert!(!self_dual, "Z2 destinations keep their source ordinal");
    let reordered = check_compact_braid_diagonal!(
        symtn_core::U1FusionRule,
        [
            (SectorId::from(symtn_core::U1Irrep::new(-1).unwrap()), 1),
            (SectorId::from(symtn_core::U1Irrep::new(1).unwrap()), 3),
        ]
    );
    assert!(reordered, "the U(1) braid moves a destination ordinal");
}

#[test]
fn compact_braid_declines_coefficients_outside_the_payload_dtype() {
    let provider = Arc::new(ExternalZ2::<2>);
    let leg = SectorLeg::new([(SectorId::new(1), 2)], false);
    let source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::clone(&provider),
        symtn_core::FusionTreeHomSpace::new(
            FusionProductSpace::new([leg.clone()]),
            FusionProductSpace::new([leg]),
        ),
    )
    .unwrap();
    let operation = TreeTransformOperation::braid([1], [0], [0], [1]);
    let destination = source.transformed_multiplicity_free(&operation).unwrap();
    let f32_spectrum = [SectorSpectrum {
        sector: SectorId::new(1),
        values: vec![1.0f32, 2.0],
    }];
    let compiled = symtn_tensors::TreeTransformStructure::compile_structures(
        destination.space().structure(),
        source.space().structure(),
        &[symtn_operations::TreeTransformBlockSpec::single(0, 0, 1e100).with_source_axes([1, 0])],
    )
    .unwrap();
    assert!(braid_bond_data::<f32>(
        source.space(),
        destination.space(),
        &compiled,
        &f32_spectrum,
    )
    .is_none());
    let f64_spectrum = [SectorSpectrum {
        sector: SectorId::new(1),
        values: vec![1.0f64, 2.0],
    }];
    assert!(braid_bond_data::<f64>(
        source.space(),
        destination.space(),
        &compiled,
        &f64_spectrum,
    )
    .is_some());
    let underflow_provider = Arc::new(ExternalZ2::<1>);
    let underflow_source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::clone(&underflow_provider),
        source.space().homspace().clone(),
    )
    .unwrap();
    let underflow_destination = underflow_source
        .transformed_multiplicity_free(&operation)
        .unwrap();
    let underflow_compiled = symtn_tensors::TreeTransformStructure::compile_structures(
        underflow_destination.space().structure(),
        underflow_source.space().structure(),
        &[symtn_operations::TreeTransformBlockSpec::single(0, 0, 1e-100).with_source_axes([1, 0])],
    )
    .unwrap();
    assert!(braid_bond_data::<f32>(
        underflow_source.space(),
        underflow_destination.space(),
        &underflow_compiled,
        &f32_spectrum,
    )
    .is_none());
}

#[test]
fn external_multiplicity_free_provider_matches_direct_transform() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let provider = Arc::new(ExternalZ2::<0>);
    let leg = SectorLeg::new([(SectorId::new(0), 2)], false);
    let source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::clone(&provider),
        symtn_core::FusionTreeHomSpace::new(
            FusionProductSpace::new([leg.clone()]),
            FusionProductSpace::new([leg]),
        ),
    )
    .unwrap();
    let operation = TreeTransformOperation::permute([1], [0]);
    let source_data = vec![1.0, 2.0, 3.0, 4.0];

    let expected_destination = source.transformed_multiplicity_free(&operation).unwrap();
    let mut expected_data = vec![0.0; expected_destination.space().required_len().unwrap()];
    let mut direct = Ctx::<f64, RuleIdentity>::default();
    direct
        .tree_context_mut()
        .tree_transform_dyn_into(
            engine,
            provider.as_ref(),
            operation.clone(),
            expected_destination.space().structure(),
            source.space().structure(),
            &mut expected_data,
            &source_data,
            1.0,
            0.0,
        )
        .unwrap();

    let mut context = Ctx::<f64, RuleIdentity>::default();
    let (actual_destination, actual_data) = context
        .tree_context_mut()
        .tree_transform_owned_multiplicity_free_in(engine, &source, &source_data, &operation, 1.0)
        .unwrap();

    assert_eq!(actual_destination.space(), expected_destination.space());
    assert_eq!(actual_data, expected_data);
}

#[test]
fn external_multiplicity_free_provider_contracts_direct_with_output_order() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let provider = Arc::new(ExternalZ2::<0>);
    let lhs_codomain = SectorLeg::new([(SectorId::new(0), 2)], false);
    let contracted = SectorLeg::new([(SectorId::new(0), 3)], false);
    let rhs_domain = SectorLeg::new([(SectorId::new(0), 4)], false);
    let lhs = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::clone(&provider),
        symtn_core::FusionTreeHomSpace::new(
            FusionProductSpace::new([lhs_codomain.clone()]),
            FusionProductSpace::new([contracted.clone()]),
        ),
    )
    .unwrap();
    let rhs = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::clone(&provider),
        symtn_core::FusionTreeHomSpace::new(
            FusionProductSpace::new([contracted]),
            FusionProductSpace::new([rhs_domain.clone()]),
        ),
    )
    .unwrap();
    let lhs_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs_data = vec![
        7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
    ];

    let mut context = Ctx::<f64, RuleIdentity>::default();
    let destination = BoundDynamicFusionMapSpace::contracted_multiplicity_free_ordered(
        &lhs,
        &rhs,
        &[1],
        &[0],
        OutputAxisOrder::from_axes(&[1, 0]),
    )
    .unwrap();
    let mut data = vec![0.0; destination.space().required_len().unwrap()];
    context
        .tensorcontract_planned_into(
            engine,
            &destination,
            &mut data,
            (FusionOperand::direct(lhs.space()), &lhs_data),
            (FusionOperand::direct(rhs.space()), &rhs_data),
            &[1],
            &[0],
            &[1, 0],
            1.0,
            symtn_tensors::ContractDestinationInit::Zeroed,
        )
        .unwrap();

    let expected_destination = symtn_core::FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new([(SectorId::new(0), 4)], true)]),
        FusionProductSpace::new([SectorLeg::new([(SectorId::new(0), 2)], true)]),
    );
    assert_eq!(destination.space().homspace(), &expected_destination);
    assert_eq!(
        data,
        [76.0, 103.0, 130.0, 157.0, 100.0, 136.0, 172.0, 208.0]
    );
}

/// A rank-3 Z2 tensor map built through the typed facade, so the gate
/// below measures the whole typed route, not this module in isolation.
fn typed_z2_facade_tensor(
    engine: &mut dyn Engine,
) -> (
    crate::typed::Runtime,
    crate::typed::TensorMap<ZNFusionRule, f64>,
) {
    let runtime = crate::typed::Runtime::new();
    let leg = crate::typed::GradedSpace::try_new(
        Arc::new(ZNFusionRule::new(2).unwrap()),
        [
            (symtn_core::ZNIrrep::new(0, 2).unwrap(), 2),
            (symtn_core::ZNIrrep::new(1, 2).unwrap(), 3),
        ],
    )
    .unwrap();
    let tensor = crate::typed::TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&leg, &leg],
        [&leg],
        |_, indices| (indices[0] * 7 + indices[1] * 3 + indices[2]) as f64 + 1.0,
    )
    .unwrap();
    (runtime, tensor)
}

/// Runs `operation` and returns
/// `(contract seam calls, tree-transform seam calls)`.
fn seam_calls<T>(operation: impl FnOnce() -> T) -> (usize, usize) {
    let calls = probe::record();
    let _output = operation();
    (
        calls.get(Event::ContractSeamCall),
        calls.get(Event::TreeTransformSeamCall),
    )
}

#[test]
fn typed_ordered_contract_is_one_fused_seam_call_and_no_permute_transform() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: a typed `contract` with a
    // non-identity output order runs the fused contraction seam exactly
    // once and never a separate permute transform.
    let (_runtime, tensor) = typed_z2_facade_tensor(engine);

    // Negative control: the counters can see the sequential shape at all.
    // A contract followed by a public permute is one fused call plus one
    // transform, which is what a regressed contract-then-permute alias
    // would look like.
    let default = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 1],
        domain: &[2, 3],
    };
    let (fused, transforms) = seam_calls(|| {
        tensor
            .contract(engine, &tensor, &default)
            .unwrap()
            .permute(engine, &[1, 0], &[3, 2])
            .unwrap()
    });
    assert_eq!((fused, transforms), (1, 1));

    // The gate: the non-identity order is folded into the one fused call.
    let ordered = ContractSpec {
        codomain: &[1, 0],
        domain: &[3, 2],
        ..default
    };
    let (fused, transforms) = seam_calls(|| tensor.contract(engine, &tensor, &ordered).unwrap());
    assert_eq!(
        (fused, transforms),
        (1, 0),
        "ordered contract must be one fused contraction, not contract-then-permute"
    );
}

#[test]
fn typed_split_moving_contract_is_one_fused_seam_call_and_no_permute_transform() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: a `ContractSpec` that moves open legs across
    // the codomain/domain split runs the fused contraction seam once and
    // no separate permute transform, where the composition it is defined
    // by (default-split contract, then permute) runs one of each.
    let (_runtime, tensor) = typed_z2_facade_tensor(engine);
    let default = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[0, 1],
        domain: &[2, 3],
    };
    for (codomain, domain) in [
        (&[0, 2, 1][..], &[3][..]),
        (&[3][..], &[1, 0, 2][..]),
        (&[][..], &[2, 0, 3, 1][..]),
    ] {
        let (fused, transforms) = seam_calls(|| {
            tensor
                .contract(engine, &tensor, &default)
                .unwrap()
                .permute(engine, codomain, domain)
                .unwrap()
        });
        assert_eq!((fused, transforms), (1, 1), "{codomain:?} <- {domain:?}");
        let spec = ContractSpec {
            codomain,
            domain,
            ..default
        };
        let (fused, transforms) = seam_calls(|| tensor.contract(engine, &tensor, &spec).unwrap());
        assert_eq!(
            (fused, transforms),
            (1, 0),
            "{codomain:?} <- {domain:?}: split-moving contract must not permute afterwards"
        );
    }
}
