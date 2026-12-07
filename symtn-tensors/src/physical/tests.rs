use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use num_complex::Complex64;
use symtn_core::{
    BraidingStyleKind, FusionProductSpace, FusionRule, FusionStyleKind, FusionTreeHomSpace,
    MultiplicityFreeFusionRule, MultiplicityFreeFusionSymbols, MultiplicityFreeRigidSymbols,
    PhysicalFusionBasis, RuleIdentity, SectorId, SectorLeg, SectorVec, U1FusionRule, U1Irrep,
};

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ProbePhysicalError;

impl fmt::Display for ProbePhysicalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("deliberate physical-basis failure")
    }
}

impl std::error::Error for ProbePhysicalError {}

struct FailingPhysicalU1 {
    calls: Arc<AtomicUsize>,
    fail: bool,
}

impl symtn_core::testing::Provider for FailingPhysicalU1 {}

impl FusionRule for FailingPhysicalU1 {
    fn rule_identity(&self) -> RuleIdentity {
        U1FusionRule.rule_identity()
    }

    fn fusion_style(&self) -> FusionStyleKind {
        U1FusionRule.fusion_style()
    }

    fn braiding_style(&self) -> BraidingStyleKind {
        U1FusionRule.braiding_style()
    }

    fn vacuum(&self) -> SectorId {
        U1FusionRule.vacuum()
    }

    fn dual(&self, sector: SectorId) -> SectorId {
        U1FusionRule.dual(sector)
    }

    fn fusion_channels(&self, left: SectorId, right: SectorId) -> SectorVec {
        U1FusionRule.fusion_channels(left, right)
    }

    fn nsymbol(&self, left: SectorId, right: SectorId, coupled: SectorId) -> usize {
        U1FusionRule.nsymbol(left, right, coupled)
    }
}

impl MultiplicityFreeFusionRule for FailingPhysicalU1 {}

impl MultiplicityFreeFusionSymbols for FailingPhysicalU1 {
    type Scalar = f64;

    fn has_trivial_associator_gauge(&self) -> bool {
        true
    }

    fn f_symbol_scalar(
        &self,
        left: SectorId,
        middle: SectorId,
        right: SectorId,
        coupled: SectorId,
        left_coupled: SectorId,
        right_coupled: SectorId,
    ) -> f64 {
        U1FusionRule.f_symbol_scalar(left, middle, right, coupled, left_coupled, right_coupled)
    }

    fn r_symbol_scalar(&self, left: SectorId, right: SectorId, coupled: SectorId) -> f64 {
        U1FusionRule.r_symbol_scalar(left, right, coupled)
    }
}

impl MultiplicityFreeRigidSymbols for FailingPhysicalU1 {
    fn dim_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.dim_scalar(sector)
    }

    fn inv_dim_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.inv_dim_scalar(sector)
    }

    fn sqrt_dim_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.sqrt_dim_scalar(sector)
    }

    fn inv_sqrt_dim_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.inv_sqrt_dim_scalar(sector)
    }

    fn twist_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.twist_scalar(sector)
    }

    fn frobenius_schur_phase_scalar(&self, sector: SectorId) -> f64 {
        U1FusionRule.frobenius_schur_phase_scalar(sector)
    }
}

impl PhysicalFusionBasis for FailingPhysicalU1 {
    type Scalar = f64;
    type Error = ProbePhysicalError;

    fn try_carrier_dimension(&self, _sector: SectorId) -> Result<usize, Self::Error> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(1)
    }

    fn try_fusion_tensor_element(
        &self,
        _left: SectorId,
        _right: SectorId,
        _coupled: SectorId,
        _left_basis: usize,
        _right_basis: usize,
        _coupled_basis: usize,
        _multiplicity: usize,
    ) -> Result<f64, Self::Error> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            Err(ProbePhysicalError)
        } else {
            Ok(1.0)
        }
    }
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() < 2.0e-12,
            "{actual} != {expected}"
        );
    }
}

fn su2_multitree_space() -> BoundDynamicFusionMapSpace<Su2Rule> {
    let half = SectorId::new(1);
    let leg = || SectorLeg::new([(half, 1)], false);
    BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(su2_rule()),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg(), leg(), leg()]),
            FusionProductSpace::new([leg()]),
        ),
    )
    .unwrap()
}

#[test]
fn su2_multitree_real_and_complex_reduced_roundtrip() {
    let space = su2_multitree_space();
    assert_eq!(space.space().structure().block_count(), 2);
    let reduced = vec![1.25, -0.75];
    let source = BoundDynamicTensorRef::try_new(&space, &reduced).unwrap();
    let (shape, physical) = expand_physical_host(source).unwrap();
    assert_eq!(shape, [2, 2, 2, 2]);
    assert_close(
        &project_physical_host(&space, &shape, &physical).unwrap(),
        &reduced,
    );

    let reduced = vec![Complex64::new(1.25, -0.5), Complex64::new(-0.75, 0.25)];
    let source = BoundDynamicTensorRef::try_new(&space, &reduced).unwrap();
    let (shape, physical) = expand_physical_host(source).unwrap();
    let projected = project_physical_host(&space, &shape, &physical).unwrap();
    for (&actual, &expected) in projected.iter().zip(&reduced) {
        assert!((actual - expected).norm() < 2.0e-12);
    }
}

#[test]
fn physical_expansion_plan_reuses_staged_provider_data() {
    let space = su2_multitree_space();
    let plan = PhysicalExpansionPlan::<Su2Rule, f64>::compile(&space).unwrap();
    assert_eq!(plan.shape(), &[2, 2, 2, 2]);
    assert_eq!(plan.provider_identity(), space.provider().rule_identity());
    let first = plan
        .expand_host(BoundDynamicTensorRef::try_new(&space, &[1.25, -0.75]).unwrap())
        .unwrap();
    let second = plan
        .expand_host(BoundDynamicTensorRef::try_new(&space, &[0.5, 0.25]).unwrap())
        .unwrap();
    assert_eq!(first.0, second.0);
    assert_ne!(first.1, second.1);
}

fn counting_u1_space(
    provider: Arc<FailingPhysicalU1>,
) -> BoundDynamicFusionMapSpace<FailingPhysicalU1> {
    let leg = SectorLeg::new([(U1Irrep::new(0).unwrap(), 1)], false);
    BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        provider,
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg.clone()]),
            FusionProductSpace::new([leg]),
        ),
    )
    .unwrap()
}

#[test]
fn physical_expansion_plan_is_provider_staged_and_reusable_for_complex_data() {
    let calls = Arc::new(AtomicUsize::new(0));
    let space = counting_u1_space(Arc::new(FailingPhysicalU1 {
        calls: Arc::clone(&calls),
        fail: false,
    }));
    let plan = PhysicalExpansionPlan::<FailingPhysicalU1, f64>::compile(&space).unwrap();
    let staged_calls = calls.load(Ordering::Relaxed);
    assert!(
        staged_calls > 0,
        "plan compilation must stage provider answers"
    );
    plan.expand_host(BoundDynamicTensorRef::try_new(&space, &[1.0]).unwrap())
        .unwrap();
    plan.expand_host(BoundDynamicTensorRef::try_new(&space, &[Complex64::new(2.0, -0.5)]).unwrap())
        .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), staged_calls);
}

#[test]
fn physical_expansion_plan_rejects_equivalent_but_distinct_provider_arc() {
    let first = counting_u1_space(Arc::new(FailingPhysicalU1 {
        calls: Arc::new(AtomicUsize::new(0)),
        fail: false,
    }));
    let second = counting_u1_space(Arc::new(FailingPhysicalU1 {
        calls: Arc::new(AtomicUsize::new(0)),
        fail: false,
    }));
    let plan = PhysicalExpansionPlan::<FailingPhysicalU1, f64>::compile(&first).unwrap();
    assert!(matches!(
        plan.expand_host(BoundDynamicTensorRef::try_new(&second, &[1.0]).unwrap()),
        Err(PhysicalConversionError::Operation(
            OperationError::StructureMismatch { .. }
        ))
    ));
}

#[test]
fn physical_expansion_plan_survives_provenance_failure() {
    let first = counting_u1_space(Arc::new(FailingPhysicalU1 {
        calls: Arc::new(AtomicUsize::new(0)),
        fail: false,
    }));
    let second = counting_u1_space(Arc::new(FailingPhysicalU1 {
        calls: Arc::new(AtomicUsize::new(0)),
        fail: false,
    }));
    let plan = PhysicalExpansionPlan::<FailingPhysicalU1, f64>::compile(&first).unwrap();
    assert!(plan
        .expand_host(BoundDynamicTensorRef::try_new(&second, &[1.0]).unwrap())
        .is_err());
    assert!(plan
        .expand_host(BoundDynamicTensorRef::try_new(&first, &[1.0]).unwrap())
        .is_ok());
}

#[test]
fn su2_recursive_embedding_matches_tensorkit_descending_basis_oracle() {
    let space = su2_multitree_space();
    let (_, singlet_path) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &[1.0, 0.0]).unwrap()).unwrap();
    let (_, triplet_path) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &[0.0, 1.0]).unwrap()).unwrap();

    // TensorKitSectors' executable basis is m=+1/2,-1/2. These are the
    // two left-associated ((1/2 x 1/2) -> 0 or 1) x 1/2 -> 1/2 columns,
    // paired with the one-leg domain identity. The asymmetric signs pin
    // recursion, coupled-index contraction, and carrier ordering rather
    // than merely checking expansion/projection self-consistency.
    let inv_sqrt_2 = 1.0 / 2.0_f64.sqrt();
    let inv_sqrt_6 = 1.0 / 6.0_f64.sqrt();
    assert!((singlet_path[1] + inv_sqrt_2).abs() < 2.0e-12);
    assert!((singlet_path[2] - inv_sqrt_2).abs() < 2.0e-12);
    assert!((singlet_path[13] + inv_sqrt_2).abs() < 2.0e-12);
    assert!((singlet_path[14] - inv_sqrt_2).abs() < 2.0e-12);
    assert!((triplet_path[1] + inv_sqrt_6).abs() < 2.0e-12);
    assert!((triplet_path[2] + inv_sqrt_6).abs() < 2.0e-12);
    assert!((triplet_path[4] - 2.0 * inv_sqrt_6).abs() < 2.0e-12);
    assert!((triplet_path[11] + 2.0 * inv_sqrt_6).abs() < 2.0e-12);
}

#[test]
fn su2_dual_map_is_tensorkit_antisymmetric_z_dagger() {
    let half = SectorId::new(1);
    let space = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(su2_rule()),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([SectorLeg::new([(half, 1)], true)]),
            FusionProductSpace::new([SectorLeg::new([(half, 1)], false)]),
        ),
    )
    .unwrap();
    let (_, physical) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &[1.0]).unwrap()).unwrap();

    // TensorKit rank-one dual convention:
    // Z_{1/2}^† = conj(sqrt(2) C[1/2,1/2,0]). In the executable
    // descending (+1/2,-1/2) basis this is [[0,1],[-1,0]]. The flat
    // physical tensor is column-major with codomain carrier first.
    assert_close(&physical, &[0.0, -1.0, 1.0, 0.0]);
    assert_close(
        &project_physical_host(&space, &[2, 2], &physical).unwrap(),
        &[1.0],
    );
}

#[test]
fn su2_projection_is_orthogonal_and_uses_categorical_dimension() {
    let space = su2_multitree_space();
    let shape = vec![2, 2, 2, 2];
    let x = (0..16)
        .map(|index| (index as f64 - 7.0) / 9.0)
        .collect::<Vec<_>>();
    let y = (0..16)
        .map(|index| (5.0 - index as f64) / 11.0)
        .collect::<Vec<_>>();

    let px_reduced = project_physical_host(&space, &shape, &x).unwrap();
    let py_reduced = project_physical_host(&space, &shape, &y).unwrap();
    let (_, px) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &px_reduced).unwrap()).unwrap();
    let (_, py) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &py_reduced).unwrap()).unwrap();
    let ppx = project_physical_host(&space, &shape, &px).unwrap();
    assert_close(&ppx, &px_reduced);

    let x_py = x.iter().zip(&py).map(|(&a, &b)| a * b).sum::<f64>();
    let px_y = px.iter().zip(&y).map(|(&a, &b)| a * b).sum::<f64>();
    assert!((x_py - px_y).abs() < 2.0e-12);

    // Every block couples to j=1/2, whose categorical dimension is 2.
    // The physical embedding therefore has norm² = dim(c) times the
    // reduced Euclidean norm²; this pins projection's inv_dim_scalar(c).
    let physical_norm = px.iter().map(|value| value * value).sum::<f64>();
    let reduced_norm = px_reduced.iter().map(|value| value * value).sum::<f64>();
    assert!((physical_norm - 2.0 * reduced_norm).abs() < 2.0e-12);
}

#[test]
fn u1_non_self_dual_z_matches_tensorkit_formula() {
    let plus = U1Irrep::new(1).unwrap();
    let minus = U1Irrep::new(-1).unwrap();
    let dual_plus = SectorLeg::new([(plus, 1)], true);
    let minus_leg = SectorLeg::new([(minus, 1)], false);
    let space = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(U1FusionRule),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([dual_plus, minus_leg]),
            FusionProductSpace::new([]),
        ),
    )
    .unwrap();
    let reduced = [3.25];
    let (shape, physical) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&space, &reduced).unwrap()).unwrap();

    // TensorKit: Z_q^† = conj(sqrt(dim(q)) C[dual(q),q,1]). For U(1)
    // every factor is exactly one, including the non-self-dual q=+1 leg.
    assert_eq!(shape, [1, 1]);
    assert_eq!(physical, reduced);
    assert_eq!(
        project_physical_host(&space, &shape, &physical).unwrap(),
        reduced
    );
}

#[test]
fn rank_zero_and_disjoint_dense_data_are_handled() {
    let scalar_space = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(U1FusionRule),
        FusionTreeHomSpace::new(FusionProductSpace::new([]), FusionProductSpace::new([])),
    )
    .unwrap();
    let reduced = [2.5];
    let (shape, physical) =
        expand_physical_host(BoundDynamicTensorRef::try_new(&scalar_space, &reduced).unwrap())
            .unwrap();
    assert!(shape.is_empty());
    assert_eq!(physical, reduced);
    assert_eq!(
        project_physical_host(&scalar_space, &shape, &physical).unwrap(),
        reduced
    );

    let plus = SectorLeg::new([(U1Irrep::new(1).unwrap(), 1)], false);
    let minus = SectorLeg::new([(U1Irrep::new(-1).unwrap(), 1)], false);
    let disjoint = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(U1FusionRule),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([plus]),
            FusionProductSpace::new([minus]),
        ),
    )
    .unwrap();
    assert_eq!(disjoint.space().required_len().unwrap(), 0);
    assert!(project_physical_host(&disjoint, &[1, 1], &[7.0])
        .unwrap()
        .is_empty());
}

#[test]
fn physical_shape_and_length_fail_before_output_publication() {
    let space = su2_multitree_space();
    assert!(matches!(
        project_physical_host(&space, &[16], &[0.0; 16]),
        Err(PhysicalConversionError::Operation(
            OperationError::ShapeMismatch { .. }
        ))
    ));
    assert!(matches!(
        project_physical_host(&space, &[2, 2, 2, 2], &[0.0; 15]),
        Err(PhysicalConversionError::Operation(
            OperationError::ElementCountMismatch { .. }
        ))
    ));
    assert!(matches!(
        checked_product::<_, std::convert::Infallible>([usize::MAX, 2]),
        Err(PhysicalConversionError::Operation(
            OperationError::ElementCountOverflow
        ))
    ));
}

#[test]
fn provider_failure_remains_typed_during_transactional_staging() {
    let space = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(FailingPhysicalU1 {
            calls: Arc::new(AtomicUsize::new(0)),
            fail: true,
        }),
        FusionTreeHomSpace::new(FusionProductSpace::new([]), FusionProductSpace::new([])),
    )
    .unwrap();
    assert!(matches!(
        project_physical_host(&space, &[], &[1.0]),
        Err(PhysicalConversionError::Provider(ProbePhysicalError))
    ));
}
