use super::*;
use crate::tables::*;
use num_complex::Complex64;
use symtn_core::FusionTreeKey;

/// Fibonacci `(τ) → τ` and `(τ, τ) → τ` trace trees, where TensorKit's
/// `dim(τ)/dim(τ)` is exactly 1 and a non-dual second `τ` contributes
/// `twist(τ) = cispi(-4/5)` (hand values). The previous `φ · fl(1/φ)`
/// factor gave `1 - 2⁻⁵³`.
#[test]
fn multiplicity_free_channel_factor_is_the_dimension_quotient() {
    let rule = table_fibonacci();
    // The table's derived twist (Σ_b d_b/d_τ R^{ττ}_b), which is within
    // (1, 1) ulp of the correctly rounded hand value `cispi(-4/5)`; the
    // factor multiplies it by an exact 1, so it is pinned bitwise.
    let twist = rule.twist_scalar(symtn_core::SectorId::new(1));
    let hand = Complex64::new(-0.8090169943749475, -0.5877852522924731);
    assert!(
        (twist - hand).norm() <= 2.0 * f64::EPSILON,
        "{twist} != {hand}"
    );
    let tree = |uncoupled: &[usize], coupled, dual: &[bool], vertices: &[usize]| {
        FusionTreeKey::try_from_sector_ids_for_rule(
            &rule,
            uncoupled.iter().copied(),
            coupled,
            dual.iter().copied(),
            [],
            vertices.iter().copied(),
        )
        .unwrap()
    };
    let cases = [
        (tree(&[1], 1, &[false], &[]), Complex64::new(1.0, 0.0)),
        (
            tree(&[1, 1], 1, &[false, true], &[1]),
            Complex64::new(1.0, 0.0),
        ),
        (tree(&[1, 1], 1, &[false, false], &[1]), twist),
    ];
    for (trace_tree, want) in cases {
        let actual = <MultiplicityFreeAdmissionMode as TraceTermMode<_>>::channel_factor(
            &rule,
            trace_tree.as_view(),
        )
        .unwrap();
        assert_eq!(
            (actual.re.to_bits(), actual.im.to_bits()),
            (want.re.to_bits(), want.im.to_bits()),
            "{trace_tree:?}: {actual} != {want}"
        );
    }
}
