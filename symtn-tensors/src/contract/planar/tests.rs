use super::*;

fn orders(
    lhs: (usize, usize),
    rhs: (usize, usize),
    lhs_axes: &[usize],
    rhs_axes: &[usize],
    codomain: &[usize],
    domain: &[usize],
) -> Result<[[Vec<usize>; 2]; 3], OperationError> {
    let output: Vec<usize> = codomain.iter().chain(domain).copied().collect();
    PlanarContractOrders::validate(lhs, rhs, lhs_axes, rhs_axes, &output, codomain.len()).map(
        |orders| {
            [orders.lhs, orders.rhs, orders.output]
                .map(|[c, d]| [c.into_iter().collect(), d.into_iter().collect()])
        },
    )
}

#[test]
fn tensorkit_reorder_indices_examples() {
    // `@planar C[b d; h f] := A[a b; c d] * B[c f; a h]`: the steps
    // `transpose(A, ((2,4),(1,3)))`, `transpose(B, ((3,1),(4,2)))`.
    assert_eq!(
        orders((2, 4), (2, 4), &[0, 2], &[2, 0], &[0, 1], &[3, 2]).unwrap(),
        [
            [vec![1, 3], vec![0, 2]],
            [vec![2, 0], vec![3, 1]],
            [vec![0, 1], vec![2, 3]]
        ]
    );
    // `gc.jl`: `@planar θ′[l s1 s2; r] := H[s1 s2; t1 t2] * θ[l t1 t2; r]`
    // keeps H, transposes θ to ((2,3),(1,4)) and the result to
    // ((3,1,2),(4,)).
    assert_eq!(
        orders((2, 4), (3, 4), &[2, 3], &[1, 2], &[2, 0, 1], &[3]).unwrap(),
        [
            [vec![0, 1], vec![2, 3]],
            [vec![1, 2], vec![0, 3]],
            [vec![2, 0, 1], vec![3]]
        ]
    );
}

#[test]
fn composition_shapes_are_identity_transposes() {
    let mul =
        PlanarContractOrders::validate((2, 4), (2, 4), &[2, 3], &[0, 1], &[0, 1, 2, 3], 2).unwrap();
    assert!(mul.is_composition((2, 4), (2, 4)));
    // A full contraction of matching boundaries picks the rotation
    // where both operands are read in place.
    let full = PlanarContractOrders::validate((0, 2), (2, 2), &[0, 1], &[0, 1], &[], 0).unwrap();
    assert!(full.is_composition((0, 2), (2, 2)));
    // An outer product with nothing contracted: `(a ←) ⊗ (← b)`.
    let outer = PlanarContractOrders::validate((1, 1), (0, 1), &[], &[], &[0, 1], 1).unwrap();
    assert!(outer.is_composition((1, 1), (0, 1)));
}

#[test]
fn non_planar_specs_are_rejected_by_condition() {
    let not_planar = |orders: Result<_, OperationError>, condition: &str| {
        matches!(orders, Err(OperationError::InvalidArgument { message })
            if message.contains("not planar") && message.contains(condition))
    };
    // Same orientation: walking A's arc forward walks B's forward too.
    assert!(not_planar(
        orders((2, 4), (2, 4), &[0, 2], &[0, 2], &[0, 1], &[2, 3]),
        "legs of the right tensor"
    ));
    // A's contracted axes a, d are not adjacent on (a b d c).
    assert!(not_planar(
        orders((2, 4), (2, 4), &[0, 3], &[1, 0], &[0, 1], &[2, 3]),
        "legs of the left tensor"
    ));
    // The output swaps two of A's open legs: not a rotation.
    assert!(not_planar(
        orders((2, 4), (2, 4), &[0, 2], &[2, 0], &[1, 0], &[3, 2]),
        "output legs"
    ));
    // Malformed specs keep the ordinary contraction's errors.
    assert!(matches!(
        orders((2, 4), (2, 4), &[0, 0], &[1, 2], &[0, 1], &[2, 3]),
        Err(OperationError::InvalidAxisSet { tensor: "lhs", .. })
    ));
    assert!(matches!(
        orders((2, 4), (2, 4), &[0], &[1, 2], &[0, 1], &[2, 3]),
        Err(OperationError::ContractAxisCountMismatch { .. })
    ));
}
