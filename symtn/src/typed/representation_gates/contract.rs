use super::*;
use crate::typed::reduction_ops::host_weighted_inner;

#[test]
fn inner_rejects_malformed_scalar_range() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let tensor = su2_lazy_fixture(engine);
    let structure = owned(&tensor).space.space().structure();
    let data = tensor.dense_data().unwrap();
    let short = &data[..data.len() - 1];
    for (lhs, rhs) in [(short, data), (short, short)] {
        let error = host_weighted_inner(
            engine,
            false,
            structure,
            owned(&tensor).space.space().nout(),
            lhs,
            rhs,
            |_| Ok::<_, Error>(1.0),
        )
        .unwrap_err();
        assert!(matches!(error, Error::Internal(_)));
    }
}

#[test]
fn inner_keeps_empty_and_non_fusion_boundaries() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let empty = BlockStructure::empty(3);
    assert_eq!(
        host_weighted_inner::<f64, Error>(engine, false, &empty, 1, &[], &[], |_| Ok(7.0)).unwrap(),
        0.0
    );

    let trivial = BlockStructure::trivial(&[2, 2]).unwrap();
    let error = host_weighted_inner(engine, false, &trivial, 1, &[1.0; 4], &[1.0; 4], |_| {
        Ok::<_, Error>(1.0)
    })
    .unwrap_err();
    assert!(matches!(error, Error::Internal(what) if
        what.contains("non-packed coupled-sector layout")));
}

#[test]
fn weighted_trace_keeps_misaligned_and_nonpacked_layouts_on_the_literal_walk() {
    let tree = |dual| {
        FusionTreeKey::try_from_sector_ids_for_rule(
            &ZNFusionRule::new(2).unwrap(),
            [0],
            0,
            [dual],
            [],
            [],
        )
        .unwrap()
    };
    let (a, b) = (tree(false), tree(true));
    let block = |row: &FusionTreeKey, col: &FusionTreeKey, offset| {
        BlockSpec::with_key(
            BlockKey::FusionTree(FusionTreePairKey::pair(row.clone(), col.clone())),
            vec![1, 1],
            vec![1, 2],
            offset,
        )
        .unwrap()
    };
    // The packed matrix's logical row order is [a, b] while its columns
    // are [b, a]; its two literal diagonal blocks occur b then a.
    let misaligned = BlockStructure::from_blocks(vec![
        block(&a, &b, 0),
        block(&b, &b, 1),
        block(&a, &a, 2),
        block(&b, &a, 3),
    ])
    .unwrap();
    assert!(!misaligned.coupled_sector_regions(1).unwrap().unwrap()[0].has_aligned_diagonal());
    let mut weights = Vec::new();
    let value = weighted_trace(&misaligned, 1, &[10.0, 20.0, 30.0, 40.0], |sector| {
        weights.push(sector);
        Ok::<_, Error>(2.0)
    })
    .unwrap();
    assert_eq!(value, 100.0);
    assert_eq!(weights, vec![SectorId::new(0), SectorId::new(0)]);

    let nonpacked = BlockStructure::from_blocks(vec![BlockSpec::with_key(
        BlockKey::FusionTree(FusionTreePairKey::pair(a.clone(), a)),
        vec![2, 2],
        vec![2, 4],
        0,
    )
    .unwrap()])
    .unwrap();
    assert_eq!(nonpacked.coupled_sector_regions(1).unwrap(), None);
    let value = weighted_trace(&nonpacked, 1, &[3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0], |_| {
        Ok::<_, Error>(2.0)
    })
    .unwrap();
    assert_eq!(value, 16.0);
}

/// The block-diagonal sum of `n = 2^20` terms of `0.1f32` stays within
/// `(1024 + n / 1024) u` of the exact `n * 0.1f32`, `u = 2^-24`; a running
/// `f32` sum is off by about a hundred times that.
#[test]
fn strided_sum_error_does_not_grow_with_length() {
    let n = 1_usize << 20;
    let exact = n as f64 * f64::from(0.1_f32);
    let bound = (1024.0 + n as f64 / 1024.0) * 2.0_f64.powi(-24) * exact;
    let sum = strided_sum(n, |_| 0.1_f32);
    assert!(
        (f64::from(sum) - exact).abs() <= bound,
        "{sum} against {exact}"
    );
}
