use super::*;
use crate::su2::{su2_irrep, su2_rule};
use symtn::sector::ZNIrrep;

fn host_svd_trunc<R, D>(
    engine: &mut dyn symtn::typed::Engine,
    source: &TensorMap<R, D>,
    truncation: &Truncation,
    to_f64: impl Fn(D) -> f64,
) -> HostSvdTrunc<R, D>
where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: symtn::typed::FactorizationScalar + symtn::typed::SpectrumMagnitude,
{
    let (Svd { u, s, vh }, found) = source
        .svd_trunc(
            engine,
            &codomain_axes(source),
            &domain_axes(source),
            truncation,
        )
        .unwrap();
    HostSvdTrunc {
        u,
        vh,
        singular_values: labelled_f64(engine, &s, to_f64),
        s,
        error: found.error,
    }
}

/// Device `svd_trunc` equals Host `svd_trunc` in the kept bond space and the
/// factor layouts exactly, and in the kept spectrum and the reconstruction
/// `u s vh` to dtype tolerance. The device factors carry the Host gauge only
/// to rounding (and are basis-dependent in a degenerate spectrum), so
/// `u`/`vh` payloads are never compared bit for bit.
fn assert_typed_cuda_svd_trunc_matches_host<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    source: &TensorMap<R, f64>,
    truncation: &Truncation,
) where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + std::fmt::Debug,
{
    let provider = source.provider() as *const R;
    let runtime = symtn::typed::__network::runtime_identity(source.runtime());
    let source_bits: Vec<_> = source
        .dense_data()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let expected = host_svd_trunc(engine, source, truncation, |value: f64| value);
    let source_device = source.place(cuda).unwrap();

    let (
        Svd {
            u: u_device,
            s: s_device,
            vh: vh_device,
        },
        found,
    ) = source_device
        .svd_trunc(
            cuda,
            &codomain_axes(&source_device),
            &domain_axes(&source_device),
            truncation,
        )
        .unwrap();
    for factor in [&u_device, &s_device, &vh_device] {
        assert!(std::ptr::eq(factor.provider(), provider));
        assert!(runtime.matches(factor.runtime()));
        assert_eq!(factor.placement(), symtn::expert::Placement::Cuda(0));
    }
    let u = u_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let s = s_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let vh = vh_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let selection = &found.selection;

    // The kept bond space is exactly Host's, including the empty bond of a
    // discard-all policy.
    assert_eq!(*selection.subspace(), expected.s.domain()[0]);
    for (actual, expected) in [(&u, &expected.u), (&s, &expected.s), (&vh, &expected.vh)] {
        assert_eq!(structural_snapshot(actual), structural_snapshot(expected));
    }
    // Per sector and matched by provider label: `diagview` orders by encoded
    // `SectorId`, the Host oracle by decoded label, and those two orders are
    // not the same contract.
    let mut kept = s.diagview(engine).unwrap();
    kept.sort_by(|left, right| left.sector.cmp(&right.sector));
    assert_eq!(kept.len(), expected.singular_values.len());
    for (actual, expected) in kept.iter().zip(&expected.singular_values) {
        assert_eq!(actual.sector, expected.sector);
        numerics::assert_slices_close(
            "actual.values",
            &actual.values,
            &expected.values,
            FACTOR_TERMS,
        );
    }
    assert!((found.error - expected.error).abs() <= 1e-10 * (1.0 + expected.error));

    assert!(is_isometric!(engine, u, 1e-10));
    assert!(is_isometric!(engine, vh.adjoint(engine).unwrap(), 1e-10));
    let actual_rebuilt = u.compose(engine, &s).unwrap().compose(engine, &vh).unwrap();
    let expected_rebuilt = expected
        .u
        .compose(engine, &expected.s)
        .unwrap()
        .compose(engine, &expected.vh)
        .unwrap();
    numerics::assert_slices_close(
        "actual_rebuilt",
        actual_rebuilt.dense_data().unwrap(),
        expected_rebuilt.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_eq!(
        source_device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        source_bits
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_compact_streams_dense_multiplicity_free_f64_factors() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let u1 = Arc::new(U1FusionRule);
    let tall = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 3), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let wide = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let rectangular =
        TensorMap::from_subblock_fn(engine, &runtime, [&tall], [&wide], |_, indices| {
            if indices[0] == indices[1] {
                6.0 + indices[0] as f64
            } else {
                (1 + indices[0] + 2 * indices[1]) as f64
            }
        })
        .unwrap();
    assert_typed_cuda_svd_matches_host(engine, cuda, &rectangular);

    let rank_deficient =
        TensorMap::from_subblock_fn(engine, &runtime, [&tall], [&tall], |_, indices| {
            (indices[0] + 1) as f64 * (indices[1] + 1) as f64
        })
        .unwrap();
    assert_typed_cuda_svd_matches_host(engine, cuda, &rank_deficient);

    let su2 = Arc::new(su2_rule());
    let su2_leg =
        GradedSpace::try_new(Arc::clone(&su2), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    let multi_tree = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2_leg, &su2_leg],
        [&su2_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    let multi_tree_snapshot = structural_snapshot(&multi_tree);
    assert!(multi_tree_snapshot
        .blocks
        .iter()
        .enumerate()
        .any(|(index, left)| {
            multi_tree_snapshot.blocks[index + 1..].iter().any(|right| {
                left.fusion_trees.coupled() == right.fusion_trees.coupled()
                    && left.fusion_trees != right.fusion_trees
            })
        }));
    assert_typed_cuda_svd_matches_host(engine, cuda, &multi_tree);

    let all_zero: TensorMap<_, f64> = TensorMap::zeros(engine, &runtime, [&wide], [&wide]).unwrap();
    assert!(all_zero
        .dense_data()
        .unwrap()
        .iter()
        .all(|value| *value == 0.0));
    assert_typed_cuda_svd_matches_host(engine, cuda, &all_zero);

    let fermion = Arc::new(FermionParityFusionRule::new());
    let fermion_leg = GradedSpace::try_new(
        Arc::clone(&fermion),
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .unwrap();
    let fermion_tensor = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&fermion_leg],
        [&fermion_leg],
        |_, indices| (1 + indices[0] + 3 * indices[1]) as f64,
    )
    .unwrap();
    assert_typed_cuda_svd_matches_host(engine, cuda, &fermion_tensor);

    let product = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            U1FusionRule,
            FermionParityFusionRule::new(),
        )
        .unwrap(),
    );
    let product_leg = GradedSpace::try_new(
        Arc::clone(&product),
        [
            (
                ProductSector::new(U1Irrep::new(0).unwrap(), FermionParityIrrep::EVEN),
                2,
            ),
            (
                ProductSector::new(U1Irrep::new(1).unwrap(), FermionParityIrrep::ODD),
                1,
            ),
        ],
    )
    .unwrap();
    let product_tensor = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product_leg],
        [&product_leg],
        |_, indices| (2 + indices[0] + indices[1]) as f64,
    )
    .unwrap();
    assert_typed_cuda_svd_matches_host(engine, cuda, &product_tensor);

    let zn3 = Arc::new(ZNFusionRule::new(3).unwrap());
    let charge0 = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(0, zn3.category().modulus()).unwrap(), 2)],
    )
    .unwrap();
    let charge1 = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(1, zn3.category().modulus()).unwrap(), 3)],
    )
    .unwrap();
    let empty: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&charge0], [&charge1], |_, _| 1.0).unwrap();
    assert_typed_cuda_svd_matches_host(engine, cuda, &empty);

    let device = rectangular.place(cuda).unwrap();
    let source_bits: Vec<_> = device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert!(matches!(
        device.adjoint(cuda).unwrap().svd_compact(cuda, &[0], &[1]),
        Err(symtn::typed::Error::UnsupportedOnDevice(_))
    ));
    let expected = rectangular
        .svd_compact(
            engine,
            &codomain_axes(&rectangular),
            &domain_axes(&rectangular),
        )
        .unwrap();
    for _ in 0..3 {
        let device_result = device
            .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap();
        assert_cuda_svd_result(engine, &rectangular, &expected, device_result);
    }

    assert_eq!(
        device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        source_bits
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_compact_handles_large_wide_sector() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let rows =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 8)]).unwrap();
    let cols =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 1025)]).unwrap();
    let source = TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&cols], |_, indices| {
        let row = indices[0];
        let col = indices[1];
        ((row * 17 + col * 13 + 3) % 31) as f64 / 31.0 - 0.5 + if row == col { 2.0 } else { 0.0 }
    })
    .unwrap();

    assert_typed_cuda_svd_matches_host(engine, cuda, &source);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_trunc_handles_large_wide_sector() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    // What: the 8 x 1025 cuSOLVER path with a kept prefix.
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let rows =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 8)]).unwrap();
    let cols =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 1025)]).unwrap();
    let source = TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&cols], |_, indices| {
        let row = indices[0];
        let col = indices[1];
        ((row * 17 + col * 13 + 3) % 31) as f64 / 31.0 - 0.5 + if row == col { 2.0 } else { 0.0 }
    })
    .unwrap();

    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &source, &Truncation::rank(4));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_trunc_matches_host_policies_structure_and_ownership() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    // What: all truncation policies and supported provider families match the
    // Host semantic oracle without comparing backend-dependent U/Vh gauges.
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let rows = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 3), (U1Irrep::new(1).unwrap(), 2)],
    )
    .unwrap();
    let cols = GradedSpace::try_new(
        Arc::clone(&provider),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(2).unwrap(), 1)],
    )
    .unwrap();
    let mixed = TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&cols], |_, indices| {
        if indices[0] == indices[1] {
            5.0 + indices[0] as f64
        } else {
            (1 + indices[0] + 2 * indices[1]) as f64
        }
    })
    .unwrap();
    let same_identity_space = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let policies = [
        Truncation::Full,
        Truncation::rank(0),
        Truncation::rank(2),
        Truncation::rank(usize::MAX),
        Truncation::absolute_cutoff(0.25).unwrap(),
        Truncation::relative_inf_cutoff(0.2).unwrap(),
        Truncation::relative_error(0.1).unwrap(),
        Truncation::space(same_identity_space.truncspace()),
        Truncation::rank(3).and(Truncation::absolute_cutoff(0.1).unwrap()),
    ];
    for policy in &policies {
        assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &mixed, policy);
    }

    let dimension_calls = Arc::new(AtomicUsize::new(0));
    let reentrant = Arc::new(ReentrantDimensionRule {
        calls: Arc::clone(&dimension_calls),
    });
    let reentrant_leg = GradedSpace::try_new(Arc::clone(&reentrant), [(ProbeSector, 2)]).unwrap();
    let reentrant_source = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&reentrant_leg],
        [&reentrant_leg],
        |_, indices| (1 + indices[0] + indices[1]) as f64,
    )
    .unwrap();
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &reentrant_source, &Truncation::rank(1));
    assert!(dimension_calls.load(Ordering::SeqCst) > 0);

    // `[3, 2] <- [3, 2]` factors put a 2x2 block at element offset 9, an
    // unaligned destination for the device factor copy; these two fixtures
    // cover that layout through the truncation.
    let rank_deficient =
        TensorMap::from_subblock_fn(engine, &runtime, [&rows], [&rows], |_, indices| {
            (indices[0] + 1) as f64 * (indices[1] + 1) as f64
        })
        .unwrap();
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &rank_deficient, &Truncation::rank(1));
    let all_zero: TensorMap<_, f64> = TensorMap::zeros(engine, &runtime, [&rows], [&rows]).unwrap();
    assert_typed_cuda_svd_trunc_matches_host(
        engine,
        cuda,
        &all_zero,
        &Truncation::relative_error(0.0).unwrap(),
    );

    let no_intersection_rows =
        GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(4).unwrap(), 2)]).unwrap();
    let no_intersection: TensorMap<_, f64> = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&no_intersection_rows],
        [&cols],
        |_, _| 1.0,
    )
    .unwrap();
    assert!(no_intersection.dense_data().unwrap().is_empty());
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &no_intersection, &Truncation::Full);

    let su2 = Arc::new(su2_rule());
    let su2_leg =
        GradedSpace::try_new(Arc::clone(&su2), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    let multi_tree = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2_leg, &su2_leg],
        [&su2_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &multi_tree, &Truncation::rank(3));

    let fermion = Arc::new(FermionParityFusionRule::new());
    let fermion_leg = GradedSpace::try_new(
        Arc::clone(&fermion),
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .unwrap();
    let fermion_tensor = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&fermion_leg],
        [&fermion_leg],
        |_, indices| (1 + indices[0] + 3 * indices[1]) as f64,
    )
    .unwrap();
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &fermion_tensor, &Truncation::rank(2));

    let product = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            U1FusionRule,
            FermionParityFusionRule::new(),
        )
        .unwrap(),
    );
    let product_leg = GradedSpace::try_new(
        Arc::clone(&product),
        [
            (
                ProductSector::new(U1Irrep::new(0).unwrap(), FermionParityIrrep::EVEN),
                2,
            ),
            (
                ProductSector::new(U1Irrep::new(1).unwrap(), FermionParityIrrep::ODD),
                1,
            ),
        ],
    )
    .unwrap();
    let product_tensor = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product_leg],
        [&product_leg],
        |_, indices| (2 + indices[0] + indices[1]) as f64,
    )
    .unwrap();
    assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &product_tensor, &Truncation::rank(2));

    // Repetition bears on the device SVD, which is `svd_compact`.
    let device = mixed.place(cuda).unwrap();
    let expected = device
        .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap()
        .s
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let expected_spectrum = expected.diagview(engine).unwrap();
    for _ in 0..2 {
        let actual = device
            .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap()
            .s
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap();
        assert_eq!(actual.diagview(engine).unwrap(), expected_spectrum);
    }
}

fn assert_c64_svd_trunc_matches_host<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    source: &TensorMap<R, Complex64>,
    truncation: &Truncation,
) where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
        + std::fmt::Debug,
{
    let source_data = source.dense_data().unwrap().to_vec();
    let expected = host_svd_trunc(engine, source, truncation, |value: Complex64| value.re);
    let device = source.place(cuda).unwrap();

    let (
        Svd {
            u: u_device,
            s: s_device,
            vh: vh_device,
        },
        found,
    ) = device
        .svd_trunc(
            cuda,
            &codomain_axes(&device),
            &domain_axes(&device),
            truncation,
        )
        .unwrap();
    assert_device_factor_handles(source, [&u_device, &s_device, &vh_device]);
    let u = u_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let s = s_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let vh = vh_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let selection = &found.selection;

    assert_eq!(*selection.subspace(), expected.s.domain()[0]);
    for (actual, expected) in [(&u, &expected.u), (&s, &expected.s), (&vh, &expected.vh)] {
        assert_eq!(structural_snapshot(actual), structural_snapshot(expected));
    }
    let mut kept = s.diagview(engine).unwrap();
    kept.sort_by(|left, right| left.sector.cmp(&right.sector));
    assert_eq!(kept.len(), expected.singular_values.len());
    for (actual, expected) in kept.iter().zip(&expected.singular_values) {
        assert_eq!(actual.sector, expected.sector);
        let values: Vec<f64> = actual.values.iter().map(|value| value.re).collect();
        numerics::assert_slices_close("values", &values, &expected.values, FACTOR_TERMS);
    }
    assert!((found.error - expected.error).abs() <= 1e-9 * (1.0 + expected.error));

    assert!(is_isometric!(engine, u, 1e-10), "U^H U = I");
    assert!(
        is_isometric!(engine, vh.adjoint(engine).unwrap(), 1e-10),
        "V^H V = I"
    );
    let actual_rebuilt = u.compose(engine, &s).unwrap().compose(engine, &vh).unwrap();
    let expected_rebuilt = expected
        .u
        .compose(engine, &expected.s)
        .unwrap()
        .compose(engine, &expected.vh)
        .unwrap();
    numerics::assert_slices_close(
        "actual_rebuilt",
        actual_rebuilt.dense_data().unwrap(),
        expected_rebuilt.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_eq!(
        device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        source_data
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_c64_svd_matches_host_spectra_and_truncation_policies() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let u1 = Arc::new(U1FusionRule);
    let rows = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 3), (U1Irrep::new(1).unwrap(), 2)],
    )
    .unwrap();
    let cols = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let rectangular = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&rows],
        [&cols],
        distinct_c64_fill(),
    )
    .unwrap();
    assert_c64_svd_matches_host(engine, cuda, &rectangular);

    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    let su2_tensor = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2, &su2],
        [&su2, &su2],
        distinct_c64_fill(),
    )
    .unwrap();
    assert_c64_svd_matches_host(engine, cuda, &su2_tensor);

    let unmatched_space = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let policies = [
        // Full, discard-all, and mixed keep/drop decisions.
        Truncation::Full,
        Truncation::rank(0),
        Truncation::rank(2),
        Truncation::rank(usize::MAX),
        Truncation::absolute_cutoff(0.25).unwrap(),
        Truncation::relative_inf_cutoff(0.2).unwrap(),
        Truncation::relative_error(0.1).unwrap(),
        Truncation::space(unmatched_space.truncspace()),
        Truncation::rank(3).and(Truncation::absolute_cutoff(0.1).unwrap()),
    ];
    for policy in &policies {
        assert_c64_svd_trunc_matches_host(engine, cuda, &rectangular, policy);
    }
    assert_c64_svd_trunc_matches_host(engine, cuda, &su2_tensor, &Truncation::rank(2));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_su2_svd_trunc_matches_host_at_every_weighted_rank_budget() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    // What: SU(2) spectra with nontrivial degeneracies and quantum dimensions
    // 1, 2 and 3 take the Host decision at every integer rank budget, most of
    // which land exactly on a cumulative `dim(c)` sum, in f64 and c64.
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
    )
    .unwrap();
    // Hashed fills keep singular values apart, so device rounding cannot
    // reorder a near-tie that the budget then splits.
    let mut ordinal = 0usize;
    let real = TensorMap::from_subblock_fn(engine, &runtime, [&leg, &leg], [&leg], |_, _| {
        ordinal += 1;
        pseudo_random_c64(ordinal).re
    })
    .unwrap();
    let complex = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&leg, &leg],
        [&leg],
        distinct_c64_fill(),
    )
    .unwrap();
    for budget in 0..=12 {
        assert_typed_cuda_svd_trunc_matches_host(engine, cuda, &real, &Truncation::rank(budget));
        assert_c64_svd_trunc_matches_host(engine, cuda, &complex, &Truncation::rank(budget));
    }
}

/// Over `svd_compact` of the same input, `svd_trunc` downloads one more
/// buffer: the `K = sum_c min(m_c, n_c)` diagonal entries of `s`, in the
/// payload dtype. The factors stay on the device.
fn assert_svd_trunc_downloads_only_the_spectrum<D>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    source: &TensorMap<U1FusionRule, D>,
) where
    D: symtn::typed::CudaFactorizationPayload
        + symtn::typed::FactorizationScalar
        + symtn::typed::SpectrumMagnitude,
{
    let k: usize = source
        .svd_compact(engine, &[0], &[1])
        .unwrap()
        .s
        .diagview(engine)
        .unwrap()
        .iter()
        .map(|entry| entry.values.len())
        .sum();
    assert!(k > 0);
    let device = source.place(cuda).unwrap();
    let before = symtn::expert::cuda_transfer_stats();
    let compact = device.svd_compact(cuda, &[0], &[1]).unwrap();
    let middle = symtn::expert::cuda_transfer_stats();
    let truncated = device
        .svd_trunc(cuda, &[0], &[1], &Truncation::rank(2))
        .unwrap();
    let after = symtn::expert::cuda_transfer_stats();
    drop((compact, truncated));
    assert_eq!(
        after.d2h_calls - middle.d2h_calls,
        middle.d2h_calls - before.d2h_calls + 1
    );
    assert_eq!(
        after.d2h_bytes - middle.d2h_bytes,
        middle.d2h_bytes - before.d2h_bytes + (k * std::mem::size_of::<D>()) as u64
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_trunc_downloads_only_the_spectrum() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let u1 = Arc::new(U1FusionRule);
    let rows = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 3), (U1Irrep::new(1).unwrap(), 2)],
    )
    .unwrap();
    let cols = GradedSpace::try_new(
        Arc::clone(&u1),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let complex = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&rows],
        [&cols],
        distinct_c64_fill(),
    )
    .unwrap();
    let mut real_fill = distinct_c64_fill();
    let real = TensorMap::<_, f64>::from_subblock_fn(
        engine,
        &runtime,
        [&rows],
        [&cols],
        |trees, index| real_fill(trees, index).re,
    )
    .unwrap();
    assert_svd_trunc_downloads_only_the_spectrum(engine, cuda, &real);
    assert_svd_trunc_downloads_only_the_spectrum(engine, cuda, &complex);
}
