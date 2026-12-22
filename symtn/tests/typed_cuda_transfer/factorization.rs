use super::*;
use crate::su2::{su2_irrep, su2_rule};
use symtn::sector::ZNIrrep;

/// [`HostSvdTrunc`] for the Hermitian eigendecomposition.
struct HostEighTrunc<R: SectorCodec, D> {
    d: TensorMap<R, D>,
    v: TensorMap<R, D>,
    eigenvalues: Vec<symtn::typed::SectorSpectrum<R::Sector, f64>>,
    error: f64,
}

fn host_eigh_trunc<R, D>(
    engine: &mut dyn symtn::typed::Engine,
    source: &TensorMap<R, D>,
    truncation: &Truncation,
    to_f64: impl Fn(D) -> f64,
) -> HostEighTrunc<R, D>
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
    let Eigh { d, v } = source
        .eigh_full(
            engine,
            &codomain_axes(source),
            &domain_axes(source),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let found = d.domain()[0]
        .find_truncated(&d.diagview(engine).unwrap(), truncation)
        .unwrap();
    let d = d
        .restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])
        .unwrap();
    HostEighTrunc {
        v: v.restrict_leg(engine, &[(v.codomain_rank(), &found.selection)])
            .unwrap(),
        eigenvalues: labelled_f64(engine, &d, to_f64),
        d,
        error: found.error,
    }
}

fn assert_reduction_parity<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    lhs: &TensorMap<R, f64>,
    rhs: &TensorMap<R, f64>,
) where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let expected_inner = lhs.inner(engine, rhs).unwrap();
    let expected_norm = lhs.norm(engine, 2.0).unwrap();
    let lhs_device = lhs.place(cuda).unwrap();
    let rhs_device = rhs.place(cuda).unwrap();
    let inner = lhs_device.inner(cuda, &rhs_device).unwrap();
    let norm = lhs_device.norm(cuda, 2.0).unwrap();
    let tolerance = 1e-12 * (1.0 + expected_inner.abs().max(expected_norm));

    assert!((inner - expected_inner).abs() <= tolerance);
    assert!((norm - expected_norm).abs() <= tolerance);
    let self_inner = lhs_device.inner(cuda, &lhs_device).unwrap();
    assert!((self_inner - norm.powi(2)).abs() <= 1e-12 * (1.0 + self_inner.abs()));
}

fn assert_typed_cuda_qr_matches_host<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    source: &TensorMap<R, f64>,
) where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let provider = source.provider() as *const R;
    let runtime = symtn::typed::__network::runtime_identity(source.runtime());
    let source_bits: Vec<_> = source
        .dense_data()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let Qr {
        q: expected_left,
        r: expected_right,
    } = source
        .qr_compact(engine, &codomain_axes(source), &domain_axes(source))
        .unwrap();
    let source_device = source.place(cuda).unwrap();
    let Qr {
        q: left_device,
        r: right_device,
    } = source_device
        .qr_compact(
            cuda,
            &codomain_axes(&source_device),
            &domain_axes(&source_device),
        )
        .unwrap();

    for factor in [&left_device, &right_device] {
        assert!(std::ptr::eq(factor.provider(), provider));
        assert!(runtime.matches(factor.runtime()));
        assert_eq!(factor.placement(), symtn::expert::Placement::Cuda(0));
    }
    let left = left_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let right = right_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    numerics::assert_slices_close(
        "left",
        left.dense_data().unwrap(),
        expected_left.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    numerics::assert_slices_close(
        "right",
        right.dense_data().unwrap(),
        expected_right.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_eq!(
        structural_snapshot(&left),
        structural_snapshot(&expected_left)
    );
    assert_eq!(
        structural_snapshot(&right),
        structural_snapshot(&expected_right)
    );
    let rebuilt = left.compose(engine, &right).unwrap();
    numerics::assert_slices_close(
        "rebuilt",
        rebuilt.dense_data().unwrap(),
        source.dense_data().unwrap(),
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

fn assert_finite_r_diagonal_nonnegative<R>(right: &TensorMap<R, f64>)
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64> + CheckedFusionAlgebra + SectorCodec,
{
    for block_index in 0..right.subblock_count() {
        let block = right.subblock(block_index).unwrap();
        let diagonal_len = block.shape()[0].min(block.shape()[1]);
        for index in 0..diagonal_len {
            let value = right.dense_data().unwrap()
                [block.offset() + index * block.strides()[0] + index * block.strides()[1]];
            if value.is_finite() {
                assert!(value >= 0.0, "negative finite R diagonal {value:?}");
            }
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_reductions_cover_weights_providers_lazy_and_preflight() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();

    let u1_provider = Arc::new(U1FusionRule);
    let u1_leg = GradedSpace::try_new(
        Arc::clone(&u1_provider),
        [(U1Irrep::new(0).unwrap(), 1), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let u1_lhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&u1_leg], [&u1_leg], |trees, _| {
            if trees.coupled() == &U1Irrep::new(0).unwrap() {
                1.0
            } else {
                2.0
            }
        })
        .unwrap();
    let u1_rhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&u1_leg], [&u1_leg], |trees, _| {
            if trees.coupled() == &U1Irrep::new(0).unwrap() {
                3.0
            } else {
                4.0
            }
        })
        .unwrap();
    assert_eq!(u1_lhs.inner(engine, &u1_rhs).unwrap(), 11.0);
    assert_reduction_parity(engine, cuda, &u1_lhs, &u1_rhs);

    let u1_device = u1_lhs.place(cuda).unwrap();
    let u1_norm = u1_device.norm(cuda, 2.0).unwrap();
    let lazy = u1_device.adjoint(cuda).unwrap();
    assert!((lazy.norm(cuda, 2.0).unwrap() - u1_norm).abs() < 1e-12);
    assert!(matches!(
        lazy.inner(cuda, &lazy),
        Err(symtn::typed::Error::UnsupportedOnDevice(_))
    ));
    let u1_rhs_device = u1_rhs.place(cuda).unwrap();
    let repeated = u1_device.inner(cuda, &u1_rhs_device).unwrap();
    for _ in 0..3 {
        assert_eq!(u1_device.inner(cuda, &u1_rhs_device).unwrap(), repeated);
    }

    let su2_provider = Arc::new(su2_rule());
    let spin0 = su2_irrep(0);
    let spin_half = su2_irrep(1);
    let su2_leg = GradedSpace::try_new(
        Arc::clone(&su2_provider),
        [(spin0.clone(), 1), (spin_half.clone(), 1)],
    )
    .unwrap();
    let su2_lhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&su2_leg], [&su2_leg], |trees, _| {
            if trees.coupled() == &spin0 {
                1.0
            } else {
                2.0
            }
        })
        .unwrap();
    let su2_rhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&su2_leg], [&su2_leg], |trees, _| {
            if trees.coupled() == &spin0 {
                3.0
            } else {
                4.0
            }
        })
        .unwrap();
    // dim(j=0) * 1 * 3 + dim(j=1/2) * 2 * 4 = 1 * 3 + 2 * 8.
    assert_eq!(su2_lhs.inner(engine, &su2_rhs).unwrap(), 19.0);
    assert_reduction_parity(engine, cuda, &su2_lhs, &su2_rhs);

    let su2_rank5_lhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2_leg, &su2_leg, &su2_leg],
        [&su2_leg, &su2_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    let su2_rank5_rhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2_leg, &su2_leg, &su2_leg],
        [&su2_leg, &su2_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 3.0,
    )
    .unwrap();
    assert_reduction_parity(engine, cuda, &su2_rank5_lhs, &su2_rank5_rhs);

    let fz2_provider = Arc::new(FermionParityFusionRule::new());
    let fz2_leg = GradedSpace::try_new(
        Arc::clone(&fz2_provider),
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .unwrap();
    let fz2_lhs =
        TensorMap::from_subblock_fn(engine, &runtime, [&fz2_leg], [&fz2_leg], |_, indices| {
            indices.iter().sum::<usize>() as f64 + 1.0
        })
        .unwrap();
    let fz2_rhs =
        TensorMap::from_subblock_fn(engine, &runtime, [&fz2_leg], [&fz2_leg], |_, indices| {
            indices.iter().sum::<usize>() as f64 + 3.0
        })
        .unwrap();
    assert_reduction_parity(engine, cuda, &fz2_lhs, &fz2_rhs);

    let product_provider = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            U1FusionRule,
            FermionParityFusionRule::new(),
        )
        .unwrap(),
    );
    let product_leg = GradedSpace::try_new(
        Arc::clone(&product_provider),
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
    let product_lhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product_leg],
        [&product_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 2.0,
    )
    .unwrap();
    let product_rhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product_leg],
        [&product_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 5.0,
    )
    .unwrap();
    assert_reduction_parity(engine, cuda, &product_lhs, &product_rhs);

    let callback_count = Arc::new(AtomicUsize::new(0));
    let probe_provider = Arc::new(ReentrantDimensionRule {
        calls: Arc::clone(&callback_count),
    });
    let probe_leg = GradedSpace::try_new(Arc::clone(&probe_provider), [(ProbeSector, 1)]).unwrap();
    let probe_lhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&probe_leg], [&probe_leg], |_, _| 2.0)
            .unwrap();
    let probe_rhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&probe_leg], [&probe_leg], |_, _| 3.0)
            .unwrap();
    let calls_before_reduction = callback_count.load(Ordering::SeqCst);
    let probe_rhs_device = probe_rhs.place(cuda).unwrap();
    assert_eq!(
        probe_lhs
            .place(cuda)
            .unwrap()
            .inner(cuda, &probe_rhs_device)
            .unwrap(),
        6.0
    );
    assert!(callback_count.load(Ordering::SeqCst) > calls_before_reduction);

    // The same custom provider through a device structural transform.
    let probe_device = probe_lhs.place(cuda).unwrap();
    assert_eq!(
        probe_device
            .permute(cuda, &[1], &[0])
            .unwrap()
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        probe_lhs
            .permute(engine, &[1], &[0])
            .unwrap()
            .dense_data()
            .unwrap()
    );

    let other_runtime = Runtime::new();
    let foreign =
        TensorMap::from_subblock_fn(engine, &other_runtime, [&u1_leg], [&u1_leg], |_, _| 1.0)
            .unwrap()
            .place(cuda)
            .unwrap();
    assert_eq!(
        u1_device.inner(cuda, &foreign).unwrap_err(),
        symtn::typed::Error::RuntimeMismatch
    );

    let wider = GradedSpace::try_new(
        Arc::clone(&u1_provider),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let mismatched = TensorMap::from_subblock_fn(engine, &runtime, [&wider], [&wider], |_, _| 1.0)
        .unwrap()
        .place(cuda)
        .unwrap();
    assert!(matches!(
        u1_device.inner(cuda, &mismatched),
        Err(symtn::typed::Error::Operation(operation))
            if matches!(*operation, symtn::typed::OperationError::SpaceMismatch { .. })
    ));
    assert_eq!(
        u1_device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        u1_lhs.dense_data().unwrap()
    );

    let zn3 = Arc::new(ZNFusionRule::new(3).unwrap());
    let charge0 = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(0, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let charge1 = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(1, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let empty: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&charge0], [&charge1], |_, _| 1.0).unwrap();
    assert!(empty.dense_data().unwrap().is_empty());
    let empty_device = empty.place(cuda).unwrap();
    assert_eq!(empty_device.norm(cuda, 2.0).unwrap(), 0.0);
    assert_eq!(empty_device.inner(cuda, &empty_device).unwrap(), 0.0);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_qr_compact_streams_multiplicity_free_f64_factors() {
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
    let mixed = TensorMap::from_subblock_fn(engine, &runtime, [&tall], [&wide], |_, indices| {
        if indices[0] == indices[1] {
            6.0 + indices[0] as f64
        } else {
            (1 + indices[0] + 2 * indices[1]) as f64
        }
    })
    .unwrap();
    assert_typed_cuda_qr_matches_host(engine, cuda, &mixed);

    let charge_zero_only =
        GradedSpace::try_new(Arc::clone(&u1), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let unmatched = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&tall],
        [&charge_zero_only],
        |_, indices| {
            if indices[0] == indices[1] {
                4.0 + indices[0] as f64
            } else {
                1.0
            }
        },
    )
    .unwrap();
    assert_typed_cuda_qr_matches_host(engine, cuda, &unmatched);

    let square = TensorMap::from_subblock_fn(engine, &runtime, [&wide], [&wide], |_, indices| {
        if indices[0] == indices[1] {
            8.0 + indices[0] as f64
        } else {
            (1 + indices[0] + indices[1]) as f64
        }
    })
    .unwrap();
    assert_typed_cuda_qr_matches_host(engine, cuda, &square);

    let su2 = Arc::new(su2_rule());
    let su2_leg =
        GradedSpace::try_new(Arc::clone(&su2), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    let su2_tensor =
        TensorMap::from_subblock_fn(engine, &runtime, [&su2_leg], [&su2_leg], |_, indices| {
            if indices[0] == indices[1] {
                7.0 + indices[0] as f64
            } else {
                1.0
            }
        })
        .unwrap();
    assert_typed_cuda_qr_matches_host(engine, cuda, &su2_tensor);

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
        |_, indices| {
            if indices[0] == indices[1] {
                5.0 + indices[0] as f64
            } else {
                1.0
            }
        },
    )
    .unwrap();
    assert_typed_cuda_qr_matches_host(engine, cuda, &product_tensor);

    let multi_tree = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2_leg, &su2_leg],
        [&su2_leg],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    let Qr {
        q: expected_multi_left,
        r: expected_multi_right,
    } = multi_tree
        .qr_compact(
            engine,
            &codomain_axes(&multi_tree),
            &domain_axes(&multi_tree),
        )
        .unwrap();
    let multi_tree_device = multi_tree.place(cuda).unwrap();
    let Qr { q: left, r: right } = multi_tree_device
        .qr_compact(
            cuda,
            &codomain_axes(&multi_tree_device),
            &domain_axes(&multi_tree_device),
        )
        .unwrap();
    let left = left.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
    let right = right.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
    assert_eq!(
        structural_snapshot(&left),
        structural_snapshot(&expected_multi_left)
    );
    assert_eq!(
        structural_snapshot(&right),
        structural_snapshot(&expected_multi_right)
    );
    let rebuilt = left.compose(engine, &right).unwrap();
    numerics::assert_slices_close(
        "rebuilt",
        rebuilt.dense_data().unwrap(),
        multi_tree.dense_data().unwrap(),
        FACTOR_TERMS,
    );

    let zero = TensorMap::from_subblock_fn(engine, &runtime, [&wide], [&wide], |_, _| 0.0).unwrap();
    let zero_device = zero.place(cuda).unwrap();
    let Qr {
        q: zero_left,
        r: zero_right,
    } = zero_device
        .qr_compact(
            cuda,
            &codomain_axes(&zero_device),
            &domain_axes(&zero_device),
        )
        .unwrap();
    let zero_left = zero_left
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let zero_right = zero_right
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let zero_rebuilt = zero_left.compose(engine, &zero_right).unwrap();
    numerics::assert_slices_close(
        "zero_rebuilt",
        zero_rebuilt.dense_data().unwrap(),
        zero.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_finite_r_diagonal_nonnegative(&zero_right);

    let rank_deficient_leg =
        GradedSpace::try_new(Arc::clone(&u1), [(U1Irrep::new(0).unwrap(), 3)]).unwrap();
    let rank_deficient = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&rank_deficient_leg],
        [&rank_deficient_leg],
        |_, indices| (indices[0] + 1) as f64 * (indices[1] + 1) as f64,
    )
    .unwrap();
    let Qr {
        q: rank_left,
        r: rank_right,
    } = rank_deficient
        .place(cuda)
        .unwrap()
        .qr_compact(
            cuda,
            &codomain_axes(&rank_deficient),
            &domain_axes(&rank_deficient),
        )
        .unwrap();
    let rank_left = rank_left
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let rank_right = rank_right
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert!(is_isometric!(engine, rank_left, 1e-10));
    numerics::assert_slices_close(
        "rank_left .compose(rank_right)",
        rank_left
            .compose(engine, &rank_right)
            .unwrap()
            .dense_data()
            .unwrap(),
        rank_deficient.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_finite_r_diagonal_nonnegative(&rank_right);

    let tiny_negative = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&charge_zero_only],
        [&charge_zero_only],
        |_, indices| {
            if indices[0] == indices[1] {
                -1.0e-300 * (indices[0] + 1) as f64
            } else {
                0.0
            }
        },
    )
    .unwrap();
    let Qr {
        q: tiny_left,
        r: tiny_right,
    } = tiny_negative
        .place(cuda)
        .unwrap()
        .qr_compact(
            cuda,
            &codomain_axes(&tiny_negative),
            &domain_axes(&tiny_negative),
        )
        .unwrap();
    let tiny_left = tiny_left
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let tiny_right = tiny_right
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    numerics::assert_slices_close(
        "tiny_left .compose(tiny_right)",
        tiny_left
            .compose(engine, &tiny_right)
            .unwrap()
            .dense_data()
            .unwrap(),
        tiny_negative.dense_data().unwrap(),
        FACTOR_TERMS,
    );
    assert_finite_r_diagonal_nonnegative(&tiny_right);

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
    assert!(empty.dense_data().unwrap().is_empty());
    assert_typed_cuda_qr_matches_host(engine, cuda, &empty);

    let device = mixed.place(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    assert!(matches!(
        lazy.qr_compact(cuda, &codomain_axes(&lazy), &domain_axes(&lazy)),
        Err(symtn::typed::Error::UnsupportedOnDevice(_))
    ));
    let expected = device
        .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let expected_left = expected
        .q
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let expected_right = expected
        .r
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    for _ in 0..3 {
        let actual = device
            .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap();
        numerics::assert_slices_close(
            "actual.q",
            actual
                .q
                .place(&mut symtn::typed::CpuEngine::serial())
                .unwrap()
                .dense_data()
                .unwrap(),
            expected_left.dense_data().unwrap(),
            FACTOR_TERMS,
        );
        numerics::assert_slices_close(
            "actual.r",
            actual
                .r
                .place(&mut symtn::typed::CpuEngine::serial())
                .unwrap()
                .dense_data()
                .unwrap(),
            expected_right.dense_data().unwrap(),
            FACTOR_TERMS,
        );
    }
}

/// `a + a^H` as a Hermitian fixture with nonzero imaginary off-diagonals: a
/// transpose-only admission rule would reject it.
fn hermitian_c64<R>(
    engine: &mut dyn symtn::typed::Engine,
    source: &TensorMap<R, Complex64>,
) -> TensorMap<R, Complex64>
where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let source_adjoint = source.adjoint(engine).unwrap();
    let hermitian = source
        .axpby(
            engine,
            Complex64::new(1.0, 0.0),
            &source_adjoint,
            Complex64::new(1.0, 0.0),
        )
        .unwrap();
    assert!(
        hermitian.subblock_count() > 0
            && (0..hermitian.subblock_count()).any(|index| {
                let block = hermitian.subblock(index).unwrap();
                (0..block.shape()[0]).any(|row| {
                    (0..block.shape()[1]).any(|col| {
                        row != col
                            && hermitian.dense_data().unwrap()[block.offset()
                                + row * block.strides()[0]
                                + col * block.strides()[1]]
                                .im
                                .abs()
                                > 1e-6
                    })
                })
            }),
        "Hermitian fixture must have nonzero imaginary off-diagonal entries"
    );
    hermitian
}

fn assert_c64_eigh_trunc_composition_matches_host<R>(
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
    let expected = host_eigh_trunc(engine, source, truncation, |value: Complex64| value.re);
    let device = source.place(cuda).unwrap();

    let Eigh {
        d: d_device,
        v: v_device,
    } = device
        .eigh_full(
            cuda,
            &codomain_axes(&device),
            &domain_axes(&device),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    assert_device_factor_handles(source, [&d_device, &v_device]);
    let d = d_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let v = v_device
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();

    let found = d.domain()[0]
        .find_truncated(&d.diagview(engine).unwrap(), truncation)
        .unwrap();
    let selection = &found.selection;
    let d = d
        .restrict_leg(engine, &[(0, selection), (1, selection)])
        .unwrap();
    let v = v
        .restrict_leg(engine, &[(v.codomain_rank(), selection)])
        .unwrap();

    assert_eq!(*selection.subspace(), expected.d.domain()[0]);
    assert_eq!(structural_snapshot(&d), structural_snapshot(&expected.d));
    assert_eq!(structural_snapshot(&v), structural_snapshot(&expected.v));
    // Hermitian eigenvalues are real for a complex payload too.
    assert!(
        d.dense_data()
            .unwrap()
            .iter()
            .all(|value| value.im.abs() <= 1e-10),
        "eigenvalues must be real"
    );
    let mut kept = d.diagview(engine).unwrap();
    kept.sort_by(|left, right| left.sector.cmp(&right.sector));
    assert_eq!(kept.len(), expected.eigenvalues.len());
    for (actual, expected) in kept.iter().zip(&expected.eigenvalues) {
        assert_eq!(actual.sector, expected.sector);
        let values: Vec<f64> = actual.values.iter().map(|value| value.re).collect();
        numerics::assert_slices_close("values", &values, &expected.values, FACTOR_TERMS);
    }
    assert!((found.error - expected.error).abs() <= 1e-9 * (1.0 + expected.error));

    assert!(is_isometric!(engine, v, 1e-10), "V^H V = I");
    if matches!(truncation, Truncation::Full) {
        let v_adjoint = v.adjoint(engine).unwrap();
        let rebuilt = v
            .compose(engine, &d)
            .unwrap()
            .compose(engine, &v_adjoint)
            .unwrap();
        numerics::assert_slices_close(
            "rebuilt",
            rebuilt.dense_data().unwrap(),
            &source_data,
            FACTOR_TERMS,
        );
    }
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
fn typed_cuda_c64_eigh_admits_hermitian_and_rejects_complex_symmetric_input() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 3), (U1Irrep::new(1).unwrap(), 2)],
    )
    .unwrap();
    let host_result = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        distinct_c64_fill(),
    )
    .unwrap();
    let hermitian = hermitian_c64(engine, &host_result);
    assert_c64_eigh_trunc_composition_matches_host(engine, cuda, &hermitian, &Truncation::Full);
    assert_c64_eigh_trunc_composition_matches_host(engine, cuda, &hermitian, &Truncation::rank(2));

    let Eigh { d, v } = hermitian
        .place(cuda)
        .unwrap()
        .eigh_full(
            cuda,
            &codomain_axes(&hermitian),
            &domain_axes(&hermitian),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let d = d.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
    let v = v.place(&mut symtn::typed::CpuEngine::serial()).unwrap();
    assert!(is_isometric!(engine, v, 1e-10), "V^H V = I");
    let v_adjoint = v.adjoint(engine).unwrap();
    numerics::assert_slices_close(
        "v.compose(d)  .compose(v.adjoint())",
        v.compose(engine, &d)
            .unwrap()
            .compose(engine, &v_adjoint)
            .unwrap()
            .dense_data()
            .unwrap(),
        hermitian.dense_data().unwrap(),
        FACTOR_TERMS,
    );

    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    let host_result = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2],
        [&su2, &su2],
        distinct_c64_fill(),
    )
    .unwrap();
    let su2_hermitian = hermitian_c64(engine, &host_result);
    assert_c64_eigh_trunc_composition_matches_host(engine, cuda, &su2_hermitian, &Truncation::Full);

    // `a^T = a` but `a^H != a`: a transpose-only admission rule would accept.
    let complex_symmetric = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        |_, indices| {
            let (row, col) = (indices[0].min(indices[1]), indices[0].max(indices[1]));
            Complex64::new(1.0 + row as f64, 1.0 + col as f64)
        },
    )
    .unwrap();
    assert!(
        complex_symmetric
            .eigh_full(
                engine,
                &codomain_axes(&complex_symmetric),
                &domain_axes(&complex_symmetric),
                HermitianTol::DEFAULT
            )
            .err()
            .unwrap()
            .report()
            .contains("eigh requires Hermitian coupled-sector blocks"),
        "the Host oracle rejects a complex-symmetric non-Hermitian input"
    );
    let device_error = complex_symmetric
        .place(cuda)
        .unwrap()
        .eigh_full(
            cuda,
            &codomain_axes(&complex_symmetric),
            &domain_axes(&complex_symmetric),
            HermitianTol::DEFAULT,
        )
        .expect_err("device EIGH must reject a complex-symmetric non-Hermitian input");
    assert!(
        matches!(
            &device_error,
            symtn::typed::Error::Operation(error)
                if matches!(
                    **error,
                    symtn::typed::OperationError::InvalidArgument { .. }
                )
        ),
        "unexpected error: {device_error:?}"
    );

    // A 2x2 hand case: `[[1, i], [-i, 1]]` is Hermitian, `[[1, i], [i, 1]]` is
    // complex-symmetric and must be rejected.
    let leg =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let hand_hermitian = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&leg],
        [&leg],
        |_, indices| match (indices[0], indices[1]) {
            (0, 1) => Complex64::new(0.0, 1.0),
            (1, 0) => Complex64::new(0.0, -1.0),
            _ => Complex64::new(1.0, 0.0),
        },
    )
    .unwrap();
    let Eigh { d, .. } = hand_hermitian
        .place(cuda)
        .unwrap()
        .eigh_full(
            cuda,
            &codomain_axes(&hand_hermitian),
            &domain_axes(&hand_hermitian),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let mut values: Vec<f64> = d
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .iter()
        .map(|z| z.re)
        .collect();
    values.sort_by(f64::total_cmp);
    numerics::assert_slices_close("values", &values, &[0.0, 0.0, 0.0, 2.0], FACTOR_TERMS);

    let hand_symmetric = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&leg],
        [&leg],
        |_, indices| {
            if indices[0] == indices[1] {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 1.0)
            }
        },
    )
    .unwrap();
    assert!(hand_symmetric
        .place(cuda)
        .unwrap()
        .eigh_full(
            cuda,
            &codomain_axes(&hand_symmetric),
            &domain_axes(&hand_symmetric),
            HermitianTol::DEFAULT
        )
        .err()
        .unwrap()
        .report()
        .contains("eigh requires Hermitian coupled-sector blocks"));
}
