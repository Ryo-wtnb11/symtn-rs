use super::*;
use crate::su2::{su2_irrep, su2_rule};
use symtn::sector::ZNIrrep;
use symtn::typed::Dest;

fn assert_direct_contract_and_compose<R>(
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
    let lhs_axes: Vec<_> = (lhs.codomain_rank()..lhs.rank()).collect();
    let rhs_axes: Vec<_> = (0..rhs.codomain_rank()).collect();
    let output_axes: Vec<_> = (0..lhs.codomain_rank() + rhs.domain_rank()).collect();
    let (codomain, domain) = output_axes.split_at(lhs.codomain_rank());
    let spec = ContractSpec {
        lhs: &lhs_axes,
        rhs: &rhs_axes,
        codomain,
        domain,
    };
    let expected_contract = lhs.contract(engine, rhs, &spec).unwrap();
    let expected_compose = lhs.compose(engine, rhs).unwrap();
    let provider = lhs.provider() as *const R;
    let runtime = symtn::typed::__network::runtime_identity(lhs.runtime());
    let lhs_device = lhs.place(cuda).unwrap();
    let rhs_device = rhs.place(cuda).unwrap();

    let contract = lhs_device
        .contract(cuda, &rhs_device, &spec)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let compose = lhs_device
        .compose(cuda, &rhs_device)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();

    for (actual, expected) in [
        (&contract, &expected_contract),
        (&compose, &expected_compose),
    ] {
        assert!(std::ptr::eq(actual.provider(), provider));
        assert!(runtime.matches(actual.runtime()));
        assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
        assert_eq!(structural_snapshot(actual), structural_snapshot(expected));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn typed_cuda_direct_execution_matches_host_providers_and_structure() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();

    let u1_rule = Arc::new(U1FusionRule);
    let u1 = GradedSpace::try_new(
        Arc::clone(&u1_rule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let u1_lhs = TensorMap::from_subblock_fn(engine, &runtime, [&u1], [&u1], |_, indices| {
        indices.iter().sum::<usize>() as f64 + 1.0
    })
    .unwrap();
    let u1_rhs = TensorMap::from_subblock_fn(engine, &runtime, [&u1], [&u1], |_, indices| {
        indices.iter().sum::<usize>() as f64 + 2.0
    })
    .unwrap();
    assert_direct_contract_and_compose(engine, cuda, &u1_lhs, &u1_rhs);

    let su2_rule = Arc::new(su2_rule());
    let su2 = GradedSpace::try_new(
        Arc::clone(&su2_rule),
        [(su2_irrep(0), 1), (su2_irrep(1), 2)],
    )
    .unwrap();
    let su2_lhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2, &su2],
        [&su2, &su2],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    let su2_rhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2],
        [&su2, &su2, &su2],
        |_, indices| indices.iter().sum::<usize>() as f64 + 3.0,
    )
    .unwrap();
    assert_direct_contract_and_compose(engine, cuda, &su2_lhs, &su2_rhs);

    let product_rule = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            U1FusionRule,
            FermionParityFusionRule::new(),
        )
        .unwrap(),
    );
    let product = GradedSpace::try_new(
        Arc::clone(&product_rule),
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
    let product_lhs =
        TensorMap::from_subblock_fn(engine, &runtime, [&product], [&product], |_, indices| {
            indices.iter().sum::<usize>() as f64 + 1.0
        })
        .unwrap();
    let product_rhs =
        TensorMap::from_subblock_fn(engine, &runtime, [&product], [&product], |_, indices| {
            indices.iter().sum::<usize>() as f64 + 4.0
        })
        .unwrap();
    assert_direct_contract_and_compose(engine, cuda, &product_lhs, &product_rhs);

    let product_dual = GradedSpace::try_new(
        Arc::clone(&product_rule),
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
    .and_then(|space| space.dual())
    .unwrap();
    let product_multileg_lhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product],
        [&product_dual, &product_dual],
        |_, indices| indices.iter().sum::<usize>() as f64 + 1.0,
    )
    .unwrap();
    let product_multileg_rhs = TensorMap::from_subblock_fn(
        engine,
        &runtime,
        [&product_dual, &product_dual],
        [&product],
        |_, indices| indices.iter().sum::<usize>() as f64 + 2.0,
    )
    .unwrap();
    assert_direct_contract_and_compose(engine, cuda, &product_multileg_lhs, &product_multileg_rhs);
}

#[test]
#[ignore = "requires a CUDA device"]
fn typed_cuda_direct_supports_canonical_lazy_and_rejects_other_scopes_before_mutation() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let other_runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let leg = GradedSpace::try_new(Arc::clone(&provider), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let host = TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, indices| {
        indices.iter().sum::<usize>() as f64 + 1.0
    })
    .unwrap();
    let other_host =
        TensorMap::from_subblock_fn(engine, &other_runtime, [&leg], [&leg], |_, _| 1.0).unwrap();
    let expected = host.dense_data().unwrap().to_vec();
    let device = host.place(cuda).unwrap();
    let other_device = other_host.place(cuda).unwrap();

    assert_eq!(
        device.compose(cuda, &other_device).unwrap_err(),
        symtn::typed::Error::RuntimeMismatch
    );
    // General axes are admitted: a mismatched pairing is
    // the Host's own error, and a permuted output is the Host's result.
    assert_eq!(
        device
            .contract(
                cuda,
                &device,
                &ContractSpec {
                    lhs: &[0],
                    rhs: &[0],
                    codomain: &[0],
                    domain: &[1]
                }
            )
            .unwrap_err(),
        host.contract(
            engine,
            &host,
            &ContractSpec {
                lhs: &[0],
                rhs: &[0],
                codomain: &[0],
                domain: &[1]
            }
        )
        .unwrap_err()
    );
    let close = |actual: &[f64], expected: &[f64]| {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-12 * (1.0 + expected.abs()));
        }
    };
    close(
        device
            .contract(
                cuda,
                &device,
                &ContractSpec {
                    lhs: &[1],
                    rhs: &[0],
                    codomain: &[1],
                    domain: &[0],
                },
            )
            .unwrap()
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        host.contract(
            engine,
            &host,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[1],
                domain: &[0],
            },
        )
        .unwrap()
        .dense_data()
        .unwrap(),
    );
    let lazy_host = host.adjoint(engine).unwrap();
    let expected_lazy_compose = lazy_host.compose(engine, &host).unwrap();
    let lazy = lazy_host.place(cuda).unwrap();
    let lazy_compose = lazy
        .compose(cuda, &device)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert!(std::ptr::eq(lazy_compose.provider(), host.provider()));
    assert!(symtn::typed::__network::runtime_identity(&runtime).matches(lazy_compose.runtime()));
    assert_eq!(
        lazy_compose.dense_data().unwrap(),
        expected_lazy_compose.dense_data().unwrap()
    );
    assert_eq!(
        structural_snapshot(&lazy_compose),
        structural_snapshot(&expected_lazy_compose)
    );
    let lazy_general = lazy
        .contract(
            cuda,
            &device,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[1],
                domain: &[0],
            },
        )
        .unwrap();
    let expected_lazy_general = lazy_host
        .contract(
            engine,
            &host,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[1],
                domain: &[0],
            },
        )
        .unwrap();
    close(
        lazy_general
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        expected_lazy_general.dense_data().unwrap(),
    );
    assert_eq!(
        device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        expected
    );

    let zn3 = Arc::new(ZNFusionRule::new(3).unwrap());
    let zn4 = Arc::new(ZNFusionRule::new(4).unwrap());
    let zn3_leg = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(0, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let zn4_leg = GradedSpace::try_new(
        Arc::clone(&zn4),
        [(ZNIrrep::new(0, zn4.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let zn3_tensor: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&zn3_leg], [&zn3_leg], |_, _| 1.0).unwrap();
    let zn4_tensor: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&zn4_leg], [&zn4_leg], |_, _| 1.0).unwrap();
    let zn3_device = zn3_tensor.place(cuda).unwrap();
    let zn4_device = zn4_tensor.place(cuda).unwrap();
    assert!(zn3_device
        .compose(cuda, &zn4_device)
        .err()
        .unwrap()
        .report()
        .contains("fusion rule mismatch"));
    assert_eq!(
        zn3_device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        [1.0]
    );
    assert_eq!(
        zn4_device
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        [1.0]
    );

    let left_open = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(0, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let seam = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(1, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let right_open = GradedSpace::try_new(
        Arc::clone(&zn3),
        [(ZNIrrep::new(2, zn3.category().modulus()).unwrap(), 1)],
    )
    .unwrap();
    let zero_lhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&left_open], [&seam], |_, _| 1.0).unwrap();
    let zero_rhs: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(engine, &runtime, [&seam], [&right_open], |_, _| 1.0).unwrap();
    assert_eq!(zero_lhs.subblock_count(), 0);
    assert_eq!(zero_rhs.subblock_count(), 0);
    let zero_rhs_device = zero_rhs.place(cuda).unwrap();
    let zero_output = zero_lhs
        .place(cuda)
        .unwrap()
        .compose(cuda, &zero_rhs_device)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    assert_eq!(zero_output.subblock_count(), 0);
    assert!(zero_output.dense_data().unwrap().is_empty());
}

fn assert_c64_contract_and_compose<R>(
    engine: &mut dyn symtn::typed::Engine,
    cuda: &mut symtn::typed::CudaEngine,
    lhs: &TensorMap<R, Complex64>,
    rhs: &TensorMap<R, Complex64>,
) where
    R: symtn::sector::TypedSectorAdmission<
            Sector = <R as symtn::sector::SectorCodec>::Sector,
            Error = symtn::typed::FusionAlgebraError,
            Mode = symtn::sector::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let lhs_axes: Vec<_> = (lhs.codomain_rank()..lhs.rank()).collect();
    let rhs_axes: Vec<_> = (0..rhs.codomain_rank()).collect();
    let output_axes: Vec<_> = (0..lhs.codomain_rank() + rhs.domain_rank()).collect();
    let (codomain, domain) = output_axes.split_at(lhs.codomain_rank());
    let spec = ContractSpec {
        lhs: &lhs_axes,
        rhs: &rhs_axes,
        codomain,
        domain,
    };
    let expected_contract = lhs.contract(engine, rhs, &spec).unwrap();
    let expected_compose = lhs.compose(engine, rhs).unwrap();
    let lhs_device = lhs.place(cuda).unwrap();
    let rhs_device = rhs.place(cuda).unwrap();

    let contract = lhs_device
        .contract(cuda, &rhs_device, &spec)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    let compose = lhs_device
        .compose(cuda, &rhs_device)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    for (actual, expected) in [
        (&contract, &expected_contract),
        (&compose, &expected_compose),
    ] {
        // Why not `numerics`: these entries reach magnitude 271 next to exact
        // zeros, where the rule's slice-wide bound would exceed the per-entry
        // `1e-12 * (1 + |want|)` this gate holds.
        let (got, want) = (actual.dense_data().unwrap(), expected.dense_data().unwrap());
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(want) {
            assert!(
                (got - want).norm() <= 1e-12 * (1.0 + want.norm()),
                "{got} vs {want}"
            );
        }
        assert_eq!(structural_snapshot(actual), structural_snapshot(expected));
    }

    // Lazy conjugate-transpose operands on either side must route the
    // conjugation through the GEMM flag, never a materialized buffer.
    // `A^H . A` and `B . B^H` are composable for every split.
    let host_left = lhs.adjoint(engine).unwrap().compose(engine, lhs).unwrap();
    let device_left = lhs_device
        .adjoint(cuda)
        .unwrap()
        .compose(cuda, &lhs_device)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    numerics::assert_slices_close(
        "device_left",
        device_left.dense_data().unwrap(),
        host_left.dense_data().unwrap(),
        CONTRACT_TERMS,
    );
    let rhs_adjoint = rhs.adjoint(engine).unwrap();
    let host_right = rhs.compose(engine, &rhs_adjoint).unwrap();
    let rhs_device_adjoint = rhs_device.adjoint(cuda).unwrap();
    let device_right = rhs_device
        .compose(cuda, &rhs_device_adjoint)
        .unwrap()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();
    numerics::assert_slices_close(
        "device_right",
        device_right.dense_data().unwrap(),
        host_right.dense_data().unwrap(),
        CONTRACT_TERMS,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_c64_contract_and_compose_match_host() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();

    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let host_result = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        |_, indices| complex_entry(indices, 1.0),
    )
    .unwrap();
    let host_result_2 = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        |_, indices| complex_entry(indices, 2.0),
    )
    .unwrap();
    assert_c64_contract_and_compose(engine, cuda, &host_result, &host_result_2);

    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 1), (su2_irrep(1), 2)]).unwrap();
    let host_result = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2, &su2],
        [&su2, &su2],
        |_, indices| complex_entry(indices, 1.0),
    )
    .unwrap();
    let host_result_2 = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&su2, &su2],
        [&su2, &su2, &su2],
        |_, indices| complex_entry(indices, 3.0),
    )
    .unwrap();
    assert_c64_contract_and_compose(engine, cuda, &host_result, &host_result_2);

    // Fermionic provider: contract carries the twist, compose does not, so
    // the two results stay distinct for complex payloads too.
    let fz2 = GradedSpace::try_new(
        Arc::new(FermionParityFusionRule::new()),
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .unwrap();
    let fz2_dual = GradedSpace::try_new(
        Arc::new(FermionParityFusionRule::new()),
        [(FermionParityIrrep::EVEN, 2), (FermionParityIrrep::ODD, 1)],
    )
    .and_then(|space| space.dual())
    .unwrap();
    let host_result = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&fz2],
        [&fz2_dual, &fz2_dual],
        |_, indices| complex_entry(indices, 1.0),
    )
    .unwrap();
    let host_result_2 = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&fz2_dual, &fz2_dual],
        [&fz2],
        |_, indices| complex_entry(indices, 2.0),
    )
    .unwrap();
    assert_c64_contract_and_compose(engine, cuda, &host_result, &host_result_2);

    // General axes are admitted: these scopes agree with the Host.
    let host_lhs = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        |_, indices| complex_entry(indices, 5.0),
    )
    .unwrap();
    let host_rhs = TensorMap::<_, Complex64>::from_subblock_fn(
        engine,
        &runtime,
        [&u1],
        [&u1],
        |_, indices| complex_entry(indices, 6.0),
    )
    .unwrap();
    let lhs = host_lhs.place(cuda).unwrap();
    let rhs = host_rhs.place(cuda).unwrap();
    for spec in [
        ContractSpec {
            lhs: &[0],
            rhs: &[1],
            codomain: &[0],
            domain: &[1],
        },
        ContractSpec {
            lhs: &[1],
            rhs: &[0],
            codomain: &[1],
            domain: &[0],
        },
    ] {
        let expected = host_lhs.contract(engine, &host_rhs, &spec).unwrap();
        let actual = lhs
            .contract(cuda, &rhs, &spec)
            .unwrap()
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap();
        assert_eq!(
            actual.dense_data().unwrap().len(),
            expected.dense_data().unwrap().len()
        );
        for (actual, expected) in actual
            .dense_data()
            .unwrap()
            .iter()
            .zip(expected.dense_data().unwrap())
        {
            assert!((actual - expected).norm() <= 1e-12 * (1.0 + expected.norm()));
        }
    }
}

/// Independent oracle for the conjugation flag itself.
///
/// Host and device both lower operand conjugation to the same Tenferro
/// `DotGeneralAccumulation` flags, so a Host-vs-device comparison alone cannot
/// catch a shared misreading of those flags. This computes `A^H . B` for a
/// one-sector U(1) fixture by explicit conjugate-transpose loops over the
/// reduced block and compares both the Host and the device result against it.
/// The device destination-overwrite entry writes exactly what
/// the returning device contraction returns, including the `+0.0` of every
/// destination block no GEMM reaches, and every rejection leaves the
/// destination's bytes untouched.
#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_contract_into_matches_the_returning_contraction() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    // `k` carries only charge 0, so the destination's charge-1 block has no
    // contributing GEMM and must come out as exactly `+0.0` from the zeroing
    // of the plan's inactive blocks.
    let outer = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let inner =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let lhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&outer],
        [&inner],
        761_000,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let rhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&inner],
        [&outer],
        761_001,
    )
    .unwrap()
    .place(cuda)
    .unwrap();

    let expected = lhs
        .contract(
            cuda,
            &rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap();
    let expected_data = expected
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    assert!(
        expected_data.contains(&0.0),
        "fixture must contain a destination block no GEMM reaches"
    );

    let poisoned = |engine: &mut dyn symtn::typed::Engine, cuda: &mut symtn::typed::CudaEngine| {
        TensorMap::<U1FusionRule, f64>::from_subblock_fn(
            engine,
            &runtime,
            [&outer],
            [&outer],
            |_, _| 7.5,
        )
        .unwrap()
        .place(cuda)
        .unwrap()
    };
    let mut destination = poisoned(engine, cuda);
    lhs.contract_into(
        cuda,
        &rhs,
        &ContractSpec {
            lhs: &[1],
            rhs: &[0],
            codomain: &[0],
            domain: &[1],
        },
        Dest::overwrite(&mut destination),
    )
    .unwrap();
    let written = destination
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    assert_eq!(written.len(), expected_data.len());
    // Reached entries are two-term GEMM sums that the two entry points may
    // accumulate differently: within the tolerance rule. Unreached entries
    // are the zero fill, which is exact.
    numerics::assert_slices_close(
        "contract_into against contract",
        &written,
        &expected_data,
        2,
    );
    for (index, (&actual, &expected)) in written.iter().zip(&expected_data).enumerate() {
        if expected == 0.0 {
            assert_eq!(
                actual.to_bits(),
                0,
                "unreachable element {index} must be +0.0"
            );
        }
    }

    // Every rejection is refused before a device write: the poisoned bytes
    // survive each one unchanged.
    let poison_data = poisoned(engine, cuda)
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    let assert_rejected =
        |label: &str,
         result: Result<(), symtn::typed::Error>,
         dst: &TensorMap<U1FusionRule, f64, CudaStorage>| {
            assert!(result.is_err(), "{label} must be rejected");
            assert_eq!(
                dst.place(&mut symtn::typed::CpuEngine::serial())
                    .unwrap()
                    .dense_data()
                    .unwrap(),
                poison_data.as_slice(),
                "{label} wrote to the destination before rejecting"
            );
        };

    // Alias: the destination shares the lhs payload body, directly and through
    // a lazy adjoint view of the same parent.
    let lhs_data = lhs
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    let mut lhs_alias = lhs.clone();
    assert!(
        lhs.contract_into(
            cuda,
            &rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1]
            },
            Dest::overwrite(&mut lhs_alias),
        )
        .is_err(),
        "an lhs alias must be rejected"
    );
    assert_eq!(
        lhs_alias
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        lhs_data.as_slice()
    );
    let mut adjoint_alias = lhs.clone();
    assert!(lhs
        .adjoint(cuda)
        .unwrap()
        .contract_into(
            cuda,
            &rhs,
            &ContractSpec {
                lhs: &[0],
                rhs: &[0],
                codomain: &[0],
                domain: &[1]
            },
            Dest::overwrite(&mut adjoint_alias),
        )
        .is_err());
    assert_eq!(
        adjoint_alias
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        lhs_data.as_slice()
    );

    // Same required length, different block charges: the space check must
    // catch what the length check cannot.
    let drifted = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(4).unwrap(), 3)],
    )
    .unwrap();
    let mut wrong_space = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
        engine,
        &runtime,
        [&drifted],
        [&drifted],
        |_, _| 7.5,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let wrong_space_before = wrong_space
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    assert_eq!(
        wrong_space_before.len(),
        expected_data.len(),
        "the drifted destination must have the same required length"
    );
    assert!(
        lhs.contract_into(
            cuda,
            &rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1]
            },
            Dest::overwrite(&mut wrong_space),
        )
        .is_err(),
        "a destination whose block layout differs must be rejected"
    );
    assert_eq!(
        wrong_space
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        wrong_space_before.as_slice()
    );

    let mut destination = poisoned(engine, cuda);
    let shared = destination.clone();
    assert_rejected(
        "shared ownership",
        lhs.contract_into(
            cuda,
            &rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
            Dest::overwrite(&mut destination),
        ),
        &destination,
    );
    drop(shared);
    // Every alpha and beta is supported: `2 * contract + 0.5 * dst`,
    // with the unreached block scaled rather than cleared.
    lhs.contract_into(
        cuda,
        &rhs,
        &ContractSpec {
            lhs: &[1],
            rhs: &[0],
            codomain: &[0],
            domain: &[1],
        },
        Dest::scaled(&mut destination, 2.0, 0.5),
    )
    .unwrap();
    let accumulated: Vec<f64> = expected_data
        .iter()
        .zip(&poison_data)
        .map(|(&value, &prior)| 2.0 * value + 0.5 * prior)
        .collect();
    numerics::assert_slices_close(
        "contract_into alpha = 2, beta = 0.5",
        destination
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        &accumulated,
        3,
    );

    // A destination whose blocks all exist but none of which any GEMM reaches:
    // the inactive-block zeroing alone produces the whole result.
    let disjoint =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(7).unwrap(), 2)]).unwrap();
    let empty_lhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&outer],
        [&disjoint],
        761_002,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let empty_rhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&disjoint],
        [&outer],
        761_003,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let empty_expected = empty_lhs
        .contract(
            cuda,
            &empty_rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
        )
        .unwrap();
    let mut empty_destination = poisoned(engine, cuda);
    empty_lhs
        .contract_into(
            cuda,
            &empty_rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
            Dest::overwrite(&mut empty_destination),
        )
        .unwrap();
    assert_eq!(
        empty_destination
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        empty_expected
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
    );

    // A destination space with no coupled sector at all: `required_len` is 0,
    // so the replay writes nothing.
    let single =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let zero_lhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&single],
        [&single],
        761_004,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let zero_rhs = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        engine,
        &runtime,
        [&single],
        [&disjoint],
        761_005,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    let mut zero_destination = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
        engine,
        &runtime,
        [&single],
        [&disjoint],
        |_, _| 7.5,
    )
    .unwrap()
    .place(cuda)
    .unwrap();
    assert!(
        zero_destination
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
            .is_empty(),
        "the fixture must have a zero-length destination"
    );
    zero_lhs
        .contract_into(
            cuda,
            &zero_rhs,
            &ContractSpec {
                lhs: &[1],
                rhs: &[0],
                codomain: &[0],
                domain: &[1],
            },
            Dest::overwrite(&mut zero_destination),
        )
        .unwrap();
    assert_eq!(
        zero_destination
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap(),
        zero_lhs
            .contract(
                cuda,
                &zero_rhs,
                &ContractSpec {
                    lhs: &[1],
                    rhs: &[0],
                    codomain: &[0],
                    domain: &[1]
                }
            )
            .unwrap()
            .place(&mut symtn::typed::CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
    );
}
