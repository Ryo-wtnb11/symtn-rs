use super::*;
use crate::su2::{su2_irrep, su2_rule};

fn assert_roundtrip<R>(cuda: &mut symtn::typed::CudaEngine, source: TensorMap<R, f64>)
where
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
    let structure = structural_snapshot(&source);
    let expected = source.dense_data().unwrap().to_vec();

    let device = source.place(cuda).unwrap();
    assert_eq!(device.placement(), symtn::expert::Placement::Cuda(0));
    let device_clone = device.clone();
    let restored = device_clone
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();

    assert!(std::ptr::eq(restored.provider(), provider));
    assert!(runtime.matches(restored.runtime()));
    assert_eq!(restored.dense_data().unwrap(), expected);
    assert_eq!(structural_snapshot(&restored), structure);
}

#[test]
#[ignore = "requires a CUDA device"]
fn builtin_and_simple_product_providers_round_trip_through_the_device() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();

    let u1_rule = Arc::new(U1FusionRule);
    let u1 = GradedSpace::try_new(
        Arc::clone(&u1_rule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 2),
        ],
    )
    .unwrap();
    assert_roundtrip(
        cuda,
        TensorMap::from_subblock_fn(engine, &runtime, [&u1], [&u1], |_, indices| {
            indices[0] as f64 + 1.0
        })
        .unwrap(),
    );

    let fz2_rule = Arc::new(FermionParityFusionRule::new());
    let fz2 = GradedSpace::try_new(
        Arc::clone(&fz2_rule),
        [(FermionParityIrrep::EVEN, 1), (FermionParityIrrep::ODD, 2)],
    )
    .unwrap();
    assert_roundtrip(
        cuda,
        TensorMap::from_subblock_fn(engine, &runtime, [&fz2], [&fz2], |_, indices| {
            indices[0] as f64 + 2.0
        })
        .unwrap(),
    );

    let su2_rule = Arc::new(su2_rule());
    let su2 = GradedSpace::try_new(
        Arc::clone(&su2_rule),
        [(su2_irrep(0), 1), (su2_irrep(1), 2)],
    )
    .unwrap();
    assert_roundtrip(
        cuda,
        TensorMap::from_subblock_fn(engine, &runtime, [&su2], [&su2], |_, indices| {
            indices[0] as f64 + 3.0
        })
        .unwrap(),
    );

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
                1,
            ),
            (
                ProductSector::new(U1Irrep::new(1).unwrap(), FermionParityIrrep::ODD),
                2,
            ),
        ],
    )
    .unwrap();
    assert_roundtrip(
        cuda,
        TensorMap::from_subblock_fn(engine, &runtime, [&product], [&product], |_, indices| {
            indices[0] as f64 + 4.0
        })
        .unwrap(),
    );
}

fn assert_c64_roundtrip<R>(cuda: &mut symtn::typed::CudaEngine, source: TensorMap<R, Complex64>)
where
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
    let structure = structural_snapshot(&source);
    let expected = source.dense_data().unwrap().to_vec();
    assert!(
        expected.iter().all(|value| value.im != 0.0),
        "fixture must have nonzero imaginary parts"
    );

    let device = source.place(cuda).unwrap();
    assert_eq!(device.placement(), symtn::expert::Placement::Cuda(0));
    let restored = device
        .clone()
        .place(&mut symtn::typed::CpuEngine::serial())
        .unwrap();

    assert!(std::ptr::eq(restored.provider(), provider));
    assert!(runtime.matches(restored.runtime()));
    assert_eq!(restored.dense_data().unwrap(), expected);
    assert_eq!(structural_snapshot(&restored), structure);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_c64_roundtrip_is_bit_exact_across_providers() {
    let engine = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();

    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 2),
        ],
    )
    .unwrap();
    assert_c64_roundtrip(
        cuda,
        TensorMap::<_, Complex64>::from_subblock_fn(
            engine,
            &runtime,
            [&u1],
            [&u1],
            |_, indices| complex_entry(indices, 1.0),
        )
        .unwrap(),
    );

    let fz2 = GradedSpace::try_new(
        Arc::new(FermionParityFusionRule::new()),
        [(FermionParityIrrep::EVEN, 1), (FermionParityIrrep::ODD, 2)],
    )
    .unwrap();
    assert_c64_roundtrip(
        cuda,
        TensorMap::<_, Complex64>::from_subblock_fn(
            engine,
            &runtime,
            [&fz2],
            [&fz2],
            |_, indices| complex_entry(indices, 2.0),
        )
        .unwrap(),
    );

    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 1), (su2_irrep(1), 2)]).unwrap();
    assert_c64_roundtrip(
        cuda,
        TensorMap::<_, Complex64>::from_subblock_fn(
            engine,
            &runtime,
            [&su2, &su2, &su2],
            [&su2, &su2],
            |_, indices| complex_entry(indices, 3.0),
        )
        .unwrap(),
    );

    let product = GradedSpace::try_new(
        Arc::new(
            symtn_sectors::ProductFusionRule::<_, _>::try_new(
                U1FusionRule,
                FermionParityFusionRule::new(),
            )
            .unwrap(),
        ),
        [
            (
                ProductSector::new(U1Irrep::new(0).unwrap(), FermionParityIrrep::EVEN),
                1,
            ),
            (
                ProductSector::new(U1Irrep::new(1).unwrap(), FermionParityIrrep::ODD),
                2,
            ),
        ],
    )
    .unwrap();
    assert_c64_roundtrip(
        cuda,
        TensorMap::<_, Complex64>::from_subblock_fn(
            engine,
            &runtime,
            [&product],
            [&product],
            |_, indices| complex_entry(indices, 4.0),
        )
        .unwrap(),
    );
}

/// A placement larger than the whole device is refused with the exact bytes
/// it needs, before any allocation or transfer. The compact diagonal keeps
/// only `dim` values on the Host; densified it is `dim² · 8` bytes, above
/// any device's memory.
#[test]
#[ignore = "requires a CUDA device"]
fn oversized_place_refused() {
    use symtn::expert::{cuda_transfer_stats, reset_cuda_transfer_stats, Device};
    use symtn::typed::{Error, SectorSpectrum};

    let cpu = &mut symtn::typed::CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let dim = 200_000;
    let charge = U1Irrep::new(0).unwrap();
    let leg = GradedSpace::try_new(Arc::new(U1FusionRule), [(charge, dim)]).unwrap();
    let spectrum = SectorSpectrum {
        sector: charge,
        values: vec![1.0_f64; dim],
    };
    let huge = TensorMap::diagonal(cpu, &runtime, &leg, [spectrum]).unwrap();

    reset_cuda_transfer_stats();
    let Err(Error::DeviceMemory {
        device,
        needed,
        available,
    }) = huge.place(cuda)
    else {
        panic!("an oversized placement must be DeviceMemory");
    };
    assert_eq!(device, Device::Cuda(0));
    assert_eq!(needed, dim * dim * std::mem::size_of::<f64>());
    assert!(available < needed);
    assert_eq!(cuda_transfer_stats(), Default::default());
}
