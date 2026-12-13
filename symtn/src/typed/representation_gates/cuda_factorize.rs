use super::*;
#[cfg(test)]
use crate::su2::{su2_irrep, su2_rule};
use crate::typed::probe::{Fault, Gauge};

/// A CUDA engine on device 0 whose factorizations split their blocks with
/// `route` (`ALL_KERNEL` or `ALL_PER_BLOCK`).
fn cuda_engine_on(route: symtn_dense::cost::CudaSmallFactorCosts) -> crate::typed::CudaEngine {
    let mut engine =
        crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    symtn_dense::set_cuda_small_factor_costs(&mut engine, Some(route));
    engine
}

/// `(qr calls, factor copies, selector uploads, zeroed outputs, assembly
/// GEMMs, live route scratch, peak route scratch)` in `recording`.
fn qr_counts(recording: &probe::Recording) -> (usize, usize, usize, usize, usize, usize, usize) {
    let (live, peak) = recording.gauge(Gauge::CudaQrScratch);
    (
        recording.get(Event::CudaQrDecomposition),
        recording.get(Event::CudaFactorCopy),
        recording.get(Event::CudaSelectorUpload),
        recording.get(Event::CudaQrZeroOutput),
        recording.get(Event::CudaAssemblyGemm),
        live,
        peak,
    )
}

/// `(successful results, spectrum scalars, zeroed outputs, live route
/// scratch, peak route scratch)` of device SVD in `recording`.
fn svd_counts(recording: &probe::Recording) -> (usize, usize, usize, usize, usize) {
    let (live, peak) = recording.gauge(Gauge::CudaSvdScratch);
    (
        recording.get(Event::CudaSvdDecomposition),
        recording.get(Event::CudaSvdSpectrumScalar),
        recording.get(Event::CudaSvdZeroOutput),
        live,
        peak,
    )
}

/// The factor spaces and routes every device factorization publishes through
/// are the Host plan's, checked without a device.
///
/// A device-typed tensor (a compact diagonal needs no device allocation)
/// builds its plan through the same `compact_factor_plan` the device QR, SVD
/// and EIGH call, and a multi-tree source with a dual leg and one-sided
/// sectors goes through `compact_factor_routes`, `executed_routes` and the SVD
/// diagonal validation. Every space must equal the Host eager factorization's
/// output space, so a device-local bond, space or route rule fails here.
#[test]
fn typed_cuda_factor_plan_publishes_the_host_factor_spaces_without_a_device() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    fn assert_host_spaces<R>(source: &TensorMap<R, f64>, plan: &CompactFactorPlan)
    where
        R: symtn_core::TypedSectorAdmission<
                Sector = <R as symtn_core::SectorCodec>::Sector,
                Error = symtn_core::FusionAlgebraError,
                Mode = symtn_core::MultiplicityFreeAdmissionMode,
            > + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec,
    {
        let cpu = &mut crate::typed::CpuEngine::serial();
        let space = source.logical_space();
        let (rows, cols) = (codomain_axes(source), domain_axes(source));
        let Qr { q, r } = source.qr_compact(cpu, &rows, &cols).unwrap();
        let Svd { u, s, vh } = source.svd_compact(cpu, &rows, &cols).unwrap();
        let left = plan.left_space(space).unwrap();
        let right = plan.right_space(space).unwrap();
        let bond = plan
            .bond_space::<symtn_core::MultiplicityFreeAdmissionMode, R>(space)
            .unwrap();
        for (host, device, what) in [
            (&q, &left, "qr q"),
            (&r, &right, "qr r"),
            (&u, &left, "svd u"),
            (&s, &bond, "svd s"),
            (&vh, &right, "svd vh"),
        ] {
            assert_eq!(host.logical_space().space(), device.space(), "{what}");
        }
        let bond_regions = sector_regions(bond.space().structure(), bond.space().nout()).unwrap();
        let diagonals = validate_cuda_svd_middle_regions(plan, &bond_regions).unwrap();
        let routes: Vec<_> = executed_routes(plan).collect();
        assert_eq!(diagonals.len(), routes.len());
        assert_eq!(routes.len(), bond_regions.len());
        for ((route, left_region, right_region), diagonal) in routes.iter().zip(&diagonals) {
            let source_region = &plan.source_regions()[route.source_region()];
            assert_eq!(route.rank(), source_region.rows().min(source_region.cols()));
            assert_eq!(plan.left_regions()[*left_region].coupled(), route.sector());
            assert_eq!(
                plan.right_regions()[*right_region].coupled(),
                route.sector()
            );
            let middle = bond_regions
                .iter()
                .find(|region| region.coupled() == route.sector())
                .unwrap();
            assert_eq!(*diagonal, middle.range().start);
        }
        if space.space().homspace().codomain() == space.space().homspace().domain() {
            let Eigh { d, v } = source
                .eigh_full(cpu, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap();
            assert_eq!(v.logical_space().space(), left.space(), "eigh v");
            assert_eq!(d.logical_space().space(), bond.space(), "eigh d");
        }
    }

    // Multi-tree sectors, a dual codomain leg, sectors on one side only.
    let source = u1_lazy_fixture(cpu);
    let plan = compact_factor_routes::<symtn_core::MultiplicityFreeAdmissionMode, _>(
        source.logical_space(),
    )
    .unwrap();
    assert!(executed_routes(&plan).count() > 1);
    assert!(plan
        .source_regions()
        .iter()
        .any(|region| region.row_trees().len() > 1));
    assert_host_spaces(&source, &plan);

    // The device method itself, on a device-typed compact diagonal (a valid
    // device tensor that needs no allocation) over a multi-sector bond; its
    // dense Host twin has the same space.
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(2).unwrap(), 1),
        ],
    )
    .unwrap();
    let dense = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
        cpu,
        &runtime,
        [&leg],
        [&leg],
        |_, index| {
            if index[0] == index[1] {
                2.0 + index[0] as f64
            } else {
                0.25
            }
        },
    )
    .unwrap();
    let spectrum = dense
        .svd_compact(cpu, &codomain_axes(&dense), &domain_axes(&dense))
        .unwrap()
        .s;
    let TypedData::Diagonal(values) = owned(&spectrum).data.as_ref() else {
        unreachable!("SVD factor is compact")
    };
    let device: TensorMap<_, f64, CudaStorage> = TensorMap {
        runtime: runtime.clone(),
        repr: owned_repr(TypedTensorBody::new(
            spectrum.logical_space().clone(),
            TypedData::<f64, CudaStorage>::Diagonal(values.clone()),
        )),
    };
    let host = spectrum.materialize(cpu).unwrap();
    assert_eq!(host.logical_space().space(), device.logical_space().space());
    assert_host_spaces(&host, &device.compact_factor_plan().unwrap());
}

#[test]
fn typed_cuda_factorizations_reject_compact_lazy_and_truncation_before_runtime_work() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let diagonal = u1_lazy_fixture(cpu)
        .svd_compact(cpu, &[0, 1], &[2])
        .unwrap()
        .s;
    let TypedData::Diagonal(spectrum) = owned(&diagonal).data.as_ref() else {
        unreachable!("SVD factor is compact")
    };
    let device_diagonal: TensorMap<_, f64, CudaStorage> = TensorMap {
        runtime: diagonal.runtime.clone(),
        repr: owned_repr(TypedTensorBody::new(
            diagonal.logical_space().clone(),
            TypedData::<f64, CudaStorage>::Diagonal(spectrum.clone()),
        )),
    };
    assert!(matches!(
        device_diagonal.qr_compact(cpu, &codomain_axes(&device_diagonal), &domain_axes(&device_diagonal)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));
    assert!(matches!(
        device_diagonal.svd_compact(cpu, &codomain_axes(&device_diagonal), &domain_axes(&device_diagonal)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));
    assert!(matches!(
        device_diagonal.eigh_full(cpu, &codomain_axes(&device_diagonal), &domain_axes(&device_diagonal), HermitianTol::DEFAULT),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));
    // The adjoint of a compact diagonal is the owned (conjugated)
    // diagonal on every storage, never a lazy view, so it is rejected as
    // compact storage. The lazy-operand rejection needs a dense device
    // parent and is covered by
    // `typed_cuda_factorizations_reject_lazy_adjoint_before_runtime_work`.
    let adjoint = device_diagonal.adjoint(cpu).unwrap();
    assert!(Arc::ptr_eq(owned(&adjoint), owned(&device_diagonal)));
    assert!(matches!(
        adjoint.qr_compact(cpu, &codomain_axes(&adjoint), &domain_axes(&adjoint)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));
    assert!(matches!(
        adjoint.svd_compact(cpu, &codomain_axes(&adjoint), &domain_axes(&adjoint)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));
    assert!(matches!(
        adjoint.eigh_full(cpu, &codomain_axes(&adjoint), &domain_axes(&adjoint), HermitianTol::DEFAULT),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("dense CUDA storage")
    ));

    let complex_spectrum: Vec<_> = spectrum
        .iter()
        .map(|entry| symtn_matrixalgebra::SectorSpectrum {
            sector: entry.sector,
            values: entry
                .values
                .iter()
                .map(|&value| num_complex::Complex64::new(value, value + 1.0))
                .collect(),
        })
        .collect();
    let complex_diagonal: TensorMap<_, num_complex::Complex64, CudaStorage<_>> = TensorMap {
        runtime: diagonal.runtime.clone(),
        repr: owned_repr(TypedTensorBody::diagonal(
            diagonal.logical_space().clone(),
            complex_spectrum.clone(),
        )),
    };
    let complex_adjoint = complex_diagonal.adjoint(cpu).unwrap();
    let TypedData::Diagonal(conjugated) = owned(&complex_adjoint).data.as_ref() else {
        unreachable!("the adjoint of a compact diagonal is compact")
    };
    for (actual, source) in conjugated.iter().zip(&complex_spectrum) {
        assert_eq!(actual.sector, source.sector);
        let expected: Vec<_> = source.values.iter().map(|value| value.conj()).collect();
        assert_eq!(actual.values, expected);
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_factorizations_reject_lazy_adjoint_before_runtime_work() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let source: TensorMap<_, f64> =
        TensorMap::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, indices| {
            indices.iter().sum::<usize>() as f64 + 1.0
        })
        .unwrap();
    let lazy = source.place(cuda).unwrap().adjoint(cuda).unwrap();
    assert!(matches!(&lazy.repr, TypedTensorRepr::Adjoint(_)));
    assert!(matches!(
        lazy.qr_compact(cuda, &codomain_axes(&lazy), &domain_axes(&lazy)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("lazy adjoint")
    ));
    assert!(matches!(
        lazy.svd_compact(cuda, &codomain_axes(&lazy), &domain_axes(&lazy)),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("lazy adjoint")
    ));
    assert!(matches!(
        lazy.eigh_full(cuda, &codomain_axes(&lazy), &domain_axes(&lazy), HermitianTol::DEFAULT),
        Err(Error::UnsupportedOnDevice(message)) if message.contains("lazy adjoint")
    ));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_full_matches_host_without_hidden_materialization() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let runtime = Runtime::new();
    let provider = Arc::new(U1FusionRule);
    let leg = GradedSpace::try_new(
        Arc::clone(&provider),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
        ],
    )
    .unwrap();
    let source = TensorMap::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, indices| {
        let (row, col) = (indices[0], indices[1]);
        if row == col {
            row as f64 + 1.0
        } else if row.abs_diff(col) == 1 {
            0.125
        } else {
            0.0
        }
    })
    .unwrap();
    let device = source.place(cuda).unwrap();

    let expected_full = source
        .eigh_full(
            cpu,
            &codomain_axes(&source),
            &domain_axes(&source),
            HermitianTol::DEFAULT,
        )
        .unwrap();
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
    assert_eq!(d_device.placement(), Placement::Cuda(0));
    assert_eq!(v_device.placement(), Placement::Cuda(0));
    assert!(Arc::ptr_eq(
        v_device.logical_space().provider_arc(),
        source.logical_space().provider_arc()
    ));
    let d = d_device
        .place(&mut crate::typed::CpuEngine::serial())
        .unwrap();
    let v = v_device
        .place(&mut crate::typed::CpuEngine::serial())
        .unwrap();
    assert_typed_map_close(cpu, &d, &expected_full.d, 1.0e-10);
    assert_typed_map_close(
        cpu,
        &source
            .compose(&mut crate::typed::CpuEngine::serial(), &v)
            .unwrap(),
        &v.compose(&mut crate::typed::CpuEngine::serial(), &d)
            .unwrap(),
        1.0e-10,
    );

    let su2_provider = Arc::new(su2_rule());
    let su2_leg = GradedSpace::try_new(
        Arc::clone(&su2_provider),
        [(su2_irrep(0), 2), (su2_irrep(1), 2)],
    )
    .unwrap();
    let su2_source =
        TensorMap::from_subblock_fn(cpu, &runtime, [&su2_leg], [&su2_leg], |_, indices| {
            if indices[0] == indices[1] {
                indices[0] as f64 + 1.0
            } else {
                0.25
            }
        })
        .unwrap();
    assert!(su2_source.subblock_count() >= 2);
    let su2_device = su2_source.place(cuda).unwrap();
    let Eigh { d: su2_d, v: su2_v } = su2_device
        .eigh_full(
            cuda,
            &codomain_axes(&su2_device),
            &domain_axes(&su2_device),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    assert!(Arc::ptr_eq(
        su2_v.logical_space().provider_arc(),
        su2_source.logical_space().provider_arc()
    ));
    let su2_d = su2_d.place(&mut crate::typed::CpuEngine::serial()).unwrap();
    let su2_v = su2_v.place(&mut crate::typed::CpuEngine::serial()).unwrap();
    assert_typed_map_close(
        cpu,
        &su2_source
            .compose(&mut crate::typed::CpuEngine::serial(), &su2_v)
            .unwrap(),
        &su2_v
            .compose(&mut crate::typed::CpuEngine::serial(), &su2_d)
            .unwrap(),
        1.0e-10,
    );

    let input_before_failure = device
        .place(&mut crate::typed::CpuEngine::serial())
        .unwrap();
    // The injected faults sit on the per-block route's solve and assembly;
    // these blocks are small enough for the kernel route otherwise.
    symtn_dense::set_cuda_small_factor_costs(
        cuda,
        Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK),
    );
    for failure in [("decomposition", 2), ("assembly", 2)] {
        probe::arm(Fault::CudaEigh(failure.0), failure.1);
        assert!(device
            .eigh_full(
                cuda,
                &codomain_axes(&device),
                &domain_axes(&device),
                HermitianTol::DEFAULT
            )
            .is_err());
        probe::disarm();
        assert_typed_map_close(
            cpu,
            &device
                .place(&mut crate::typed::CpuEngine::serial())
                .unwrap(),
            &input_before_failure,
            f64::EPSILON,
        );
    }

    let nonhermitian = TensorMap::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, indices| {
        match (indices[0], indices[1]) {
            (0, 1) => 1.0,
            _ => 0.0,
        }
    })
    .unwrap()
    .place(cuda)
    .unwrap();
    assert!(matches!(
        nonhermitian.eigh_full(cuda, &codomain_axes(&nonhermitian), &domain_axes(&nonhermitian), HermitianTol::DEFAULT),
        Err(Error::Operation(error))
            if matches!(
                error.as_ref(),
                symtn_tensors::OperationError::InvalidArgument { .. }
            )
    ));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_ascending_order_assembles_by_one_copy_per_sector() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        // The per-block route, whose assembly this pins.
        &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
    // What: cuSOLVER's ascending order is the published one, so each route
    // copies its eigenvectors once, with no selector upload and no GEMM,
    // over multi-tree sectors, and every column pairs with its value
    // (`t v = v d`).
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let source = TensorMap::<U1FusionRule, f64>::rand_with_seed(
        cpu,
        &runtime,
        [&leg, &leg],
        [&leg, &leg],
        11,
    )
    .unwrap();
    let adjoint = source.adjoint(cpu).unwrap();
    let source = source.axpby(cpu, 1.0, &adjoint, 1.0).unwrap();
    let device = source.place(cuda).unwrap();
    let sectors = sector_regions(
        device.logical_space().space().structure(),
        device.logical_space().space().nout(),
    )
    .unwrap();
    let trees: usize = sectors.iter().map(|region| region.row_trees().len()).sum();
    assert!(
        trees > sectors.len(),
        "the fixture needs multi-tree sectors"
    );

    let recording = probe::record();
    let Eigh { d, v } = device
        .eigh_full(
            cuda,
            &codomain_axes(&device),
            &domain_axes(&device),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    assert_eq!(recording.get(Event::CudaSelectorUpload), 0);
    let (_, factor_copies, _, _, assembly_gemms, _, _) = qr_counts(&recording);
    assert_eq!((factor_copies, assembly_gemms), (sectors.len(), 0));
    let (d, v) = (
        d.place(&mut crate::typed::CpuEngine::serial()).unwrap(),
        v.place(&mut crate::typed::CpuEngine::serial()).unwrap(),
    );
    assert_typed_map_close(
        cpu,
        &source
            .compose(&mut crate::typed::CpuEngine::serial(), &v)
            .unwrap(),
        &v.compose(&mut crate::typed::CpuEngine::serial(), &d)
            .unwrap(),
        1.0e-10,
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_selector_assembly_applies_a_non_identity_order() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        // The per-block route, whose selector this pins.
        &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
    // What: a solver order that is not ascending (cuSOLVER's normally is,
    // but `total_cmp` still orders `-0.0` before `+0.0`) publishes column
    // `c` of the sector's `v` as raw eigenvector `order[c]`. The selector is
    // packed and read at a nonzero offset as `eigh_full` packs one per route.
    let runtime = Runtime::new();
    let leg =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 3)]).unwrap();
    let device =
        TensorMap::<U1FusionRule, f64>::from_subblock_fn(cpu, &runtime, [&leg], [&leg], |_, _| 1.0)
            .unwrap()
            .place(cuda)
            .unwrap();
    let plan = device.compact_factor_plan().unwrap();
    let (route, left, _) = executed_routes(&plan).next().unwrap();
    let target = &plan.left_regions()[left];
    let n = route.rank();
    assert_eq!((n, target.rows(), target.range().start), (3, 3, 0));

    let mut order = vec![0; n];
    assert!(symtn_matrixalgebra::seam::ascending_eigh_order(
        &[2.0, -1.0, 0.5],
        &mut order
    ));
    assert_eq!(order, [1, 2, 0]);
    let offset = 4;
    let mut lease = crate::runtime::cuda_call(cuda).unwrap();
    let ctx = &mut *lease;
    // Raw eigenvector `j` (column-major) is `[3j + 1, 3j + 2, 3j + 3]`.
    let raw = CudaStorage::<f64>::upload_owned(ctx, (1..=9).map(f64::from).collect()).unwrap();
    let selector = upload_selector(
        ctx,
        offset + n * n,
        1,
        order
            .iter()
            .enumerate()
            .map(|(column, &row)| (offset + row + n * column, 0, 1.0)),
    )
    .unwrap();
    let mut v = CudaStorage::<f64>::upload_owned(ctx, vec![0.0; n * n]).unwrap();
    assemble_aligned_left_factor(ctx, &mut v, target, &raw.0, n, &selector, offset, n).unwrap();
    let v = v.download(ctx).unwrap();
    let expected = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0, 3.0];
    for (actual, expected) in v.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 4.0 * f64::EPSILON * expected,
            "{v:?}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_qr_work_and_preflight_are_streamed_and_transactional() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    // The per-block route, whose raw factors are route scratch.
    symtn_dense::set_cuda_small_factor_costs(
        cuda,
        Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK),
    );
    let runtime = Runtime::new();
    let provider = Arc::new(su2_rule());
    let leg = GradedSpace::try_new(
        Arc::clone(&provider),
        [(su2_irrep(0), 2), (su2_irrep(1), 2)],
    )
    .unwrap();
    let source = TensorMap::from_subblock_fn(cpu, &runtime, [&leg, &leg], [&leg], |_, indices| {
        indices.iter().sum::<usize>() as f64 + 1.0
    })
    .unwrap();
    let regions = sector_regions(
        source.logical_space().space().structure(),
        source.logical_space().space().nout(),
    )
    .unwrap();
    let nonempty = regions
        .iter()
        .filter(|region| region.rows() != 0 && region.cols() != 0)
        .count();
    let source_device = source.place(cuda).unwrap();
    // Every route places each factor by one whole-factor copy; the
    // assembly uploads and downloads nothing.
    let plan = source_device.compact_factor_plan().unwrap();
    assert_eq!(executed_routes(&plan).count(), nonempty);

    let recording = probe::record();
    source_device
        .qr_compact(
            cuda,
            &codomain_axes(&source_device),
            &domain_axes(&source_device),
        )
        .unwrap()
        .pair();
    assert_eq!(
        qr_counts(&recording),
        (
            nonempty,
            2 * nonempty,
            0,
            2,
            0,
            0,
            usize::from(nonempty != 0)
        )
    );

    let malformed_storage = {
        let call = crate::runtime::cuda_call(cuda).unwrap();
        CudaStorage::<f64>::upload(&call, &[]).unwrap()
    };
    let malformed = TensorMap {
        runtime: runtime.clone(),
        repr: owned_repr(TypedTensorBody::dense(
            source.logical_space().clone(),
            malformed_storage,
        )),
    };
    let recording = probe::record();
    assert!(matches!(
        malformed.qr_compact(cuda, &codomain_axes(&malformed), &domain_axes(&malformed)),
        Err(Error::Internal(what)) if what.contains("payload length")
    ));
    assert_eq!(qr_counts(&recording), (0, 0, 0, 0, 0, 0, 0));

    let stranded_storage = {
        let call = crate::runtime::cuda_call(cuda).unwrap();
        CudaStorage::upload(&call, source.dense_data().unwrap()).unwrap()
    };
    let stranded = TensorMap {
        runtime: Runtime::new(),
        repr: owned_repr(TypedTensorBody::dense(
            source.logical_space().clone(),
            stranded_storage,
        )),
    };
    let recording = probe::record();
    assert!(matches!(
        stranded.qr_compact(cpu, &codomain_axes(&stranded), &domain_axes(&stranded)),
        Err(error) if error_chain(&error).contains("CUDA engine")
    ));
    assert_eq!(qr_counts(&recording), (0, 0, 0, 0, 0, 0, 0));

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
        TensorMap::from_subblock_fn(cpu, &runtime, [&charge0], [&charge1], |_, _| 1.0).unwrap();
    let recording = probe::record();
    empty
        .place(cuda)
        .unwrap()
        .qr_compact(cuda, &codomain_axes(&empty), &domain_axes(&empty))
        .unwrap()
        .pair();
    assert_eq!(qr_counts(&recording), (0, 0, 0, 2, 0, 0, 0));
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_qr_solves_fitting_blocks_in_one_launch_beside_cusolver() {
    // What: one device QR call sends every block that fits one CTA's shared
    // memory to a single small-factor launch and solves the others with
    // cuSOLVER, and both routes return the Host's positive-diagonal factors
    // (unique for these full-rank blocks). The count contract: one launch,
    // one table upload, a solver call per block over the cap, and no
    // download beyond the finite-input scan.
    fn check<D: NonfiniteFixture>(runtime: &Runtime) {
        let cpu = &mut crate::typed::CpuEngine::serial();
        let cuda = &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0))
            .unwrap();
        symtn_dense::set_cuda_small_factor_costs(
            cuda,
            Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL),
        );
        // A wide 3×5 and a tall 7×2 block, and a 210×210 one over every
        // payload's cap; diagonally dominant, so well conditioned.
        let leg = |dims: [usize; 3]| {
            GradedSpace::try_new(
                Arc::new(U1FusionRule),
                (0..3).map(|charge| (U1Irrep::new(charge).unwrap(), dims[charge as usize])),
            )
            .unwrap()
        };
        let host = TensorMap::from_subblock_fn(
            cpu,
            runtime,
            [&leg([3, 210, 7])],
            [&leg([5, 210, 2])],
            |_, index| {
                let (i, j) = (index[0], index[1]);
                let re = if i == j {
                    30.0
                } else {
                    ((7 * i + 13 * j) % 11) as f64 / 11.0 - 0.5
                };
                D::from_parts(re, ((5 * i + 3 * j) % 7) as f64 / 7.0 - 0.5)
            },
        )
        .unwrap();
        let expected = host
            .qr_compact(cpu, &codomain_axes(&host), &domain_axes(&host))
            .unwrap();
        let device = host.place(cuda).unwrap();
        let plan = device.compact_factor_plan().unwrap();
        let limit = {
            let mut call = crate::runtime::cuda_call(cuda).unwrap();
            symtn_dense::cuda_small_factor_device(&mut call)
                .unwrap()
                .shared_limit
        };
        let over = executed_routes(&plan)
            .filter(|(route, _, _)| {
                let region = &plan.source_regions()[route.source_region()];
                symtn_dense::CudaSmallFactorOp::Qr
                    .footprint(
                        region.rows(),
                        region.cols(),
                        std::mem::size_of::<D>(),
                        std::mem::size_of::<D>()
                            / (1 + usize::from(<D as symtn_dense::CudaScalar>::IS_COMPLEX)),
                    )
                    .is_none_or(|bytes| bytes > limit)
            })
            .count();
        assert!(0 < over && over < executed_routes(&plan).count());

        let before = symtn_dense::cuda_transfer_stats();
        let actual = device
            .qr_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        assert_eq!(
            (
                after.small_factor_launches - before.small_factor_launches,
                after.solver_calls - before.solver_calls,
                after.h2d_calls - before.h2d_calls,
                after.d2h_calls - before.d2h_calls,
            ),
            (1, over as u64, 1, 1)
        );
        let tolerance = 1.0e3 * D::epsilon();
        for (name, host, device) in [("q", &expected.q, &actual.q), ("r", &expected.r, &actual.r)] {
            let device = device.place(cpu).unwrap();
            for (d, h) in device
                .dense_data()
                .unwrap()
                .iter()
                .zip(host.dense_data().unwrap())
            {
                let (d, h) = (d.widen_complex(), h.widen_complex());
                assert!(
                    (d - h).norm() <= tolerance * h.norm().max(1.0),
                    "{name}: {d} vs {h}"
                );
            }
        }
    }
    let runtime = Runtime::new();
    check::<f32>(&runtime);
    check::<f64>(&runtime);
    check::<num_complex::Complex32>(&runtime);
    check::<Complex64>(&runtime);
}

#[test]
fn a_device_eigh_returns_the_lowest_failing_sectors_status() {
    // What: the sector whose error a call returns. Kernel jobs report a
    // status per source region; the per-block loop stops at its first
    // failing region, so a kernel failure below it wins and one above loses.
    let cap = symtn_dense::STATUS_SWEEP_CAP;
    let jobs = [
        (4, cap | (30 << 8)),
        (1, 0),
        (6, cap),
        (2, symtn_dense::STATUS_NONFINITE),
    ];
    assert_eq!(first_status(&jobs, cap, 3), None);
    assert_eq!(first_status(&jobs, cap, 5), Some(4));
    assert_eq!(first_status(&jobs, cap, usize::MAX), Some(4));
    assert_eq!(
        first_status(&jobs, symtn_dense::STATUS_NONFINITE, usize::MAX),
        Some(2)
    );
}

/// A Hermitian `n`-block per U(1) charge with entries of `D`: diagonally
/// dominant, with an imaginary part on complex payloads.
fn eigh_fixture<D: NonfiniteFixture>(
    runtime: &Runtime,
    dims: &[usize],
) -> TensorMap<U1FusionRule, D> {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        dims.iter()
            .enumerate()
            .map(|(charge, &dim)| (U1Irrep::new(charge as i32).unwrap(), dim)),
    )
    .unwrap();
    TensorMap::from_subblock_fn(cpu, runtime, [&leg], [&leg], |_, index| {
        let (i, j) = (index[0], index[1]);
        let re = if i == j {
            (2 + i) as f64
        } else {
            1.0 / (1.0 + i.abs_diff(j) as f64)
        };
        D::from_parts(re, 0.01 * (i as f64 - j as f64))
    })
    .unwrap()
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_solves_fitting_blocks_in_one_launch_beside_cusolver() {
    // What: one device EIGH call sends every block that fits one CTA's
    // shared memory to a single small-factor launch and solves the others
    // with cuSOLVER, both against the Host (eigenvalues, and v·d = a·v with
    // v unitary). The count contract against the per-block route on the
    // same call: one launch; a solver call and a gauge launch per block over
    // the cap only; one more upload (the job table) and one more download
    // (the statuses), the spectra round trip staying for the per-block
    // blocks.
    fn check<D: NonfiniteFixture>(runtime: &Runtime) {
        let cpu = &mut crate::typed::CpuEngine::serial();
        let probe = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL);
        let limit = {
            let mut call = crate::runtime::cuda_call(probe).unwrap();
            symtn_dense::cuda_small_factor_device(&mut call)
                .unwrap()
                .shared_limit
        };
        let real = std::mem::size_of::<D>()
            / (1 + usize::from(<D as symtn_dense::CudaScalar>::IS_COMPLEX));
        let over = (1..)
            .find(|&n| {
                symtn_dense::CudaSmallFactorOp::Eigh
                    .footprint(n, n, std::mem::size_of::<D>(), real)
                    .is_none_or(|bytes| bytes > limit)
            })
            .unwrap();
        // 3, 7 and 1 fit; `over` does not.
        let host = eigh_fixture::<D>(runtime, &[3, over, 7, 1]);
        let (rows, cols) = (codomain_axes(&host), domain_axes(&host));
        let expected = host
            .eigh_full(cpu, &rows, &cols, HermitianTol::DEFAULT)
            .unwrap();
        let mut deltas = Vec::new();
        for route in [
            symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK,
            symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL,
        ] {
            let cuda = &mut cuda_engine_on(route);
            let device = host.place(cuda).unwrap();
            // Warm: module loads and pools.
            device
                .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap();
            let before = symtn_dense::cuda_transfer_stats();
            let actual = device
                .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
                .unwrap();
            let after = symtn_dense::cuda_transfer_stats();
            deltas.push((
                after.small_factor_launches - before.small_factor_launches,
                after.solver_calls - before.solver_calls,
                after.gauge_ops - before.gauge_ops,
                after.h2d_calls - before.h2d_calls,
                after.d2h_calls - before.d2h_calls,
            ));
            let d = actual
                .d
                .place(&mut crate::typed::CpuEngine::serial())
                .unwrap();
            let v = actual
                .v
                .place(&mut crate::typed::CpuEngine::serial())
                .unwrap();
            let tolerance = 1.0e3 * D::epsilon() * over as f64;
            for (got, want) in d
                .dense_data()
                .unwrap()
                .iter()
                .zip(expected.d.materialize(cpu).unwrap().dense_data().unwrap())
            {
                let (got, want) = (got.widen_complex(), want.widen_complex());
                assert!(
                    (got - want).norm() <= tolerance * want.norm().max(1.0),
                    "{got} vs {want}"
                );
            }
            let (av, vd) = (host.compose(cpu, &v).unwrap(), v.compose(cpu, &d).unwrap());
            assert_typed_map_close(cpu, &av, &vd, tolerance);
            assert!(is_isometric!(cpu, v, tolerance));
        }
        let (per_block, kernel) = (deltas[0], deltas[1]);
        assert_eq!((per_block.0, per_block.1, per_block.2), (0, 4, 4));
        assert_eq!(
            kernel,
            (1, 1, 1, per_block.3 + 1, per_block.4 + 1),
            "per-block {per_block:?}"
        );
    }
    let runtime = Runtime::new();
    check::<f32>(&runtime);
    check::<f64>(&runtime);
    check::<num_complex::Complex32>(&runtime);
    check::<Complex64>(&runtime);
}

/// A U(1) tensor of one `rows[c] × cols[c]` block per charge `c` with
/// entries of `D`: diagonally dominant where square, with an imaginary part
/// on complex payloads.
fn svd_fixture<D: NonfiniteFixture>(
    runtime: &Runtime,
    rows: &[usize],
    cols: &[usize],
) -> TensorMap<U1FusionRule, D> {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let leg = |dims: &[usize]| {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            dims.iter()
                .enumerate()
                .map(|(charge, &dim)| (U1Irrep::new(charge as i32).unwrap(), dim)),
        )
        .unwrap()
    };
    TensorMap::from_subblock_fn(cpu, runtime, [&leg(rows)], [&leg(cols)], |_, index| {
        let (i, j) = (index[0], index[1]);
        let re = if i == j {
            30.0
        } else {
            ((7 * i + 13 * j) % 11) as f64 / 11.0 - 0.5
        };
        D::from_parts(re, ((5 * i + 3 * j) % 7) as f64 / 7.0 - 0.5)
    })
    .unwrap()
}

/// The smallest square side whose SVD footprint exceeds the device's limit.
fn svd_side_over_the_cap<D: CudaFactorizationPayload>() -> usize {
    let probe = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL);
    let limit = {
        let mut call = crate::runtime::cuda_call(probe).unwrap();
        symtn_dense::cuda_small_factor_device(&mut call)
            .unwrap()
            .shared_limit
    };
    let real =
        std::mem::size_of::<D>() / (1 + usize::from(<D as symtn_dense::CudaScalar>::IS_COMPLEX));
    (1..)
        .find(|&n| {
            symtn_dense::CudaSmallFactorOp::Svd
                .footprint(n, n, std::mem::size_of::<D>(), real)
                .is_none_or(|bytes| bytes > limit)
        })
        .unwrap()
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_solves_fitting_blocks_in_one_launch_beside_cusolver() {
    // What: one device SVD call sends every block that fits one CTA's
    // shared memory to a single small-factor launch and solves the others
    // with cuSOLVER, both against the Host (singular values, u·s·vh = a,
    // u and vh orthonormal). The count contract against the per-block route
    // on the same call: one launch; a solver call and a gauge launch per
    // block over the cap only; one more upload (the job table) and one more
    // download (the statuses).
    fn check<D: NonfiniteFixture>(runtime: &Runtime) {
        let cpu = &mut crate::typed::CpuEngine::serial();
        let over = svd_side_over_the_cap::<D>();
        // A wide 3×5, a tall 7×2 and a 1×1 fit; `over` does not.
        let host = svd_fixture::<D>(runtime, &[3, over, 7, 1], &[5, over, 2, 1]);
        let (rows, cols) = (codomain_axes(&host), domain_axes(&host));
        let expected = host.svd_compact(cpu, &rows, &cols).unwrap();
        let mut deltas = Vec::new();
        for route in [
            symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK,
            symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL,
        ] {
            let cuda = &mut cuda_engine_on(route);
            let device = host.place(cuda).unwrap();
            // Warm: module loads and pools.
            device.svd_compact(cuda, &rows, &cols).unwrap();
            let before = symtn_dense::cuda_transfer_stats();
            let actual = device.svd_compact(cuda, &rows, &cols).unwrap();
            let after = symtn_dense::cuda_transfer_stats();
            deltas.push((
                after.small_factor_launches - before.small_factor_launches,
                after.solver_calls - before.solver_calls,
                after.gauge_ops - before.gauge_ops,
                after.h2d_calls - before.h2d_calls,
                after.d2h_calls - before.d2h_calls,
            ));
            let to_host = |t: &TensorMap<U1FusionRule, D, CudaStorage<D>>| {
                t.place(&mut crate::typed::CpuEngine::serial()).unwrap()
            };
            let (u, s, vh) = (to_host(&actual.u), to_host(&actual.s), to_host(&actual.vh));
            let tolerance = 1.0e3 * D::epsilon() * over as f64;
            for (got, want) in s
                .dense_data()
                .unwrap()
                .iter()
                .zip(expected.s.materialize(cpu).unwrap().dense_data().unwrap())
            {
                let (got, want) = (got.widen_complex(), want.widen_complex());
                assert!(
                    (got - want).norm() <= tolerance * want.norm().max(1.0),
                    "{got} vs {want}"
                );
            }
            let rebuilt = u.compose(cpu, &s).unwrap().compose(cpu, &vh).unwrap();
            assert_typed_map_close(cpu, &rebuilt, &host, tolerance * 30.0);
            assert!(is_isometric!(cpu, u, tolerance));
            assert!(is_isometric!(cpu, vh.adjoint(cpu).unwrap(), tolerance));
        }
        let (per_block, kernel) = (deltas[0], deltas[1]);
        assert_eq!((per_block.0, per_block.1, per_block.2), (0, 4, 4));
        assert_eq!(
            kernel,
            (1, 1, 1, per_block.3 + 1, per_block.4 + 1),
            "per-block {per_block:?}"
        );
    }
    let runtime = Runtime::new();
    check::<f32>(&runtime);
    check::<f64>(&runtime);
    check::<num_complex::Complex32>(&runtime);
    check::<Complex64>(&runtime);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_returns_a_per_block_failure_beside_kernel_blocks() {
    // What: the per-block solve of the block over the cap fails while the
    // kernel solved the others: the call returns that failure (no kernel
    // job below it reached its cap) and no factors. Which of a kernel and a
    // per-block failure wins is `first_status`'s rule, tested on its own.
    let runtime = Runtime::new();
    let over = svd_side_over_the_cap::<f64>();
    let host = svd_fixture::<f64>(&runtime, &[3, over, 7], &[5, over, 2]);
    let cuda = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL);
    let device = host.place(cuda).unwrap();
    let before = symtn_dense::cuda_transfer_stats();
    probe::arm(Fault::CudaSvd, 1);
    let result = device.svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device));
    probe::disarm();
    let after = symtn_dense::cuda_transfer_stats();
    assert_eq!(
        after.small_factor_launches - before.small_factor_launches,
        1
    );
    match result {
        Err(Error::InvalidArgument(message)) => {
            assert!(message.contains("injected CUDA SVD"), "{message}")
        }
        other => panic!("expected the injected failure, got {:?}", other.map(drop)),
    }
}

#[test]
fn a_kernel_job_at_its_sweep_cap_is_the_per_block_solvers_failure() {
    // What: the variant a kernel job that reached its sweep cap returns is
    // the one the same op's per-block solver failure reaches the caller as
    // (a CUDA backend error labelled with the solver), naming the block.
    for (op, label) in [
        (symtn_dense::CudaSmallFactorOp::Svd, "cuda_svd"),
        (symtn_dense::CudaSmallFactorOp::Eigh, "cuda_eigh"),
    ] {
        match sweep_cap_error(op, 3) {
            Error::Operation(error) => match error.as_ref() {
                symtn_tensors::OperationError::Dense(symtn_dense::DenseError::Backend {
                    backend: symtn_dense::DenseBackend::Cuda,
                    op: found,
                    message,
                }) => {
                    assert_eq!(*found, label);
                    assert!(message.contains("source region 3"), "{message}");
                }
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_reads_the_lower_triangle_on_both_routes() {
    // What: an admitted block whose upper triangle differs from the
    // conjugate of its lower one at 1e-8 (HermitianTol 1e-6) is decomposed
    // as the mirrored lower triangle on both device routes; the oracle is
    // the Host on the explicitly mirrored lower triangle.
    let cpu = &mut crate::typed::CpuEngine::serial();
    let runtime = Runtime::new();
    let leg =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 6)]).unwrap();
    let entry = |i: usize, j: usize| {
        let (lo, hi) = (i.min(j), i.max(j));
        let base = if lo == hi {
            (3 + lo) as f64
        } else {
            0.5 / (1 + hi - lo) as f64
        };
        Complex64::new(base, 0.1 * (i as f64 - j as f64))
    };
    let perturbed = TensorMap::<U1FusionRule, Complex64>::from_subblock_fn(
        cpu,
        &runtime,
        [&leg],
        [&leg],
        |_, index| {
            let (i, j) = (index[0], index[1]);
            entry(i, j)
                + if i < j {
                    Complex64::new(1e-8, -1e-8)
                } else {
                    Complex64::new(0.0, 0.0)
                }
        },
    )
    .unwrap();
    let mirrored = TensorMap::<U1FusionRule, Complex64>::from_subblock_fn(
        cpu,
        &runtime,
        [&leg],
        [&leg],
        |_, index| entry(index[0], index[1]),
    )
    .unwrap();
    let tol = HermitianTol::relative(1e-6).unwrap();
    let expected = mirrored.eigh_full(cpu, &[0], &[1], tol).unwrap();
    for route in [
        symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL,
        symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK,
    ] {
        let cuda = &mut cuda_engine_on(route);
        let actual = perturbed
            .place(cuda)
            .unwrap()
            .eigh_full(cuda, &[0], &[1], tol)
            .unwrap();
        let d = actual
            .d
            .place(&mut crate::typed::CpuEngine::serial())
            .unwrap();
        for (got, want) in d
            .dense_data()
            .unwrap()
            .iter()
            .zip(expected.d.materialize(cpu).unwrap().dense_data().unwrap())
        {
            assert!((got - want).norm() <= 1e-12, "{got} vs {want}");
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_qr_loads_the_small_block_kernel_only_when_it_launches_it() {
    // What: routing reads the device's shared-memory limit without loading
    // the small-block QR module, so a call whose blocks all exceed the cap
    // creates no vendor resource for it, and the first call that launches
    // the kernel creates exactly that one (the engine's vendor-resource
    // creation count). Every other resource of a QR call (the finite scan's,
    // cuSOLVER's) exists after the first call.
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    symtn_dense::set_cuda_small_factor_costs(
        cuda,
        Some(symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL),
    );
    // The smallest square f64 block over this device's cap, and a 4×4 one
    // that fits.
    let limit = {
        let mut call = crate::runtime::cuda_call(cuda).unwrap();
        symtn_dense::cuda_small_factor_device(&mut call)
            .unwrap()
            .shared_limit
    };
    let side = (1..)
        .find(|&n| {
            symtn_dense::CudaSmallFactorOp::Qr
                .footprint(n, n, 8, 8)
                .is_none_or(|bytes| bytes > limit)
        })
        .unwrap();
    let runtime = Runtime::new();
    let mut tensor = |dim: usize| {
        let leg = GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), dim)])
            .unwrap();
        TensorMap::<U1FusionRule, f64>::rand_with_seed(cpu, &runtime, [&leg], [&leg], 5)
            .unwrap()
            .place(cuda)
            .unwrap()
    };
    let (over, fits) = (tensor(side), tensor(4));
    let qr = |cuda: &mut crate::typed::CudaEngine,
              t: &TensorMap<U1FusionRule, f64, CudaStorage>| {
        t.qr_compact(cuda, &codomain_axes(t), &domain_axes(t))
            .unwrap()
            .pair();
    };
    for _ in 0..2 {
        qr(cuda, &over);
    }
    let (inits, launches) = (
        cuda.vendor_resource_inits(),
        symtn_dense::cuda_transfer_stats().small_factor_launches,
    );
    qr(cuda, &fits);
    assert_eq!(
        (
            cuda.vendor_resource_inits() - inits,
            symtn_dense::cuda_transfer_stats().small_factor_launches - launches,
        ),
        (1, 1)
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_work_is_streamed_and_preflight_is_transactional() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    // The per-block route's mechanics.
    let cuda = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
    let runtime = Runtime::new();
    let provider = Arc::new(su2_rule());
    let leg = GradedSpace::try_new(
        Arc::clone(&provider),
        [(su2_irrep(0), 2), (su2_irrep(1), 2)],
    )
    .unwrap();
    let source = TensorMap::from_subblock_fn(cpu, &runtime, [&leg, &leg], [&leg], |_, indices| {
        indices.iter().sum::<usize>() as f64 + 1.0
    })
    .unwrap();
    let regions = sector_regions(
        source.logical_space().space().structure(),
        source.logical_space().space().nout(),
    )
    .unwrap();
    let nonempty = regions
        .iter()
        .filter(|region| region.rows() != 0 && region.cols() != 0)
        .count();
    let singular_values = regions
        .iter()
        .map(|region| region.rows().min(region.cols()))
        .sum();
    let source_device = source.place(cuda).unwrap();
    // Compact SVD assembles by the same whole-factor copies as QR and
    // shares its copy/selector/GEMM observation.
    let recording = probe::record();
    source_device
        .svd_compact(
            cuda,
            &codomain_axes(&source_device),
            &domain_axes(&source_device),
        )
        .unwrap();
    assert_eq!(
        svd_counts(&recording),
        (nonempty, singular_values, 3, 0, usize::from(nonempty != 0))
    );
    // No device QR and no QR output upload happen here; the shared events
    // record only this assembly's copies; the gauge scales on the device,
    // so no selector is uploaded.
    assert_eq!(qr_counts(&recording), (0, 2 * nonempty, 0, 0, 0, 0, 0));

    let malformed_storage = {
        let call = crate::runtime::cuda_call(cuda).unwrap();
        CudaStorage::<f64>::upload(&call, &[]).unwrap()
    };
    let malformed = TensorMap {
        runtime: runtime.clone(),
        repr: owned_repr(TypedTensorBody::dense(
            source.logical_space().clone(),
            malformed_storage,
        )),
    };
    for lazy in [false, true] {
        let recording = probe::record();
        let rejected = if lazy {
            source_device
                .adjoint(cuda)
                .unwrap()
                .svd_compact(cuda, &[0], &[1, 2])
        } else {
            malformed.svd_compact(cuda, &codomain_axes(&malformed), &domain_axes(&malformed))
        };
        assert!(rejected.is_err());
        assert_eq!(svd_counts(&recording), (0, 0, 0, 0, 0));
    }

    let stranded_storage = {
        let call = crate::runtime::cuda_call(cuda).unwrap();
        CudaStorage::upload(&call, source.dense_data().unwrap()).unwrap()
    };
    let stranded = TensorMap {
        runtime: Runtime::new(),
        repr: owned_repr(TypedTensorBody::dense(
            source.logical_space().clone(),
            stranded_storage,
        )),
    };
    let recording = probe::record();
    assert!(stranded
        .svd_compact(cpu, &codomain_axes(&stranded), &domain_axes(&stranded))
        .is_err());
    assert_eq!(svd_counts(&recording), (0, 0, 0, 0, 0));
}

/// Each nonempty coupled sector of a host tensor as `(sector, rows, cols,
/// column-major widened values)`.
fn gauge_sector_matrices<R, D>(
    tensor: &TensorMap<R, D>,
) -> Vec<(SectorId, usize, usize, Vec<Complex64>)>
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64> + CheckedFusionAlgebra + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let tensor = tensor.materialize(cpu).unwrap();
    let data = tensor.dense_data().unwrap();
    let space = tensor.logical_space().space();
    sector_regions(space.structure(), space.nout())
        .unwrap()
        .iter()
        .filter(|region| region.rows() != 0 && region.cols() != 0)
        .map(|region| {
            let values = data[region.range()]
                .iter()
                .map(|value| value.widen_complex())
                .collect();
            (region.coupled(), region.rows(), region.cols(), values)
        })
        .collect()
}

/// `A = U diag(g) Vh` from the Host SVD of `host`, with every sector's
/// spectrum replaced by `g(i) = 2` for `i < 2` and `1 / (2 + i)` after:
/// an exactly degenerate top pair in every sector of dimension >= 2.
fn with_degenerate_spectrum<R, D>(host: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let Svd { u, s, vh } = host
        .svd_compact(cpu, &codomain_axes(host), &domain_axes(host))
        .unwrap();
    let bond = s.domain();
    let spectrum =
        TensorMap::<R, D>::from_subblock_fn(cpu, host.runtime(), &bond, &bond, |_, index| {
            if index[0] != index[1] {
                D::zero()
            } else if index[0] < 2 {
                D::from_real(2.0)
            } else {
                D::from_real(1.0 / (2 + index[0]) as f64)
            }
        })
        .unwrap();
    u.compose(cpu, &spectrum)
        .unwrap()
        .compose(cpu, &vh)
        .unwrap()
}

/// The column gauge rule: the first entry of largest magnitude (a later
/// entry must be strictly larger to replace it) is real and non-negative.
#[track_caller]
fn assert_first_pivot_real_nonnegative(what: &str, column: &[Complex64], tolerance: f64) {
    let pivot = column
        .iter()
        .copied()
        .reduce(|best, x| {
            if best.norm_sqr() < x.norm_sqr() {
                x
            } else {
                best
            }
        })
        .unwrap();
    assert!(
        pivot.im.abs() <= tolerance && pivot.re >= 0.0,
        "{what}: first largest entry {pivot} is not real non-negative: {column:?}"
    );
}

/// Device SVD consistency contract, Host SVD as the oracle: (1) singular
/// values agree; (2) a vector of a non-degenerate singular value with a
/// clear pivot agrees entrywise (same sign/phase gauge); (3) a degenerate
/// group, or a vector whose pivot is ambiguous at solver rounding, agrees
/// by its projector. Also: the pivot of every device `u` column is real
/// and non-negative. Returns how many vectors were compared entrywise.
/// Runs on both device routes (the small-block kernel and per-block
/// cuSOLVER) and returns the sum of their entrywise comparisons.
fn assert_device_svd_gauge_matches_host<R, D>(host: &TensorMap<R, D>) -> usize
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    use symtn_dense::cost::CudaSmallFactorCosts;
    [
        CudaSmallFactorCosts::ALL_KERNEL,
        CudaSmallFactorCosts::ALL_PER_BLOCK,
    ]
    .into_iter()
    .map(|route| assert_device_svd_gauge_matches_host_on(host, route))
    .sum()
}

fn assert_device_svd_gauge_matches_host_on<R, D>(
    host: &TensorMap<R, D>,
    route: symtn_dense::cost::CudaSmallFactorCosts,
) -> usize
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda = &mut cuda_engine_on(route);
    let tolerance = 1.0e3 * D::epsilon();
    let expected = host
        .svd_compact(cpu, &codomain_axes(host), &domain_axes(host))
        .unwrap();
    let actual = host
        .place(cuda)
        .unwrap()
        .svd_compact(cuda, &codomain_axes(host), &domain_axes(host))
        .unwrap();
    let actual = Svd {
        u: actual
            .u
            .place(&mut crate::typed::CpuEngine::serial())
            .unwrap(),
        s: actual
            .s
            .place(&mut crate::typed::CpuEngine::serial())
            .unwrap(),
        vh: actual
            .vh
            .place(&mut crate::typed::CpuEngine::serial())
            .unwrap(),
    };
    let matrices = |svd: &Svd<TensorMap<R, D>>| {
        (
            gauge_sector_matrices(&svd.u),
            gauge_sector_matrices(&svd.s),
            gauge_sector_matrices(&svd.vh),
        )
    };
    let (host_u, host_s, host_vh) = matrices(&expected);
    let (device_u, device_s, device_vh) = matrices(&actual);
    assert_eq!(host_u.len(), device_u.len());
    let find = |list: &[(SectorId, usize, usize, Vec<Complex64>)], sector: SectorId| {
        list.iter()
            .find(|entry| entry.0 == sector)
            .cloned()
            .expect("every sector has all three factors")
    };
    let mut entrywise = 0;
    for (sector, rows, k, u_host) in &host_u {
        let (rows, k) = (*rows, *k);
        let (_, _, _, u_device) = find(&device_u, *sector);
        let (_, _, cols, vh_host) = find(&host_vh, *sector);
        let (_, _, _, vh_device) = find(&device_vh, *sector);
        let s_host = find(&host_s, *sector).3;
        let s_device = find(&device_s, *sector).3;
        let singular = |s: &[Complex64], i: usize| s[i * (k + 1)].re;
        // (1) singular values.
        for i in 0..k {
            let (d, h) = (singular(&s_device, i), singular(&s_host, i));
            assert!(
                (d - h).abs() <= tolerance * h.abs().max(1.0),
                "s: {d} vs {h}"
            );
        }
        let u_col = |u: &[Complex64], j: usize| u[j * rows..(j + 1) * rows].to_vec();
        let vh_row =
            |vh: &[Complex64], j: usize| (0..cols).map(|c| vh[j + k * c]).collect::<Vec<_>>();
        // Device pivot: the first largest-|u| entry is real and >= 0.
        for j in 0..k {
            assert_first_pivot_real_nonnegative(
                &format!("device u column {j} of {sector:?}"),
                &u_col(&u_device, j),
                tolerance,
            );
        }
        // Group singular values into degenerate runs.
        let mut start = 0;
        while start < k {
            let mut end = start + 1;
            while end < k
                && (singular(&s_host, end - 1) - singular(&s_host, end)).abs()
                    <= 1.0e-6 * singular(&s_host, start).max(1.0)
            {
                end += 1;
            }
            let clear_pivot = |j: usize| {
                let mut magnitudes: Vec<f64> = u_col(u_host, j).iter().map(|x| x.norm()).collect();
                magnitudes.sort_by(|a, b| b.partial_cmp(a).unwrap());
                magnitudes.len() < 2 || magnitudes[0] - magnitudes[1] > 1.0e-6
            };
            if end - start == 1 && clear_pivot(start) {
                // (2) same gauge, entrywise.
                for (d, h) in u_col(&u_device, start).iter().zip(u_col(u_host, start)) {
                    assert!(
                        (d - h).norm() <= tolerance * 10.0,
                        "u {sector:?}[{start}]: {d} vs {h}"
                    );
                }
                for (d, h) in vh_row(&vh_device, start)
                    .iter()
                    .zip(vh_row(&vh_host, start))
                {
                    assert!(
                        (d - h).norm() <= tolerance * 10.0,
                        "vh {sector:?}[{start}]: {d} vs {h}"
                    );
                }
                entrywise += 1;
            } else {
                // (3) projectors of the run.
                let projector = |vectors: Vec<Vec<Complex64>>| {
                    let n = vectors[0].len();
                    let mut p = vec![Complex64::new(0.0, 0.0); n * n];
                    for v in &vectors {
                        for a in 0..n {
                            for b in 0..n {
                                p[a + n * b] += v[a] * v[b].conj();
                            }
                        }
                    }
                    p
                };
                let run = start..end;
                for (host_vectors, device_vectors) in [
                    (
                        run.clone().map(|j| u_col(u_host, j)).collect::<Vec<_>>(),
                        run.clone().map(|j| u_col(&u_device, j)).collect::<Vec<_>>(),
                    ),
                    (
                        run.clone().map(|j| vh_row(&vh_host, j)).collect(),
                        run.clone().map(|j| vh_row(&vh_device, j)).collect(),
                    ),
                ] {
                    let (p, q) = (projector(host_vectors), projector(device_vectors));
                    let difference = p
                        .iter()
                        .zip(&q)
                        .map(|(a, b)| (a - b).norm_sqr())
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        difference <= tolerance * 10.0,
                        "projector {sector:?}[{run:?}]: {difference:e}"
                    );
                }
            }
            start = end;
        }
    }
    entrywise
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_follows_the_host_gauge_with_and_without_degenerate_spectra() {
    // What: the three-part consistency contract against the Host SVD
    // over U(1) and SU(2), f64 and c64, generic and exactly degenerate
    // spectra.
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    fn cases<R>(runtime: &Runtime, leg: &GradedSpace<R>) -> usize
    where
        R: symtn_core::TypedSectorAdmission<
                Sector = <R as symtn_core::SectorCodec>::Sector,
                Error = symtn_core::FusionAlgebraError,
                Mode = symtn_core::MultiplicityFreeAdmissionMode,
            > + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec,
    {
        let cpu = &mut crate::typed::CpuEngine::serial();
        let real =
            TensorMap::<R, f64>::rand_with_seed(cpu, runtime, [leg, leg], [leg], 21).unwrap();
        let complex =
            TensorMap::<R, Complex64>::rand_with_seed(cpu, runtime, [leg, leg], [leg], 22).unwrap();
        let entrywise = assert_device_svd_gauge_matches_host(&real)
            + assert_device_svd_gauge_matches_host(&complex);
        assert_device_svd_gauge_matches_host(&with_degenerate_spectrum(&real));
        assert_device_svd_gauge_matches_host(&with_degenerate_spectrum(&complex));
        entrywise
    }
    // The entrywise (sign/phase) statement must not be vacuous.
    assert!(cases(&runtime, &u1) > 4);
    assert!(cases(&runtime, &su2) > 4);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_of_a_near_tie_follows_the_first_largest_entry() {
    let cpu = &mut crate::typed::CpuEngine::serial();
    // What: A = [[1, -1], [-1, 1]] has singular vectors whose entries tie
    // in exact arithmetic. cuSOLVER returns them 1 ulp apart
    // (0.7071067811865475 vs ...476, observed on the A100), so the rule
    // is checked exactly on the device's own output: in every column the
    // first entry of largest magnitude is positive. The ±1 scaling is
    // exact, so these magnitudes are cuSOLVER's. No column or `vh` row may
    // be zeroed (a tie-break that summed tied entries would do that).
    // The exact-tie contract (first row wins) is pinned on hand-built
    // factors in `symtn-dense/src/cuda_adapter/factor_gauge/tests.rs`.
    // On the kernel route the tie is exact (the rotation makes the two
    // magnitudes negatives of each other), and the first row wins.
    for route in [
        symtn_dense::cost::CudaSmallFactorCosts::ALL_KERNEL,
        symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK,
    ] {
        let cuda = &mut cuda_engine_on(route);
        let runtime = Runtime::new();
        let leg =
            GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
        let host = TensorMap::<U1FusionRule, f64>::from_subblock_fn(
            cpu,
            &runtime,
            [&leg],
            [&leg],
            |_, index| {
                if index[0] == index[1] {
                    1.0
                } else {
                    -1.0
                }
            },
        )
        .unwrap();
        let Svd { u, s, vh } = host
            .place(cuda)
            .unwrap()
            .svd_compact(cuda, &codomain_axes(&host), &domain_axes(&host))
            .unwrap();
        let (u, s, vh) = (
            u.place(&mut crate::typed::CpuEngine::serial()).unwrap(),
            s.place(&mut crate::typed::CpuEngine::serial()).unwrap(),
            vh.place(&mut crate::typed::CpuEngine::serial()).unwrap(),
        );
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let u = u.dense_data().unwrap();
        for column in u.chunks(2) {
            let pivot = if column[1].abs() > column[0].abs() {
                column[1]
            } else {
                column[0]
            };
            assert!(pivot > 0.0, "u = {u:?}");
        }
        let s = s.dense_data().unwrap();
        assert!((s[0] - 2.0).abs() <= 1e-12 && s[3].abs() <= 1e-12);
        // Column 0 spans [1, -1], column 1 spans [1, 1], none zeroed.
        assert!(
            (u[0] + u[1]).abs() <= 1e-12 && (u[2] - u[3]).abs() <= 1e-12,
            "u = {u:?}"
        );
        let vh = vh.dense_data().unwrap();
        for value in u.iter().chain(vh) {
            assert!(
                (value.abs() - half).abs() <= 1e-12,
                "u = {u:?}, vh = {vh:?}"
            );
        }
        // vh row 0 takes u column 0's phase: A = 2 u0 vh0 with vh0 = u0.
        assert!(
            (vh[0] - u[0]).abs() <= 1e-12 && (vh[2] - u[1]).abs() <= 1e-12,
            "vh = {vh:?}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_gauge_costs_the_documented_ops_and_only_the_finite_scan_download() {
    // What: the rustdoc's cost of the gauge. One launch per nonempty route
    // for `u` and `vh` together; nothing is uploaded (no per-route identity
    // selectors, no gauge operands) or downloaded.
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    fn check<D: CudaFactorizationPayload>(
        runtime: &Runtime,
        leg: &GradedSpace<U1FusionRule>,
        seed: u64,
    ) {
        let cpu = &mut crate::typed::CpuEngine::serial();
        // The per-block route's gauge launches.
        let cuda = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
        let host =
            TensorMap::<U1FusionRule, D>::rand_with_seed(cpu, runtime, [leg, leg], [leg], seed)
                .unwrap();
        let device = host.place(cuda).unwrap();
        let plan = device.compact_factor_plan().unwrap();
        let expected_ops = executed_routes(&plan).count() as u64;
        let recording = probe::record();
        let before = symtn_dense::cuda_transfer_stats();
        device
            .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
            .unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        let (_, _, selector_uploads, _, _, _, _) = qr_counts(&recording);
        assert_eq!(selector_uploads, 0);
        assert_eq!(after.gauge_ops - before.gauge_ops, expected_ops);
        // The finite-input scan's one scalar; nothing else.
        assert_eq!(after.d2h_calls - before.d2h_calls, 1);
        // The factors are zeroed on the device and the gauge takes its
        // operands by value.
        assert_eq!(after.h2d_calls - before.h2d_calls, 0);
    }
    check::<f64>(&runtime, &leg, 31);
    check::<Complex64>(&runtime, &leg, 32);
}

/// `H + Hᴴ` for a seeded random endomorphism `H` on `leg ⊗ leg`.
fn hermitian_fixture<R, D>(runtime: &Runtime, leg: &GradedSpace<R>, seed: u64) -> TensorMap<R, D>
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let h = TensorMap::<R, D>::rand_with_seed(cpu, runtime, [leg, leg], [leg, leg], seed).unwrap();
    let adjoint = h.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    h.axpby(cpu, D::from_real(1.0), &adjoint, D::from_real(1.0))
        .unwrap()
}

/// `V diag(g) Vᴴ` from the Host eigendecomposition of `host`, with every
/// sector's eigenvalues replaced by `g(i) = 2` for `i < 2` and `1 / (2 + i)`
/// after: an exactly degenerate pair in every sector of dimension >= 2.
fn with_degenerate_eigenvalues<R, D>(host: &TensorMap<R, D>) -> TensorMap<R, D>
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let Eigh { d, v } = host
        .eigh_full(
            cpu,
            &codomain_axes(host),
            &domain_axes(host),
            HermitianTol::DEFAULT,
        )
        .unwrap();
    let bond = d.domain();
    let spectrum =
        TensorMap::<R, D>::from_subblock_fn(cpu, host.runtime(), &bond, &bond, |_, index| {
            if index[0] != index[1] {
                D::zero()
            } else if index[0] < 2 {
                D::from_real(2.0)
            } else {
                D::from_real(1.0 / (2 + index[0]) as f64)
            }
        })
        .unwrap();
    let inverse = v.adjoint(cpu).unwrap();
    let rebuilt = v
        .compose(cpu, &spectrum)
        .unwrap()
        .compose(cpu, &inverse)
        .unwrap();
    // Exactly Hermitian again, so admission does not depend on rounding.
    let adjoint = rebuilt.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    rebuilt
        .axpby(cpu, D::from_real(0.5), &adjoint, D::from_real(0.5))
        .unwrap()
}

/// Device EIGH consistency contract, Host EIGH as the oracle: (1)
/// eigenvalues agree; (2) the vector of a non-degenerate eigenvalue with a
/// clear pivot agrees entrywise (same sign/phase gauge); (3) a degenerate
/// group, or a vector whose pivot is ambiguous at solver rounding, agrees
/// by its projector. Also: the pivot of every device column is real and
/// non-negative. Returns how many vectors were compared entrywise.
///
/// Runs on both device routes (the small-block kernel and per-block
/// cuSOLVER) and returns the sum of their entrywise comparisons.
fn assert_device_eigh_gauge_matches_host<R, D>(host: &TensorMap<R, D>) -> usize
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    use symtn_dense::cost::CudaSmallFactorCosts;
    [
        CudaSmallFactorCosts::ALL_KERNEL,
        CudaSmallFactorCosts::ALL_PER_BLOCK,
    ]
    .into_iter()
    .map(|route| assert_device_eigh_gauge_matches_host_on(host, route))
    .sum()
}

fn assert_device_eigh_gauge_matches_host_on<R, D>(
    host: &TensorMap<R, D>,
    route: symtn_dense::cost::CudaSmallFactorCosts,
) -> usize
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda = &mut cuda_engine_on(route);
    let tolerance = 1.0e3 * D::epsilon();
    let (rows, cols) = (codomain_axes(host), domain_axes(host));
    let expected = host
        .eigh_full(cpu, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();
    let actual = host
        .place(cuda)
        .unwrap()
        .eigh_full(cuda, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();
    let (host_d, host_v) = (
        gauge_sector_matrices(&expected.d),
        gauge_sector_matrices(&expected.v),
    );
    let (device_d, device_v) = (
        gauge_sector_matrices(
            &actual
                .d
                .place(&mut crate::typed::CpuEngine::serial())
                .unwrap(),
        ),
        gauge_sector_matrices(
            &actual
                .v
                .place(&mut crate::typed::CpuEngine::serial())
                .unwrap(),
        ),
    );
    assert_eq!(host_v.len(), device_v.len());
    let find = |list: &[(SectorId, usize, usize, Vec<Complex64>)], sector: SectorId| {
        list.iter()
            .find(|entry| entry.0 == sector)
            .map(|entry| entry.3.clone())
            .expect("every sector has both factors")
    };
    let mut entrywise = 0;
    for (sector, n, _, v_host) in &host_v {
        let n = *n;
        let v_device = find(&device_v, *sector);
        let (lambda_host, lambda_device) = (find(&host_d, *sector), find(&device_d, *sector));
        let lambda = |d: &[Complex64], i: usize| d[i * (n + 1)].re;
        let scale = (0..n)
            .map(|i| lambda(&lambda_host, i).abs())
            .fold(1.0, f64::max);
        // (1) eigenvalues.
        for i in 0..n {
            let (d, h) = (lambda(&lambda_device, i), lambda(&lambda_host, i));
            assert!((d - h).abs() <= tolerance * scale, "λ: {d} vs {h}");
        }
        let column = |v: &[Complex64], j: usize| v[j * n..(j + 1) * n].to_vec();
        // Device pivot: the first largest-|v| entry is real and >= 0.
        for j in 0..n {
            assert_first_pivot_real_nonnegative(
                &format!("device v column {j} of {sector:?}"),
                &column(&v_device, j),
                tolerance,
            );
        }
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            while end < n
                && lambda(&lambda_host, end) - lambda(&lambda_host, end - 1)
                    <= 1.0e2 * tolerance * scale
            {
                end += 1;
            }
            let clear_pivot = |j: usize| {
                let mut magnitudes: Vec<f64> = column(v_host, j).iter().map(|x| x.norm()).collect();
                magnitudes.sort_by(|a, b| b.partial_cmp(a).unwrap());
                magnitudes.len() < 2 || magnitudes[0] - magnitudes[1] > 1.0e2 * tolerance
            };
            if end - start == 1 && clear_pivot(start) {
                // (2) same gauge, entrywise.
                for (d, h) in column(&v_device, start).iter().zip(column(v_host, start)) {
                    assert!(
                        (d - h).norm() <= tolerance * 10.0,
                        "v {sector:?}[{start}]: {d} vs {h}"
                    );
                }
                entrywise += 1;
            } else {
                // (3) the run's projector.
                let projector = |v: &[Complex64]| {
                    let mut p = vec![Complex64::new(0.0, 0.0); n * n];
                    for j in start..end {
                        let c = column(v, j);
                        for a in 0..n {
                            for b in 0..n {
                                p[a + n * b] += c[a] * c[b].conj();
                            }
                        }
                    }
                    p
                };
                let difference = projector(v_host)
                    .iter()
                    .zip(&projector(&v_device))
                    .map(|(a, b)| (a - b).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    difference <= tolerance * 10.0,
                    "projector {sector:?}[{start}..{end}]: {difference:e}"
                );
            }
            start = end;
        }
    }
    entrywise
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_follows_the_host_gauge_with_and_without_degenerate_spectra() {
    // What: the three-part consistency contract against the Host EIGH over
    // U(1) and SU(2), every device payload, generic and exactly degenerate
    // spectra.
    let runtime = Runtime::new();
    let u1 = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let su2 =
        GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    fn cases<R, D>(runtime: &Runtime, leg: &GradedSpace<R>) -> usize
    where
        R: symtn_core::TypedSectorAdmission<
                Sector = <R as symtn_core::SectorCodec>::Sector,
                Error = symtn_core::FusionAlgebraError,
                Mode = symtn_core::MultiplicityFreeAdmissionMode,
            > + MultiplicityFreeRigidSymbols<Scalar = f64>
            + CheckedFusionAlgebra
            + SectorCodec,
        D: CudaFactorizationPayload,
    {
        let host = hermitian_fixture::<R, D>(runtime, leg, 41);
        let entrywise = assert_device_eigh_gauge_matches_host(&host);
        assert_device_eigh_gauge_matches_host(&with_degenerate_eigenvalues(&host));
        entrywise
    }
    // The entrywise (sign/phase) statement must not be vacuous.
    for entrywise in [
        cases::<_, f64>(&runtime, &u1),
        cases::<_, Complex64>(&runtime, &u1),
        cases::<_, f32>(&runtime, &u1),
        cases::<_, Complex32>(&runtime, &u1),
        cases::<_, f64>(&runtime, &su2),
        cases::<_, Complex64>(&runtime, &su2),
    ] {
        assert!(entrywise > 4, "{entrywise}");
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_eigh_gauge_costs_the_documented_ops() {
    // What: the rustdoc's cost of the eigenvector gauge: one launch per
    // nonempty route.
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 1),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    fn check<D: CudaFactorizationPayload>(runtime: &Runtime, leg: &GradedSpace<U1FusionRule>) {
        // The per-block route, whose gauge launches this pins.
        let cuda = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
        let device = hermitian_fixture::<U1FusionRule, D>(runtime, leg, 43)
            .place(cuda)
            .unwrap();
        let plan = device.compact_factor_plan().unwrap();
        let expected_ops = executed_routes(&plan).count() as u64;
        let before = symtn_dense::cuda_transfer_stats();
        device
            .eigh_full(
                cuda,
                &codomain_axes(&device),
                &domain_axes(&device),
                HermitianTol::DEFAULT,
            )
            .unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        assert_eq!(after.gauge_ops - before.gauge_ops, expected_ops);
    }
    check::<f64>(&runtime, &leg);
    check::<Complex64>(&runtime, &leg);
}

/// An independent reference for `s`: each nonempty
/// sector's cuSOLVER spectrum, downloaded and placed on a host zero
/// buffer by [`fill_diagonal_values`]. Returned as widened bits.
fn downloaded_svd_diagonal_bits<R, D>(
    engine: &mut dyn Engine,
    device: &TensorMap<R, D, CudaStorage<D>>,
    s_len: usize,
    s_structure: &BlockStructure,
) -> Vec<(u64, u64)>
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64> + CheckedFusionAlgebra + SectorCodec,
    D: CudaFactorizationPayload,
{
    let source = device.direct_cuda_storage("test").unwrap();
    let space = device.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    let mut lease = crate::runtime::cuda_call(engine).unwrap();
    let cuda = &mut *lease;
    let mut sectors = Vec::new();
    let mut spectra = Vec::new();
    for region in regions.iter() {
        if region.rows() == 0 || region.cols() == 0 {
            continue;
        }
        let (_, spectrum, _) = cuda_svd_region::<D>(
            cuda,
            &source.0,
            region.range().start,
            region.rows(),
            region.cols(),
        )
        .unwrap();
        sectors.push(region.coupled());
        spectra.push(spectrum);
    }
    let spectra: Vec<_> = sectors
        .into_iter()
        .zip(cuda_download_spectra::<D>(cuda, &spectra).unwrap())
        .map(|(sector, values)| symtn_matrixalgebra::SectorSpectrum { sector, values })
        .collect();
    let mut host = vec![<D as symtn_dense::CudaScalar>::ZERO; s_len];
    fill_diagonal_values(s_structure, &mut host, &spectra).unwrap();
    host.into_iter().map(widened_bits).collect()
}

fn widened_bits<D: FactorScalar>(value: D) -> (u64, u64) {
    let value = value.widen_complex();
    (value.re.to_bits(), value.im.to_bits())
}

fn assert_device_svd_diagonal_matches_the_downloaded_one<R, D>(host: &TensorMap<R, D>)
where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
    D: CudaFactorizationPayload,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    // The per-block route: its oracle is the per-block cuSOLVER spectrum.
    let cuda = &mut cuda_engine_on(symtn_dense::cost::CudaSmallFactorCosts::ALL_PER_BLOCK);
    let regions = sector_regions(
        host.logical_space().space().structure(),
        host.logical_space().space().nout(),
    )
    .unwrap();
    let nonempty = regions
        .iter()
        .filter(|region| region.rows() != 0 && region.cols() != 0)
        .count();
    assert!(nonempty > 1, "the fixture needs several blocks");
    let device = host.place(cuda).unwrap();
    let Svd { s, .. } = device
        .svd_compact(cuda, &codomain_axes(&device), &domain_axes(&device))
        .unwrap();
    let s = s.place(&mut crate::typed::CpuEngine::serial()).unwrap();
    let expected = downloaded_svd_diagonal_bits(
        cuda,
        &device,
        s.materialize(cpu).unwrap().dense_data().unwrap().len(),
        s.logical_space().space().structure(),
    );
    let actual: Vec<_> = s
        .materialize(cpu)
        .unwrap()
        .dense_data()
        .unwrap()
        .iter()
        .copied()
        .map(widened_bits)
        .collect();
    assert_eq!(actual, expected);
    // The spectra themselves agree with the Host SVD to dtype tolerance.
    let Svd { s: host_s, .. } = host
        .svd_compact(cpu, &codomain_axes(host), &domain_axes(host))
        .unwrap();
    let tolerance = 1.0e3 * D::epsilon();
    let host_s = host_s.materialize(cpu).unwrap();
    for (device, host) in s
        .materialize(cpu)
        .unwrap()
        .dense_data()
        .unwrap()
        .iter()
        .zip(host_s.dense_data().unwrap())
    {
        let (device, host) = (device.widen_complex(), host.widen_complex());
        assert!(
            (device - host).norm() <= tolerance * host.norm().max(1.0),
            "{device} vs {host}"
        );
    }
}

/// Every fixture below has a coupled sector on one side only: it has no
/// block, no route and no diagonal region, and must not shift the others.
fn assert_device_svd_diagonal_every_dtype<R>(
    runtime: &Runtime,
    codomain: &[&GradedSpace<R>],
    domain: &[&GradedSpace<R>],
) where
    R: symtn_core::TypedSectorAdmission<
            Sector = <R as symtn_core::SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec,
{
    let cpu = &mut crate::typed::CpuEngine::serial();
    let fused = |legs: &[&GradedSpace<R>]| {
        legs[1..]
            .iter()
            .fold(legs[0].clone(), |acc, leg| acc.fuse(leg).unwrap())
            .sectors()
            .unwrap()
    };
    let (coupled_codomain, coupled_domain) = (fused(codomain), fused(domain));
    assert!(
        coupled_codomain
            .iter()
            .any(|sector| !coupled_domain.contains(sector))
            || coupled_domain
                .iter()
                .any(|sector| !coupled_codomain.contains(sector)),
        "the fixture needs a coupled sector on one side only"
    );
    let mut host = |seed| {
        TensorMap::<R, f64>::rand_with_seed(
            &mut *cpu,
            runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            seed,
        )
        .unwrap()
    };
    assert_device_svd_diagonal_matches_the_downloaded_one(&host(3));
    assert_device_svd_diagonal_matches_the_downloaded_one(
        &TensorMap::<R, Complex64>::rand_with_seed(
            cpu,
            runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            5,
        )
        .unwrap(),
    );
    assert_device_svd_diagonal_matches_the_downloaded_one(
        &TensorMap::<R, f32>::rand_with_seed(
            cpu,
            runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            7,
        )
        .unwrap(),
    );
    assert_device_svd_diagonal_matches_the_downloaded_one(
        &TensorMap::<R, num_complex::Complex32>::rand_with_seed(
            cpu,
            runtime,
            codomain.iter().copied(),
            domain.iter().copied(),
            11,
        )
        .unwrap(),
    );
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_svd_diagonal_written_on_device_equals_the_downloaded_diagonal_bitwise() {
    // What: `s` is written by a device strided copy of each sector's
    // spectrum; it must equal, bit for bit, the host-filled `s` built from
    // the same solver's downloaded spectra, across symmetries, dtypes,
    // multi-tree sectors and an empty coupled sector.
    let runtime = Runtime::new();

    let u1 = Arc::new(U1FusionRule);
    let u1_leg = |charges: &[(i32, usize)]| {
        GradedSpace::try_new(
            Arc::clone(&u1),
            charges
                .iter()
                .map(|&(charge, dim)| (U1Irrep::new(charge).unwrap(), dim)),
        )
        .unwrap()
    };
    let small = u1_leg(&[(-1, 2), (0, 1), (1, 2)]);
    // Coupled sector 3 exists in the domain only: an empty route.
    let wide = u1_leg(&[(-1, 3), (0, 4), (1, 2), (3, 2)]);
    assert_device_svd_diagonal_every_dtype(&runtime, &[&small, &small], &[&wide]);

    let su2 = Arc::new(su2_rule());
    let su2_leg =
        GradedSpace::try_new(Arc::clone(&su2), [(su2_irrep(0), 2), (su2_irrep(1), 2)]).unwrap();
    // Spin 3/2 occurs in the codomain only.
    assert_device_svd_diagonal_every_dtype(&runtime, &[&su2_leg, &su2_leg, &su2_leg], &[&su2_leg]);

    let fermion = Arc::new(
        ProductFusionRule::<_, _>::try_new(U1FusionRule, FermionParityFusionRule::new()).unwrap(),
    );
    let fermion_leg = GradedSpace::try_new(
        Arc::clone(&fermion),
        [
            (
                ProductSector::new(U1Irrep::new(0).unwrap(), FermionParityIrrep::EVEN),
                2,
            ),
            (
                ProductSector::new(U1Irrep::new(1).unwrap(), FermionParityIrrep::ODD),
                2,
            ),
            (
                ProductSector::new(U1Irrep::new(-1).unwrap(), FermionParityIrrep::ODD),
                1,
            ),
        ],
    )
    .unwrap();
    assert_device_svd_diagonal_every_dtype(
        &runtime,
        &[&fermion_leg, &fermion_leg],
        &[&fermion_leg],
    );
}

/// A payload built from widened components; the imaginary part is dropped
/// for a real payload.
trait NonfiniteFixture: CudaFactorizationPayload {
    const MAX: f64;
    const SUBNORMAL: f64;
    fn from_parts(re: f64, im: f64) -> Self;
}
impl NonfiniteFixture for f32 {
    const MAX: f64 = f32::MAX as f64;
    const SUBNORMAL: f64 = (f32::MIN_POSITIVE / 4.0) as f64;
    fn from_parts(re: f64, _: f64) -> Self {
        re as f32
    }
}
impl NonfiniteFixture for f64 {
    const MAX: f64 = f64::MAX;
    const SUBNORMAL: f64 = f64::MIN_POSITIVE / 4.0;
    fn from_parts(re: f64, _: f64) -> Self {
        re
    }
}
impl NonfiniteFixture for num_complex::Complex32 {
    const MAX: f64 = f32::MAX as f64;
    const SUBNORMAL: f64 = (f32::MIN_POSITIVE / 4.0) as f64;
    fn from_parts(re: f64, im: f64) -> Self {
        num_complex::Complex32::new(re as f32, im as f32)
    }
}
impl NonfiniteFixture for Complex64 {
    const MAX: f64 = f64::MAX;
    const SUBNORMAL: f64 = f64::MIN_POSITIVE / 4.0;
    fn from_parts(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
}

/// Three U(1) sectors of `rows x cols` blocks, real symmetric and
/// diagonally dominant when square; `entry` replaces the last element of the
/// last sector, so a check that stopped early would miss it.
fn finite_input_fixture<D: NonfiniteFixture>(
    runtime: &Runtime,
    rows: usize,
    cols: usize,
    entry: Option<(f64, f64)>,
) -> TensorMap<U1FusionRule, D> {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let leg = |dim: usize| {
        GradedSpace::try_new(
            Arc::new(U1FusionRule),
            (0..3).map(|charge| (U1Irrep::new(charge).unwrap(), dim)),
        )
        .unwrap()
    };
    let last = U1Irrep::new(2).unwrap();
    TensorMap::from_subblock_fn(cpu, runtime, [&leg(rows)], [&leg(cols)], |trees, index| {
        let (i, j) = (index[0], index[1]);
        if let Some((re, im)) = entry {
            if *trees.coupled() == last && i == rows - 1 && j == cols - 1 {
                return D::from_parts(re, im);
            }
        }
        let value = if i == j {
            (rows + i) as f64
        } else {
            1.0 / (1.0 + i.abs_diff(j) as f64)
        };
        D::from_parts(value, 0.0)
    })
    .unwrap()
}

#[derive(Clone, Copy, Debug)]
enum FiniteInputOp {
    Qr,
    Svd,
    Eigh,
}

/// Runs `op` on the current split; the error is rendered for comparison.
fn run_finite_input_op<D, S>(
    engine: &mut dyn Engine,
    tensor: &TensorMap<U1FusionRule, D, S>,
    op: FiniteInputOp,
) -> Result<(), String>
where
    D: FactorizationScalar,
    S: FactorExec<U1FusionRule, D>,
{
    let (rows, cols) = (codomain_axes(tensor), domain_axes(tensor));
    match op {
        FiniteInputOp::Qr => tensor.qr_compact(engine, &rows, &cols).map(drop),
        FiniteInputOp::Svd => tensor.svd_compact(engine, &rows, &cols).map(drop),
        FiniteInputOp::Eigh => tensor
            .eigh_full(engine, &rows, &cols, HermitianTol::DEFAULT)
            .map(drop),
    }
    .map_err(|err| format!("{err:?}"))
}

fn assert_device_refuses_nonfinite_input_like_the_host<D: NonfiniteFixture>(runtime: &Runtime) {
    let cpu = &mut crate::typed::CpuEngine::serial();
    let cuda =
        &mut crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    let mut entries = vec![
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0),
    ];
    if <D as symtn_dense::CudaScalar>::IS_COMPLEX {
        entries.extend([(0.0, f64::INFINITY), (0.0, f64::NAN)]);
    }
    let mut cases = vec![
        (FiniteInputOp::Qr, 8, 8),
        (FiniteInputOp::Svd, 8, 8),
        (FiniteInputOp::Eigh, 8, 8),
    ];
    if <D as symtn_dense::CudaScalar>::IS_COMPLEX && <D as FactorScalar>::epsilon() < 1e-10 {
        // Above 1024 rows cuSOLVER's SVD is `gesvd`, which returns NaN
        // factors for a nonfinite input unless symtn rejects it first.
        cases.push((FiniteInputOp::Svd, 1100, 4));
    }
    for (op, rows, cols) in cases {
        for entry in &entries {
            let host = finite_input_fixture::<D>(runtime, rows, cols, Some(*entry));
            let expected = run_finite_input_op(cpu, &host, op).unwrap_err();
            assert!(
                expected.contains("input components must be finite"),
                "{op:?} {entry:?}: Host {expected}"
            );
            let device = host.place(cuda).unwrap();
            let before = symtn_dense::cuda_transfer_stats();
            let refused = run_finite_input_op(cuda, &device, op).unwrap_err();
            let after = symtn_dense::cuda_transfer_stats();
            assert_eq!(refused, expected, "{op:?} {rows}x{cols} {entry:?}");
            // No solver ran and no output was uploaded or allocated: the
            // scan's one scalar is the only transfer.
            assert_eq!(
                (
                    after.solver_calls - before.solver_calls,
                    after.h2d_calls - before.h2d_calls,
                    after.device_allocs - before.device_allocs,
                    after.d2h_calls - before.d2h_calls,
                ),
                (0, 0, 0, 1),
                "{op:?} {rows}x{cols} {entry:?}"
            );
        }
        // The extremes of the finite range pass the check; whatever the
        // solver then does, the call is not refused as nonfinite input.
        let mut finite = vec![(D::MAX, 0.0), (-D::MAX, 0.0), (D::SUBNORMAL, 0.0)];
        if <D as symtn_dense::CudaScalar>::IS_COMPLEX {
            finite.push((D::MAX, D::MAX));
        }
        for entry in finite {
            let device = finite_input_fixture::<D>(runtime, rows, cols, Some(entry))
                .place(cuda)
                .unwrap();
            if let Err(err) = run_finite_input_op(cuda, &device, op) {
                assert!(
                    !err.contains("input components must be finite"),
                    "{op:?} {entry:?}: {err}"
                );
            }
        }
        // A subnormal entry is an ordinary finite input: the device result
        // is the Host's.
        let host = finite_input_fixture::<D>(runtime, rows, cols, Some((D::SUBNORMAL, 0.0)));
        let device = host.place(cuda).unwrap();
        let before = symtn_dense::cuda_transfer_stats();
        run_finite_input_op(cuda, &device, op).unwrap();
        let after = symtn_dense::cuda_transfer_stats();
        let solves = |stats: symtn_dense::CudaTransferStats| {
            stats.solver_calls + stats.small_factor_launches
        };
        assert!(solves(after) > solves(before), "{op:?}");
        run_finite_input_op(cpu, &host, op).unwrap();
    }
}

#[test]
#[ignore = "requires a real CUDA device"]
fn typed_cuda_factorizations_refuse_nonfinite_input_with_the_host_error() {
    // What: eager device QR, SVD and EIGH refuse a NaN or infinite real or
    // imaginary component with the Host's error, before any
    // solver call or output upload; EIGH reports it ahead of Hermiticity.
    let runtime = Runtime::new();
    assert_device_refuses_nonfinite_input_like_the_host::<f32>(&runtime);
    assert_device_refuses_nonfinite_input_like_the_host::<f64>(&runtime);
    assert_device_refuses_nonfinite_input_like_the_host::<num_complex::Complex32>(&runtime);
    assert_device_refuses_nonfinite_input_like_the_host::<Complex64>(&runtime);
}
