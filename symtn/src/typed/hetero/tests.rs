use super::*;
use crate::sector::{U1FusionRule, U1Irrep};

fn hx() -> HeteroEngine {
    HeteroEngine::new(CpuEngine::serial(), [], Work::Factor(FactorKind::Svd)).unwrap()
}

/// Three coupled sectors of distinct sizes: 9, 1 and 4 elements in block
/// (sector id) order.
fn fixture(engine: &mut CpuEngine) -> TensorMap<U1FusionRule, f64> {
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    TensorMap::rand_with_seed(engine, &runtime, [&leg], [&leg], 7).unwrap()
}

fn bits(engine: &mut CpuEngine, tensor: &TensorMap<U1FusionRule, f64>) -> Vec<u64> {
    let dense = tensor.materialize(engine).unwrap();
    dense
        .dense_data()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn a_host_round_trip_through_mixed_is_bitwise_exact() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fixture(cpu);
    for source in [tensor.clone(), tensor.adjoint(cpu).unwrap()] {
        let mixed = source.place(&mut hx.by(|_| Device::Host)).unwrap();
        assert_eq!(mixed.placement(), Placement::Mixed);
        assert!(mixed
            .residency()
            .devices()
            .all(|device| device == Device::Host));
        let back = mixed.place(cpu).unwrap();
        assert_eq!(bits(cpu, &back), bits(cpu, &source));
    }
}

#[test]
fn a_rule_naming_an_ordinal_without_an_engine_is_refused() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fixture(cpu);
    assert!(matches!(
        tensor.place(&mut hx.by(|_| Device::Cuda(0))),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn a_stack_has_no_mixed_placement() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fixture(cpu);
    let stack = StackedTensorMap::pack(&[&tensor, &tensor]).unwrap();
    assert!(matches!(
        stack.place(&mut hx.by(|_| Device::Host)),
        Err(Error::UnsupportedOnDevice(_))
    ));
}

#[test]
fn a_residency_compacts_each_device_part_in_block_order() {
    let cpu = &mut CpuEngine::serial();
    let tensor = fixture(cpu);
    let space = tensor.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    let lens: Vec<usize> = regions.iter().map(|region| region.range().len()).collect();
    assert_eq!(lens, [9, 1, 4]);
    let devices = [Device::Host, Device::Cuda(0), Device::Host];
    let residency = Residency::new(
        Arc::clone(space.structure()),
        space.nout(),
        &regions,
        &devices,
    );
    assert_eq!(
        &*residency.region,
        [(Device::Host, 0), (Device::Cuda(0), 0), (Device::Host, 9)]
    );
    assert_eq!(residency.part_len(Device::Host), 13);
    assert_eq!(residency.part_len(Device::Cuda(0)), 1);
    assert_eq!(residency.part_len(Device::Cuda(1)), 0);
}

#[test]
fn a_host_operation_on_the_hetero_engine_runs_on_its_cpu_engine() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fixture(cpu);
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[0],
        domain: &[1],
    };
    let expected = tensor.contract(cpu, &tensor, &spec).unwrap();
    let actual = tensor.contract(&mut hx, &tensor, &spec).unwrap();
    assert_eq!(bits(cpu, &actual), bits(cpu, &expected));
}

#[test]
fn a_rule_sees_each_block_as_blocks_reports_it_also_through_a_lazy_adjoint() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let runtime = Runtime::new();
    let rows = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 2), (U1Irrep::new(1).unwrap(), 3)],
    )
    .unwrap();
    let cols = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [(U1Irrep::new(0).unwrap(), 5), (U1Irrep::new(1).unwrap(), 1)],
    )
    .unwrap();
    let tensor =
        TensorMap::<U1FusionRule, f64>::rand_with_seed(cpu, &runtime, [&rows], [&cols], 1).unwrap();
    for source in [tensor.clone(), tensor.adjoint(cpu).unwrap()] {
        let expected: Vec<_> = source
            .blocks()
            .unwrap()
            .enumerate()
            .map(|(index, (_, block))| (index, block.rows(), block.cols()))
            .collect();
        let seen = std::cell::RefCell::new(Vec::new());
        source
            .place(&mut hx.by(|block: BlockShape| {
                seen.borrow_mut()
                    .push((block.index, block.rows, block.cols));
                Device::Host
            }))
            .unwrap();
        assert_eq!(seen.into_inner(), expected);
    }
}
