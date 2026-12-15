use super::*;
use crate::sector::{U1FusionRule, U1Irrep};

fn hx() -> HeteroEngine {
    HeteroEngine::new(CpuEngine::serial(), []).unwrap()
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

/// The values of a Mixed tensor, gathered on the Host.
fn mixed_bits(tensor: TensorMap<U1FusionRule, f64, Mixed<f64>>) -> Vec<u64> {
    let cpu = &mut CpuEngine::serial();
    let host = tensor.place(cpu).unwrap();
    bits(cpu, &host)
}

/// The elementwise family on an all-Host Mixed payload equals the Host
/// operation: bit for bit for the maps, within a few ulps for the
/// reductions, whose per-block sums the Host reduction groups differently.
#[test]
fn the_elementwise_family_on_a_host_part_equals_the_host_operation() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let x = fixture(cpu);
    let transposed = x.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    let y = x.axpby(cpu, -0.5, &transposed, 0.25).unwrap();
    let on_host = |t: &TensorMap<U1FusionRule, f64>, hx: &mut HeteroEngine| {
        t.place(&mut hx.by(|_| Device::Host)).unwrap()
    };
    let (mx, my) = (on_host(&x, &mut hx), on_host(&y, &mut hx));

    let expected = x.scale(cpu, 3.0).unwrap();
    assert_eq!(
        mixed_bits(mx.scale(&mut hx, 3.0).unwrap()),
        bits(cpu, &expected)
    );
    let expected = x.axpby(cpu, 2.0, &y, -1.5).unwrap();
    assert_eq!(
        mixed_bits(mx.axpby(&mut hx, 2.0, &my, -1.5).unwrap()),
        bits(cpu, &expected)
    );
    let expected = x.zeros_like(cpu).unwrap();
    assert_eq!(
        mixed_bits(mx.zeros_like(&mut hx).unwrap()),
        bits(cpu, &expected)
    );

    // Fresh, unshared destinations: `scale(1)` copies exactly.
    let mut destination = on_host(&y, &mut hx);
    mx.axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    let mut expected = y.scale(cpu, 1.0).unwrap();
    x.axpby_into(cpu, Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    assert_eq!(mixed_bits(destination), bits(cpu, &expected));

    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
    close(mx.inner(&mut hx, &my).unwrap(), x.inner(cpu, &y).unwrap());
    close(mx.norm(&mut hx, 2.0).unwrap(), x.norm(cpu, 2.0).unwrap());
}

#[test]
fn kernels_a_mixed_payload_lacks_are_refused() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let x = fixture(cpu);
    let mx = x.place(&mut hx.by(|_| Device::Host)).unwrap();
    // As on CUDA, `inner` has no lazy-adjoint kernel.
    let square = mx.adjoint(&mut hx).unwrap();
    assert!(matches!(
        mx.inner(&mut hx, &square),
        Err(Error::UnsupportedOnDevice(_))
    ));
    // Only `p = 2` exists, as on CUDA.
    assert!(matches!(
        mx.norm(&mut hx, 1.0),
        Err(Error::UnsupportedOnDevice(_))
    ));
}

/// A part's second operand read from two buffers (its own blocks and the
/// blocks staged to it, interleaved) gives the Host kernels the values the
/// operand held whole in the part's order gives them, bit for bit.
#[test]
fn a_host_part_reading_staged_blocks_equals_reading_its_operand_whole() {
    use super::stage::{BlockRead, Piece, Read};
    let cpu = &mut CpuEngine::serial();
    // Part blocks of 9, 1, 4 and 2 elements; blocks 0 and 2 are resident
    // (at 0 and 9 of their own part), blocks 1 and 3 staged (at 0 and 1).
    let lens = [9, 1, 4, 2];
    let x: Vec<f64> = (0..16).map(|i| i as f64 * 0.75 - 4.0).collect();
    let whole: Vec<f64> = (0..16).map(|i| (i * i) as f64 * 0.125 - 1.0).collect();
    let starts = [0, 9, 10, 14];
    let resident: Vec<f64> = [0, 2]
        .iter()
        .flat_map(|&b| whole[starts[b]..starts[b] + lens[b]].iter().copied())
        .collect();
    let staged: Vec<f64> = [1, 3]
        .iter()
        .flat_map(|&b| whole[starts[b]..starts[b] + lens[b]].iter().copied())
        .collect();
    let block = |block, piece, from| BlockRead {
        block,
        piece,
        from,
        at: starts[block],
        len: lens[block],
    };
    let read = Read {
        pieces: smallvec::smallvec![resident.as_slice(), staged.as_slice()],
        kinds: smallvec::smallvec![Piece::Resident, Piece::Download(0)],
        starts: SmallVec::new(),
        blocks: vec![
            block(0, 0, 0),
            block(1, 1, 0),
            block(2, 0, 9),
            block(3, 1, 1),
        ],
    };
    assert!(read.whole(16).is_none());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let expected =
        super::super::linear_ops::host_combine(cpu, &x, 2.0, Some((&whole, -1.5))).unwrap();
    let combined = elementwise::host_combine_read(cpu, &x, 2.0, Some((&read, -1.5))).unwrap();
    assert_eq!(bits(&combined), bits(&expected));

    let mut expected = x.clone();
    super::super::linear_ops::axpby_slice(
        &mut expected,
        &whole,
        2.0,
        0.5,
        symtn_operations::host_pool::Exec::serial(),
    )
    .unwrap();
    let mut destination = x.clone();
    elementwise::host_axpby_read_into(cpu, &read, &mut destination, 2.0, 0.5).unwrap();
    assert_eq!(bits(&destination), bits(&expected));
}

/// A re-placement reuses a part exactly when that device holds the same
/// blocks at the same offsets in both residencies: here device 0 keeps
/// block 0, while blocks 1 and 2 exchange the Host and device 1.
#[test]
fn a_re_placement_reuses_exactly_the_parts_whose_blocks_and_offsets_are_unchanged() {
    let cpu = &mut CpuEngine::serial();
    let tensor = fixture(cpu);
    let space = tensor.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    let residency = |devices: &[Device]| {
        Residency::new(
            Arc::clone(space.structure()),
            space.nout(),
            &regions,
            devices,
        )
    };
    let (g0, g1) = (Device::Cuda(0), Device::Cuda(1));
    let from = residency(&[g0, Device::Host, g1]);
    let to = residency(&[g0, g1, Device::Host]);
    let unchanged =
        |from: &Residency, to: &Residency, device| from.starts(device) == to.starts(device);
    assert!(unchanged(&from, &to, g0));
    assert!(!unchanged(&from, &to, Device::Host));
    assert!(!unchanged(&from, &to, g1));
    // Block 0 leaves device 0, which keeps block 2: block 2 moves to offset
    // 0 of a smaller part, so device 0's part is rebuilt.
    let from = residency(&[g0, Device::Host, g0]);
    let to = residency(&[Device::Host, Device::Host, g0]);
    assert!(!unchanged(&from, &to, g0));
}

/// Assembling a Mixed payload on a residency that keeps a part's blocks
/// and offsets shares that part's buffer with the source; the same blocks
/// placed from a whole payload are copied into a new buffer.
#[test]
fn assembling_an_unchanged_part_shares_the_source_buffer() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fixture(cpu);
    let mx = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let TypedData::Dense(stored) = mx.storage_body().data.as_ref() else {
        unreachable!()
    };
    let space = mx.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    let target = Arc::new(Residency::new(
        Arc::clone(space.structure()),
        space.nout(),
        &regions,
        &vec![Device::Host; regions.len()],
    ));
    let shared = assemble(
        &mut hx.engines(),
        &Source::mixed(stored),
        &regions,
        Arc::clone(&target),
    )
    .unwrap();
    assert!(Arc::ptr_eq(&shared.host, &stored.host));
    let copied = assemble(
        &mut hx.engines(),
        &Source::whole(Device::Host, Part::Host(stored.host.as_slice()), &regions),
        &regions,
        target,
    )
    .unwrap();
    assert!(!Arc::ptr_eq(&copied.host, &stored.host));
    assert_eq!(copied.host.as_slice(), stored.host.as_slice());
}

/// A destination that shares a part with another payload (as a
/// re-placement shares its unchanged parts with its source) is refused as
/// shared, and is left as it was.
#[test]
fn an_axpby_into_destination_sharing_a_part_is_refused_untouched() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let x = fixture(cpu);
    let mx = x.place(&mut hx.by(|_| Device::Host)).unwrap();
    let TypedData::Dense(stored) = mx.storage_body().data.as_ref() else {
        unreachable!()
    };
    let sharing = Mixed {
        host: Arc::clone(&stored.host),
        devices: SmallVec::new(),
        residency: Arc::clone(&stored.residency),
    };
    let mut destination = mx.with_mixed(sharing);
    let before = mixed_bits(mx.clone());
    assert_eq!(
        mx.axpby_into(&mut hx, Dest::scaled(&mut destination, 2.0, 0.5)),
        Err(Error::DestinationShared)
    );
    assert_eq!(mixed_bits(destination), before);
}

/// Each part's per-block products, summed in global block order, give the
/// serial Host reduction over the whole payload bit for bit, whichever part
/// holds each block: two parts holding alternating blocks.
///
/// Negative control (run once): summing the same products in part order
/// instead (`sum_in_block_order` without its sort) fails this assertion in
/// the last bit of the imaginary part.
#[test]
fn inner_partials_summed_in_block_order_equal_the_serial_host_reduction() {
    use super::stage::{BlockRead, Piece, Read};
    let cpu = &mut CpuEngine::serial();
    let x = fermionic::<num_complex::Complex64>(cpu);
    let y = x
        .scale(cpu, num_complex::Complex64::new(0.3, -1.1))
        .unwrap();
    let space = x.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    assert!(regions.len() >= 3);
    // Distinct weights per block, so a misattributed block changes the sum.
    let weight = |sector| {
        regions
            .iter()
            .position(|region| region.coupled() == sector)
            .map_or(0.0, |index| 1.0 + index as f64 * 0.5)
    };
    let weights: Vec<f64> = regions
        .iter()
        .map(|region| weight(region.coupled()))
        .collect();
    let (a, b) = (x.dense_data().unwrap(), y.dense_data().unwrap());
    let expected = super::super::numeric::coupled_region_inner::<_, _, Error>(
        space.structure(),
        space.nout(),
        a,
        b,
        |sector| Ok(weight(sector)),
    )
    .unwrap();

    let mut values = Vec::new();
    for part in 0..2 {
        let (mut lhs, mut rhs, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
        for (index, region) in regions.iter().enumerate().filter(|(i, _)| i % 2 == part) {
            blocks.push(BlockRead {
                block: index,
                piece: 0,
                from: lhs.len(),
                at: lhs.len(),
                len: region.range().len(),
            });
            lhs.extend_from_slice(&a[region.range()]);
            rhs.extend_from_slice(&b[region.range()]);
        }
        let read = Read {
            pieces: smallvec::smallvec![rhs.as_slice()],
            kinds: smallvec::smallvec![Piece::Resident],
            starts: SmallVec::new(),
            blocks,
        };
        values.extend(elementwise::host_block_inners(cpu, &lhs, &read, &weights).unwrap());
    }
    let total = elementwise::sum_in_block_order(values);
    assert_eq!(
        (total.re.to_bits(), total.im.to_bits()),
        (expected.re.to_bits(), expected.im.to_bits())
    );
}

/// `inner` of an all-Host Mixed payload under a non-Abelian rule (`dim(c)`
/// weights, no whole-buffer shortcut) equals the serial Host `inner` bit
/// for bit; on a team engine, a payload large enough to split across the
/// team gives the Host value within rounding, the same bits on every call.
#[test]
fn inner_of_a_host_part_equals_the_host_inner() {
    use crate::su2::{su2_irrep, su2_rule};
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let leg = |n| {
        GradedSpace::try_new(
            Arc::new(su2_rule()),
            [(su2_irrep(0), n), (su2_irrep(1), n), (su2_irrep(2), n)],
        )
        .unwrap()
    };
    let small = leg(2);
    let runtime = Runtime::new();
    let x =
        TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&small, &small], [&small], 3).unwrap();
    let y =
        TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&small, &small], [&small], 4).unwrap();
    let on_host = |t: &TensorMap<_, f64>, hx: &mut HeteroEngine| {
        t.place(&mut hx.by(|_| Device::Host)).unwrap()
    };
    let (mx, my) = (on_host(&x, &mut hx), on_host(&y, &mut hx));
    assert_eq!(
        mx.inner(&mut hx, &my).unwrap().to_bits(),
        x.inner(cpu, &y).unwrap().to_bits()
    );

    let large = leg(24);
    let x =
        TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&large, &large], [&large], 5).unwrap();
    let y =
        TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&large, &large], [&large], 6).unwrap();
    let pool = crate::typed::Pool::builder().threads(4).build().unwrap();
    let mut team = HeteroEngine::new(CpuEngine::new(pool), []).unwrap();
    let (mx, my) = (on_host(&x, &mut team), on_host(&y, &mut team));
    let first = mx.inner(&mut team, &my).unwrap();
    assert_eq!(mx.inner(&mut team, &my).unwrap().to_bits(), first.to_bits());
    let expected = x.inner(cpu, &y).unwrap();
    assert!((first - expected).abs() <= 1e-12 * expected.abs().max(1.0));
}

type FermionicRule =
    symtn_sectors::ProductFusionRule<crate::sector::FermionParityFusionRule, U1FusionRule>;

/// A fermionic fZ2 ⊠ U(1) tensor with several coupled sectors, whose twist
/// is not the identity on every block.
fn fermionic<D>(engine: &mut CpuEngine) -> TensorMap<FermionicRule, D>
where
    D: TensorScalar,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    use crate::sector::{FermionParityFusionRule, FermionParityIrrep, ProductSector};
    let rule = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            FermionParityFusionRule::new(),
            U1FusionRule,
        )
        .unwrap(),
    );
    let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
    let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
    let v =
        GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)]).unwrap();
    let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
    TensorMap::rand_with_seed(engine, &Runtime::new(), [&v, &w], [&v], 9).unwrap()
}

/// The twist body on two compacted parts (alternating blocks), reassembled,
/// equals the body on the whole payload, bit for bit.
#[test]
fn the_twist_body_on_two_part_subsets_reassembles_the_whole_payload() {
    let cpu = &mut CpuEngine::serial();
    let tensor = fermionic::<f64>(cpu);
    let space = tensor.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    assert!(regions.len() >= 3);
    let data = tensor.dense_data().unwrap().to_vec();
    let factor = |index: usize, _: &BlockKey| Some(index as f64 + 2.0);
    let mut whole = data.clone();
    super::super::block_layout::scale_blocks_impl(
        space,
        symtn_core::AllRegions,
        &mut whole,
        factor,
    )
    .unwrap();

    let mut reassembled = vec![0.0; data.len()];
    for part in 0..2 {
        let mut starts = vec![None; regions.len()];
        let mut buffer = Vec::new();
        for (index, region) in regions.iter().enumerate().filter(|(i, _)| i % 2 == part) {
            starts[index] = Some(buffer.len());
            buffer.extend_from_slice(&data[region.range()]);
        }
        let subset = symtn_core::PartRegions::new(&regions, &starts, buffer.len()).unwrap();
        super::super::block_layout::scale_blocks_impl(space, subset, &mut buffer, factor).unwrap();
        for (index, region) in regions.iter().enumerate() {
            if let Some(start) = starts[index] {
                reassembled[region.range()]
                    .copy_from_slice(&buffer[start..start + region.range().len()]);
            }
        }
    }
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&reassembled), bits(&whole));
}

#[test]
fn the_twist_of_a_host_part_equals_the_host_twist() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fermionic::<f64>(cpu);
    let expected = tensor
        .twist(cpu, &[0, 1], crate::typed::Direction::Forward)
        .unwrap();
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let twisted = mixed
        .twist(&mut hx, &[0, 1], crate::typed::Direction::Forward)
        .unwrap();
    assert_eq!(twisted.residency(), mixed.residency());
    let back = twisted.place(cpu).unwrap();
    let bits = |t: &TensorMap<_, f64>| {
        t.dense_data()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&back), bits(&expected));
    assert_ne!(bits(&expected), bits(&tensor));
}

/// The adjoint materialize body on two compacted parts (alternating
/// sectors of parent and adjoint alike), reassembled, equals the body on the
/// whole payload, bit for bit.
/// Real and complex: a complex payload also conjugates.
#[test]
fn the_adjoint_body_on_two_part_subsets_reassembles_the_whole_payload() {
    adjoint_body_reassembles::<f64>();
    adjoint_body_reassembles::<num_complex::Complex64>();
}

fn adjoint_body_reassembles<D>()
where
    D: TensorScalar + Bits,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D> + TypedAdjointSpace<FermionicRule>,
{
    let cpu = &mut CpuEngine::serial();
    let tensor = fermionic::<D>(cpu);
    let adjoint = tensor.adjoint(cpu).unwrap();
    let parent_space = tensor.logical_space().space();
    let adjoint_space = adjoint.logical_space().space();
    let parent_regions = sector_regions(parent_space.structure(), parent_space.nout()).unwrap();
    let adjoint_regions = sector_regions(adjoint_space.structure(), adjoint_space.nout()).unwrap();
    assert!(parent_regions.len() >= 3);
    let data = tensor.dense_data().unwrap().to_vec();
    let all = symtn_core::AllRegions;
    let whole =
        symtn_tensors::materialize_adjoint_data_dyn(parent_space, adjoint_space, &data, all, all)
            .unwrap();

    // Compacts the regions of `part` (alternating by index) of `payload`.
    let compact = |regions: &[CoupledSectorRegion], payload: &[D], part: usize| {
        let mut starts = vec![None; regions.len()];
        let mut buffer = Vec::new();
        for (index, region) in regions.iter().enumerate().filter(|(i, _)| i % 2 == part) {
            starts[index] = Some(buffer.len());
            buffer.extend_from_slice(&payload[region.range()]);
        }
        (starts, buffer)
    };
    let mut reassembled = vec![D::zero(); whole.len()];
    for part in 0..2 {
        let (parent_starts, buffer) = compact(&parent_regions, &data, part);
        let (adjoint_starts, _) = compact(&adjoint_regions, &whole, part);
        let parent =
            symtn_core::PartRegions::new(&parent_regions, &parent_starts, buffer.len()).unwrap();
        let adjoint =
            symtn_core::PartRegions::new(&adjoint_regions, &adjoint_starts, buffer.len()).unwrap();
        let output = symtn_tensors::materialize_adjoint_data_dyn(
            parent_space,
            adjoint_space,
            &buffer,
            parent,
            adjoint,
        )
        .unwrap();
        for (index, region) in adjoint_regions.iter().enumerate() {
            if let Some(start) = adjoint_starts[index] {
                reassembled[region.range()]
                    .copy_from_slice(&output[start..start + region.range().len()]);
            }
        }
    }
    let bits = |v: &[D]| v.iter().map(Bits::bits).collect::<Vec<_>>();
    assert_eq!(bits(&reassembled), bits(&whole));
}

/// A payload scalar's bits, for bitwise comparisons across scalar types.
trait Bits {
    fn bits(&self) -> (u64, u64);
}

impl Bits for f64 {
    fn bits(&self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}

impl Bits for num_complex::Complex64 {
    fn bits(&self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

#[test]
fn materialize_of_a_host_part_equals_the_host_materialize() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fermionic::<f64>(cpu);
    let bits = |t: &TensorMap<_, f64>| {
        t.dense_data()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    for source in [tensor.clone(), tensor.adjoint(cpu).unwrap()] {
        let expected = source.materialize(cpu).unwrap();
        let mixed = source.place(&mut hx.by(|_| Device::Host)).unwrap();
        let materialized = mixed.materialize(&mut hx).unwrap();
        assert_eq!(
            materialized.residency().devices().collect::<Vec<_>>(),
            mixed.residency().devices().collect::<Vec<_>>()
        );
        assert_eq!(bits(&materialized.place(cpu).unwrap()), bits(&expected));
    }
}

/// One Host factorization body on the regions of `plan` in `data`: its
/// factor buffers in plan order (left, then right, as far as it has them)
/// and its spectra per route.
type FactorBody<D> =
    fn(&mut CpuEngine, &Runtime, &[D], &CompactFactorPlan) -> (Vec<Vec<D>>, Vec<SectorSpectrum>);

use symtn_matrixalgebra::seam::{ExecutorLease, FactorFamily};
use symtn_matrixalgebra::SectorSpectrum;

fn qr_body<D: FactorizationScalar>(
    cpu: &mut CpuEngine,
    runtime: &Runtime,
    data: &[D],
    plan: &CompactFactorPlan,
) -> (Vec<Vec<D>>, Vec<SectorSpectrum>) {
    let (q, r) = super::super::factorize::RuntimeDense(runtime)
        .run(|dense| symtn_matrixalgebra::seam::qr_compact_regions(cpu, dense, data, plan))
        .unwrap();
    (vec![q, r], Vec::new())
}

fn svd_body<D: FactorizationScalar>(
    cpu: &mut CpuEngine,
    runtime: &Runtime,
    data: &[D],
    plan: &CompactFactorPlan,
) -> (Vec<Vec<D>>, Vec<SectorSpectrum>) {
    let (u, vh, spectra) = super::super::factorize::RuntimeDense(runtime)
        .run(|dense| symtn_matrixalgebra::seam::svd_compact_regions(cpu, dense, data, plan))
        .unwrap();
    (vec![u, vh], spectra)
}

fn eigh_body<D: FactorizationScalar>(
    cpu: &mut CpuEngine,
    runtime: &Runtime,
    data: &[D],
    plan: &CompactFactorPlan,
) -> (Vec<Vec<D>>, Vec<SectorSpectrum>) {
    let (v, spectra) = super::super::factorize::RuntimeDense(runtime)
        .run(|dense| symtn_matrixalgebra::seam::eigh_full_regions(cpu, dense, data, plan))
        .unwrap();
    (vec![v], spectra)
}

/// A factorization's Host body on two compacted parts (alternating input
/// blocks), each on its part of the plan with its factors on the sector map,
/// reassembled, equals the body on the whole payload, bit for bit.
fn factor_body_reassembles<D>(tensor: &TensorMap<FermionicRule, D>, body: FactorBody<D>)
where
    D: CudaPayload + FactorizationScalar + Bits,
{
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let space = tensor.logical_space();
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<
        <FermionicRule as TypedSectorAdmission>::Mode,
        FermionicRule,
    >(space)
    .unwrap();
    let regions = plan.source_regions();
    assert!(regions.len() >= 3);
    let data = tensor.dense_data().unwrap();
    let (whole, whole_spectra) = body(cpu, &runtime, data, &plan);

    let devices: Vec<Device> = (0..regions.len())
        .map(|index| [Device::Host, Device::Cuda(0)][index % 2])
        .collect();
    let space = space.space();
    let from = Residency::new(
        Arc::clone(space.structure()),
        space.nout(),
        regions,
        &devices,
    );
    let factor = |layout: BoundDynamicFusionMapSpace<FermionicRule>,
                  factor_regions: &[CoupledSectorRegion]| {
        let layout = layout.space();
        from.by_sector(
            regions,
            Arc::clone(layout.structure()),
            layout.nout(),
            factor_regions,
        )
        .unwrap()
    };
    let left = factor(
        plan.left_space(tensor.logical_space()).unwrap(),
        plan.left_regions(),
    );
    let right = factor(
        plan.right_space(tensor.logical_space()).unwrap(),
        plan.right_regions(),
    );
    let outputs: [(&Residency, &[CoupledSectorRegion]); 2] =
        [(&left, plan.left_regions()), (&right, plan.right_regions())];
    let mut reassembled: Vec<Vec<D>> = whole.iter().map(|w| vec![D::zero(); w.len()]).collect();
    for device in [Device::Host, Device::Cuda(0)] {
        let part = super::factor::part_plan(&plan, device, &from, outputs).unwrap();
        // A part's plan holds regions only.
        assert!(part.left_space(tensor.logical_space()).is_err());
        let compacted: Vec<D> = regions
            .iter()
            .zip(&devices)
            .filter(|(_, d)| **d == device)
            .flat_map(|(region, _)| data[region.range()].iter().copied())
            .collect();
        let (factors, spectra) = body(cpu, &runtime, &compacted, &part);
        for (local, entry) in spectra.iter().enumerate() {
            let whole = &whole_spectra[part.global_region(local)];
            assert_eq!(entry.sector, whole.sector);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&entry.values), bits(&whole.values));
        }
        for ((output, (residency, factor_regions)), whole) in
            factors.iter().zip(outputs).zip(&mut reassembled)
        {
            assert_eq!(output.len(), residency.part_len(device));
            for (index, region) in factor_regions.iter().enumerate() {
                if let Some(start) = residency.starts(device)[index] {
                    whole[region.range()]
                        .copy_from_slice(&output[start..start + region.range().len()]);
                }
            }
        }
    }
    let bits = |v: &[D]| v.iter().map(Bits::bits).collect::<Vec<_>>();
    for (reassembled, whole) in reassembled.iter().zip(&whole) {
        assert_eq!(bits(reassembled), bits(whole));
    }
}

#[test]
fn the_qr_body_on_two_part_subsets_reassembles_the_whole_payload() {
    let cpu = &mut CpuEngine::serial();
    factor_body_reassembles(&fermionic::<f64>(cpu), qr_body);
    factor_body_reassembles(&fermionic::<num_complex::Complex64>(cpu), qr_body);
}

#[test]
fn the_svd_body_on_two_part_subsets_reassembles_the_whole_payload() {
    let cpu = &mut CpuEngine::serial();
    factor_body_reassembles(&fermionic::<f64>(cpu), svd_body);
    factor_body_reassembles(&fermionic::<num_complex::Complex64>(cpu), svd_body);
}

/// A fermionic endomorphism `V ⊗ W ← V ⊗ W`, so it and its adjoint share a
/// space.
fn fermionic_square<D>(
    engine: &mut CpuEngine,
    runtime: &Runtime,
    seed: u64,
) -> TensorMap<FermionicRule, D>
where
    D: TensorScalar,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    use crate::sector::{FermionParityFusionRule, FermionParityIrrep, ProductSector};
    let rule = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            FermionParityFusionRule::new(),
            U1FusionRule,
        )
        .unwrap(),
    );
    let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
    let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
    let v =
        GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)]).unwrap();
    let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
    TensorMap::rand_with_seed(engine, runtime, [&v, &w], [&v, &w], seed).unwrap()
}

/// One lazy-adjoint operand of `axpby` (either side) and of `axpby_into`
/// on an all-Host Mixed payload equals the Host operation bit for bit, real
/// and complex.
#[test]
fn a_lazy_adjoint_operand_on_a_host_part_equals_the_host_operation() {
    lazy_operand_matches_host::<f64>();
    lazy_operand_matches_host::<num_complex::Complex64>();
}

fn lazy_operand_matches_host<D>()
where
    D: CudaPayload + TensorScalar + Bits,
    <FermionicRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<FermionicRule, D>
        + TypedAdjointSpace<FermionicRule>
        + crate::typed::cuda_storage::CudaAdmission<FermionicRule>,
{
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let mut hx = hx();
    let (a, b) = (
        fermionic_square::<D>(cpu, &runtime, 21),
        fermionic_square::<D>(cpu, &runtime, 22),
    );
    let (ma, mb) = (
        a.place(&mut hx.by(|_| Device::Host)).unwrap(),
        b.place(&mut hx.by(|_| Device::Host)).unwrap(),
    );
    let (alpha, beta) = (D::from_real(2.0), D::from_real(-0.75));
    let bits = |t: &TensorMap<FermionicRule, D>| {
        t.materialize(&mut CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .map(Bits::bits)
            .collect::<Vec<_>>()
    };
    let back =
        |t: TensorMap<FermionicRule, D, Mixed<D>>| t.place(&mut CpuEngine::serial()).unwrap();

    let (lazy_b, lazy_mb) = (b.adjoint(cpu).unwrap(), mb.adjoint(&mut hx).unwrap());
    let expected = a.axpby(cpu, alpha, &lazy_b, beta).unwrap();
    let sum = ma.axpby(&mut hx, alpha, &lazy_mb, beta).unwrap();
    assert_eq!(sum.residency(), ma.residency());
    assert_eq!(bits(&back(sum)), bits(&expected));

    let (lazy_a, lazy_ma) = (a.adjoint(cpu).unwrap(), ma.adjoint(&mut hx).unwrap());
    let expected = lazy_a.axpby(cpu, alpha, &b, beta).unwrap();
    let sum = lazy_ma.axpby(&mut hx, alpha, &mb, beta).unwrap();
    assert_eq!(bits(&back(sum)), bits(&expected));

    let mut expected = b.scale(cpu, D::from_real(1.0)).unwrap();
    lazy_a
        .axpby_into(cpu, Dest::scaled(&mut expected, alpha, beta))
        .unwrap();
    let mut destination = mb.scale(&mut hx, D::from_real(1.0)).unwrap();
    lazy_ma
        .axpby_into(&mut hx, Dest::scaled(&mut destination, alpha, beta))
        .unwrap();
    assert_eq!(bits(&back(destination)), bits(&expected));
}

/// The oriented Host kernels on two parts (alternating blocks), each
/// reading the lazy adjoint's parent blocks from two buffers (the even
/// parent blocks in one, the odd in another), reassembled, equal the
/// kernels on the whole payload bit for bit.
#[test]
fn the_oriented_kernels_on_part_pieces_reassemble_the_whole_payload() {
    use symtn_core::{AllRegions, PartRegions};
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let (a, b) = (
        fermionic_square::<num_complex::Complex64>(cpu, &runtime, 23),
        fermionic_square::<num_complex::Complex64>(cpu, &runtime, 24),
    );
    let lazy = b.adjoint(cpu).unwrap();
    let TypedTensorRepr::Adjoint(view) = &lazy.repr else {
        unreachable!()
    };
    let logical = a.logical_space().space();
    let parent = view.adjoint.parent().space();
    let logical_regions = sector_regions(logical.structure(), logical.nout()).unwrap();
    let parent_regions = sector_regions(parent.structure(), parent.nout()).unwrap();
    assert!(logical_regions.len() >= 3);
    let (x, y) = (a.dense_data().unwrap(), view.parent_data());
    let (alpha, beta) = (
        num_complex::Complex64::new(2.0, 0.5),
        num_complex::Complex64::new(-0.75, 1.0),
    );
    let direct = symtn_tensors::FusionOperand::direct(logical);
    let adjoint = view.adjoint.operand();
    let whole = symtn_tensors::oriented_fusion_add_owned(
        logical.structure(),
        AllRegions,
        direct,
        &[(x, AllRegions)],
        adjoint,
        &[(y, AllRegions)],
        alpha,
        beta,
    )
    .unwrap();
    let mut whole_into = x.to_vec();
    symtn_tensors::oriented_fusion_axpby_into(
        symtn_operations::host_pool::Exec::serial(),
        logical.structure(),
        AllRegions,
        &mut whole_into,
        adjoint,
        &[(y, AllRegions)],
        alpha,
        beta,
    )
    .unwrap();

    // Compacts the regions `keep` selects of `data`.
    let compact = |regions: &[CoupledSectorRegion],
                   data: &[num_complex::Complex64],
                   keep: &dyn Fn(usize) -> bool| {
        let mut starts = vec![None; regions.len()];
        let mut buffer = Vec::new();
        for (index, region) in regions.iter().enumerate().filter(|(i, _)| keep(*i)) {
            starts[index] = Some(buffer.len());
            buffer.extend_from_slice(&data[region.range()]);
        }
        (starts, buffer)
    };
    let (mut sum, mut into) = (
        vec![num_complex::Complex64::new(0.0, 0.0); whole.len()],
        vec![num_complex::Complex64::new(0.0, 0.0); whole.len()],
    );
    for part in 0..2 {
        let held = |index: usize| index % 2 == part;
        let (out_starts, x_part) = compact(&logical_regions, x, &held);
        let out = PartRegions::new(&logical_regions, &out_starts, x_part.len()).unwrap();
        // The parent blocks of this part, split by parity of their own
        // index into two buffers; each buffer holds only this part's ones.
        let sector_held = |index: usize| {
            let coupled = parent_regions[index].coupled();
            let logical = logical_regions
                .binary_search_by_key(&coupled, CoupledSectorRegion::coupled)
                .unwrap();
            held(logical)
        };
        let pieces: Vec<_> = (0..2)
            .map(|parity| compact(&parent_regions, y, &|i| sector_held(i) && i % 2 == parity))
            .collect();
        let y_pieces: Vec<_> = pieces
            .iter()
            .map(|(starts, buffer)| {
                (
                    buffer.as_slice(),
                    PartRegions::new(&parent_regions, starts, buffer.len()).unwrap(),
                )
            })
            .collect();
        let x_pieces = [(x_part.as_slice(), out)];
        let part_sum = symtn_tensors::oriented_fusion_add_owned(
            logical.structure(),
            out,
            direct,
            &x_pieces,
            adjoint,
            &y_pieces,
            alpha,
            beta,
        )
        .unwrap();
        let mut part_into = x_part.clone();
        symtn_tensors::oriented_fusion_axpby_into(
            symtn_operations::host_pool::Exec::serial(),
            logical.structure(),
            out,
            &mut part_into,
            adjoint,
            &y_pieces,
            alpha,
            beta,
        )
        .unwrap();
        for (index, region) in logical_regions.iter().enumerate() {
            if let Some(start) = out_starts[index] {
                let n = region.range().len();
                sum[region.range()].copy_from_slice(&part_sum[start..start + n]);
                into[region.range()].copy_from_slice(&part_into[start..start + n]);
            }
        }
    }
    let bits = |v: &[num_complex::Complex64]| v.iter().map(Bits::bits).collect::<Vec<_>>();
    assert_eq!(bits(&sum), bits(&whole));
    assert_eq!(bits(&into), bits(&whole_into));
}

/// A Hermitian fermionic endomorphism `a + a†` with several coupled sectors.
macro_rules! hermitian {
    ($cpu:expr, $scalar:ty) => {{
        use crate::sector::{FermionParityFusionRule, FermionParityIrrep, ProductSector};
        let rule = Arc::new(
            symtn_sectors::ProductFusionRule::<_, _>::try_new(
                FermionParityFusionRule::new(),
                U1FusionRule,
            )
            .unwrap(),
        );
        let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
        let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
        let v = GradedSpace::try_new(Arc::clone(&rule), [(even(0), 2), (odd(1), 2), (odd(-1), 1)])
            .unwrap();
        let w = GradedSpace::try_new(rule, [(even(0), 1), (odd(1), 3), (even(1), 2)]).unwrap();
        let a = TensorMap::<FermionicRule, $scalar>::rand_with_seed(
            $cpu,
            &Runtime::new(),
            [&v, &w],
            [&v, &w],
            5,
        )
        .unwrap();
        let adjoint = a.adjoint($cpu).unwrap().materialize($cpu).unwrap();
        let one = <$scalar>::from(1.0);
        a.axpby($cpu, one, &adjoint, one).unwrap()
    }};
}

#[test]
fn the_eigh_body_on_two_part_subsets_reassembles_the_whole_payload() {
    let cpu = &mut CpuEngine::serial();
    factor_body_reassembles(&hermitian!(cpu, f64), eigh_body);
    factor_body_reassembles(&hermitian!(cpu, num_complex::Complex64), eigh_body);
}

/// A factorization of an all-Host Mixed payload equals the Host
/// factorization bit for bit, and each factor's block `c` lives with the
/// input's block `c`.
#[test]
fn qr_of_a_host_part_equals_the_host_qr() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fermionic::<f64>(cpu);
    let expected = tensor.qr_compact(cpu, &[0, 1], &[2]).unwrap();
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let Qr { q, r } = mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
    for (factor, expected) in [(q, expected.q), (r, expected.r)] {
        assert!(factor.residency().devices().all(|d| d == Device::Host));
        let back = factor.place(cpu).unwrap();
        assert_eq!(
            back.logical_space().space(),
            expected.logical_space().space()
        );
        let bits = |t: &TensorMap<_, f64>| {
            t.dense_data()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&back), bits(&expected));
    }
}

/// Compact SVD and EIGH of an all-Host Mixed payload equal the Host
/// factorizations: `u`, `vh` and `v` bit for bit, and the bond factor holds
/// the Host spectrum on its diagonal, dense, as on CUDA.
#[test]
fn svd_and_eigh_of_a_host_part_equal_the_host_factorizations() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let bits = |t: &TensorMap<FermionicRule, f64>| {
        t.materialize(&mut CpuEngine::serial())
            .unwrap()
            .dense_data()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let on_host = |t: TensorMap<FermionicRule, f64, Mixed<f64>>| {
        assert!(t.residency().devices().all(|d| d == Device::Host));
        t.place(&mut CpuEngine::serial()).unwrap()
    };

    let tensor = fermionic::<f64>(cpu);
    let expected = tensor.svd_compact(cpu, &[0, 1], &[2]).unwrap();
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let Svd { u, s, vh } = mixed.svd_compact(&mut hx, &[0, 1], &[2]).unwrap();
    assert_eq!(bits(&on_host(u)), bits(&expected.u));
    assert_eq!(bits(&on_host(s)), bits(&expected.s));
    assert_eq!(bits(&on_host(vh)), bits(&expected.vh));

    let tensor = hermitian!(cpu, f64);
    let expected = tensor
        .eigh_full(cpu, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let Eigh { d, v } = mixed
        .eigh_full(&mut hx, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    assert_eq!(bits(&on_host(d)), bits(&expected.d));
    assert_eq!(bits(&on_host(v)), bits(&expected.v));
}

/// Six U(1) sectors of an endomorphism, every block 2 x 2: Hermitian except
/// block 2, and with a NaN in block 5.
fn eigh_ranking_payload(cpu: &mut CpuEngine) -> (TensorMap<U1FusionRule, f64>, Vec<f64>) {
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        (-2..4).map(|q| (U1Irrep::new(q).unwrap(), 2)),
    )
    .unwrap();
    let a = TensorMap::<U1FusionRule, f64>::rand_with_seed(cpu, &Runtime::new(), [&leg], [&leg], 3)
        .unwrap();
    let transposed = a.adjoint(cpu).unwrap().materialize(cpu).unwrap();
    let h = a.axpby(cpu, 1.0, &transposed, 1.0).unwrap();
    let space = h.logical_space().space();
    let regions = sector_regions(space.structure(), space.nout()).unwrap();
    assert_eq!(regions.len(), 6);
    let mut data = h.dense_data().unwrap().to_vec();
    data[regions[2].range().start + 1] += 1.0;
    data[regions[5].range().start] = f64::NAN;
    (h, data)
}

/// The parts of an EIGH rank their faults as the single-device op orders
/// its checks: one part failing the Hermitian check at block 2 and the
/// other the finite-input scan at block 5 give the finite-input error, the
/// error of the whole payload. Two Host engines stand in for the Host and
/// the device part: a part's fault comes from its own Host body on its own
/// blocks.
#[test]
fn the_eigh_parts_rank_a_finite_input_fault_before_an_earlier_hermitian_fault() {
    let cpu = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let (h, data) = eigh_ranking_payload(cpu);
    let expected: Error =
        symtn_matrixalgebra::seam::require_finite_factor_input(&data, FactorFamily::Eigh)
            .unwrap_err()
            .into();
    let space = h.logical_space();
    let plan = symtn_matrixalgebra::seam::compact_factor_routes::<
        <U1FusionRule as TypedSectorAdmission>::Mode,
        U1FusionRule,
    >(space)
    .unwrap();
    let regions = plan.source_regions();
    let stand_in = Device::Cuda(0);
    // The stand-in holds the lower blocks, so a ranking by block alone
    // would pick its Hermitian fault.
    let devices = [
        stand_in,
        stand_in,
        stand_in,
        Device::Host,
        Device::Host,
        Device::Host,
    ];
    let structure = |space: &BoundDynamicFusionMapSpace<U1FusionRule>| {
        (Arc::clone(space.space().structure()), space.space().nout())
    };
    let (input_structure, nout) = structure(space);
    let from = Residency::new(input_structure, nout, regions, &devices);
    let mapped = |space: &BoundDynamicFusionMapSpace<U1FusionRule>,
                  factor_regions: &[CoupledSectorRegion]| {
        let (structure, nout) = structure(space);
        from.by_sector(regions, structure, nout, factor_regions)
            .unwrap()
    };
    let left = mapped(&plan.left_space(space).unwrap(), plan.left_regions());
    let right = mapped(&plan.right_space(space).unwrap(), plan.right_regions());
    let bond_space = plan
        .bond_space::<<U1FusionRule as TypedSectorAdmission>::Mode, U1FusionRule>(space)
        .unwrap();
    let bond_regions = sector_regions(bond_space.space().structure(), 1).unwrap();
    let bond = mapped(&bond_space, &bond_regions);
    let parts = [Device::Host, stand_in]
        .into_iter()
        .map(|device| {
            let part = super::factor::part_plan(
                &plan,
                device,
                &from,
                [(&left, plan.left_regions()), (&right, plan.right_regions())],
            )
            .unwrap();
            let compacted: Vec<f64> = regions
                .iter()
                .zip(&devices)
                .filter(|(_, d)| **d == device)
                .flat_map(|(region, _)| data[region.range()].iter().copied())
                .collect();
            let middle = super::factor::rebased(&bond, &bond_regions, device);
            (device, (compacted, part, middle, bond.part_len(device)))
        })
        .collect();
    let (mut local, mut spawned) = (CpuEngine::serial(), CpuEngine::serial());
    let error = run_stage(
        StageEngines::Split {
            local: (Device::Host, &mut local),
            others: vec![(stand_in, &mut spawned)],
        },
        parts,
        |label, (data, plan, middle, middle_len), engine| {
            super::factor::host_eigh_part(
                engine,
                &runtime,
                &data,
                &plan,
                &middle,
                middle_len,
                HermitianTol::DEFAULT,
                elementwise::first_block(&from, label),
            )
        },
    )
    .unwrap_err();
    assert_eq!(error, expected);
}

/// A valid moved leg-role split needs a permute, which Mixed does not
/// have; malformed leg roles are the permute's own error, as on the Host.
#[test]
fn a_mixed_factorization_refuses_moved_leg_roles_after_validating_them() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let tensor = fermionic::<f64>(cpu);
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    assert!(matches!(
        mixed.qr_compact(&mut hx, &[0], &[1, 2]),
        Err(Error::UnsupportedOnDevice(_))
    ));
    let malformed = tensor.qr_compact(cpu, &[0, 0], &[2]).unwrap_err();
    assert!(matches!(malformed, Error::Operation(_)));
    assert_eq!(
        mixed.qr_compact(&mut hx, &[0, 0], &[2]).unwrap_err(),
        malformed
    );
}

/// A checked Generic rule (SU(2), several fusion trees per coupled sector)
/// factors on Mixed through the plan path, as on CUDA, and equals the Host
/// factorization, which publishes through the checked matricization path.
#[test]
fn qr_of_a_checked_generic_host_part_equals_the_host_qr() {
    use crate::su2::{su2_irrep, su2_rule};
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let v = GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(su2_irrep(0), 1), (su2_irrep(1), 2), (su2_irrep(2), 1)],
    )
    .unwrap();
    let tensor =
        TensorMap::<_, f64>::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v], 11).unwrap();
    let expected = tensor.qr_compact(cpu, &[0, 1], &[2]).unwrap();
    let mixed = tensor.place(&mut hx.by(|_| Device::Host)).unwrap();
    let Qr { q, r } = mixed.qr_compact(&mut hx, &[0, 1], &[2]).unwrap();
    for (factor, expected) in [(q, expected.q), (r, expected.r)] {
        let back = factor.place(cpu).unwrap();
        assert_eq!(
            back.logical_space().space(),
            expected.logical_space().space()
        );
        let bits = |t: &TensorMap<_, f64>| {
            t.dense_data()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&back), bits(&expected));
    }
}

/// A rank-(2, 1) U(1) tensor with a dual leg, so a permute moves blocks
/// between coupled sectors.
fn rank3(engine: &mut CpuEngine) -> TensorMap<U1FusionRule, f64> {
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 2),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let dual = leg.dual().unwrap();
    TensorMap::rand_with_seed(engine, &runtime, [&leg, &dual], [&leg], 11).unwrap()
}

/// The transforms of an all-Host Mixed payload, owned, lazy-adjoint and
/// `_into`, equal the Host transforms bit for bit and keep every block on
/// the Host.
#[test]
fn transforms_of_a_host_part() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let x = rank3(cpu);
    let mx = x.place(&mut hx.by(|_| Device::Host)).unwrap();
    let all_host = |t: &TensorMap<U1FusionRule, f64, Mixed<f64>>| {
        assert!(t.residency().devices().all(|d| d == Device::Host));
    };
    let check = |mixed: TensorMap<U1FusionRule, f64, Mixed<f64>>,
                 host: TensorMap<U1FusionRule, f64>| {
        all_host(&mixed);
        let cpu = &mut CpuEngine::serial();
        assert_eq!(mixed_bits(mixed), bits(cpu, &host));
    };
    check(
        mx.permute(&mut hx, &[2, 0], &[1]).unwrap(),
        x.permute(cpu, &[2, 0], &[1]).unwrap(),
    );
    check(
        mx.braid(&mut hx, &[1], &[0, 2], &[0, 1, 2]).unwrap(),
        x.braid(cpu, &[1], &[0, 2], &[0, 1, 2]).unwrap(),
    );
    check(
        mx.repartition(&mut hx, 1).unwrap(),
        x.repartition(cpu, 1).unwrap(),
    );
    check(
        mx.transpose(&mut hx, &[2], &[1, 0]).unwrap(),
        x.transpose(cpu, &[2], &[1, 0]).unwrap(),
    );
    let (ma, a) = (mx.adjoint(&mut hx).unwrap(), x.adjoint(cpu).unwrap());
    check(
        ma.permute(&mut hx, &[1, 0], &[2]).unwrap(),
        a.permute(cpu, &[1, 0], &[2]).unwrap(),
    );

    let host_destination = x.permute(cpu, &[2, 0], &[1]).unwrap();
    let mut expected = host_destination.scale(cpu, 1.0).unwrap();
    x.permute_into(cpu, &[2, 0], &[1], Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    let mut destination = host_destination
        .place(&mut hx.by(|_| Device::Host))
        .unwrap();
    mx.permute_into(
        &mut hx,
        &[2, 0],
        &[1],
        Dest::scaled(&mut destination, 2.0, 0.5),
    )
    .unwrap();
    check(destination, expected);
}

/// `trace_pairs` of an all-Host Mixed payload, owned, lazy-adjoint and
/// `_into`, equals the Host trace bit for bit and keeps every block on the
/// Host.
#[test]
fn trace_of_a_host_part() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 1),
            (U1Irrep::new(0).unwrap(), 2),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let x: TensorMap<U1FusionRule, f64> =
        TensorMap::rand_with_seed(cpu, &runtime, [&leg, &leg], [&leg, &leg], 13).unwrap();
    let mx = x.place(&mut hx.by(|_| Device::Host)).unwrap();
    let check = |mixed: TensorMap<U1FusionRule, f64, Mixed<f64>>,
                 host: TensorMap<U1FusionRule, f64>| {
        assert!(mixed.residency().devices().all(|d| d == Device::Host));
        let cpu = &mut CpuEngine::serial();
        assert_eq!(mixed_bits(mixed), bits(cpu, &host));
    };
    check(
        mx.trace_pairs(&mut hx, &[(0, 2)]).unwrap(),
        x.trace_pairs(cpu, &[(0, 2)]).unwrap(),
    );
    let (ma, a) = (mx.adjoint(&mut hx).unwrap(), x.adjoint(cpu).unwrap());
    check(
        ma.trace_pairs(&mut hx, &[(1, 3)]).unwrap(),
        a.trace_pairs(cpu, &[(1, 3)]).unwrap(),
    );
    let start = x
        .trace_pairs(cpu, &[(0, 2)])
        .unwrap()
        .scale(cpu, 3.0)
        .unwrap();
    let mut expected = start.scale(cpu, 1.0).unwrap();
    x.trace_pairs_into(cpu, &[(0, 2)], Dest::scaled(&mut expected, 2.0, 0.5))
        .unwrap();
    let mut destination = start.place(&mut hx.by(|_| Device::Host)).unwrap();
    mx.trace_pairs_into(&mut hx, &[(0, 2)], Dest::scaled(&mut destination, 2.0, 0.5))
        .unwrap();
    check(destination, expected);
}

/// `$a.$method(cx, $b, ...)` on all-Host Mixed operands equals it on the
/// Host operands bit for bit and keeps every block on the Host; with a
/// trailing `into`, also `contract_into` with `alpha = 2`, `beta = 1/2`
/// into a nonzero destination. Why bitwise: on one device a route with an
/// output transform always folds, so the part replays the same stage
/// sequence through the same eager entry as the Host call: the same
/// source moves, the core GEMMs into the kept scratch with `beta = 0` (the
/// eager entry holds no core slot, so both refill it every call), and the
/// same output transform; a route without one runs the same owned or
/// initialized core entry.
macro_rules! same_on_host_part {
    ($cpu:ident, $hx:ident, $a:expr, $b:expr, compose) => {{
        let (a, b) = (&$a, &$b);
        let (ma, mb) = (
            a.place(&mut $hx.by(|_| Device::Host)).unwrap(),
            b.place(&mut $hx.by(|_| Device::Host)).unwrap(),
        );
        let host = a.compose($cpu, b).unwrap();
        let mixed = ma.compose(&mut $hx, &mb).unwrap();
        assert!(mixed.residency().devices().all(|d| d == Device::Host));
        assert_same(&mixed.place($cpu).unwrap(), &host);
    }};
    ($cpu:ident, $hx:ident, $a:expr, $b:expr, $spec:expr $(, $into:ident)?) => {{
        let (a, b, spec) = (&$a, &$b, &$spec);
        let (ma, mb) = (
            a.place(&mut $hx.by(|_| Device::Host)).unwrap(),
            b.place(&mut $hx.by(|_| Device::Host)).unwrap(),
        );
        let host = a.contract($cpu, b, spec).unwrap();
        let mixed = ma.contract(&mut $hx, &mb, spec).unwrap();
        assert!(mixed.residency().devices().all(|d| d == Device::Host));
        assert_same(&mixed.place($cpu).unwrap(), &host);
        $(
            let _ = stringify!($into);
            let start = host.scale($cpu, 3.0.into()).unwrap();
            let mut expected = start.scale($cpu, 1.0.into()).unwrap();
            a.contract_into($cpu, b, spec, Dest::scaled(&mut expected, 2.0.into(), 0.5.into()))
                .unwrap();
            let mut destination = start.place(&mut $hx.by(|_| Device::Host)).unwrap();
            ma.contract_into(
                &mut $hx,
                &mb,
                spec,
                Dest::scaled(&mut destination, 2.0.into(), 0.5.into()),
            )
            .unwrap();
            assert!(destination.residency().devices().all(|d| d == Device::Host));
            assert_same(&destination.place($cpu).unwrap(), &expected);
        )?
    }};
}

/// Equal payloads, element for element.
fn assert_same<R, D: TensorScalar + std::fmt::Debug>(
    actual: &TensorMap<R, D>,
    expected: &TensorMap<R, D>,
) {
    assert_eq!(actual.dense_data().unwrap(), expected.dense_data().unwrap());
}

/// Equal payloads to dtype tolerance: each element within `1e-12` of the
/// expected payload's largest magnitude.
fn assert_close<R, D: TensorScalar + std::fmt::Debug + std::ops::Sub<Output = D>>(
    actual: &TensorMap<R, D>,
    expected: &TensorMap<R, D>,
) {
    let (actual, expected) = (actual.dense_data().unwrap(), expected.dense_data().unwrap());
    assert_eq!(actual.len(), expected.len());
    let scale = expected
        .iter()
        .map(|&x| x.abs_value())
        .fold(0.0, f64::max)
        .max(1.0);
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (*a - *e).abs_value() <= 1e-12 * scale,
            "[{index}]: {a:?} vs {e:?}"
        );
    }
}

/// `contract`, `compose` and `contract_into` of all-Host Mixed payloads
/// equal the Host operations: U(1) with a dual leg on the Core, and the
/// folded CopyC and transformed-tree routes, a lazy-adjoint operand, SU(2), a twisted
/// fZ2 ⊠ U(1) contraction, real and complex, and with `cgc-gen` an SU(3)
/// composition with outer multiplicity.
#[test]
fn contractions_of_a_host_part() {
    let cpu = &mut CpuEngine::serial();
    let mut hx = hx();
    let spec = |lhs, rhs, codomain, domain| ContractSpec {
        lhs,
        rhs,
        codomain,
        domain,
    };

    // U(1) `[V, V*] ← [V]`.
    let x = rank3(cpu);
    let xa = x.adjoint(cpu).unwrap();
    same_on_host_part!(cpu, hx, x, xa, compose);
    same_on_host_part!(cpu, hx, x, xa, spec(&[2], &[0], &[0, 1], &[2, 3]), into);
    same_on_host_part!(cpu, hx, x, xa, spec(&[2], &[0], &[3, 0], &[1, 2]), into);
    same_on_host_part!(cpu, hx, x, xa, spec(&[0, 1], &[1, 2], &[0], &[1]), into);
    same_on_host_part!(cpu, hx, xa, x, spec(&[1], &[0], &[0, 2], &[3, 1]));

    // SU(2) `[V, V] ← [V]`.
    {
        use crate::su2::{su2_irrep, su2_rule};
        let v = GradedSpace::try_new(
            Arc::new(su2_rule()),
            [(su2_irrep(0), 1), (su2_irrep(1), 2), (su2_irrep(2), 1)],
        )
        .unwrap();
        let s =
            TensorMap::<_, f64>::rand_with_seed(cpu, &Runtime::new(), [&v, &v], [&v], 11).unwrap();
        let sa = s.adjoint(cpu).unwrap();
        same_on_host_part!(cpu, hx, s, sa, compose);
        same_on_host_part!(cpu, hx, s, sa, spec(&[1], &[2], &[0, 3], &[2, 1]), into);
    }

    // fZ2 ⊠ U(1) `[V, W] ← [V]`: pairing a codomain leg with a domain leg
    // twists.
    let f = fermionic::<f64>(cpu);
    let fa = f.adjoint(cpu).unwrap();
    same_on_host_part!(cpu, hx, f, fa, compose);
    same_on_host_part!(cpu, hx, f, fa, spec(&[1], &[2], &[0, 2], &[1, 3]), into);
    let c = fermionic::<num_complex::Complex64>(cpu);
    let ca = c.adjoint(cpu).unwrap();
    same_on_host_part!(cpu, hx, c, ca, spec(&[1], &[2], &[0, 2], &[1, 3]), into);

    #[cfg(feature = "cgc-gen")]
    {
        use crate::sector::{CheckedGenericAdmissionMode, LieGroupFusionRule};
        let su3 = |labels: &[i64]| {
            fusion_symbols::lie::LieGroup::new(fusion_symbols::lie::GroupId::su(3).unwrap())
                .unwrap()
                .irrep(labels)
                .unwrap()
        };
        let rule = Arc::new(
            LieGroupFusionRule::<CheckedGenericAdmissionMode>::new(
                fusion_symbols::lie::GroupId::su(3).unwrap(),
            )
            .unwrap(),
        );
        let octet = GradedSpace::try_new(Arc::clone(&rule), [(su3(&[1, 1]), 2), (su3(&[0, 0]), 1)])
            .unwrap();
        let runtime = Runtime::new();
        let a = TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&octet, &octet], [&octet], 5)
            .unwrap();
        let b = TensorMap::<_, f64>::rand_with_seed(cpu, &runtime, [&octet], [&octet, &octet], 6)
            .unwrap();
        same_on_host_part!(cpu, hx, a, b, compose);
    }
}

/// A Host CPU engine beside device 0's engine.
fn device_hx() -> HeteroEngine {
    let cuda = crate::typed::CudaEngine::open(crate::typed::CudaDeviceId::from_ordinal(0)).unwrap();
    HeteroEngine::new(CpuEngine::serial(), [cuda]).unwrap()
}

/// Device-state checkouts on `hx`'s device-0 engine while `run` runs.
fn checkouts(hx: &mut HeteroEngine, run: impl FnOnce(&mut HeteroEngine)) -> usize {
    let count = |hx: &mut HeteroEngine| crate::runtime::cuda_checkouts(hx.cuda_mut(0).unwrap());
    let before = count(hx);
    run(hx);
    count(hx) - before
}

/// On a Host + device-0 payload (one device part, `k = 1`), each stage
/// checks the device engine's state out once: an elementwise op, a
/// transform and a contraction without an output transform once; a
/// contraction with an output transform once when it folds (core and
/// destination wholly on the device, so the output stage reads only the
/// device's core part) and twice when the output is a second stage (the
/// destination's Host part reads core regions on the device). A call
/// refused at admission, building the engine set and placing (onto a split,
/// at an unchanged residency, onto the device only, and gathered onto the
/// CUDA engine) check nothing out.
#[test]
#[ignore = "needs CUDA"]
fn one_checkout_per_stage() {
    const G: Device = Device::Cuda(0);
    let split = |block: BlockShape| if block.index == 0 { G } else { Device::Host };
    let cpu = &mut CpuEngine::serial();
    let mut hx = device_hx();
    assert_eq!(crate::runtime::cuda_checkouts(hx.cuda_mut(0).unwrap()), 0);
    let x = fixture(cpu);
    let mx = x.place(&mut hx.by(split)).unwrap();
    let r = rank3(cpu);
    let mr = r.place(&mut hx.by(split)).unwrap();
    let mut permuted = r
        .permute(cpu, &[2, 0], &[1])
        .unwrap()
        .place(&mut hx.by(split))
        .unwrap();
    let mut composed = x
        .compose(cpu, &x)
        .unwrap()
        .place(&mut hx.by(split))
        .unwrap();
    let compose = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[0],
        domain: &[1],
    };
    // Codomain legs from both operands: only an output transform orders them.
    let interleaved = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[3, 0],
        domain: &[1, 2],
    };
    let ra = r.adjoint(cpu).unwrap();
    let (dr, dra) = (
        r.place(&mut hx.by(|_| G)).unwrap(),
        ra.place(&mut hx.by(|_| G)).unwrap(),
    );
    let interleaved_host = r.contract(cpu, &ra, &interleaved).unwrap();
    let mut interleaved_into = interleaved_host.place(&mut hx.by(split)).unwrap();
    let mut folded_into = interleaved_host.place(&mut hx.by(|_| G)).unwrap();

    let place = |hx: &mut HeteroEngine| {
        drop(x.place(&mut hx.by(split)).unwrap());
        drop(mx.place(&mut hx.by(split)).unwrap());
        drop(mx.place(&mut hx.by(|_| G)).unwrap());
        drop(mx.place(hx.cuda_mut(0).unwrap()).unwrap());
    };
    assert_eq!(checkouts(&mut hx, place), 0);
    assert_eq!(checkouts(&mut hx, |hx| drop(mx.scale(hx, 2.0).unwrap())), 1);
    let permute = |hx: &mut HeteroEngine| {
        mr.permute_into(hx, &[2, 0], &[1], Dest::overwrite(&mut permuted))
            .unwrap()
    };
    assert_eq!(checkouts(&mut hx, permute), 1);
    let one_stage = |hx: &mut HeteroEngine| {
        mx.contract_into(hx, &mx, &compose, Dest::overwrite(&mut composed))
            .unwrap()
    };
    assert_eq!(checkouts(&mut hx, one_stage), 1);
    let folded = |hx: &mut HeteroEngine| {
        dr.contract_into(hx, &dra, &interleaved, Dest::overwrite(&mut folded_into))
            .unwrap()
    };
    assert_eq!(checkouts(&mut hx, folded), 1);
    let two_stage = |hx: &mut HeteroEngine| {
        dr.contract_into(
            hx,
            &dra,
            &interleaved,
            Dest::overwrite(&mut interleaved_into),
        )
        .unwrap()
    };
    assert_eq!(checkouts(&mut hx, two_stage), 2);

    let mut other = device_hx();
    let refused = |other: &mut HeteroEngine| {
        assert!(matches!(
            mx.scale(other, 2.0),
            Err(Error::PlacementMismatch)
        ));
    };
    assert_eq!(checkouts(&mut other, refused), 0);
}

/// A device contraction whose output transform folds (destination wholly on
/// the device) and one that keeps two stages (the destination's Host part
/// reads core regions on the device) both equal the Host `contract_into`
/// with `alpha = 2`, `beta = 1/2`, to dtype tolerance.
#[test]
#[ignore = "needs CUDA"]
fn fold_condition() {
    const G: Device = Device::Cuda(0);
    let split = |block: BlockShape| if block.index == 0 { G } else { Device::Host };
    let cpu = &mut CpuEngine::serial();
    let mut hx = device_hx();
    let r = rank3(cpu);
    let ra = r.adjoint(cpu).unwrap();
    let interleaved = ContractSpec {
        lhs: &[2],
        rhs: &[0],
        codomain: &[3, 0],
        domain: &[1, 2],
    };
    let start = r
        .contract(cpu, &ra, &interleaved)
        .unwrap()
        .scale(cpu, 3.0)
        .unwrap();
    let mut expected = start.scale(cpu, 1.0).unwrap();
    r.contract_into(
        cpu,
        &ra,
        &interleaved,
        Dest::scaled(&mut expected, 2.0, 0.5),
    )
    .unwrap();
    let (dr, dra) = (
        r.place(&mut hx.by(|_| G)).unwrap(),
        ra.place(&mut hx.by(|_| G)).unwrap(),
    );
    for at in [
        &(|_: BlockShape| G) as &dyn Fn(BlockShape) -> Device,
        &split,
    ] {
        let mut destination = start.place(&mut hx.by(at)).unwrap();
        dr.contract_into(
            &mut hx,
            &dra,
            &interleaved,
            Dest::scaled(&mut destination, 2.0, 0.5),
        )
        .unwrap();
        assert_close(&destination.place(cpu).unwrap(), &expected);
    }
}
