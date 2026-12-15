//! A tree transform partitioned over a Host + Host group: each group's
//! restriction replayed into its own compacted part (through a combined
//! source view where its sources mix) and reassembled equals the
//! unpartitioned Host replay.
//!
//! The second group carries the label `Device::Cuda(0)` but runs on a CPU
//! engine: the restriction is structural, so the label only names a part.

use num_complex::Complex64;
use symtn_operations::{
    follow_data, DenseTreeTransformOperations, SubsetSource, TreeTransformBackend,
    TreeTransformSubset, TreeTransformWorkspace,
};
use symtn_tensors::{
    trace_contributions, tree_transform_contributions, tree_transform_subset, RegionDevices,
    TreeTransformOperation, TreeTransformStructure,
};

use super::*;
use crate::sector::{FermionParityFusionRule, FermionParityIrrep, ProductSector};
use crate::sector::{U1FusionRule, U1Irrep};
use crate::su2::{su2_irrep, su2_rule, Su2Rule};

const SECOND: Device = Device::Cuda(0);
const GROUPS: [Device; 2] = [Device::Host, SECOND];

type FermionicRule = symtn_sectors::ProductFusionRule<FermionParityFusionRule, U1FusionRule>;

/// A payload scalar as `(re, im)`, and the NaN every output buffer starts
/// as, so an element no replay writes cannot pass as a written zero.
trait Parts: Copy {
    fn parts(self) -> (f64, f64);
    fn nan() -> Self;
}

impl Parts for f64 {
    fn parts(self) -> (f64, f64) {
        (self, 0.0)
    }
    fn nan() -> Self {
        f64::NAN
    }
}

impl Parts for Complex64 {
    fn parts(self) -> (f64, f64) {
        (self.re, self.im)
    }
    fn nan() -> Self {
        Complex64::new(f64::NAN, f64::NAN)
    }
}

/// A staged transform and the stored payload it reads.
struct Case<D> {
    transform: TreeTransformStructure<f64>,
    src_nout: usize,
    dst_nout: usize,
    source: Vec<D>,
}

/// Stages `operation` of `tensor` (whose stored payload is split at
/// `src_nout`: a lazy adjoint's parent's split) on the multiplicity-free
/// lane.
fn stage<R, D>(
    tensor: &TensorMap<R, D>,
    src_nout: usize,
    operation: &TreeTransformOperation,
) -> Case<D>
where
    R: symtn_core::MultiplicityFreeRigidSymbols<Scalar = f64>
        + symtn_tensors::TreeTransformRuleCacheKey<Key = symtn_core::RuleIdentity>,
    D: TensorScalar + ScalarOps,
{
    let engine = &mut CpuEngine::serial();
    let (_, source) = tensor.fusion_operand_and_data();
    let mut lease = crate::runtime::ContextLease::new();
    let staged = lease
        .context()
        .multiplicity_free_lane::<D>()
        .unwrap()
        .tree_context_mut()
        .stage_tree_transform_multiplicity_free_in(
            engine,
            tensor.fusion_source(),
            source.len(),
            operation,
        )
        .unwrap();
    Case {
        transform: staged.structure().clone(),
        src_nout,
        dst_nout: staged.nout(),
        source: source.into_owned(),
    }
}

fn regions(structure: &BlockStructure, nout: usize) -> Arc<[CoupledSectorRegion]> {
    structure.coupled_sector_regions(nout).unwrap().unwrap()
}

/// Source devices alternate by region from the Host.
fn alternate(count: usize) -> Vec<Device> {
    (0..count)
        .map(|region| {
            if region % 2 == 0 {
                Device::Host
            } else {
                SECOND
            }
        })
        .collect()
}

/// The destination residency of a fixture.
#[derive(Clone, Copy)]
enum Destination {
    /// The source's pattern: equal residency for a sector-preserving
    /// transform.
    LikeSource,
    /// The first half of the regions on the second group, the rest on the
    /// Host: unlike the source's alternation, so blocks cross groups and
    /// the rows of a Multi block land on both.
    Halves,
}

impl Destination {
    fn devices(self, count: usize) -> Vec<Device> {
        match self {
            Self::LikeSource => alternate(count),
            Self::Halves => (0..count)
                .map(|region| {
                    if region < count / 2 {
                        SECOND
                    } else {
                        Device::Host
                    }
                })
                .collect(),
        }
    }
}

fn replay<D>(
    engine: &mut dyn Engine,
    transform: &TreeTransformStructure<f64>,
    destination: &mut [D],
    source: &[D],
    alpha: D,
    theta: &[(usize, f64)],
) -> Result<(), OperationError>
where
    D: TensorScalar + ScalarOps + symtn_tensors::DenseRecouplingScalar,
    D: RecouplingCoefficientAction<f64> + symtn_tensors::ConjugateValue,
{
    DenseTreeTransformOperations::default_executor().tree_transform_structure_overwrite_into_raw(
        engine,
        &mut TreeTransformWorkspace::default(),
        transform,
        transform.dst_structure(),
        transform.src_structure(),
        destination,
        source,
        alpha,
        theta,
    )
}

/// The unpartitioned Host replay.
fn whole<D>(case: &Case<D>, alpha: D, theta: &[(usize, f64)]) -> Vec<D>
where
    D: TensorScalar + ScalarOps + Parts + symtn_tensors::DenseRecouplingScalar,
    D: RecouplingCoefficientAction<f64> + symtn_tensors::ConjugateValue,
{
    let len = case.transform.dst_structure().required_len().unwrap();
    let mut out = vec![D::nan(); len];
    replay(
        &mut CpuEngine::serial(),
        &case.transform,
        &mut out,
        &case.source,
        alpha,
        theta,
    )
    .unwrap();
    out
}

/// The group's restriction, its source buffer (its own part in place, or
/// the view gathered from both parts) and its rebased θ list.
struct Group<'a, D: Clone> {
    subset: Arc<TreeTransformSubset<f64>>,
    source: std::borrow::Cow<'a, [D]>,
    theta: Vec<(usize, f64)>,
    len: usize,
}

/// The partitioned replay, reassembled in canonical order, and each group's
/// restriction.
fn partitioned<D>(
    case: &Case<D>,
    destination: Destination,
    alpha: D,
    theta: &[(usize, f64)],
) -> (Vec<D>, Vec<Arc<TreeTransformSubset<f64>>>)
where
    D: TensorScalar + ScalarOps + Parts + symtn_tensors::DenseRecouplingScalar,
    D: RecouplingCoefficientAction<f64> + symtn_tensors::ConjugateValue,
{
    let dst_regions = regions(case.transform.dst_structure(), case.dst_nout);
    let src_regions = regions(case.transform.src_structure(), case.src_nout);
    let dst_devices = destination.devices(dst_regions.len());
    let src_devices = alternate(src_regions.len());
    let dst = RegionDevices {
        nout: case.dst_nout,
        devices: &dst_devices,
    };
    let src = RegionDevices {
        nout: case.src_nout,
        devices: &src_devices,
    };
    // The source parts, compacted per group as a placement lays them out.
    let src_parts: Vec<Vec<D>> = GROUPS
        .iter()
        .map(|&device| {
            src_regions
                .iter()
                .zip(&src_devices)
                .filter(|&(_, &d)| d == device)
                .flat_map(|(region, _)| case.source[region.range()].iter().copied())
                .collect()
        })
        .collect();
    let group = |index: usize| {
        GROUPS
            .iter()
            .position(|&d| d == src_devices[index])
            .unwrap()
    };
    let mut inputs = Vec::new();
    for (slot, &device) in GROUPS.iter().enumerate() {
        let (_, len) = symtn_core::part_starts(&dst_regions, &dst_devices, device);
        if len == 0 {
            continue;
        }
        let subset = tree_transform_subset(&case.transform, dst, src, device).unwrap();
        let source = match subset.source() {
            SubsetSource::Part => std::borrow::Cow::Borrowed(&src_parts[slot][..]),
            SubsetSource::View { regions, len } => {
                let mut view = vec![D::nan(); *len];
                for &(region, offset) in regions.iter() {
                    let owner = group(region);
                    let (owner_starts, _) =
                        symtn_core::part_starts(&src_regions, &src_devices, GROUPS[owner]);
                    let start = owner_starts[region].unwrap();
                    let n = src_regions[region].range().len();
                    view[offset..offset + n].copy_from_slice(&src_parts[owner][start..start + n]);
                }
                std::borrow::Cow::Owned(view)
            }
        };
        let mut rebased = Vec::new();
        subset.destination_scales(theta, &mut rebased);
        inputs.push((
            device,
            Group {
                subset,
                source,
                theta: rebased,
                len,
            },
        ));
    }
    let subsets = inputs
        .iter()
        .map(|(_, group)| Arc::clone(&group.subset))
        .collect();
    let (mut local, mut spawned) = (CpuEngine::serial(), CpuEngine::serial());
    let parts = run_stage(
        StageEngines::Split {
            local: (Device::Host, &mut local),
            others: vec![(SECOND, &mut spawned)],
        },
        inputs,
        |_, group: Group<'_, D>, engine| {
            let mut out = vec![D::nan(); group.len];
            replay(
                engine,
                group.subset.transform(),
                &mut out,
                &group.source,
                alpha,
                &group.theta,
            )
            .map_err(|error| Fault::new(0, 0, error))?;
            Ok(out)
        },
    )
    .unwrap();
    let mut out = vec![D::nan(); case.transform.dst_structure().required_len().unwrap()];
    for (device, part) in parts {
        let (part_starts, _) = symtn_core::part_starts(&dst_regions, &dst_devices, device);
        for (region, start) in dst_regions.iter().zip(part_starts) {
            if let Some(start) = start {
                out[region.range()].copy_from_slice(&part[start..start + region.range().len()]);
            }
        }
    }
    (out, subsets)
}

fn assert_close<D: Parts>(actual: &[D], expected: &[D]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        let ((ar, ai), (er, ei)) = (a.parts(), e.parts());
        let scale = er.abs().max(ei.abs()).max(1.0);
        assert!(
            (ar - er).abs() <= 1e-12 * scale && (ai - ei).abs() <= 1e-12 * scale,
            "{ar}+{ai}i vs {er}+{ei}i"
        );
    }
}

fn u1_leg(sectors: &[(i32, usize)]) -> GradedSpace<U1FusionRule> {
    GradedSpace::try_new(
        Arc::new(U1FusionRule),
        sectors
            .iter()
            .map(|&(charge, dim)| (U1Irrep::new(charge).unwrap(), dim)),
    )
    .unwrap()
}

/// U(1) `[v, w̄] ← [v]` (one dual leg), repartitioned: Single blocks only.
fn u1<D: TensorScalar + ScalarOps>() -> (TensorMap<U1FusionRule, D>, TreeTransformOperation)
where
    <U1FusionRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<U1FusionRule, D>,
{
    let v = u1_leg(&[(-1, 2), (0, 3), (1, 2)]);
    let w = u1_leg(&[(0, 1), (1, 2), (2, 1)]).dual().unwrap();
    let tensor = TensorMap::rand_with_seed(
        &mut CpuEngine::serial(),
        &Runtime::new(),
        [&v, &w],
        [&v],
        31,
    )
    .unwrap();
    (tensor, TreeTransformOperation::permute([2, 0], [1]))
}

fn su2_leg() -> GradedSpace<Su2Rule> {
    GradedSpace::try_new(
        Arc::new(su2_rule()),
        [(su2_irrep(0), 2), (su2_irrep(1), 2), (su2_irrep(2), 1)],
    )
    .unwrap()
}

/// SU(2) `[V, V] ← [V, V]`, repartitioned: Multi blocks whose destination
/// rows have several coupled sectors, so they straddle the groups.
fn su2<D: TensorScalar + ScalarOps>() -> (TensorMap<Su2Rule, D>, TreeTransformOperation)
where
    <Su2Rule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<Su2Rule, D>,
{
    let v = su2_leg();
    let tensor = TensorMap::rand_with_seed(
        &mut CpuEngine::serial(),
        &Runtime::new(),
        [&v, &v],
        [&v, &v],
        37,
    )
    .unwrap();
    (tensor, TreeTransformOperation::permute([2, 0], [3, 1]))
}

/// fZ2 ⊠ U(1) `[v, w] ← [v]`, repartitioned to `[v] ← [v, w]`.
fn fermionic<D: TensorScalar + ScalarOps>() -> (TensorMap<FermionicRule, D>, TreeTransformOperation)
where
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    let rule = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            FermionParityFusionRule::new(),
            U1FusionRule,
        )
        .unwrap(),
    );
    let even = |q| ProductSector::new(FermionParityIrrep::EVEN, U1Irrep::new(q).unwrap());
    let odd = |q| ProductSector::new(FermionParityIrrep::ODD, U1Irrep::new(q).unwrap());
    let v = GradedSpace::try_new(
        Arc::clone(&rule),
        [(even(0), 2), (odd(1), 2), (odd(-1), 1), (even(2), 1)],
    )
    .unwrap();
    let w = GradedSpace::try_new(
        rule,
        [(even(0), 1), (odd(1), 3), (even(1), 2), (odd(-2), 1)],
    )
    .unwrap();
    let tensor = TensorMap::rand_with_seed(
        &mut CpuEngine::serial(),
        &Runtime::new(),
        [&v, &w],
        [&v],
        41,
    )
    .unwrap();
    (tensor, TreeTransformOperation::permute([0], [2, 1]))
}

/// Every fixture of the matrix, staged: U(1) with a dual leg, SU(2) owned
/// and as a lazy-adjoint source, and fZ2 ⊠ U(1).
fn matrix<D>() -> Vec<Case<D>>
where
    D: TensorScalar + ScalarOps,
    <U1FusionRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<U1FusionRule, D>,
    <Su2Rule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<Su2Rule, D> + TypedAdjointSpace<Su2Rule>,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    let (u1, u1_op) = u1::<D>();
    let (su2, su2_op) = su2::<D>();
    let adjoint = su2.adjoint(&mut CpuEngine::serial()).unwrap();
    let (fermionic, fermionic_op) = fermionic::<D>();
    vec![
        stage(&u1, 2, &u1_op),
        stage(&su2, 2, &su2_op),
        stage(&adjoint, 2, &su2_op),
        stage(&fermionic, 2, &fermionic_op),
    ]
}

fn partitioned_equals_whole<D>(alpha: D)
where
    D: TensorScalar + ScalarOps + Parts + symtn_tensors::DenseRecouplingScalar,
    D: RecouplingCoefficientAction<f64> + symtn_tensors::ConjugateValue,
    <U1FusionRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<U1FusionRule, D>,
    <Su2Rule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<Su2Rule, D> + TypedAdjointSpace<Su2Rule>,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    let mut views = 0;
    for case in matrix::<D>() {
        let (parts, subsets) = partitioned(&case, Destination::Halves, alpha, &[]);
        assert_close(&parts, &whole(&case, alpha, &[]));
        views += subsets
            .iter()
            .filter(|subset| matches!(subset.source(), SubsetSource::View { .. }))
            .count();
    }
    // The matrix reaches the combined source view.
    assert!(views > 0);
}

/// U(1) with a dual leg, SU(2) owned and lazy-adjoint, fZ2 ⊠ U(1); real.
#[test]
fn partitioned_replay_real() {
    partitioned_equals_whole(0.75);
}

/// The same matrix, complex.
#[test]
fn partitioned_replay_complex() {
    partitioned_equals_whole(Complex64::new(0.75, -0.5));
}

/// Over both groups, every Single block and every Multi destination row of
/// the SU(2) repartition is kept exactly once, and some Multi block is split
/// between the groups (so the fixture exercises restricted rows).
#[test]
fn each_row_once() {
    let (tensor, operation) = su2::<f64>();
    let case = stage(&tensor, 2, &operation);
    let rows = |transform: &TreeTransformStructure<f64>| {
        transform
            .blocks()
            .iter()
            .map(|block| match *block {
                symtn_operations::TreeTransformBlock::Single { .. } => (1, 0),
                symtn_operations::TreeTransformBlock::Multi { dst_count, .. } => (0, dst_count),
            })
            .fold((0, 0), |(s, m), (bs, bm)| (s + bs, m + bm))
    };
    let (_, subsets) = partitioned(&case, Destination::Halves, 1.0, &[]);
    let kept = subsets
        .iter()
        .map(|subset| rows(subset.transform()))
        .fold((0, 0), |(s, m), (bs, bm)| (s + bs, m + bm));
    assert_eq!(kept, rows(&case.transform));
    let multis = |transform: &TreeTransformStructure<f64>| {
        transform
            .blocks()
            .iter()
            .filter(|block| matches!(block, symtn_operations::TreeTransformBlock::Multi { .. }))
            .count()
    };
    let kept_multis: usize = subsets
        .iter()
        .map(|subset| multis(subset.transform()))
        .sum();
    assert!(kept_multis > multis(&case.transform));
}

/// A θ list on every non-empty destination block of the fZ2 ⊠ U(1)
/// repartition, rebased per group: values equal the unpartitioned replay
/// with the whole list.
#[test]
fn fermionic_theta_rebased() {
    let (tensor, operation) = fermionic::<f64>();
    let case = stage(&tensor, 2, &operation);
    let theta = theta_list(case.transform.dst_structure());
    assert!(theta.len() >= 2);
    let expected = whole(&case, 1.0, &theta);
    assert!(expected != whole(&case, 1.0, &[]));
    let (parts, _) = partitioned(&case, Destination::Halves, 1.0, &theta);
    assert_close(&parts, &expected);
}

/// After a θ-scaled replay, a plain replay with the same core and
/// residencies reads the same cached restriction and applies no θ.
#[test]
fn theta_never_cached() {
    // Alone in a child process: a sibling test's cache clear would split
    // the two lookups.
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_ISOLATED_THETA_NEVER_CACHED",
        "typed::hetero::partition_tests::theta_never_cached",
    ) {
        return;
    }
    let (tensor, operation) = fermionic::<f64>();
    let case = stage(&tensor, 2, &operation);
    let theta = theta_list(case.transform.dst_structure());
    let (_, scaled) = partitioned(&case, Destination::Halves, 1.0, &theta);
    let (plain, subsets) = partitioned(&case, Destination::Halves, 1.0, &[]);
    assert!(scaled.iter().zip(&subsets).all(|(a, b)| Arc::ptr_eq(a, b)));
    assert_close(&plain, &whole(&case, 1.0, &[]));
}

/// A permute that keeps every leg on its side maps each coupled sector to
/// itself: every group reads its own source part in place (no staging, no
/// view copy).
#[test]
fn same_side_reads_in_place() {
    let (tensor, _) = su2::<f64>();
    let case = stage(&tensor, 2, &TreeTransformOperation::permute([1, 0], [3, 2]));
    let (parts, subsets) = partitioned(&case, Destination::LikeSource, 1.0, &[]);
    assert!(subsets
        .iter()
        .all(|subset| *subset.source() == SubsetSource::Part));
    assert_close(&parts, &whole(&case, 1.0, &[]));
}

/// A restriction is one entry of the completed-transformer cache: a miss
/// adds one entry charged at least the restriction's own bytes, a repeat
/// lookup returns that entry, and a cache clear drops it.
#[test]
fn subset_cache_entry() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_ISOLATED_SUBSET_CACHE_ENTRY",
        "typed::hetero::partition_tests::subset_cache_entry",
    ) {
        return;
    }
    let (tensor, operation) = su2::<f64>();
    let case = stage(&tensor, 2, &operation);
    let dst_devices =
        Destination::Halves.devices(regions(case.transform.dst_structure(), case.dst_nout).len());
    let src_devices = alternate(regions(case.transform.src_structure(), case.src_nout).len());
    let lookup = || {
        tree_transform_subset(
            &case.transform,
            RegionDevices {
                nout: case.dst_nout,
                devices: &dst_devices,
            },
            RegionDevices {
                nout: case.src_nout,
                devices: &src_devices,
            },
            Device::Host,
        )
        .unwrap()
    };
    let before = crate::test_cache::completed();
    let first = lookup();
    let after = crate::test_cache::completed();
    assert_eq!(after.entries(), before.entries() + 1);
    assert!(after.charged_bytes() - before.charged_bytes() >= first.charged_bytes() as u64);
    assert!(Arc::ptr_eq(&first, &lookup()));
    crate::cache::clear();
    assert!(!Arc::ptr_eq(&first, &lookup()));
}

/// A distinct `θ` on every non-empty destination block, by offset:
/// `-1, -2, …`, so a block scaled by another block's θ is visible.
fn theta_list(structure: &BlockStructure) -> Vec<(usize, f64)> {
    let mut offsets: Vec<usize> = (0..structure.block_count())
        .map(|index| structure.block(index).unwrap())
        .filter(|block| block.shape().iter().product::<usize>() > 0)
        .map(|block| block.offset())
        .collect();
    offsets.sort_unstable();
    offsets
        .into_iter()
        .enumerate()
        .map(|(k, offset)| (offset, -(k as f64) - 1.0))
        .collect()
}

/// `2 · id` on the U(1) fixture's layout with no spec for its last
/// non-empty block, which is therefore an inactive destination: replayed
/// partitioned, every block equals twice its source and that block is
/// zero (by hand), though every output buffer starts as NaN.
#[test]
fn inactive_destination_zeroed() {
    let (tensor, _) = u1::<f64>();
    let space = tensor.logical_space().space();
    let structure = Arc::clone(space.structure());
    let nonempty = |index: usize| {
        let block = structure.block(index).unwrap();
        (block.shape().iter().product::<usize>() > 0).then_some(block.offset())
    };
    let inactive = (0..structure.block_count())
        .filter_map(|index| nonempty(index).map(|offset| (offset, index)))
        .max()
        .unwrap()
        .1;
    let specs: Vec<_> = (0..structure.block_count())
        .filter(|&index| index != inactive)
        .map(|index| symtn_operations::TreeTransformBlockSpec::single(index, index, 2.0))
        .collect();
    let transform = TreeTransformStructure::compile_indexed_shared_structures(
        Arc::clone(&structure),
        Arc::clone(&structure),
        &specs,
        false,
    )
    .unwrap();
    let source = tensor.dense_data().unwrap().to_vec();
    let mut expected: Vec<f64> = source.iter().map(|x| 2.0 * x).collect();
    let block = structure.block(inactive).unwrap();
    let mut index = vec![0usize; block.shape().len()];
    loop {
        let offset = block.offset()
            + index
                .iter()
                .zip(block.strides())
                .map(|(i, s)| i * s)
                .sum::<usize>();
        expected[offset] = 0.0;
        let Some(axis) = (0..index.len()).find(|&axis| index[axis] + 1 < block.shape()[axis])
        else {
            break;
        };
        index[axis] += 1;
        index[..axis].fill(0);
    }
    let case = Case {
        transform,
        src_nout: space.nout(),
        dst_nout: space.nout(),
        source,
    };
    let (parts, subsets) = partitioned(&case, Destination::Halves, 1.0, &[]);
    // One restriction holds the inactive destination.
    let inactive_entries = |subset: &TreeTransformSubset<f64>| {
        let layouts = subset.transform().layout_diagnostics();
        (0..layouts.len())
            .filter(|&entry| {
                layouts.entry(entry).unwrap().role
                    == symtn_operations::TreeTransformLayoutRole::InactiveDestination
            })
            .count()
    };
    assert_eq!(
        subsets
            .iter()
            .map(|subset| inactive_entries(subset))
            .sum::<usize>(),
        1
    );
    assert_close(&parts, &expected);
}

/// A compiled trace, the split of its result, and the stored payload.
struct TraceCase<D> {
    trace: symtn_tensors::TensorTraceFusionStructure<f64>,
    src_nout: usize,
    dst_nout: usize,
    source: Vec<D>,
}

/// Compiles `tensor` traced over `(lhs, rhs)` with `output` kept, the
/// result split at `dst_nout`.
fn compile_trace<R, D>(
    tensor: &TensorMap<R, D>,
    output: &[usize],
    lhs: &[usize],
    rhs: &[usize],
    dst_nout: usize,
) -> TraceCase<D>
where
    R: symtn_core::MultiplicityFreeRigidSymbols<Scalar = f64> + symtn_core::CheckedFusionAlgebra,
    D: TensorScalar + ScalarOps,
{
    let space = &tensor.storage_body().space;
    let axes = symtn_tensors::TensorTraceAxisSpec::new(output, lhs, rhs);
    let stage = symtn_tensors::tensortrace_stage_multiplicity_free(space, axes, dst_nout).unwrap();
    let (_, (trace, nout)) = symtn_tensors::tensortrace_multiplicity_free_with(
        stage,
        space,
        axes,
        |_| None::<D>,
        |trace, _, nout| Ok::<_, OperationError>((trace.clone(), nout)),
    )
    .unwrap();
    let (_, source) = tensor.fusion_operand_and_data();
    TraceCase {
        trace,
        src_nout: space.space().nout(),
        dst_nout: nout,
        source: source.into_owned(),
    }
}

/// `alpha · trace + beta · start` of the whole payload on the Host.
fn whole_trace<D>(case: &TraceCase<D>, start: &[D], alpha: D, beta: D) -> Vec<D>
where
    D: TensorScalar + ScalarOps + symtn_tensors::ConjugateValue + RecouplingCoefficientAction<f64>,
{
    let mut out = start.to_vec();
    symtn_tensors::tensortrace_fusion_structure_into_host(
        symtn_operations::host_pool::Exec::serial(),
        &case.trace,
        &mut out,
        case.trace.src_structure(),
        &case.source,
        alpha,
        beta,
    )
    .unwrap();
    out
}

/// Each group's trace restriction run into its compacted part (owned, and
/// `_into` from `start`'s blocks), reassembled in canonical order.
fn partitioned_trace<D>(
    case: &TraceCase<D>,
    start: &[D],
    alpha: D,
    beta: D,
) -> (Vec<D>, Vec<D>, usize)
where
    D: TensorScalar
        + ScalarOps
        + Parts
        + symtn_tensors::ConjugateValue
        + RecouplingCoefficientAction<f64>,
{
    let dst_regions = regions(case.trace.dst_structure(), case.dst_nout);
    let src_regions = regions(case.trace.src_structure(), case.src_nout);
    let dst_devices = Destination::Halves.devices(dst_regions.len());
    let src_devices = alternate(src_regions.len());
    let dst = RegionDevices {
        nout: case.dst_nout,
        devices: &dst_devices,
    };
    let src = RegionDevices {
        nout: case.src_nout,
        devices: &src_devices,
    };
    let part_of = |data: &[D], regions: &[CoupledSectorRegion], devices: &[Device], device| {
        regions
            .iter()
            .zip(devices)
            .filter(|&(_, &d)| d == device)
            .flat_map(|(region, _)| data[region.range()].iter().copied())
            .collect::<Vec<D>>()
    };
    let len = case.trace.dst_structure().required_len().unwrap();
    let (mut owned, mut into) = (vec![D::nan(); len], vec![D::nan(); len]);
    let mut views = 0;
    for device in GROUPS {
        let (part_starts, part_len) = symtn_core::part_starts(&dst_regions, &dst_devices, device);
        if part_len == 0 {
            continue;
        }
        let subset = symtn_tensors::trace_subset(&case.trace, dst, src, device).unwrap();
        let source = match subset.source() {
            SubsetSource::Part => part_of(&case.source, &src_regions, &src_devices, device),
            SubsetSource::View { regions, len } => {
                views += 1;
                let mut view = vec![D::nan(); *len];
                for &(region, offset) in regions.iter() {
                    let range = src_regions[region].range();
                    view[offset..offset + range.len()].copy_from_slice(&case.source[range]);
                }
                view
            }
        };
        let trace = subset.trace();
        let exec = symtn_operations::host_pool::Exec::serial;
        let part = symtn_tensors::tensortrace_fusion_structure_owned_host(
            exec(),
            trace,
            case.dst_nout,
            trace.src_structure(),
            &source,
            alpha,
        )
        .unwrap();
        let mut part_into = part_of(start, &dst_regions, &dst_devices, device);
        symtn_tensors::tensortrace_fusion_structure_into_host(
            exec(),
            trace,
            &mut part_into,
            trace.src_structure(),
            &source,
            alpha,
            beta,
        )
        .unwrap();
        for (region, at) in dst_regions.iter().zip(&part_starts) {
            if let Some(at) = *at {
                let n = region.range().len();
                owned[region.range()].copy_from_slice(&part[at..at + n]);
                into[region.range()].copy_from_slice(&part_into[at..at + n]);
            }
        }
    }
    (owned, into, views)
}

/// Every trace fixture: U(1) with a dual leg, SU(2) (coefficients other
/// than 1), and fZ2 ⊠ U(1).
fn trace_matrix<D>() -> Vec<TraceCase<D>>
where
    D: TensorScalar + ScalarOps,
    <U1FusionRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<U1FusionRule, D>,
    <Su2Rule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<Su2Rule, D>,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    let (u1, _) = u1::<D>();
    let (su2, _) = su2::<D>();
    let (fermionic, _) = fermionic::<D>();
    vec![
        compile_trace(&u1, &[1], &[0], &[2], 1),
        compile_trace(&su2, &[1, 3], &[0], &[2], 1),
        compile_trace(&fermionic, &[1], &[0], &[2], 1),
    ]
}

fn partitioned_trace_equals_whole<D>(alpha: D, beta: D)
where
    D: TensorScalar
        + ScalarOps
        + Parts
        + symtn_tensors::ConjugateValue
        + RecouplingCoefficientAction<f64>,
    <U1FusionRule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<U1FusionRule, D>,
    <Su2Rule as TypedSectorAdmission>::Mode: TypedTensorConstructionDispatch<Su2Rule, D>,
    <FermionicRule as TypedSectorAdmission>::Mode:
        TypedTensorConstructionDispatch<FermionicRule, D>,
{
    let mut views = 0;
    for case in trace_matrix::<D>() {
        let len = case.trace.dst_structure().required_len().unwrap();
        let start: Vec<D> = (0..len)
            .map(|i| D::from_real(1.0 + i as f64 * 0.25))
            .collect();
        let (owned, into, case_views) = partitioned_trace(&case, &start, alpha, beta);
        assert_close(
            &owned,
            &whole_trace(&case, &vec![D::zero(); len], alpha, D::zero()),
        );
        assert_close(&into, &whole_trace(&case, &start, alpha, beta));
        views += case_views;
    }
    // The matrix reaches the combined source view.
    assert!(views > 0);
}

/// A trace partitioned over two groups, owned and `_into`, equals the whole
/// trace: U(1) dual leg, SU(2), fZ2 ⊠ U(1); real.
#[test]
fn partitioned_trace_real() {
    partitioned_trace_equals_whole(0.75, 0.5);
}

/// The same matrix, complex.
#[test]
fn partitioned_trace_complex() {
    partitioned_trace_equals_whole(Complex64::new(0.75, -0.5), Complex64::new(0.5, 0.25));
}

/// A trace restriction of a resident trace is cached: one entry per miss,
/// charged at least its own bytes, the same `Arc` on a hit, and gone after
/// a cache clear.
#[test]
fn trace_subset_cache_entry() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_ISOLATED_TRACE_SUBSET_CACHE_ENTRY",
        "typed::hetero::partition_tests::trace_subset_cache_entry",
    ) {
        return;
    }
    let (tensor, _) = su2::<f64>();
    // The second compile binds the resident core.
    let _ = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    let case = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    assert!(case.trace.is_cached());
    let dst_devices =
        Destination::Halves.devices(regions(case.trace.dst_structure(), case.dst_nout).len());
    let src_devices = alternate(regions(case.trace.src_structure(), case.src_nout).len());
    let lookup = || {
        symtn_tensors::trace_subset(
            &case.trace,
            RegionDevices {
                nout: case.dst_nout,
                devices: &dst_devices,
            },
            RegionDevices {
                nout: case.src_nout,
                devices: &src_devices,
            },
            Device::Host,
        )
        .unwrap()
    };
    let before = crate::test_cache::completed();
    let first = lookup();
    let after = crate::test_cache::completed();
    assert_eq!(after.entries(), before.entries() + 1);
    assert!(after.charged_bytes() - before.charged_bytes() >= first.charged_bytes() as u64);
    assert!(Arc::ptr_eq(&first, &lookup()));
    crate::cache::clear();
    assert!(!Arc::ptr_eq(&first, &lookup()));
}

/// A trace's contribution table is cached with a resident core: one entry
/// charged at least the table's bytes, the same `Arc` on the next call.
#[test]
fn trace_contributions_cache_entry() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_ISOLATED_TRACE_CONTRIBUTIONS_CACHE_ENTRY",
        "typed::hetero::partition_tests::trace_contributions_cache_entry",
    ) {
        return;
    }
    let (tensor, _) = su2::<f64>();
    let _ = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    let case = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    assert!(case.trace.is_cached());
    let lookup = || trace_contributions(&case.trace, case.dst_nout, case.src_nout).unwrap();
    let before = crate::test_cache::completed();
    let first = lookup();
    let after = crate::test_cache::completed();
    assert_eq!(after.entries(), before.entries() + 1);
    assert!(after.charged_bytes() - before.charged_bytes() >= first.charged_bytes() as u64);
    assert!(Arc::ptr_eq(&first, &lookup()));
}

/// A trace whose core the cache refused publishes no contribution table,
/// even once the cache admits again: each call builds its own.
#[test]
fn refused_trace_core_publishes_no_contributions() {
    if crate::test_cache::run_isolated_or_return(
        "SYMTN_ISOLATED_REFUSED_TRACE_CORE_CONTRIBUTIONS",
        "typed::hetero::partition_tests::refused_trace_core_publishes_no_contributions",
    ) {
        return;
    }
    let (tensor, _) = su2::<f64>();
    let kind = symtn_core::StructureCacheKind::CompletedTreeTransformer;
    let budget = crate::test_cache::completed().byte_budget();
    crate::cache::clear();
    crate::cache::configure_budgets([(kind, 0)]);
    let case = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    crate::cache::configure_budgets([(kind, budget)]);
    assert!(!case.trace.is_cached());
    let lookup = || trace_contributions(&case.trace, case.dst_nout, case.src_nout).unwrap();
    let first = lookup();
    assert_eq!(crate::test_cache::completed().entries(), 0);
    assert!(!Arc::ptr_eq(&first, &lookup()));
}

/// SU(2) leg: spin 0 twice, spin 1 once.
fn spin_leg() -> GradedSpace<Su2Rule> {
    GradedSpace::try_new(Arc::new(su2_rule()), [(su2_irrep(0), 2), (su2_irrep(2), 1)]).unwrap()
}

/// `[V, V] ← [V]` repartitioned to `[V] ← [V, V]`, its result's coupled
/// sector the first leg's. Source region J = 0 holds `(0,0→0 ← 0)` 8 and
/// `(1,1→0 ← 0)` 2 elements; J = 1 holds `(0,1→1 ← 1)` 2, `(1,0→1 ← 1)` 2
/// and `(1,1→1 ← 1)` 1. Destination region 0 reads 8 from J = 0 and 2 from
/// J = 1; region 1 reads 2 from J = 0 and 2 + 1 from J = 1.
#[test]
fn transform_follows_data() {
    let v = spin_leg();
    let tensor: TensorMap<Su2Rule, f64> =
        TensorMap::rand_with_seed(&mut CpuEngine::serial(), &Runtime::new(), [&v, &v], [&v], 3)
            .unwrap();
    let case = stage(&tensor, 2, &TreeTransformOperation::permute([0], [2, 1]));
    let dst = regions(case.transform.dst_structure(), case.dst_nout);
    let src = regions(case.transform.src_structure(), case.src_nout);
    assert_eq!((src.len(), dst.len()), (2, 2));
    let table =
        tree_transform_contributions(&case.transform, case.dst_nout, case.src_nout).unwrap();
    let devices =
        |src_devices: &[Device]| follow_data(dst.len(), src_devices, table.iter()).to_vec();
    // Region 0: 8 against 2; region 1: 2 against 3.
    assert_eq!(devices(&[Device::Host, SECOND]), [Device::Host, SECOND]);
    assert_eq!(devices(&[SECOND, Device::Host]), [SECOND, Device::Host]);
}

/// `[V, V] ← [V, V]` traced over `(0, 2)` to `[V] ← [V]`. Destination
/// region 0 (`0 ← 0`) reads `((0,0)→0 ← (0,0)→0)`, 16 elements in J = 0,
/// and `((1,0)→1 ← (1,0)→1)`, 4 in J = 1; region 1 (`1 ← 1`) reads
/// `((0,1)→1 ← (0,1)→1)`, 4 in J = 1, and `((1,1)→J ← (1,1)→J)`, 1 in each
/// J.
#[test]
fn trace_follows_data() {
    let v = spin_leg();
    let tensor: TensorMap<Su2Rule, f64> = TensorMap::rand_with_seed(
        &mut CpuEngine::serial(),
        &Runtime::new(),
        [&v, &v],
        [&v, &v],
        3,
    )
    .unwrap();
    let case = compile_trace(&tensor, &[1, 3], &[0], &[2], 1);
    let dst = regions(case.trace.dst_structure(), case.dst_nout);
    let table = trace_contributions(&case.trace, case.dst_nout, case.src_nout).unwrap();
    let devices =
        |src_devices: &[Device]| follow_data(dst.len(), src_devices, table.iter()).to_vec();
    // Region 0: 16 against 4; region 1: 1 + 1 against 5.
    assert_eq!(
        devices(&[SECOND, Device::Host, SECOND]),
        [SECOND, Device::Host]
    );
    assert_eq!(
        devices(&[Device::Host, SECOND, Device::Host]),
        [Device::Host, SECOND]
    );
}

/// A trace whose source blocks each write several destination blocks of
/// one region (three-leg trees with an inner label) counts each source
/// block once per region: the residency equals the rule applied to the
/// distinct `(region, source block)` pairs, not to the terms.
#[test]
fn trace_counts_each_block_once() {
    let v = spin_leg();
    let tensor: TensorMap<Su2Rule, f64> = TensorMap::rand_with_seed(
        &mut CpuEngine::serial(),
        &Runtime::new(),
        [&v, &v, &v, &v],
        [&v, &v, &v, &v],
        5,
    )
    .unwrap();
    let case = compile_trace(&tensor, &[1, 2, 3, 5, 6, 7], &[0], &[4], 3);
    let dst = regions(case.trace.dst_structure(), case.dst_nout);
    let src = regions(case.trace.src_structure(), case.src_nout);
    let region_of = |structure: &BlockStructure, regions: &[CoupledSectorRegion], block| {
        let offset = structure.block(block).unwrap().offset();
        regions
            .iter()
            .position(|region| region.range().contains(&offset))
    };
    let mut pairs: Vec<(usize, usize)> = case
        .trace
        .terms()
        .iter()
        .filter_map(|term| {
            region_of(case.trace.dst_structure(), &dst, term.dst_block())
                .map(|region| (region, term.src_block()))
        })
        .collect();
    let terms = pairs.len();
    pairs.sort_unstable();
    pairs.dedup();
    // The fixture has repeated pairs.
    assert!(pairs.len() < terms);
    let table = trace_contributions(&case.trace, case.dst_nout, case.src_nout).unwrap();
    for src_devices in [alternate(src.len()), Destination::Halves.devices(src.len())] {
        let mut tally = vec![[0usize; 2]; dst.len()];
        let mut lowest = vec![[usize::MAX; 2]; dst.len()];
        for &(region, block) in &pairs {
            let Some(s) = region_of(case.trace.src_structure(), &src, block) else {
                continue;
            };
            let slot = usize::from(src_devices[s] == SECOND);
            tally[region][slot] += case
                .trace
                .src_structure()
                .block(block)
                .unwrap()
                .element_count()
                .unwrap();
            lowest[region][slot] = lowest[region][slot].min(s);
        }
        let expected: Vec<Device> = (0..dst.len())
            .map(|region| {
                let [host, device] = tally[region];
                let [host_lowest, device_lowest] = lowest[region];
                if device > host || (device == host && device > 0 && device_lowest < host_lowest) {
                    SECOND
                } else if host == 0 && device == 0 {
                    src_devices[0]
                } else {
                    Device::Host
                }
            })
            .collect();
        assert_eq!(
            follow_data(dst.len(), &src_devices, table.iter()).to_vec(),
            expected
        );
    }
}
