//! A planned contraction route replayed over a Host + Host group through
//! the production restriction: [`StorageContractResolution::stages`], the
//! core site of each coupled sector ([`ContractStages::core_sites`]) and
//! each group's share ([`ContractStages::restrict`]), replayed by the
//! unchanged Host route executor; an output transform is then restricted
//! to the groups and replayed, or, where every group's output reads only
//! its own core regions, folded into each group's share. Reassembled, the
//! result equals the unpartitioned contraction, whose values the existing
//! suites check against dense expansion and TensorKit's `blas_contract!`
//! steps.
//!
//! The second group carries the label `Device::Cuda(0)` but runs on a CPU
//! engine: every restriction is structural, so the label only names a
//! part. The operands live in alternating regions, or the first half on
//! the Host and the rest on the second group, so sources, borrowed
//! operands and the output read through views where residencies differ.

use super::*;
use crate::contract::backend::TensorContractWorkspace;
use crate::contract::fusion_block::BackendRank2Gemm;
use crate::contract::resolution::ContractRoute;
use crate::contract::{ContractStages, CoreSites, Layout, PartRoute, StorageContractResolution};
use crate::{
    tree_transform_contributions, tree_transform_subset, RegionDevices, TreeTransformStructure,
};
use symtn_core::{CoupledSectorRegion, Device};
use symtn_operations::{
    follow_data, ContractDestinationInit, FusionBlockContractPlan, FusionBlockContractWorkspace,
    SubsetSource, TreeTransformBackend, TreeTransformWorkspace,
};

const GROUPS: [Device; 2] = [Device::Host, Device::Cuda(0)];
const HOST: Device = Device::Host;
const GPU: Device = Device::Cuda(0);

/// Exactly representable payload in `{-2, ..., 2}`.
fn data(len: usize, salt: usize) -> Vec<f64> {
    (0..len)
        .map(|index| ((index * 7 + salt) % 5) as f64 - 2.0)
        .collect()
}

fn regions(layout: Layout<'_>) -> Arc<[CoupledSectorRegion]> {
    layout.0.coupled_sector_regions(layout.1).unwrap().unwrap()
}

/// Each region's start in `device`'s part (compacted in region order) and
/// the part's length.
fn starts(
    regions: &[CoupledSectorRegion],
    devices: &[Device],
    device: Device,
) -> (Vec<Option<usize>>, usize) {
    let mut len = 0;
    let starts = regions
        .iter()
        .zip(devices)
        .map(|(region, &d)| {
            (d == device).then(|| {
                len += region.range().len();
                len - region.range().len()
            })
        })
        .collect();
    (starts, len)
}

fn gather(
    whole: &[f64],
    regions: &[CoupledSectorRegion],
    starts: &[Option<usize>],
    len: usize,
) -> Vec<f64> {
    let mut part = vec![f64::NAN; len];
    for (region, start) in regions.iter().zip(starts) {
        if let Some(start) = *start {
            part[start..start + region.range().len()].copy_from_slice(&whole[region.range()]);
        }
    }
    part
}

fn scatter(
    whole: &mut [f64],
    part: &[f64],
    regions: &[CoupledSectorRegion],
    starts: &[Option<usize>],
) {
    for (region, start) in regions.iter().zip(starts) {
        if let Some(start) = *start {
            whole[region.range()].copy_from_slice(&part[start..start + region.range().len()]);
        }
    }
}

/// The buffer `source` names on `device`, built from the whole payload.
fn read(
    source: &SubsetSource,
    (layout, whole): (Layout<'_>, &[f64]),
    devices: &[Device],
    device: Device,
) -> Vec<f64> {
    let regions = regions(layout);
    match source {
        SubsetSource::Part => {
            let (starts, len) = starts(&regions, devices, device);
            gather(whole, &regions, &starts, len)
        }
        SubsetSource::View { regions: view, len } => {
            let mut buffer = vec![f64::NAN; *len];
            for &(region, offset) in view.iter() {
                let range = regions[region].range();
                buffer[offset..offset + range.len()].copy_from_slice(&whole[range]);
            }
            buffer
        }
    }
}

/// Where a stored operand's regions live.
#[derive(Clone, Copy, Debug)]
enum Residency {
    Alternate,
    /// The first half on the Host, the rest on the second group.
    Halves,
}

impl Residency {
    fn devices(self, count: usize) -> Vec<Device> {
        match self {
            Self::Alternate => (0..count).map(|region| GROUPS[region % 2]).collect(),
            Self::Halves => (0..count)
                .map(|region| GROUPS[usize::from(region >= count / 2)])
                .collect(),
        }
    }
}

/// `transform` restricted to `device` and replayed into a zeroed part,
/// reading the source part in place or a view gathered from `src_whole`.
fn output_part(
    engine: &mut dyn Engine,
    transform: &TreeTransformStructure<f64>,
    (dst, dst_devices): (Layout<'_>, &[Device]),
    (src, src_devices, src_whole): (Layout<'_>, &[Device], &[f64]),
    device: Device,
) -> (Vec<Option<usize>>, Vec<f64>) {
    let (dst_starts, len) = starts(&regions(dst), dst_devices, device);
    let subset = tree_transform_subset(
        transform,
        RegionDevices {
            nout: dst.1,
            devices: dst_devices,
        },
        RegionDevices {
            nout: src.1,
            devices: src_devices,
        },
        device,
    )
    .unwrap();
    let source = read(subset.source(), (src, src_whole), src_devices, device);
    let mut part = vec![0.0; len];
    DenseTreeTransformOperations::default_executor()
        .tree_transform_structure_overwrite_into_raw(
            engine,
            &mut TreeTransformWorkspace::default(),
            subset.transform(),
            subset.transform().dst_structure(),
            subset.transform().src_structure(),
            &mut part,
            &source,
            1.0,
            &[],
        )
        .unwrap();
    (dst_starts, part)
}

/// `resolution` over both groups with the stored operands at `residency`,
/// reassembled in canonical order. Each part's core destination starts as
/// NaN: `beta = 0` never reads it.
fn partitioned(
    resolution: &StorageContractResolution<f64>,
    dst: Layout<'_>,
    lhs: (Layout<'_>, &[f64]),
    rhs: (Layout<'_>, &[f64]),
    residency: (Residency, Residency),
) -> Vec<f64> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let stages = resolution.stages(dst, lhs.0, rhs.0).unwrap();
    let lhs_devices = residency.0.devices(regions(lhs.0).len());
    let rhs_devices = residency.1.devices(regions(rhs.0).len());
    let sites = stages.core_sites(&lhs_devices, &rhs_devices, None).unwrap();
    let core = stages.output().map_or(dst, |(_, core, _)| core);
    let core_regions = regions(core);
    let mut core_out = vec![f64::NAN; core.0.required_len().unwrap()];
    for device in GROUPS {
        let part = stages
            .restrict(&sites, &lhs_devices, &rhs_devices, device, None)
            .unwrap();
        let left = read(&part.lhs, lhs, &lhs_devices, device);
        let right = read(&part.rhs, rhs, &rhs_devices, device);
        let (dst_starts, dst_len) = starts(&core_regions, &sites.destination, device);
        let mut out = vec![f64::NAN; dst_len];
        Context::<f64>::default()
            .execute_contract_resolution_host(
                engine,
                &part.resolution,
                (core.0, &mut out),
                (lhs.0 .0, &left),
                (rhs.0 .0, &right),
                1.0,
                ContractDestinationInit::Axpby(0.0),
            )
            .unwrap();
        scatter(&mut core_out, &out, &core_regions, &dst_starts);
    }
    let Some((transform, _, _)) = stages.output() else {
        return core_out;
    };
    let dst_regions = regions(dst);
    let table = tree_transform_contributions(transform, dst.1, core.1).unwrap();
    let dst_devices = follow_data(dst_regions.len(), &sites.destination, table.iter());
    let mut out = vec![f64::NAN; dst.0.required_len().unwrap()];
    for device in GROUPS {
        let (starts, part) = output_part(
            engine,
            transform,
            (dst, &dst_devices),
            (core, &sites.destination, &core_out),
            device,
        );
        scatter(&mut out, &part, &dst_regions, &starts);
    }
    out
}

/// `alpha · resolution(lhs, rhs) + beta · start` and the owned
/// `resolution(lhs, rhs)` with each group's output stage folded into its
/// share: the result's regions follow the data, and each group replays its
/// sources, core and output in one pass into its result part, through the
/// initialized and the owned entry. `None` for a route without an output
/// transform, or when some group's output reads another group's core
/// regions, which `restrict` then refuses to fold.
fn folded(
    resolution: &StorageContractResolution<f64>,
    (dst, start): (Layout<'_>, &[f64]),
    lhs: (Layout<'_>, &[f64]),
    rhs: (Layout<'_>, &[f64]),
    residency: (Residency, Residency),
    (alpha, beta): (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>)> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let stages = resolution.stages(dst, lhs.0, rhs.0).unwrap();
    let lhs_devices = residency.0.devices(regions(lhs.0).len());
    let rhs_devices = residency.1.devices(regions(rhs.0).len());
    let sites = stages.core_sites(&lhs_devices, &rhs_devices, None).unwrap();
    let (transform, core, _) = stages.output()?;
    let dst_regions = regions(dst);
    let table = tree_transform_contributions(transform, dst.1, core.1).unwrap();
    let dst_devices = follow_data(dst_regions.len(), &sites.destination, table.iter());
    let subsets = GROUPS.map(|device| {
        tree_transform_subset(
            transform,
            RegionDevices {
                nout: dst.1,
                devices: &dst_devices,
            },
            RegionDevices {
                nout: core.1,
                devices: &sites.destination,
            },
            device,
        )
        .unwrap()
    });
    if let Some((device, view)) = GROUPS
        .into_iter()
        .zip(&subsets)
        .find(|(_, subset)| !matches!(subset.source(), SubsetSource::Part))
    {
        let refused = stages.restrict(
            &sites,
            &lhs_devices,
            &rhs_devices,
            device,
            Some(Arc::clone(view)),
        );
        assert!(matches!(
            refused,
            Err(crate::OperationError::InvalidArgument { .. })
        ));
        return None;
    }
    let mut out = vec![f64::NAN; dst.0.required_len().unwrap()];
    let mut owned = out.clone();
    for (device, subset) in GROUPS.into_iter().zip(subsets) {
        let part = stages
            .restrict(&sites, &lhs_devices, &rhs_devices, device, Some(subset))
            .unwrap();
        let left = read(&part.lhs, lhs, &lhs_devices, device);
        let right = read(&part.rhs, rhs, &rhs_devices, device);
        let (starts, len) = starts(&dst_regions, &dst_devices, device);
        let mut buffer = gather(start, &dst_regions, &starts, len);
        Context::<f64>::default()
            .execute_contract_resolution_host(
                engine,
                &part.resolution,
                (dst.0, &mut buffer),
                (lhs.0 .0, &left),
                (rhs.0 .0, &right),
                alpha,
                ContractDestinationInit::Axpby(beta),
            )
            .unwrap();
        scatter(&mut out, &buffer, &dst_regions, &starts);
        let part = Context::<f64>::default()
            .execute_contract_resolution_host_owned(
                engine,
                &part.resolution,
                dst.0,
                (lhs.0 .0, &left),
                (rhs.0 .0, &right),
            )
            .unwrap();
        assert_eq!(part.len(), len, "{device:?}: owned part length");
        scatter(&mut owned, &part, &dst_regions, &starts);
    }
    Some((out, owned))
}

const RESIDENCIES: [(Residency, Residency); 2] = [
    (Residency::Alternate, Residency::Alternate),
    (Residency::Halves, Residency::Alternate),
];

fn kind(resolution: &StorageContractResolution<f64>) -> RouteKind {
    match resolution.route {
        ContractRoute::Core { .. } => RouteKind::Core,
        ContractRoute::CopyC(_) => RouteKind::CopyC,
        ContractRoute::DynamicTree(_) => RouteKind::DynamicTree,
        ContractRoute::Part(_) => unreachable!("the planner returns whole routes"),
    }
}

/// One contraction operand: its logical space, its stored parent and
/// whether it is that parent's lazy adjoint.
type Side<'a, R> = (
    &'a BoundDynamicFusionMapSpace<R>,
    &'a BoundDynamicFusionMapSpace<R>,
    bool,
);

fn operand<R>(stored: &BoundDynamicFusionMapSpace<R>, lazy: bool) -> FusionOperand<'_> {
    if lazy {
        FusionOperand::adjoint(stored.space())
    } else {
        FusionOperand::direct(stored.space())
    }
}

fn layout<R>(space: &BoundDynamicFusionMapSpace<R>) -> Layout<'_> {
    (space.space().structure(), space.space().nout())
}

fn direct<R>(space: &BoundDynamicFusionMapSpace<R>) -> Side<'_, R> {
    (space, space, false)
}

/// Plans `lhs·rhs` with the planner the eager entry runs, checks it takes `route`, and
/// checks the partitioned replay at both residency patterns against the
/// unpartitioned eager contraction, and the folded replay where it folds:
/// into a destination against `2 · contraction + 0.5 · start`, owned
/// against the contraction. Returns the resolution and, per
/// residency pattern, whether its output stage folded (`None`: the route
/// has none).
fn check<R>(
    name: &str,
    route: RouteKind,
    (lhs, lhs_stored, lhs_lazy): Side<'_, R>,
    (rhs, rhs_stored, rhs_lazy): Side<'_, R>,
    (lhs_axes, rhs_axes, output): (&[usize], &[usize], &[usize]),
) -> (StorageContractResolution<f64>, [Option<bool>; 2])
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64>
        + crate::TreeTransformRuleCacheKey<Key = RuleIdentity>,
{
    let engine = &mut symtn_dense::CpuEngine::serial();
    let order = OutputAxisOrder::from_axes(output);
    let axes = TensorContractSpec::new(lhs_axes, rhs_axes, order);
    let dst = BoundDynamicFusionMapSpace::contracted_multiplicity_free_ordered(
        lhs, rhs, lhs_axes, rhs_axes, order,
    )
    .unwrap();
    let resolution = Context::<f64>::default()
        .plan_contract(
            engine,
            &dst,
            operand(lhs_stored, lhs_lazy),
            operand(rhs_stored, rhs_lazy),
            lhs_axes,
            rhs_axes,
            output,
        )
        .unwrap();
    assert_eq!(kind(&resolution), route, "{name}");
    let lhs_data = data(lhs_stored.space().required_len().unwrap(), 1);
    let rhs_data = data(rhs_stored.space().required_len().unwrap(), 3);
    let mut whole = vec![0.0; dst.space().required_len().unwrap()];
    Context::<f64>::default()
        .tensorcontract_prelowered_into(
            engine,
            &dst,
            &mut whole,
            operand(lhs_stored, lhs_lazy),
            &lhs_data,
            operand(rhs_stored, rhs_lazy),
            &rhs_data,
            axes,
            1.0,
            crate::ContractDestinationInit::Axpby(0.0),
        )
        .unwrap();
    assert!(
        whole.iter().any(|&value| value != 0.0),
        "{name}: empty fixture"
    );
    let start = data(whole.len(), 5);
    let scaled: Vec<f64> = whole
        .iter()
        .zip(&start)
        .map(|(&value, &start)| 2.0 * value + 0.5 * start)
        .collect();
    let folds = RESIDENCIES.map(|residency| {
        let (lhs, rhs) = (
            (layout(lhs_stored), &lhs_data[..]),
            (layout(rhs_stored), &rhs_data[..]),
        );
        assert_close(
            &partitioned(&resolution, layout(&dst), lhs, rhs, residency),
            &whole,
            &format!("{name}, {residency:?}"),
        );
        let folded = folded(
            &resolution,
            (layout(&dst), &start),
            lhs,
            rhs,
            residency,
            (2.0, 0.5),
        );
        if let Some((into, owned)) = &folded {
            assert_close(into, &scaled, &format!("{name} folded, {residency:?}"));
            assert_close(
                owned,
                &whole,
                &format!("{name} folded owned, {residency:?}"),
            );
        }
        let staged = resolution.stages(layout(&dst), lhs.0, rhs.0).unwrap();
        staged.output().map(|_| folded.is_some())
    });
    (resolution, folds)
}

fn assert_close(found: &[f64], want: &[f64], what: &str) {
    assert_eq!(found.len(), want.len(), "{what}");
    for (index, (&found, &want)) in found.iter().zip(want).enumerate() {
        assert!(
            (found - want).abs() <= 1e-12 * (1.0 + want.abs()),
            "{what} [{index}]: {found} vs {want}"
        );
    }
}

/// The multiplicity fixture: `X·X` for `X: [1, 1] ← [1, 1]` over a rule
/// with `N(1, 1, 1) = 2`, whose sector-1 matrix stacks both vertex labels.
/// The plan comes from the checked lane's core builders, in its order: the
/// canonical coupled-region builder, and the general checked builder only
/// when that declines. The oracle is its unpartitioned replay. One
/// residency: with two sectors, alternating and halves are one partition.
fn multiplicity_core() {
    let rule = crate::tests::GenericMultiplicityRule;
    let homspace = FusionTreeHomSpace::from_sector_ids([(1, 2), (1, 1)], [(1, 2), (1, 1)]);
    let space = crate::DynamicFusionMapSpace::from_final_homspace_generic(&rule, homspace).unwrap();
    let structure = space.structure();
    let plan = FusionBlockContractPlan::try_from_canonical_coupled_regions_with_ops_generic(
        structure,
        2,
        structure,
        2,
        structure,
        2,
        symtn_dense::MatrixOp::Identity,
        symtn_dense::MatrixOp::Identity,
    )
    .unwrap()
    .unwrap_or_else(|| {
        crate::contract::compile_checked_generic_core_plan_general(
            structure, 2, structure, 2, structure, 2,
        )
        .unwrap()
    });
    let len = space.required_len().unwrap();
    let (lhs, rhs) = (data(len, 1), data(len, 3));
    let mut whole = vec![0.0; len];
    plan.execute_raw_zeroed(
        &mut symtn_dense::CpuEngine::serial(),
        &mut crate::StridedHostKernelAdapter::default(),
        &mut BackendRank2Gemm::<_, _, f64>::new(
            &mut DenseTreeTransformOperations::default(),
            &mut TensorContractWorkspace::default(),
        ),
        &mut FusionBlockContractWorkspace::default(),
        structure,
        &mut whole,
        structure,
        &lhs,
        structure,
        &rhs,
        1.0,
    )
    .unwrap();
    assert!(whole.iter().any(|&value| value != 0.0));
    let resolution = StorageContractResolution::new(ContractRoute::Core {
        plan: Arc::new(plan),
        swapped: false,
    });
    let layout = (structure, 2);
    assert_close(
        &partitioned(
            &resolution,
            layout,
            (layout, &lhs),
            (layout, &rhs),
            RESIDENCIES[0],
        ),
        &whole,
        "multiplicity",
    );
}

/// Core (U(1) with a dual contracted leg, swapped, and a borrowed SU(2)
/// storage adjoint), CopyC (U(1), SU(2)) and DynamicTree (U(1) with source
/// and output transforms, a dual leg, SU(2), and an SU(2) lazy adjoint both
/// borrowed as its parent's storage adjoint and copied) routes, plus a
/// multiplicity core: partitioned with operands at alternating and split
/// residencies, each equals the unpartitioned contraction.
#[test]
fn partitioned_routes() {
    let u1 = Arc::new(U1FusionRule);
    let su2 = Arc::new(su2_rule());
    let (v, w_dual) = (wide_leg, || narrow_leg(true));
    let u1_v = || u1_leg(false);
    let lhs = space(&u1, vec![v(), v()], vec![w_dual()]);
    let rhs = space(&u1, vec![w_dual()], vec![v()]);
    check(
        "U1 dual core",
        RouteKind::Core,
        direct(&lhs),
        direct(&rhs),
        (&[2], &[0], &[0, 1, 2]),
    );

    let square = space(&u1, vec![u1_v(), u1_v()], vec![u1_v(), u1_v()]);
    for (name, route, axes) in [
        (
            "U1 C2 swapped",
            RouteKind::Core,
            ([0, 1], [2, 3], [2, 3, 0, 1]),
        ),
        ("U1 C1p", RouteKind::CopyC, ([3, 2], [1, 0], [1, 0, 3, 2])),
    ] {
        check(
            name,
            route,
            direct(&square),
            direct(&square),
            (&axes.0, &axes.1, &axes.2),
        );
    }
    let su2_square = space(&su2, vec![su2_leg(), su2_leg()], vec![su2_leg(), su2_leg()]);
    check(
        "SU2 C1p",
        RouteKind::CopyC,
        direct(&su2_square),
        direct(&su2_square),
        (&[3, 2], &[1, 0], &[1, 0, 3, 2]),
    );
    let p_adjoint = crate::adjoint_bound_space_dyn(&su2_square).unwrap();
    check(
        "SU2 lazy mul!",
        RouteKind::Core,
        (&p_adjoint, &su2_square, true),
        direct(&su2_square),
        (&[2, 3], &[0, 1], &[0, 1, 2, 3]),
    );

    for (name, case) in [
        ("U1 rank 5", u1_case()),
        (
            "U1 dual transformed rhs",
            overwrite_cases().swap_remove(2).1,
        ),
    ] {
        let axes = (
            &case.lhs_axes[..],
            &case.rhs_axes[..],
            &case.output_axes[..],
        );
        check(
            name,
            RouteKind::DynamicTree,
            direct(&case.lhs),
            direct(&case.rhs),
            axes,
        );
    }
    let case = su2_case();
    let axes = (
        &case.lhs_axes[..],
        &case.rhs_axes[..],
        &case.output_axes[..],
    );
    check(
        "SU2",
        RouteKind::DynamicTree,
        direct(&case.lhs),
        direct(&case.rhs),
        axes,
    );

    // A lazy adjoint through DynamicTree, read as its parent's storage
    // adjoint (borrowed) and copied through its oriented source transform.
    let su2_three = space(&su2, vec![su2_leg(), su2_leg()], vec![su2_leg()]);
    for (name, rhs, axes, borrowed) in [
        (
            "SU2 lazy DynamicTree borrowed",
            &su2_square,
            ([2, 3], [1, 0], &[0, 1, 2, 3][..]),
            true,
        ),
        (
            "SU2 lazy DynamicTree copied",
            &su2_three,
            ([1, 3], [2, 0], &[0, 1, 2][..]),
            false,
        ),
    ] {
        let (resolution, _) = check(
            name,
            RouteKind::DynamicTree,
            (&p_adjoint, &su2_square, true),
            direct(rhs),
            (&axes.0, &axes.1, axes.2),
        );
        let ContractRoute::DynamicTree(artifact) = &resolution.route else {
            unreachable!("checked above");
        };
        assert_eq!(
            (
                artifact.lhs_borrowed,
                artifact.lhs_transform.core_is_storage_adjoint
            ),
            (borrowed, borrowed),
            "{name}"
        );
    }

    multiplicity_core();
}

/// A twisted fZ2 ⊠ U(1) DynamicTree contraction (a nonempty θ list on its
/// source transform), partitioned, equals the unpartitioned contraction.
#[test]
fn fermionic_tree() {
    twisted_tree();
}

/// The twisted fZ2 ⊠ U(1) DynamicTree fixture through [`check`].
fn twisted_tree() -> [Option<bool>; 2] {
    let twisted = fermionic_cases().into_iter().find_map(|(name, case)| {
        let engine = &mut symtn_dense::CpuEngine::serial();
        let resolution = Context::<f64>::default()
            .plan_contract(
                engine,
                &case.dst(),
                FusionOperand::direct(case.lhs.space()),
                FusionOperand::direct(case.rhs.space()),
                &case.lhs_axes,
                &case.rhs_axes,
                &case.output_axes,
            )
            .unwrap();
        (kind(&resolution) == RouteKind::DynamicTree && resolution.requires_source_twist())
            .then_some((name, case))
    });
    let (name, case) = twisted.expect("a twisted fermionic DynamicTree fixture");
    let axes = (
        &case.lhs_axes[..],
        &case.rhs_axes[..],
        &case.output_axes[..],
    );
    check(
        name,
        RouteKind::DynamicTree,
        direct(&case.lhs),
        direct(&case.rhs),
        axes,
    )
    .1
}

/// The output stage folds into each group's share exactly when every
/// group's output reads only its own core regions: a CopyC permute keeps
/// each coupled sector in place, so it folds at both residencies; the
/// twisted fZ2 ⊠ U(1) DynamicTree output moves legs across the split, so
/// some group's output reads the other's core regions and the call keeps
/// two stages. Both equal the unpartitioned contraction ([`check`]).
#[test]
fn fold_condition() {
    let u1 = Arc::new(U1FusionRule);
    let v = || u1_leg(false);
    let square = space(&u1, vec![v(), v()], vec![v(), v()]);
    let (_, folds) = check(
        "U1 C1p",
        RouteKind::CopyC,
        direct(&square),
        direct(&square),
        (&[3, 2], &[1, 0], &[1, 0, 3, 2]),
    );
    assert_eq!(folds, [Some(true); 2]);
    assert_eq!(twisted_tree(), [Some(false); 2]);
}

/// A Core route whose jobs carry a fermionic twist as a non-unit
/// coefficient (`A: V⊗V ← V*⊗V*` against `B: V*⊗V* ← V⊗V`, sorted into
/// `mul!` form), partitioned, equals the unpartitioned contraction.
#[test]
fn twisted_core() {
    let rule = Arc::new(
        symtn_sectors::ProductFusionRule::<_, _>::try_new(
            FermionParityFusionRule::new(),
            U1FusionRule,
        )
        .unwrap(),
    );
    let (v, v_dual) = (
        || fermion_u1_leg(&rule, false),
        || fermion_u1_leg(&rule, true),
    );
    let lhs = space(&rule, vec![v(), v()], vec![v_dual(), v_dual()]);
    let rhs = space(&rule, vec![v_dual(), v_dual()], vec![v(), v()]);
    let (resolution, _) = check(
        "fZ2xU1 twisted core",
        RouteKind::Core,
        (&lhs, &lhs, false),
        (&rhs, &rhs, false),
        (&[3, 2], &[1, 0], &[0, 1, 2, 3]),
    );
    // Identity operands with signed coefficients, not all one.
    let (plan, _) = resolution.direct_core().unwrap();
    plan.require_identity_signed_direct_replay().unwrap();
    assert!(plan.require_identity_direct_replay().is_err());
}

/// A U(1) leg with `degeneracies[q]` states of charge `q`.
fn charge_leg(degeneracies: [usize; 4]) -> SectorLeg {
    SectorLeg::new(
        (0..4).filter(|&q| degeneracies[q] > 0).map(|q| {
            (
                SectorId::from(U1Irrep::new(q as i32).unwrap()),
                degeneracies[q],
            )
        }),
        false,
    )
}

/// `L: rows ← contracted` and `R: contracted ← cols`, one coupled matrix
/// per charge. Per sector `(|L_c|, |R_c|)`: (2, 4), (6, 3), (3, 3); sector
/// 3 has no contracted states, so its destination is inactive.
fn sector_fixture() -> [BoundDynamicFusionMapSpace<U1FusionRule>; 2] {
    let (rows, contracted, cols) = ([1, 2, 3, 2], [2, 3, 1, 0], [2, 1, 3, 3]);
    let u1 = Arc::new(U1FusionRule);
    [
        space(&u1, vec![charge_leg(rows)], vec![charge_leg(contracted)]),
        space(&u1, vec![charge_leg(contracted)], vec![charge_leg(cols)]),
    ]
}

/// `first·second` contracting `first`'s axis 1 (or 0 when `swapped`) with
/// the other's, planned into the `rows ← cols` destination.
fn plan_sector_fixture(
    first: &BoundDynamicFusionMapSpace<U1FusionRule>,
    second: &BoundDynamicFusionMapSpace<U1FusionRule>,
    swapped: bool,
) -> (
    StorageContractResolution<f64>,
    BoundDynamicFusionMapSpace<U1FusionRule>,
) {
    let (lhs_axes, rhs_axes, output) = if swapped {
        ([0], [1], [1, 0])
    } else {
        ([1], [0], [0, 1])
    };
    let dst = BoundDynamicFusionMapSpace::contracted_multiplicity_free_partitioned(
        first,
        second,
        &lhs_axes,
        &rhs_axes,
        OutputAxisOrder::from_axes(&output),
        1,
    )
    .unwrap();
    let resolution = Context::<f64>::default()
        .plan_contract(
            &mut symtn_dense::CpuEngine::serial(),
            &dst,
            FusionOperand::direct(first.space()),
            FusionOperand::direct(second.space()),
            &lhs_axes,
            &rhs_axes,
            &output,
        )
        .unwrap();
    assert_eq!(kind(&resolution), RouteKind::Core);
    assert_eq!(resolution.is_swapped_core(), swapped);
    (resolution, dst)
}

/// Each sector's GEMM runs where its larger operand lives, a tie on the
/// caller's lhs (also when the plan's left operand is the caller's rhs);
/// the inactive sector 3 on the lhs's first region's device; forced sites
/// replace the rule. Borrowed operands keep their residency.
#[test]
fn core_site_rule() {
    let [l, r] = sector_fixture();
    let (l_at, r_at) = ([GPU, GPU, HOST], [HOST, HOST, GPU]);
    for (swapped, (lhs, lhs_at), (rhs, rhs_at), want) in [
        (false, (&l, l_at), (&r, r_at), [HOST, GPU, HOST, GPU]),
        (true, (&r, r_at), (&l, l_at), [HOST, GPU, GPU, HOST]),
    ] {
        let (resolution, dst) = plan_sector_fixture(lhs, rhs, swapped);
        let stages = resolution
            .stages(layout(&dst), layout(lhs), layout(rhs))
            .unwrap();
        let CoreSites {
            destination,
            lhs,
            rhs,
            ..
        } = stages.core_sites(&lhs_at, &rhs_at, None).unwrap();
        assert_eq!(
            (&*destination, &*lhs, &*rhs),
            (&want[..], &lhs_at[..], &rhs_at[..]),
            "swapped: {swapped}"
        );
    }
    let (resolution, dst) = plan_sector_fixture(&l, &r, false);
    let stages = resolution
        .stages(layout(&dst), layout(&l), layout(&r))
        .unwrap();
    let forced = [GPU, HOST, GPU, HOST];
    assert_eq!(
        stages
            .core_sites(&l_at, &r_at, Some(&forced))
            .unwrap()
            .destination[..],
        forced
    );
}

/// Each job's regions are looked up once per call: `core_sites` and every
/// device's `restrict` together look up the three sides of each of the
/// fixture's three jobs (sectors 0 to 2; sector 3 has none), on one device
/// as on two.
#[test]
fn job_regions_once() {
    let [l, r] = sector_fixture();
    let (resolution, dst) = plan_sector_fixture(&l, &r, false);
    let stages = resolution
        .stages(layout(&dst), layout(&l), layout(&r))
        .unwrap();
    for (l_at, r_at) in [
        ([HOST; 3], [HOST; 3]),
        ([GPU, GPU, HOST], [HOST, HOST, GPU]),
    ] {
        symtn_operations::take_region_lookups();
        let sites = stages.core_sites(&l_at, &r_at, None).unwrap();
        for device in GROUPS.into_iter().filter(|d| sites.destination.contains(d)) {
            stages.restrict(&sites, &l_at, &r_at, device, None).unwrap();
        }
        assert_eq!(symtn_operations::take_region_lookups(), 3 * 3, "{l_at:?}");
    }
}

/// With both borrowed operands of every sector apart, the elements read
/// from another device's regions are `Σ_c min(|L_c|, |R_c|)` =
/// 2 + 3 + 3: each sector stages only its smaller operand.
#[test]
fn borrowed_stages_min() {
    let [l, r] = sector_fixture();
    let (l_at, r_at) = ([GPU, GPU, HOST], [HOST, HOST, GPU]);
    let (resolution, dst) = plan_sector_fixture(&l, &r, false);
    let stages = resolution
        .stages(layout(&dst), layout(&l), layout(&r))
        .unwrap();
    let sites = stages.core_sites(&l_at, &r_at, None).unwrap();
    let mut staged = 0;
    for device in GROUPS {
        let part = stages.restrict(&sites, &l_at, &r_at, device, None).unwrap();
        for (source, stored, at) in [(&part.lhs, &l, &l_at), (&part.rhs, &r, &r_at)] {
            if let SubsetSource::View { regions: view, .. } = source {
                let regions = regions(layout(stored));
                staged += view
                    .iter()
                    .filter(|&&(region, _)| at[region] != device)
                    .map(|&(region, _)| regions[region].range().len())
                    .sum::<usize>();
            }
        }
    }
    assert_eq!(staged, 8);
}

/// A copied operand's core region is written on the device of the GEMM
/// reading it, the destination region of its coupled sector, also where
/// its sources live elsewhere.
#[test]
fn copied_at_site() {
    let case = u1_case();
    let resolution = Context::<f64>::default()
        .plan_contract(
            &mut symtn_dense::CpuEngine::serial(),
            &case.dst(),
            FusionOperand::direct(case.lhs.space()),
            FusionOperand::direct(case.rhs.space()),
            &case.lhs_axes,
            &case.rhs_axes,
            &case.output_axes,
        )
        .unwrap();
    let ContractRoute::DynamicTree(artifact) = &resolution.route else {
        panic!("a DynamicTree fixture");
    };
    let dst = case.dst();
    let stages = resolution
        .stages(layout(&dst), layout(&case.lhs), layout(&case.rhs))
        .unwrap();
    // Operands wholly apart, so every sector's smaller copied region moves.
    let lhs_at = vec![HOST; regions(layout(&case.lhs)).len()];
    let rhs_at = vec![GPU; regions(layout(&case.rhs)).len()];
    let sites = stages.core_sites(&lhs_at, &rhs_at, None).unwrap();
    let core = stages.output().map_or(layout(&dst), |(_, core, _)| core);
    let core_regions = regions(core);
    let mut checked = 0;
    for (entry, borrowed, at) in [
        (&artifact.lhs_transform, artifact.lhs_borrowed, &sites.lhs),
        (&artifact.rhs_transform, artifact.rhs_borrowed, &sites.rhs),
    ] {
        if borrowed {
            continue;
        }
        let operand = regions((entry.space.structure(), entry.space.nout()));
        for (region, device) in operand.iter().zip(at.iter()) {
            let Some(index) = core_regions
                .iter()
                .position(|core| core.coupled() == region.coupled() && !core.range().is_empty())
            else {
                continue;
            };
            if !region.range().is_empty() {
                assert_eq!(*device, sites.destination[index]);
                checked += 1;
            }
        }
    }
    assert!(checked > 0, "a copied operand region read by a GEMM");
}

/// A device whose three core buffers (destination and both operands) are
/// each the whole payload at canonical offsets, a resident part or a staged
/// view, replays the parent plan itself (shared, not rebuilt), with values
/// bitwise equal to the rebuilt restriction's; every other share gets a
/// rebuilt plan. Core (also with forced sites and a staged operand), CopyC
/// and DynamicTree (copied sources, U(1) and SU(2)) routes, on inexact data.
#[test]
fn whole_device_shares_plan() {
    let [l, r] = sector_fixture();
    let (core, core_dst) = plan_sector_fixture(&l, &r, false);
    let u1 = Arc::new(U1FusionRule);
    let v = || u1_leg(false);
    let square = space(&u1, vec![v(), v()], vec![v(), v()]);
    let mut partial = [0; 4];
    partial[0] = whole_device_case("U1 core", &core, layout(&core_dst), layout(&l), layout(&r));
    let order = OutputAxisOrder::from_axes(&[1, 0, 3, 2]);
    let copy_dst = BoundDynamicFusionMapSpace::contracted_multiplicity_free_ordered(
        &square,
        &square,
        &[3, 2],
        &[1, 0],
        order,
    )
    .unwrap();
    let copy = Context::<f64>::default()
        .plan_contract(
            &mut symtn_dense::CpuEngine::serial(),
            &copy_dst,
            FusionOperand::direct(square.space()),
            FusionOperand::direct(square.space()),
            &[3, 2],
            &[1, 0],
            &[1, 0, 3, 2],
        )
        .unwrap();
    assert_eq!(kind(&copy), RouteKind::CopyC);
    partial[1] = whole_device_case(
        "U1 CopyC",
        &copy,
        layout(&copy_dst),
        layout(&square),
        layout(&square),
    );
    partial[2] = whole_tree_case("U1 tree", u1_case());
    partial[3] = whole_tree_case("SU2 tree", su2_case());

    // Forced destination sites on the Host with the rhs partly remote: every
    // job runs on the Host and reads every rhs region, so the rhs is a
    // staged view of the whole payload at canonical offsets, and the plan
    // is shared.
    let stages = core
        .stages(layout(&core_dst), layout(&l), layout(&r))
        .unwrap();
    let (l_at, r_at) = ([HOST; 3], [HOST, GPU, HOST]);
    let forced = [HOST; 4];
    let sites = stages.core_sites(&l_at, &r_at, Some(&forced)).unwrap();
    let part = stages.restrict(&sites, &l_at, &r_at, HOST, None).unwrap();
    assert!(
        matches!(part.rhs, SubsetSource::View { .. }),
        "a partly remote rhs is staged"
    );
    assert!(share_case(
        "U1 core, forced, staged rhs",
        &stages,
        (layout(&core_dst), layout(&l), layout(&r)),
        (&l_at, &r_at),
        Some(&forced),
        HOST,
    ));
    // The U(1) tree fixture puts every region of all three core sides on
    // one device at both residencies, so it has no partial share.
    assert!(
        partial[0] > 0 && partial[1] > 0 && partial[3] > 0,
        "{partial:?}"
    );
}

/// [`whole_device_case`] on a DynamicTree fixture.
fn whole_tree_case<R>(name: &str, case: Case<R>) -> usize
where
    R: MultiplicityFreeRigidSymbols<Scalar = f64>
        + crate::TreeTransformRuleCacheKey<Key = RuleIdentity>,
{
    let dst = case.dst();
    let resolution = Context::<f64>::default()
        .plan_contract(
            &mut symtn_dense::CpuEngine::serial(),
            &dst,
            FusionOperand::direct(case.lhs.space()),
            FusionOperand::direct(case.rhs.space()),
            &case.lhs_axes,
            &case.rhs_axes,
            &case.output_axes,
        )
        .unwrap();
    assert_eq!(kind(&resolution), RouteKind::DynamicTree, "{name}");
    whole_device_case(
        name,
        &resolution,
        layout(&dst),
        layout(&case.lhs),
        layout(&case.rhs),
    )
}

/// Inexact payload: no product of two entries is a small integer.
fn inexact(len: usize, salt: usize) -> Vec<f64> {
    data(len, salt)
        .into_iter()
        .map(|value| value / 3.0 + 0.1)
        .collect()
}

/// One device's core buffers in plan order (destination, left, right): each
/// region's start in it and its length, read off the part the way the
/// executor fills it. A copied operand is the core-layout buffer its source
/// transform writes on its job sites; a borrowed one is the resident part
/// or the staged view `restrict` names.
type Buffers = [(Vec<Option<usize>>, usize); 3];

fn buffers(
    stages: &ContractStages<'_, f64>,
    sites: &CoreSites,
    (lhs_at, rhs_at): (&[Device], &[Device]),
    device: Device,
    part: &PartRoute<f64>,
) -> Buffers {
    let ContractRoute::Part(route) = &part.resolution.route else {
        unreachable!("restrict returns a part");
    };
    let (_, [dst, left, right]) = stages.plan_sides();
    let (lhs, rhs) = if route.swapped {
        (right, left)
    } else {
        (left, right)
    };
    let operand = |regions: &[CoupledSectorRegion],
                   copied: bool,
                   site: &[Device],
                   stored: &[Device],
                   read: &SubsetSource| match (copied, read) {
        (true, _) => starts(regions, site, device),
        (false, SubsetSource::Part) => starts(regions, stored, device),
        (false, SubsetSource::View { regions: view, len }) => {
            let mut starts = vec![None; regions.len()];
            for &(region, offset) in view.iter() {
                starts[region] = Some(offset);
            }
            (starts, *len)
        }
    };
    let lhs = operand(
        lhs,
        route.lhs_source.is_some(),
        &sites.lhs,
        lhs_at,
        &part.lhs,
    );
    let rhs = operand(
        rhs,
        route.rhs_source.is_some(),
        &sites.rhs,
        rhs_at,
        &part.rhs,
    );
    let (left, right) = if route.swapped {
        (rhs, lhs)
    } else {
        (lhs, rhs)
    };
    [starts(dst, &sites.destination, device), left, right]
}

/// The sharing rule: each buffer is the whole payload of the plan's side,
/// every region at its canonical offset.
fn whole(stages: &ContractStages<'_, f64>, buffers: &Buffers) -> bool {
    let (parent, sides) = stages.plan_sides();
    sides.iter().zip(buffers).zip(parent.member_lens()).all(
        |((regions, (starts, len)), whole_len)| {
            *len == whole_len
                && regions
                    .iter()
                    .zip(starts)
                    .all(|(region, &start)| start == Some(region.range().start))
        },
    )
}

/// `device`'s share at the given residency (and forced destination sites):
/// whether its plan is the parent's, and, when it is, that its values equal
/// bitwise those of a part carrying the rebuilt restriction. Returns whether
/// the rule says the buffers are whole.
fn share_case(
    name: &str,
    stages: &ContractStages<'_, f64>,
    (dst, lhs, rhs): (Layout<'_>, Layout<'_>, Layout<'_>),
    (lhs_at, rhs_at): (&[Device], &[Device]),
    forced: Option<&[Device]>,
    device: Device,
) -> bool {
    let sites = stages.core_sites(lhs_at, rhs_at, forced).unwrap();
    let part = stages
        .restrict(&sites, lhs_at, rhs_at, device, None)
        .unwrap();
    let buffers = buffers(stages, &sites, (lhs_at, rhs_at), device, &part);
    let whole = whole(stages, &buffers);
    let (parent, sides) = stages.plan_sides();
    let ContractRoute::Part(route) = &part.resolution.route else {
        unreachable!("restrict returns a part");
    };
    assert_eq!(
        Arc::ptr_eq(&route.plan, parent),
        whole,
        "{name}, {device:?}: shared exactly when whole"
    );
    if !whole {
        return false;
    }
    let [(dst_starts, dst_len), (left_starts, left_len), (right_starts, right_len)] = &buffers;
    let rebuilt = parent
        .restrict(
            &sites.jobs,
            (sides[0], dst_starts, *dst_len),
            (sides[1], left_starts, *left_len),
            (sides[2], right_starts, *right_len),
        )
        .unwrap();
    let mut rebuilt_part = (**route).clone();
    rebuilt_part.plan = Arc::new(rebuilt);
    let rebuilt = StorageContractResolution::new(ContractRoute::Part(Box::new(rebuilt_part)));
    let core = stages.output().map_or(dst, |(_, core, _)| core);
    let (lhs_data, rhs_data) = (
        inexact(lhs.0.required_len().unwrap(), 1),
        inexact(rhs.0.required_len().unwrap(), 3),
    );
    let left = read(&part.lhs, (lhs, &lhs_data), lhs_at, device);
    let right = read(&part.rhs, (rhs, &rhs_data), rhs_at, device);
    let run = |resolution: &StorageContractResolution<f64>| {
        let mut out = vec![f64::NAN; *dst_len];
        Context::<f64>::default()
            .execute_contract_resolution_host(
                &mut symtn_dense::CpuEngine::serial(),
                resolution,
                (core.0, &mut out),
                (lhs.0, &left),
                (rhs.0, &right),
                1.0,
                ContractDestinationInit::Axpby(0.0),
            )
            .unwrap();
        out.into_iter().map(f64::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(run(&part.resolution), run(&rebuilt), "{name}: values");
    true
}

/// [`whole_device_shares_plan`] on one planned route: all on the Host
/// shares, then every share at the Halves and Alternate residencies
/// follows the rule. Returns how many shares were not whole.
fn whole_device_case(
    name: &str,
    resolution: &StorageContractResolution<f64>,
    dst: Layout<'_>,
    lhs: Layout<'_>,
    rhs: Layout<'_>,
) -> usize {
    let stages = resolution.stages(dst, lhs, rhs).unwrap();
    let layouts = (dst, lhs, rhs);
    let (lhs_count, rhs_count) = (regions(lhs).len(), regions(rhs).len());
    let (lhs_host, rhs_host) = (vec![HOST; lhs_count], vec![HOST; rhs_count]);
    assert!(
        share_case(name, &stages, layouts, (&lhs_host, &rhs_host), None, HOST),
        "{name}: all on the Host is whole"
    );
    let mut partial = 0;
    for residency in [Residency::Halves, Residency::Alternate] {
        let (lhs_at, rhs_at) = (residency.devices(lhs_count), residency.devices(rhs_count));
        let sites = stages.core_sites(&lhs_at, &rhs_at, None).unwrap();
        for device in GROUPS.into_iter().filter(|d| sites.destination.contains(d)) {
            if !share_case(name, &stages, layouts, (&lhs_at, &rhs_at), None, device) {
                partial += 1;
            }
        }
    }
    partial
}
