//! A planned contraction route replayed over a Host + Host group: per group
//! the source transforms restricted to its core-operand part (their θ list
//! rebased), the core plan restricted to its parts, then the output
//! transform restricted to its destination part. Reassembled, the result
//! equals the unpartitioned contraction, whose values the existing suites
//! check against dense expansion and TensorKit's `blas_contract!` steps.
//!
//! The second group carries the label `Device::Cuda(0)` but runs on a CPU
//! engine: every restriction is structural, so the label only names a
//! part. A caller's operand lives in alternating regions; the core site of
//! each coupled sector alternates, or the first half sits on the Host and
//! the rest on the second group, so source and output transforms read through views where the
//! residencies differ.

use super::*;
use crate::contract::backend::TensorContractWorkspace;
use crate::contract::dynamic::DynamicFusionTransformedSourceEntry;
use crate::contract::fusion_block::BackendRank2Gemm;
use crate::contract::resolution::ContractRoute;
use crate::contract::StorageContractResolution;
use crate::{tree_transform_subset, RegionDevices, TreeTransformStructure};
use symtn_core::{BlockStructure, CoupledSectorRegion, Device};
use symtn_operations::{
    FusionBlockContractPlan, FusionBlockContractWorkspace, SubsetSource, TreeTransformBackend,
    TreeTransformWorkspace,
};

const GROUPS: [Device; 2] = [Device::Host, Device::Cuda(0)];

/// Exactly representable payload in `{-2, ..., 2}`.
fn data(len: usize, salt: usize) -> Vec<f64> {
    (0..len)
        .map(|index| ((index * 7 + salt) % 5) as f64 - 2.0)
        .collect()
}

fn regions(structure: &BlockStructure, nout: usize) -> Arc<[CoupledSectorRegion]> {
    structure.coupled_sector_regions(nout).unwrap().unwrap()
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

fn alternate(count: usize) -> Vec<Device> {
    (0..count).map(|region| GROUPS[region % 2]).collect()
}

/// The core site of each core-destination region.
#[derive(Clone, Copy, Debug)]
enum Sites {
    Alternate,
    /// The first half on the Host, the rest on the second group.
    Halves,
}

impl Sites {
    fn devices(self, count: usize) -> Vec<Device> {
        match self {
            Self::Alternate => alternate(count),
            Self::Halves => (0..count)
                .map(|region| GROUPS[usize::from(region >= count / 2)])
                .collect(),
        }
    }
}

/// A structure at its codomain split.
type Layout<'a> = (&'a Arc<BlockStructure>, usize);

/// A source transform, the payload layout it reads and its θ list.
type Source<'a> = (
    &'a TreeTransformStructure<f64>,
    Layout<'a>,
    &'a [(usize, f64)],
);

/// One core operand: the layout the core reads, the caller's payload, and
/// the source transform copying the payload into that layout (with its θ
/// list and the payload's layout), if any.
struct Operand<'a> {
    core: Layout<'a>,
    payload: &'a [f64],
    source: Option<Source<'a>>,
}

/// A route's stages with every split they are read at; operands in the
/// core plan's order.
struct Stages<'a> {
    core_dst: Layout<'a>,
    left: Operand<'a>,
    right: Operand<'a>,
    plan: &'a FusionBlockContractPlan<f64>,
    /// The output transform and the caller's destination layout.
    output: Option<(&'a TreeTransformStructure<f64>, Layout<'a>)>,
}

/// `transform` restricted to `device` and replayed into a zeroed part,
/// reading the source part in place or a view gathered from `src_whole`;
/// `theta` is rebased onto the part.
fn transform_part(
    engine: &mut dyn Engine,
    transform: &TreeTransformStructure<f64>,
    (dst, dst_devices): (Layout<'_>, &[Device]),
    (src, src_devices, src_whole): (Layout<'_>, &[Device], &[f64]),
    device: Device,
    theta: &[(usize, f64)],
) -> (Vec<Option<usize>>, usize, Vec<f64>) {
    let dst_regions = regions(dst.0, dst.1);
    let src_regions = regions(src.0, src.1);
    let (dst_starts, len) = starts(&dst_regions, dst_devices, device);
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
    let source = match subset.source() {
        SubsetSource::Part => {
            let (src_starts, src_len) = starts(&src_regions, src_devices, device);
            gather(src_whole, &src_regions, &src_starts, src_len)
        }
        SubsetSource::View { regions, len } => {
            let mut view = vec![f64::NAN; *len];
            for &(region, offset) in regions.iter() {
                let range = src_regions[region].range();
                view[offset..offset + range.len()].copy_from_slice(&src_whole[range]);
            }
            view
        }
    };
    let mut rebased = Vec::new();
    subset.destination_scales(theta, &mut rebased);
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
            &rebased,
        )
        .unwrap();
    (dst_starts, len, part)
}

/// The route over both groups, reassembled in canonical order.
fn partitioned(stages: &Stages<'_>, sites: Sites) -> Vec<f64> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let core_regions = regions(stages.core_dst.0, stages.core_dst.1);
    let core_devices = sites.devices(core_regions.len());
    // An operand region follows the core site of its coupled sector; one
    // no destination sector has is never read.
    let by_site = |regions: &[CoupledSectorRegion]| -> Vec<Device> {
        regions
            .iter()
            .map(|region| {
                core_regions
                    .iter()
                    .position(|core| core.coupled() == region.coupled())
                    .map_or(Device::Host, |index| core_devices[index])
            })
            .collect()
    };
    let mut core_out = vec![f64::NAN; stages.core_dst.0.required_len().unwrap()];
    for device in GROUPS {
        let mut side = |operand: &Operand<'_>| {
            let core = regions(operand.core.0, operand.core.1);
            let (starts, len, buffer) = match operand.source {
                Some((transform, payload, theta)) => transform_part(
                    engine,
                    transform,
                    (operand.core, &by_site(&core)),
                    (
                        payload,
                        &alternate(regions(payload.0, payload.1).len()),
                        operand.payload,
                    ),
                    device,
                    theta,
                ),
                // A borrowed operand is read from one buffer holding every
                // region; the regions this group does not read stay unread.
                None => (
                    core.iter()
                        .map(|region| Some(region.range().start))
                        .collect(),
                    operand.payload.len(),
                    operand.payload.to_vec(),
                ),
            };
            (core, starts, len, buffer)
        };
        let (left_regions, left_starts, left_len, left) = side(&stages.left);
        let (right_regions, right_starts, right_len, right) = side(&stages.right);
        let (dst_starts, dst_len) = starts(&core_regions, &core_devices, device);
        let part = stages
            .plan
            .restrict(
                (&core_regions, &dst_starts, dst_len),
                (&left_regions, &left_starts, left_len),
                (&right_regions, &right_starts, right_len),
            )
            .unwrap();
        let mut out = vec![0.0; dst_len];
        part.execute_raw_zeroed(
            engine,
            &mut crate::StridedHostKernelAdapter::default(),
            &mut BackendRank2Gemm::<_, _, f64>::new(
                &mut DenseTreeTransformOperations::default(),
                &mut TensorContractWorkspace::default(),
            ),
            &mut FusionBlockContractWorkspace::default(),
            stages.core_dst.0,
            &mut out,
            stages.left.core.0,
            &left,
            stages.right.core.0,
            &right,
            1.0,
        )
        .unwrap();
        scatter(&mut core_out, &out, &core_regions, &dst_starts);
    }
    let Some((transform, dst)) = stages.output else {
        return core_out;
    };
    let dst_regions = regions(dst.0, dst.1);
    let dst_devices = alternate(dst_regions.len());
    let mut out = vec![f64::NAN; dst.0.required_len().unwrap()];
    for device in GROUPS {
        let (starts, _, part) = transform_part(
            engine,
            transform,
            (dst, &dst_devices),
            (stages.core_dst, &core_devices, &core_out),
            device,
            &[],
        );
        scatter(&mut out, &part, &dst_regions, &starts);
    }
    out
}

/// The stages of `resolution`. `lhs` and `rhs` are the stored payloads at
/// their own splits (a lazy adjoint's parent); `temporary_nout` is the
/// CopyC temporary's split.
fn stages<'a>(
    resolution: &'a StorageContractResolution<f64>,
    dst: Layout<'a>,
    lhs: (Layout<'a>, &'a [f64]),
    rhs: (Layout<'a>, &'a [f64]),
    temporary_nout: usize,
) -> Stages<'a> {
    let borrowed = |(core, payload): (Layout<'a>, &'a [f64])| Operand {
        core,
        payload,
        source: None,
    };
    let order = |swapped: bool| {
        if swapped {
            (borrowed(rhs), borrowed(lhs))
        } else {
            (borrowed(lhs), borrowed(rhs))
        }
    };
    match &resolution.route {
        ContractRoute::Core { plan, swapped } => {
            let (left, right) = order(*swapped);
            Stages {
                core_dst: dst,
                left,
                right,
                plan,
                output: None,
            }
        }
        ContractRoute::CopyC(copy) => {
            let (left, right) = order(copy.swapped);
            Stages {
                core_dst: (&copy.temporary, temporary_nout),
                left,
                right,
                plan: &copy.core,
                output: Some((&copy.transform, dst)),
            }
        }
        ContractRoute::DynamicTree(artifact) => {
            let [lhs_scales, rhs_scales] = artifact.stage_scales();
            let operand = |entry: &'a DynamicFusionTransformedSourceEntry<f64>,
                           borrowed: bool,
                           (payload, data): (Layout<'a>, &'a [f64]),
                           theta| {
                let space = &entry.space;
                match borrowed {
                    true if entry.core_is_storage_adjoint => Operand {
                        core: (&entry.replay_structure, space.nin()),
                        payload: data,
                        source: None,
                    },
                    true => Operand {
                        core: (space.structure(), space.nout()),
                        payload: data,
                        source: None,
                    },
                    false => Operand {
                        core: (space.structure(), space.nout()),
                        payload: data,
                        source: Some((
                            entry.transform_structure.as_ref().unwrap(),
                            (&entry.replay_structure, payload.1),
                            theta,
                        )),
                    },
                }
            };
            let (left, right) = artifact.core_order(
                operand(
                    &artifact.lhs_transform,
                    artifact.lhs_borrowed,
                    lhs,
                    lhs_scales,
                ),
                operand(
                    &artifact.rhs_transform,
                    artifact.rhs_borrowed,
                    rhs,
                    rhs_scales,
                ),
            );
            let core_dst = artifact.core_dst.as_ref();
            Stages {
                core_dst: core_dst
                    .map_or(dst, |entry| (entry.space.structure(), entry.space.nout())),
                left,
                right,
                plan: &artifact.block_plan,
                output: core_dst.map(|entry| (&entry.output_transform_structure, dst)),
            }
        }
    }
}

fn kind(resolution: &StorageContractResolution<f64>) -> RouteKind {
    match resolution.route {
        ContractRoute::Core { .. } => RouteKind::Core,
        ContractRoute::CopyC(_) => RouteKind::CopyC,
        ContractRoute::DynamicTree(_) => RouteKind::DynamicTree,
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
/// checks the partitioned replay at both site patterns against the
/// unpartitioned eager contraction. Returns the resolution.
fn check<R>(
    name: &str,
    route: RouteKind,
    (lhs, lhs_stored, lhs_lazy): Side<'_, R>,
    (rhs, rhs_stored, rhs_lazy): Side<'_, R>,
    (lhs_axes, rhs_axes, output): (&[usize], &[usize], &[usize]),
) -> StorageContractResolution<f64>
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
    // The CopyC temporary is the core's own default output: its codomain
    // is the first core operand's open legs, equal on both sides here.
    let open = lhs.space().rank() - lhs_axes.len();
    if route == RouteKind::CopyC {
        assert_eq!(open, rhs.space().rank() - rhs_axes.len(), "{name}");
    }
    let stages = stages(
        &resolution,
        layout(&dst),
        (layout(lhs_stored), &lhs_data),
        (layout(rhs_stored), &rhs_data),
        open,
    );
    for sites in [Sites::Alternate, Sites::Halves] {
        assert_close(
            &partitioned(&stages, sites),
            &whole,
            &format!("{name}, {sites:?}"),
        );
    }
    resolution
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
/// when that declines. The oracle is its unpartitioned replay. One site
/// pattern: with two sectors, alternating and halves are one partition.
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
    let operand = |payload| Operand {
        core: (structure, 2),
        payload,
        source: None,
    };
    let stages = Stages {
        core_dst: (structure, 2),
        left: operand(&lhs),
        right: operand(&rhs),
        plan: &plan,
        output: None,
    };
    assert_close(
        &partitioned(&stages, Sites::Alternate),
        &whole,
        "multiplicity",
    );
}

/// Core (U(1) with a dual contracted leg, swapped, and a borrowed SU(2)
/// storage adjoint), CopyC (U(1), SU(2)) and DynamicTree (U(1) with source
/// and output transforms, a dual leg, SU(2)) routes, plus a multiplicity
/// core: partitioned at alternating and split core sites, each equals the
/// unpartitioned contraction.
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

    multiplicity_core();
}

/// A twisted fZ2 ⊠ U(1) DynamicTree contraction (a nonempty θ list on its
/// source transform), partitioned, equals the unpartitioned contraction.
#[test]
fn fermionic_tree() {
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
    );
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
    let resolution = check(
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
