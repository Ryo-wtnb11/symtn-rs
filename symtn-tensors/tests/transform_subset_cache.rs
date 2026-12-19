//! The cached per-device restriction of a completed transformer
//! (`tree_transform_subset`): a warm lookup allocates nothing, and a parent
//! the cache refused publishes no restriction.

use std::sync::Arc;
use symtn_dense::Engine;

use symtn_core::{
    Device, FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg, StructureCacheKind,
    U1FusionRule, U1Irrep,
};
use symtn_tensors::{
    tree_transform_subset, BoundDynamicFusionMapSpace, RegionDevices,
    TreeTransformExecutionContext, TreeTransformOperation, TreeTransformStructure,
};

use crate::counting_alloc;

const KIND: StructureCacheKind = StructureCacheKind::CompletedTreeTransformer;

/// U(1) charges `-reach..=reach`, degeneracy two for charge zero.
fn leg(reach: i32) -> SectorLeg {
    SectorLeg::new(
        (-reach..=reach).map(|charge| {
            (
                SectorId::from(U1Irrep::new(charge).unwrap()),
                if charge == 0 { 2 } else { 1 },
            )
        }),
        false,
    )
}

/// The codomain swap `[v, v] ← [v]` → `[v, v] ← [v]` and its split sides.
/// Why a swap: the refusal test needs the parent's charge above its Host
/// restriction's, and a restriction also charges its bound structures while
/// the core charge holds no per-job schedule tables, so the Host part must
/// read few source regions; a swap keeps each coupled sector, so it reads one.
fn stage(engine: &mut dyn Engine) -> (TreeTransformStructure<f64>, usize, usize) {
    let source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(U1FusionRule),
        FusionTreeHomSpace::new(
            FusionProductSpace::new([leg(8), leg(8)]),
            FusionProductSpace::new([leg(8)]),
        ),
    )
    .unwrap();
    let mut context = TreeTransformExecutionContext::<f64>::default();
    let staged = context
        .stage_tree_transform_multiplicity_free_in(
            engine,
            symtn_tensors::FusionSource::Direct(&source),
            source.space().required_len(),
            &TreeTransformOperation::permute([1, 0], [2]),
        )
        .unwrap();
    (staged.structure().clone(), staged.nout(), 2)
}

/// Destination region 0 on the Host, everything else on `Cuda(0)`: the
/// Host restriction is one small region and the view of its sources.
fn devices(
    transform: &TreeTransformStructure<f64>,
    dst_nout: usize,
    src_nout: usize,
) -> (Vec<Device>, Vec<Device>) {
    let count = |structure: &symtn_core::BlockStructure, nout| {
        structure
            .coupled_sector_regions(nout)
            .unwrap()
            .unwrap()
            .len()
    };
    let dst = (0..count(transform.dst_structure(), dst_nout))
        .map(|region| {
            if region == 0 {
                Device::Host
            } else {
                Device::Cuda(0)
            }
        })
        .collect();
    let src = vec![Device::Cuda(0); count(transform.src_structure(), src_nout)];
    (dst, src)
}

fn lookup(
    transform: &TreeTransformStructure<f64>,
    (dst_nout, src_nout): (usize, usize),
    (dst, src): &(Vec<Device>, Vec<Device>),
) -> Arc<symtn_operations::TreeTransformSubset<f64>> {
    tree_transform_subset(
        transform,
        RegionDevices {
            nout: dst_nout,
            devices: dst,
        },
        RegionDevices {
            nout: src_nout,
            devices: src,
        },
        Device::Host,
    )
    .unwrap()
}

#[test]
fn warm_subset_lookup_allocates_nothing() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = counting_alloc::serial();
    symtn_core::clear_structure_caches();
    let (transform, dst_nout, src_nout) = stage(engine);
    assert!(transform.is_cached());
    let layout = devices(&transform, dst_nout, src_nout);
    let first = lookup(&transform, (dst_nout, src_nout), &layout);
    let (warm, allocs) =
        counting_alloc::measure(|| lookup(&transform, (dst_nout, src_nout), &layout));
    assert!(Arc::ptr_eq(&first, &warm));
    assert_eq!(allocs.calls, 0);
}

/// A parent core heavier than the cache admits gets a new identity on every
/// call, so a restriction keyed on it is never published, even one small
/// enough to be admitted.
#[test]
fn refused_parent_publishes_no_subset() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let _serial = counting_alloc::serial();
    let budget = symtn_core::structure_cache_info(KIND).byte_budget();
    let charged = || symtn_core::structure_cache_info(KIND).charged_bytes();
    symtn_core::clear_structure_caches();
    let (transform, dst_nout, src_nout) = stage(engine);
    let layout = devices(&transform, dst_nout, src_nout);
    let parent = charged();
    lookup(&transform, (dst_nout, src_nout), &layout);
    let subset = charged() - parent;
    assert!(
        subset > 0 && subset < parent,
        "subset {subset} B, parent {parent} B"
    );

    // The smallest budget whose largest admitted entry holds the subset.
    let max_entry = |bytes| {
        symtn_core::set_structure_cache_byte_budget(KIND, bytes);
        symtn_core::structure_cache_info(KIND).max_entry_bytes()
    };
    let (mut lo, mut hi) = (1u64, budget);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if max_entry(mid) >= subset {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert!(max_entry(lo) < parent);

    symtn_core::clear_structure_caches();
    let (transform, dst_nout, src_nout) = stage(engine);
    assert!(!transform.is_cached());
    lookup(&transform, (dst_nout, src_nout), &layout);
    assert_eq!(symtn_core::structure_cache_info(KIND).entries(), 0);
    symtn_core::set_structure_cache_byte_budget(KIND, budget);
}
