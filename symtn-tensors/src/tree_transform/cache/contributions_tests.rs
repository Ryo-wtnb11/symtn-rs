//! The cached region-pair contribution table: equality with the per-entry
//! walk and with hand-counted sums, a warm lookup's work, and the entry's
//! charge.

use std::sync::Arc;

use symtn_core::{
    CoupledSectorRegion, Device, FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg,
    StructureCacheKind,
};
use symtn_operations::{follow_data, take_layout_entry_visits, TreeTransformBlock};

use super::{tree_transform_contributions, ContributionKey};
use crate::su2::su2_rule;
use crate::tree_transform::cache::{TreeTransformPlanning, ENTRY_OVERHEAD_BYTES};
use crate::{BoundDynamicFusionMapSpace, TreeTransformOperation, TreeTransformStructure};

const H: Device = Device::Host;
const G: Device = Device::Cuda(0);

/// A resident SU(2) transform and the splits its regions are read at.
struct Case {
    transform: TreeTransformStructure<f64>,
    dst_nout: usize,
    src_nout: usize,
}

/// An SU(2) leg with `(sector id, degeneracy)` entries.
fn leg(sectors: &[(usize, usize)]) -> SectorLeg {
    SectorLeg::new(sectors.iter().map(|&(id, d)| (SectorId::new(id), d)), false)
}

/// `operation` on a canonical `codomain ← domain` space, from the
/// completed-transformer cache (canonical structures, so it is resident).
fn case(
    codomain: Vec<SectorLeg>,
    domain: Vec<SectorLeg>,
    operation: TreeTransformOperation,
) -> Case {
    let src_nout = codomain.len();
    let source = BoundDynamicFusionMapSpace::from_final_homspace_multiplicity_free(
        Arc::new(su2_rule()),
        FusionTreeHomSpace::new(
            FusionProductSpace::new(codomain),
            FusionProductSpace::new(domain),
        ),
    )
    .unwrap();
    let destination = source.transformed_multiplicity_free(&operation).unwrap();
    let transform = TreeTransformPlanning::default()
        .resolve_tree_pair(
            &mut symtn_dense::CpuEngine::serial(),
            &su2_rule(),
            &operation,
            destination.space().structure(),
            source.space().structure(),
            false,
        )
        .unwrap();
    Case {
        transform,
        dst_nout: destination.space().nout(),
        src_nout,
    }
}

/// `[V, V, V] ← [V]` (V: spin 0 twice, 1/2 and 1 once each) with its last
/// two codomain legs exchanged: an F-move across the inner line, so the
/// transform has Multi blocks.
fn multi() -> Case {
    let v = || leg(&[(0, 2), (1, 1), (2, 1)]);
    case(
        vec![v(), v(), v()],
        vec![v()],
        TreeTransformOperation::permute([0, 2, 1], [3]),
    )
}

/// `[V, V] ← [V]` (V: spin 0 `d0` times, spin 1 `d1` times) repartitioned
/// to `[V] ← [V, V]`, whose coupled sector is the first leg's, so each
/// destination region is fed by both source regions.
fn repartition(d0: usize, d1: usize) -> Case {
    let v = || leg(&[(0, d0), (2, d1)]);
    case(
        vec![v(), v()],
        vec![v()],
        TreeTransformOperation::permute([0], [2, 1]),
    )
}

fn regions(case: &Case) -> [Arc<[CoupledSectorRegion]>; 2] {
    [
        (case.transform.dst_structure(), case.dst_nout),
        (case.transform.src_structure(), case.src_nout),
    ]
    .map(|(structure, nout)| structure.coupled_sector_regions(nout).unwrap().unwrap())
}

fn table(case: &Case) -> Vec<(usize, usize, usize)> {
    tree_transform_contributions(&case.transform, case.dst_nout, case.src_nout)
        .unwrap()
        .iter()
        .collect()
}

/// Per block, each source entry once per destination region its rows hit,
/// in block order, unsorted and unsummed.
fn walk(case: &Case) -> Vec<(usize, usize, usize)> {
    let [dst, src] = regions(case);
    let layouts = case.transform.layouts();
    let region = |regions: &[CoupledSectorRegion], entry: usize| {
        let offset = layouts.entry(entry).offset as usize;
        regions
            .iter()
            .position(|region| region.range().contains(&offset))
    };
    let mut walk = Vec::new();
    for block in case.transform.blocks() {
        let (dst_entries, src_entries) = match *block {
            TreeTransformBlock::Single {
                dst_layout,
                src_layout,
                ..
            } => (dst_layout..dst_layout + 1, src_layout..src_layout + 1),
            TreeTransformBlock::Multi {
                dst_layout_start,
                dst_count,
                src_layout_start,
                src_count,
                ..
            } => (
                dst_layout_start..dst_layout_start + dst_count,
                src_layout_start..src_layout_start + src_count,
            ),
        };
        let mut rows: Vec<usize> = dst_entries.filter_map(|e| region(&dst, e)).collect();
        rows.sort_unstable();
        rows.dedup();
        for entry in src_entries {
            if let Some(s) = region(&src, entry) {
                let elements = layouts.entry(entry).element_count;
                walk.extend(rows.iter().map(|&r| (r, s, elements)));
            }
        }
    }
    walk
}

/// The cached table is the per-entry walk sorted by `(destination, source)`
/// with equal pairs summed, and every placement of the source regions (all
/// two-device ones and a three-device one) reads the same residency from
/// either: on a Multi fixture and on repartitions whose destination regions
/// are each fed by two source regions.
#[test]
fn table_matches_walk() {
    let multi = multi();
    assert!(multi
        .transform
        .blocks()
        .iter()
        .any(|block| matches!(block, TreeTransformBlock::Multi { .. })));
    for case in [multi, repartition(2, 1), repartition(1, 1)] {
        let raw = walk(&case);
        let mut summed: Vec<(usize, usize, usize)> = Vec::new();
        let mut sorted = raw.clone();
        sorted.sort_unstable_by_key(|&(r, s, _)| (r, s));
        for (r, s, elements) in sorted {
            match summed.last_mut() {
                Some(last) if (last.0, last.1) == (r, s) => last.2 += elements,
                _ => summed.push((r, s, elements)),
            }
        }
        let table = table(&case);
        assert_eq!(table, summed);
        let [dst, src] = regions(&case);
        let mut placements: Vec<Vec<Device>> = (0..1usize << src.len())
            .map(|mask| (0..src.len()).map(|s| [H, G][(mask >> s) & 1]).collect())
            .collect();
        placements.push(
            (0..src.len())
                .map(|s| [Device::Cuda(1), H, G][s % 3])
                .collect(),
        );
        for devices in placements {
            assert_eq!(
                follow_data(dst.len(), &devices, table.iter().copied()),
                follow_data(dst.len(), &devices, raw.iter().copied()),
                "{devices:?}"
            );
        }
    }
}

/// Hand counts of the repartition: destination region 0 (`0 ← ..`) reads
/// `(0,0→0 ← 0)`, `d0³`, from source region 0 and `(0,1→1 ← 1)`, `d0·d1²`,
/// from region 1; region 1 reads `(1,1→0 ← 0)`, `d0·d1²`, from region 0 and
/// `(1,0→1 ← 1)` + `(1,1→1 ← 1)`, `d0·d1² + d1³`, from region 1. At
/// `d0 = d1 = 1` region 0 is a tie, which goes to source region 0's device.
#[test]
fn repartition_table() {
    let two_one = repartition(2, 1);
    assert_eq!(
        table(&two_one),
        [(0, 0, 8), (0, 1, 2), (1, 0, 2), (1, 1, 3)]
    );
    let one_one = repartition(1, 1);
    let ones = table(&one_one);
    assert_eq!(ones, [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 2)]);
    assert_eq!(&*follow_data(2, &[G, H], ones.iter().copied()), [G, H]);
    assert_eq!(&*follow_data(2, &[H, G], ones.iter().copied()), [H, G]);
}

/// A warm lookup returns the resident table without visiting a layout
/// entry, so its work does not grow with the transform.
#[test]
fn warm_lookup_visits_no_entry() {
    let _guard = crate::test_support::CACHE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Case { transform, .. } = multi();
    let cold = tree_transform_contributions(&transform, 3, 3).unwrap();
    take_layout_entry_visits();
    let warm = tree_transform_contributions(&transform, 3, 3).unwrap();
    assert_eq!(take_layout_entry_visits(), 0);
    assert!(Arc::ptr_eq(&cold, &warm));
}

/// A published table is one completed-transformer entry charged as its key,
/// the entry overhead, the table value and its pairs; a structure-cache
/// clear removes it.
#[test]
fn entry_charged_and_cleared() {
    if crate::test_support::run_isolated_or_return(
        "SYMTN_TENSORS_CONTRIBUTIONS_CHARGE_ISOLATED",
        "tree_transform::cache::contributions::tests::entry_charged_and_cleared",
    ) {
        return;
    }
    let info = || symtn_core::structure_cache_info(StructureCacheKind::CompletedTreeTransformer);
    let Case { transform, .. } = multi();
    let before = info();
    let table = tree_transform_contributions(&transform, 3, 3).unwrap();
    let after = info();
    let charge = core::mem::size_of::<ContributionKey>()
        + ENTRY_OVERHEAD_BYTES
        + core::mem::size_of::<symtn_operations::RegionContributions>()
        + table.iter().len() * core::mem::size_of::<(u32, u32, usize)>();
    assert_eq!(
        (
            after.entries() - before.entries(),
            after.charged_bytes() - before.charged_bytes()
        ),
        (1, charge as u64)
    );
    symtn_core::clear_structure_caches();
    assert_eq!(info().entries(), 0);
}
