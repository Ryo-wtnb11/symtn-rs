use std::sync::Arc;

use symtn_core::{BlockKey, BlockSpec, BlockStructure};

use super::*;
use crate::{TreeTransformBlockSpec, TreeTransformStructure};

impl SharedPayload for usize {}
impl SharedPayload for &str {}

/// Every Multi block priced buffered, or every one direct.
const BUFFERED: Route = |blocks, _, _| vec![true; blocks.len()];
const DIRECT: Route = |blocks, _, _| vec![false; blocks.len()];
/// A transform's buffered decision for its `[rows, cols, n]` Multi blocks.
type Route = fn(&[[usize; 3]], &[bool], &[bool]) -> Vec<bool>;

fn structure(shapes: Vec<Vec<usize>>) -> Arc<BlockStructure> {
    Arc::new(BlockStructure::packed_column_major(shapes[0].len(), shapes).unwrap())
}

#[test]
fn a_single_block_lowers_to_the_structures_baked_fused_layout() {
    // What: the device move carries the compiled fused triple, not the raw
    // block rank, and the permutation lives in the destination strides.
    let dst_space = structure(vec![vec![2, 3]]);
    let src_space = structure(vec![vec![3, 2]]);
    let compiled = TreeTransformStructure::compile_structures(
        &dst_space,
        &src_space,
        &[TreeTransformBlockSpec::single(0, 0, -1.0_f64).with_source_axes([1, 0])],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();

    assert_eq!(plan.moves.len(), 1);
    let entry = &plan.moves[0];
    assert_eq!(entry.dims.iter().product::<usize>(), 6);
    assert_eq!(entry.dims.len(), entry.dst_strides.len());
    assert_eq!(entry.dims.len(), entry.src_strides.len());
    assert_ne!(entry.dst_strides, entry.src_strides);
    assert_eq!(entry.coefficient, Some(0));
    assert!(plan.zeros.is_empty());
}

#[test]
fn a_multi_block_lowers_to_pack_gemm_and_scatter_over_the_plans_offsets() {
    // What: a recoupling block becomes one pack per source layout, one GEMM
    // whose shape is (element_count, src_count, dst_count), and one scatter
    // per destination layout — with every workspace offset taken from the
    // compile-time recoupling plan, and with no per-column coefficient.
    let dst_space = structure(vec![vec![2, 3], vec![2, 3]]);
    let src_space = structure(vec![vec![3, 2], vec![3, 2], vec![3, 2]]);
    let compiled = TreeTransformStructure::compile_structures(
        &dst_space,
        &src_space,
        &[TreeTransformBlockSpec::multi(
            vec![0, 1],
            vec![0, 1, 2],
            vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .with_source_axes([1, 0])],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();

    assert!(plan.moves.is_empty(), "no Single block");
    assert_eq!(plan.recouplings.len(), 1);
    let entry = &plan.recouplings[0];
    assert_eq!(entry.packs.len(), 3);
    assert_eq!(entry.scatters.len(), 2);
    assert_eq!(entry.job.rows, 6, "element count");
    assert_eq!(entry.job.contracted, 3, "source count");
    assert_eq!(entry.job.cols, 2, "destination count");
    for column in entry.packs.iter().chain(&entry.scatters) {
        assert_eq!(column.coefficient, None, "columns copy unscaled");
        assert_eq!(column.dims.iter().product::<usize>(), 6);
    }
    // Pack i writes column i of the job's source; scatter j reads column j
    // of its destination.
    let packed: Vec<usize> = entry.packs.iter().map(|pack| pack.dst_offset).collect();
    assert_eq!(packed, vec![0, 6, 12]);
    let scattered: Vec<usize> = entry
        .scatters
        .iter()
        .map(|scatter| scatter.src_offset)
        .collect();
    assert_eq!(scattered, vec![0, 6]);
    assert_eq!(plan.workspace_source_len, 18);
    assert_eq!(plan.workspace_destination_len, 12);
    // No device re-pack: the block's matrix is addressed at its own
    // `coefficient_start` in the structure's payload.
    assert_eq!(entry.matrix_offset, 0);
}

#[test]
fn several_multi_blocks_keep_the_recoupling_plans_order_and_offsets() {
    // What: the plan sorts jobs by element count, so its order is not the
    // block order; the device must address each block's columns through the
    // plan's own offsets, and the coefficient ranges must follow the same
    // order so a job's `rhs_offset` names its own matrix.
    let space = structure(vec![
        vec![2, 3],
        vec![2, 3],
        vec![2, 2],
        vec![2, 2],
        vec![2, 2],
    ]);
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[
            // Declared first, but 6 elements wide, so the plan runs it second.
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0_f64, 2.0, 3.0, 4.0]),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], vec![5.0_f64, 6.0, 7.0, 8.0]),
            TreeTransformBlockSpec::single(4, 4, -1.0_f64),
        ],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();

    assert_eq!(plan.moves.len(), 1, "the Single block is still lowered");
    let shapes: Vec<usize> = plan
        .recouplings
        .iter()
        .map(|entry| entry.job.rows)
        .collect();
    assert_eq!(shapes, vec![4, 6], "sorted by element count");
    // Disjoint, contiguous workspace columns in that same order.
    assert_eq!(plan.recouplings[0].job.lhs_offset, 0);
    assert_eq!(plan.recouplings[1].job.lhs_offset, 8);
    assert_eq!(plan.workspace_source_len, 20);
    assert_eq!(plan.workspace_destination_len, 20);
    // The 4-element block was declared second, so its matrix is the second
    // run of the payload although it is the first job of the plan: the
    // device addresses it where the structure put it, not where the host's
    // re-packed scratch would. The payload holds the one Single scalar
    // first, so the matrices start at 1.
    let matrices: Vec<usize> = plan
        .recouplings
        .iter()
        .map(|entry| entry.matrix_offset)
        .collect();
    assert_eq!(matrices, vec![5, 1]);
    assert_eq!(
        compiled.gathered_coefficients(),
        [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
    assert_eq!(plan.recouplings[0].job.rhs_offset, 0);
    assert_eq!(plan.recouplings[1].job.rhs_offset, 4);
}

#[test]
fn the_cache_evicts_the_least_recently_used_beyond_its_entry_cap() {
    // What: the byte budget alone would let an unbounded number of tiny
    // structures accumulate, so the entry cap bounds the cache — and with
    // it the lookup scan — independently of size.
    let structures: Vec<Arc<()>> = (0..DEFAULT_STRUCTURE_CACHE_ENTRIES + 1)
        .map(|_| Arc::new(()))
        .collect();
    let key = |index: usize| StructureKey {
        structure: Arc::downgrade(&structures[index]),
        scalar: TypeId::of::<f64>(),
        context: 3,
        scales: Vec::new(),
    };
    let mut cache = PreparedDeviceCache::new(usize::MAX, DEFAULT_STRUCTURE_CACHE_ENTRIES);
    for index in 0..structures.len() {
        cache.insert(key(index), index, 1);
    }

    assert_eq!(cache.entry_count(), DEFAULT_STRUCTURE_CACHE_ENTRIES);
    assert_eq!(cache.get(&key(0)), None, "the oldest entry was evicted");
    assert_eq!(cache.get(&key(1)), Some(&1));
    assert_eq!(cache.retained_bytes(), DEFAULT_STRUCTURE_CACHE_ENTRIES);
}

#[test]
fn zero_extent_blocks_are_skipped_and_inactive_layouts_are_planned() {
    // What: an untouched destination layout becomes a zero fill sized for
    // the template, and an empty block submits nothing at all.
    let blocks = vec![
        BlockSpec::with_key(BlockKey::ordinal(0), vec![2, 2], vec![1, 2], 0).unwrap(),
        BlockSpec::with_key(BlockKey::ordinal(1), vec![3, 2], vec![1, 3], 4).unwrap(),
        BlockSpec::with_key(BlockKey::ordinal(2), vec![0, 2], vec![1, 1], 10).unwrap(),
    ];
    let space = Arc::new(BlockStructure::from_blocks_with_rank(2, blocks).unwrap());
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[
            TreeTransformBlockSpec::single(0, 0, 1.0_f64),
            TreeTransformBlockSpec::single(2, 2, 1.0_f64),
        ],
    )
    .unwrap();

    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();
    assert_eq!(plan.moves.len(), 1, "the zero-extent block is skipped");
    assert_eq!(plan.zeros.len(), 1, "block 1 is never written");
    // The zero region is the compiled one-sided role: the column-major
    // `[3, 2]` block with strides `[1, 3]` addresses offsets 4..10, the
    // same element set as one fused axis `[6]` of stride 1.
    assert_eq!(plan.zeros[0].dims, vec![6]);
    assert_eq!(plan.zeros[0].strides, vec![1]);
    assert_eq!(plan.zeros[0].offset, 4);
    assert_eq!(plan.max_zero_len, 6);
}

#[test]
fn padded_extent_one_and_rank_zero_inactive_layouts_keep_their_element_sets() {
    // What: a zero region that cannot fuse to one axis keeps the gaps of
    // its padded block — `[2, 1, 3]` with strides `[1, 1, 4]` drops the
    // extent-1 axis and addresses 6, 7, 10, 11, 14, 15 as `[2, 3]` /
    // `[1, 4]` — and a rank-0 block is one element, `[1]` / `[0]`.
    let blocks = vec![
        BlockSpec::with_key(BlockKey::ordinal(0), vec![2, 3, 1], vec![1, 2, 6], 0).unwrap(),
        BlockSpec::with_key(BlockKey::ordinal(1), vec![2, 1, 3], vec![1, 1, 4], 6).unwrap(),
    ];
    let space = Arc::new(BlockStructure::from_blocks_with_rank(3, blocks).unwrap());
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[TreeTransformBlockSpec::single(0, 0, 1.0_f64)],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();
    assert_eq!(plan.zeros.len(), 1);
    assert_eq!(plan.zeros[0].dims, vec![2, 3]);
    assert_eq!(plan.zeros[0].strides, vec![1, 4]);
    assert_eq!(plan.zeros[0].offset, 6);
    assert_eq!(plan.max_zero_len, 6);

    let scalars = Arc::new(
        BlockStructure::packed_column_major(0, [Vec::<usize>::new(), Vec::new()]).unwrap(),
    );
    let compiled = TreeTransformStructure::compile_structures(
        &scalars,
        &scalars,
        &[TreeTransformBlockSpec::single(1, 0, 2.0_f64)],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), BUFFERED).unwrap();
    assert_eq!(plan.zeros.len(), 1);
    assert_eq!(plan.zeros[0].dims, vec![1]);
    assert_eq!(plan.zeros[0].strides, vec![0]);
    assert_eq!(plan.zeros[0].offset, 0);
    assert_eq!(plan.max_zero_len, 1);
}

#[test]
fn the_cache_keys_on_structure_identity_dtype_and_context() {
    // What: nothing but the exact triple hits, so a second structure, a
    // second dtype or a second context prepares its own device state.
    let live = Arc::new(());
    let other = Arc::new(());
    let key = |structure: &Arc<()>, scalar, context| StructureKey {
        structure: Arc::downgrade(structure),
        scalar,
        context,
        scales: Vec::new(),
    };
    let mut cache = PreparedDeviceCache::new(1024, DEFAULT_STRUCTURE_CACHE_ENTRIES);
    cache.insert(key(&live, TypeId::of::<f64>(), 1), "f64@1", 8);

    assert_eq!(
        cache.get(&key(&live, TypeId::of::<f64>(), 1)),
        Some(&"f64@1")
    );
    assert_eq!(cache.get(&key(&live, TypeId::of::<u32>(), 1)), None);
    assert_eq!(cache.get(&key(&live, TypeId::of::<f64>(), 2)), None);
    assert_eq!(cache.get(&key(&other, TypeId::of::<f64>(), 1)), None);
    assert_eq!(cache.retained_bytes(), 8);
}

#[test]
fn a_dropped_structure_is_purged_and_its_bytes_released() {
    let live = Arc::new(());
    let doomed = Arc::new(());
    let mut cache = PreparedDeviceCache::new(1024, DEFAULT_STRUCTURE_CACHE_ENTRIES);
    cache.insert(
        StructureKey {
            structure: Arc::downgrade(&doomed),
            scalar: TypeId::of::<f64>(),
            context: 1,
            scales: Vec::new(),
        },
        "doomed",
        64,
    );
    cache.insert(
        StructureKey {
            structure: Arc::downgrade(&live),
            scalar: TypeId::of::<f64>(),
            context: 1,
            scales: Vec::new(),
        },
        "live",
        16,
    );
    assert_eq!(cache.retained_bytes(), 80);

    drop(doomed);
    cache.purge_dead();

    assert_eq!(cache.entry_count(), 1);
    assert_eq!(cache.retained_bytes(), 16);
    assert_eq!(
        cache.values_on(1).copied().collect::<Vec<_>>(),
        vec!["live"]
    );
}

#[test]
fn the_budget_evicts_least_recently_used_and_always_keeps_the_newest() {
    let structures: Vec<Arc<()>> = (0..3).map(|_| Arc::new(())).collect();
    let key = |index: usize| StructureKey {
        structure: Arc::downgrade(&structures[index]),
        scalar: TypeId::of::<f64>(),
        context: 7,
        scales: Vec::new(),
    };
    let mut cache = PreparedDeviceCache::new(100, DEFAULT_STRUCTURE_CACHE_ENTRIES);
    cache.insert(key(0), 0, 60);
    cache.insert(key(1), 1, 30);
    // Touching 0 makes 1 the least recently used.
    assert_eq!(cache.get(&key(0)), Some(&0));
    cache.insert(key(2), 2, 30);

    assert_eq!(cache.entry_count(), 2);
    assert_eq!(cache.get(&key(1)), None);
    assert_eq!(cache.get(&key(0)), Some(&0));
    assert_eq!(cache.get(&key(2)), Some(&2));

    // An entry larger than the whole budget still replaces everything and
    // stays, so the structure being replayed is never re-uploaded.
    cache.insert(key(1), 1, 4096);
    assert_eq!(cache.entry_count(), 1);
    assert_eq!(cache.get(&key(1)), Some(&1));
    assert_eq!(cache.retained_bytes(), 4096);
}

/// A value holding a shared payload, as a prepared structure holds its
/// uploaded coefficients.
struct Holder(Arc<()>);

impl SharedPayload for Holder {
    fn shared_payload(&self) -> Option<*const ()> {
        Some(Arc::as_ptr(&self.0))
    }
}

#[test]
fn a_shared_payload_is_charged_once_and_released_with_its_last_holder() {
    // What: holders of one payload are separate entries charged
    // once; the charge survives eviction and purge of any holder but the
    // last, whose removal releases it; another payload is charged apart.
    let structures: Vec<Arc<()>> = (0..4).map(|_| Arc::new(())).collect();
    let key = |index: usize| StructureKey {
        structure: Arc::downgrade(&structures[index]),
        scalar: TypeId::of::<f64>(),
        context: 7,
        scales: Vec::new(),
    };
    let shared = Arc::new(());
    let mut cache = PreparedDeviceCache::new(100, 3);
    cache.insert(key(0), Holder(Arc::clone(&shared)), 40);
    cache.insert(key(1), Holder(Arc::clone(&shared)), 40);
    assert_eq!((cache.entry_count(), cache.retained_bytes()), (2, 40));

    // A second 40-byte payload fits a 100-byte budget only because the
    // first is charged once.
    cache.insert(key(2), Holder(Arc::new(())), 40);
    assert_eq!((cache.entry_count(), cache.retained_bytes()), (3, 80));

    // The entry cap evicts holder 0, the charged one: the charge moves.
    cache.insert(key(3), Holder(Arc::new(())), 10);
    assert_eq!(cache.position(&key(0)), None);
    assert_eq!((cache.entry_count(), cache.retained_bytes()), (3, 90));

    // Purging the last holder releases the shared payload.
    let mut structures = structures;
    structures[1] = Arc::new(());
    cache.purge_dead();
    assert_eq!((cache.entry_count(), cache.retained_bytes()), (2, 50));
    assert_eq!(Arc::strong_count(&shared), 1, "no entry holds the payload");
}

/// The move items of one structure, applied to host buffers by walking each
/// item's geometry: wave 0, the recoupling GEMMs (`U[dst][src]` read from
/// the coefficient payload), wave 1. The Host's `TransformScale` supplies
/// the per-element arithmetic, as the kernel mirrors it; a Recouple element
/// sums its source trees in list order.
#[allow(clippy::too_many_arguments)]
fn replay_items<D>(
    waves: &[Vec<CudaMoveItem>; 2],
    plan: &DeviceTransformPlan,
    payload: &[f64],
    source: &[D],
    destination: &mut [D],
    alpha: D,
    accumulate: bool,
) where
    D: crate::RecouplingCoefficientAction<f64>
        + Copy
        + PartialEq
        + num_traits::One
        + num_traits::Zero
        + core::ops::Mul<Output = D>
        + core::ops::Add<Output = D>
        + Conj,
{
    let mut workspace_source = vec![D::zero(); plan.workspace_source_len];
    let mut workspace_destination = vec![D::zero(); plan.workspace_destination_len];
    let put = |slot: &mut D, value: D| *slot = if accumulate { *slot + value } else { value };
    let walk = |item: &CudaMoveItem, mut visit: &mut dyn FnMut(usize, usize)| {
        let rank = item.dims.len();
        let mut index = vec![0usize; rank];
        for _ in 0..item.dims.iter().product::<usize>() {
            let at = |offset: usize, strides: &[usize]| {
                offset + (0..rank).map(|r| index[r] * strides[r]).sum::<usize>()
            };
            visit(
                at(item.dst_offset, &item.dst_strides),
                at(item.src_offset, &item.src_strides),
            );
            for r in 0..rank {
                index[r] += 1;
                if index[r] < item.dims[r] {
                    break;
                }
                index[r] = 0;
            }
        }
        let _ = &mut visit;
    };
    let scale = |item: &CudaMoveItem| {
        let theta = item.theta_bits.map(f64::from_bits);
        let alpha = theta.map_or(alpha, |theta| alpha.scale_by_coefficient(theta));
        let coefficient = match item.kind {
            CudaMoveKind::Recouple => 1.0,
            _ => item.coefficient.map_or(1.0, |index| payload[index]),
        };
        crate::scalar::TransformScale::new(alpha, coefficient)
    };
    for item in &waves[0] {
        let read = |x: D| if item.conjugate { x.conj() } else { x };
        match item.kind {
            CudaMoveKind::Zero => walk(item, &mut |d, _| {
                if !accumulate {
                    destination[d] = D::zero();
                }
            }),
            CudaMoveKind::Pack => walk(item, &mut |d, s| workspace_source[d] = read(source[s])),
            CudaMoveKind::Move => walk(item, &mut |d, s| {
                put(&mut destination[d], scale(item).apply(read(source[s])))
            }),
            CudaMoveKind::Scatter => unreachable!("scatters are wave 1"),
            CudaMoveKind::Recouple => {
                let list = &plan.direct_sources[item.sources.unwrap()];
                let row = item.coefficient.unwrap();
                let rank = item.dims.len();
                let trees = list.offsets.len();
                let reads: Vec<CudaMoveItem> = (0..trees)
                    .map(|j| CudaMoveItem {
                        src_offset: list.offsets[j],
                        src_strides: list.strides[j * rank..(j + 1) * rank].to_vec(),
                        ..item.clone()
                    })
                    .collect();
                // One walk per source tree, in the same element order.
                let mut sums: Vec<(usize, D)> = Vec::new();
                for (j, read_item) in reads.iter().enumerate() {
                    let u = D::coefficient_as_data(payload[row + j]);
                    let mut at = 0;
                    walk(read_item, &mut |d, s| {
                        let term = u * read(source[s]);
                        if j == 0 {
                            sums.push((d, term));
                        } else {
                            sums[at].1 = sums[at].1 + term;
                        }
                        at += 1;
                    });
                }
                for (d, sum) in sums {
                    put(&mut destination[d], scale(item).apply(sum));
                }
            }
        }
    }
    for recoupling in &plan.recouplings {
        let job = recoupling.job;
        for d in 0..job.cols {
            for e in 0..job.rows {
                let mut sum = D::zero();
                for s in 0..job.contracted {
                    let u = D::coefficient_as_data(
                        payload[recoupling.matrix_offset + d * job.contracted + s],
                    );
                    sum = sum + workspace_source[job.lhs_offset + s * job.rows + e] * u;
                }
                workspace_destination[job.dst_offset + d * job.rows + e] = sum;
            }
        }
    }
    for item in &waves[1] {
        walk(item, &mut |d, s| {
            put(
                &mut destination[d],
                scale(item).apply(workspace_destination[s]),
            )
        });
    }
}

trait Conj {
    fn conj(self) -> Self;
}
impl Conj for f64 {
    fn conj(self) -> Self {
        self
    }
}
impl Conj for num_complex::Complex64 {
    fn conj(self) -> Self {
        num_complex::Complex64::conj(&self)
    }
}

fn close<D: Copy + Into<num_complex::Complex64>>(got: &[D], want: &[D]) -> bool {
    got.iter().zip(want).all(|(&g, &w)| {
        let (g, w): (num_complex::Complex64, num_complex::Complex64) = (g.into(), w.into());
        (g - w).norm() <= 1e-12 * (1.0 + w.norm())
    })
}

fn items_match_the_host_replay<D>(conjugate: bool, make: fn(f64, f64) -> D, route: Route)
where
    D: crate::RecouplingCoefficientAction<f64>
        + crate::TreeTransformScalar
        + Copy
        + PartialEq
        + core::fmt::Debug
        + num_traits::One
        + num_traits::Zero
        + core::ops::Mul<Output = D>
        + core::ops::Add<Output = D>
        + Conj
        + Into<num_complex::Complex64>,
{
    // A permuted recoupling block (2 destination × 3 source trees), a
    // permuted scaled Single block, a zero-coefficient Single block and an
    // inactive destination block.
    let dst_space = structure(vec![
        vec![2, 3],
        vec![2, 3],
        vec![4, 5],
        vec![3, 3],
        vec![2, 2],
    ]);
    let src_space = structure(vec![
        vec![3, 2],
        vec![3, 2],
        vec![3, 2],
        vec![5, 4],
        vec![2, 2],
    ]);
    let matrix = [0.5, -1.0, 2.0, 0.25, 3.0, -0.75];
    let compiled = TreeTransformStructure::compile_structures_with_storage_conjugation(
        &dst_space,
        &src_space,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1, 2], matrix.to_vec())
                .with_source_axes([1, 0]),
            TreeTransformBlockSpec::single(2, 3, -1.5_f64).with_source_axes([1, 0]),
            TreeTransformBlockSpec::single(4, 4, 0.0_f64),
        ],
        conjugate,
    )
    .unwrap();
    let task = compiled.task_view().unwrap();
    let plan = compile_device_plan(task, route).unwrap();
    assert_eq!(
        (plan.direct.len(), plan.recouplings.len()),
        if route(&[[2, 3, 6]], &[false], &[true])[0] {
            (0, 1)
        } else {
            (1, 0)
        }
    );
    let singles = task.single_coefficients().to_vec();
    let payload = compiled.gathered_coefficients();
    // Packed column-major: blocks 0 and 1 hold 6 elements each.
    let theta_offset = 12;
    let waves = move_waves(
        &plan,
        task.storage_conjugate(),
        |index| match singles[index] {
            0.0 => SingleCoefficient::Zero,
            1.0 => SingleCoefficient::Unit,
            _ => SingleCoefficient::Scaled,
        },
        |offset| (offset == theta_offset).then(|| (-1.0f64).to_bits()),
    );
    let len = src_space.required_len().unwrap();
    let source: Vec<D> = (0..len)
        .map(|i| make(i as f64 * 0.75 - 9.0, 1.0 - i as f64 * 0.125))
        .collect();
    let dst_len = dst_space.required_len().unwrap();
    let initial: Vec<D> = (0..dst_len)
        .map(|i| make(-2.0 - i as f64, 0.5 * i as f64))
        .collect();
    for accumulate in [false, true] {
        let mut host = initial.clone();
        let one = D::one();
        if accumulate {
            crate::tree_transform_structure_with_strided_kernel_raw(
                strided_kernel::Exec::serial(),
                &mut crate::StridedHostKernelAdapter::default(),
                &mut crate::TreeTransformWorkspace::default(),
                &compiled,
                &dst_space,
                &src_space,
                &mut host,
                &source,
                one,
                one,
            )
            .unwrap();
        } else {
            crate::tree_transform_structure_overwrite_with_strided_kernel_raw(
                strided_kernel::Exec::serial(),
                &mut crate::StridedHostKernelAdapter::default(),
                &mut crate::TreeTransformWorkspace::default(),
                &compiled,
                &dst_space,
                &src_space,
                &mut host,
                &source,
                one,
            )
            .unwrap();
        }
        // θ = -1 on block 2 is the Host replay followed by negating that
        // block's contribution.
        for index in theta_offset..theta_offset + 4 * 5 {
            let contribution = if accumulate {
                host[index] + initial[index] * make(-1.0, 0.0)
            } else {
                host[index]
            };
            let negated = contribution * make(-1.0, 0.0);
            host[index] = if accumulate {
                initial[index] + negated
            } else {
                negated
            };
        }
        let mut items = initial.clone();
        replay_items(
            &waves, &plan, &payload, &source, &mut items, one, accumulate,
        );
        assert!(
            close(&items, &host),
            "accumulate = {accumulate}, conjugate = {conjugate}\nitems {items:?}\nhost  {host:?}"
        );
    }
}

#[test]
fn move_items_reproduce_the_host_replay() {
    // What: the move-kernel items of a structure (Single, zero-coefficient,
    // inactive, pack and scatter or in-kernel recoupling, θ, conjugation) are
    // the Host replay of the same structure, overwriting and accumulating, on
    // either recoupling route. The item walk never
    // reads the encoded table; `symtn-dense` pins the encoding against the
    // same walk.
    for route in [BUFFERED, DIRECT] {
        items_match_the_host_replay::<f64>(false, |re, _| re, route);
        for conjugate in [false, true] {
            items_match_the_host_replay::<num_complex::Complex64>(
                conjugate,
                num_complex::Complex64::new,
                route,
            );
        }
    }
}

/// A value with a payload of its own (a move table) beside a shared one.
struct Tabled(Arc<()>, usize);

impl SharedPayload for Tabled {
    fn shared_payload(&self) -> Option<*const ()> {
        Some(Arc::as_ptr(&self.0))
    }

    fn own_device_bytes(&self) -> usize {
        self.1
    }
}

#[test]
fn a_theta_list_is_its_own_entry_with_its_own_table_bytes() {
    // What: θ is baked into the table, so two θ lists of one structure are
    // two entries; they share the coefficient payload (charged once) while
    // each table is charged to its own entry and released with it.
    let live = Arc::new(());
    let key = |scales: Vec<(usize, [u64; 2])>| StructureKey {
        structure: Arc::downgrade(&live),
        scalar: TypeId::of::<f64>(),
        context: 1,
        scales,
    };
    let payload = Arc::new(());
    let mut cache = PreparedDeviceCache::new(1024, 2);
    cache.insert(key(Vec::new()), Tabled(Arc::clone(&payload), 8), 100);
    let twisted = vec![(4, [(-1.0f64).to_bits(), 0])];
    assert!(cache.get(&key(twisted.clone())).is_none());
    cache.insert(key(twisted.clone()), Tabled(Arc::clone(&payload), 16), 100);
    assert_eq!(cache.retained_bytes(), 100 + 8 + 16);
    assert!(cache.get(&key(twisted)).is_some());

    // The entry cap evicts the plain entry: its table goes, the shared
    // payload's charge moves to the remaining holder.
    cache.insert(key(vec![(0, [2, 0])]), Tabled(Arc::new(()), 4), 50);
    assert_eq!(cache.retained_bytes(), 100 + 16 + 50 + 4);
}

/// Every element access of one Multi block, as
/// `(destination position, [source position per source tree])`, sorted.
type Recoupled = Vec<(usize, Vec<usize>)>;

/// Positions of `item`'s elements, walked with an odometer:
/// `(destination, source)` in the item's element order.
fn positions(
    dims: &[usize],
    dst: (usize, &[usize]),
    src: (usize, &[usize]),
) -> Vec<(usize, usize)> {
    let rank = dims.len();
    let mut index = vec![0usize; rank];
    let mut out = Vec::new();
    for _ in 0..dims.iter().product::<usize>() {
        let at = |(offset, strides): (usize, &[usize])| {
            offset + (0..rank).map(|r| index[r] * strides[r]).sum::<usize>()
        };
        out.push((at(dst), at(src)));
        for r in 0..rank {
            index[r] += 1;
            if index[r] < dims[r] {
                break;
            }
            index[r] = 0;
        }
    }
    out
}

/// The buffered lowering's accesses, composed through the workspace column:
/// scatter `i` writes column position `c` to its destination, pack `j` fills
/// position `c` from its source.
fn through_the_column(recoupling: &DeviceRecouplingSpec) -> Recoupled {
    let n = recoupling.job.rows;
    let mut column_reads = vec![vec![0usize; recoupling.packs.len()]; n];
    for (j, pack) in recoupling.packs.iter().enumerate() {
        let base = recoupling.job.lhs_offset + j * n;
        let pairs = positions(
            &pack.dims,
            (pack.dst_offset, &pack.dst_strides),
            (pack.src_offset, &pack.src_strides),
        );
        for (column, source) in pairs {
            column_reads[column - base][j] = source;
        }
    }
    let mut out = Vec::new();
    for (i, scatter) in recoupling.scatters.iter().enumerate() {
        let base = recoupling.job.dst_offset + i * n;
        let pairs = positions(
            &scatter.dims,
            (scatter.dst_offset, &scatter.dst_strides),
            (scatter.src_offset, &scatter.src_strides),
        );
        for (destination, column) in pairs {
            out.push((destination, column_reads[column - base].clone()));
        }
    }
    out.sort_unstable();
    out
}

/// The in-kernel lowering's accesses: each destination tree over the block's
/// radix, reading every source tree at the same radix index.
fn in_the_kernel(plan: &DeviceTransformPlan, block: &DeviceDirectSpec) -> Recoupled {
    let sources = &plan.direct_sources[block.sources];
    let rank = block.dims.len();
    let mut out = Vec::new();
    for (offset, strides) in &block.destinations {
        let reads: Vec<Vec<(usize, usize)>> = (0..sources.offsets.len())
            .map(|j| {
                positions(
                    &block.dims,
                    (*offset, strides),
                    (
                        sources.offsets[j],
                        &sources.strides[j * rank..(j + 1) * rank],
                    ),
                )
            })
            .collect();
        for (element, &(destination, _)) in reads[0].iter().enumerate() {
            out.push((
                destination,
                reads.iter().map(|tree| tree[element].1).collect(),
            ));
        }
    }
    out.sort_unstable();
    out
}

#[test]
fn an_in_kernel_recoupling_reads_what_the_buffered_route_packs_and_scatters() {
    // What: the radix shared by a block's trees reproduces, element for
    // element, the Host's pack → GEMM → scatter: each destination element
    // reads, from every source tree, exactly the element the pack put at the
    // column position its scatter takes. The trees live in blocks of
    // different padding (as trees of different coupled sectors do), and the
    // permutation makes the pack and scatter roles fuse differently.
    let padded = |shape: &[usize], lds: &[usize]| {
        let mut offset = 0;
        let blocks = lds
            .iter()
            .enumerate()
            .map(|(index, &ld)| {
                // Column-major with the leading axis padded to `ld`.
                let mut strides = vec![1, ld];
                for r in 2..shape.len() {
                    strides.push(strides[r - 1] * shape[r - 1]);
                }
                let len = strides[shape.len() - 1] * shape[shape.len() - 1];
                let spec =
                    BlockSpec::with_key(BlockKey::ordinal(index), shape.to_vec(), strides, offset)
                        .unwrap();
                offset += len;
                spec
            })
            .collect();
        Arc::new(BlockStructure::from_blocks_with_rank(shape.len(), blocks).unwrap())
    };
    // [destination shape, source shape, destination leading dimensions,
    // source leading dimensions, source axes]
    let cases: [[&[usize]; 5]; 3] = [
        // 2-D: a transpose between trees of different leading dimensions.
        [&[2, 3], &[3, 2], &[2, 4], &[3, 5, 4], &[1, 0]],
        // 3-D: the destination keeps a fused pair the source splits.
        [&[2, 3, 4], &[4, 2, 3], &[2, 5], &[4, 6, 7], &[1, 2, 0]],
        // 10-D reversal: nothing fuses, so the radix is wider than the
        // kernel's specialised ranks and takes its runtime-rank loop.
        [
            &[2; 10],
            &[2; 10],
            &[2, 3],
            &[3, 2],
            &[9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        ],
    ];
    for [dst_shape, src_shape, dst_lds, src_lds, axes] in cases {
        let dst_space = padded(dst_shape, dst_lds);
        let src_space = padded(src_shape, src_lds);
        let rows = dst_lds.len();
        let cols = src_lds.len();
        let matrix: Vec<f64> = (0..rows * cols).map(|k| k as f64 + 1.0).collect();
        let compiled = TreeTransformStructure::compile_structures(
            &dst_space,
            &src_space,
            &[
                TreeTransformBlockSpec::multi((0..rows).collect(), (0..cols).collect(), matrix)
                    .with_source_axes(axes.to_vec()),
            ],
        )
        .unwrap();
        let task = compiled.task_view().unwrap();
        let buffered = compile_device_plan(task, BUFFERED).unwrap();
        let direct = compile_device_plan(task, DIRECT).unwrap();
        assert_eq!(
            direct.direct.len(),
            1,
            "{dst_shape:?}: lowered in the kernel"
        );
        if dst_shape.len() == 10 {
            assert!(
                direct.direct[0].dims.len() >= 9,
                "the reversal keeps its axes"
            );
        }
        assert_eq!(
            in_the_kernel(&direct, &direct.direct[0]),
            through_the_column(&buffered.recouplings[0]),
            "{dst_shape:?}"
        );
    }
}

#[test]
fn the_workspace_holds_only_the_buffered_blocks() {
    // What: a block recoupled in the kernel needs no workspace column, so a
    // structure's workspace is its buffered blocks' columns, packed from 0,
    // and nothing when every block is direct.
    let space = structure(vec![vec![2, 3], vec![2, 3], vec![2, 2], vec![2, 2]]);
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0_f64, 2.0, 3.0, 4.0]),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], vec![5.0_f64, 6.0, 7.0, 8.0]),
        ],
    )
    .unwrap();
    let task = compiled.task_view().unwrap();
    let mixed = compile_device_plan(task, |blocks, _, _| {
        blocks.iter().map(|b| b[2] == 6).collect()
    })
    .unwrap();
    assert_eq!((mixed.direct.len(), mixed.recouplings.len()), (1, 1));
    assert_eq!(mixed.recouplings[0].job.lhs_offset, 0);
    assert_eq!(mixed.recouplings[0].job.dst_offset, 0);
    assert_eq!(
        (mixed.workspace_source_len, mixed.workspace_destination_len),
        (12, 12)
    );
    let direct = compile_device_plan(task, DIRECT).unwrap();
    assert_eq!(
        (
            direct.workspace_source_len,
            direct.workspace_destination_len
        ),
        (0, 0)
    );
    assert!(direct.recouplings.is_empty());
}

#[test]
fn a_block_wider_than_the_kernels_radix_is_buffered() {
    // What: the kernel indexes at most `RECOUPLE_MAX_RANK` axes per element,
    // so a block whose trees share no narrower radix (a reversal of more
    // axes than that, which nothing fuses) takes the GEMM route whatever its
    // price.
    let rank = RECOUPLE_MAX_RANK + 1;
    let space = structure(vec![vec![2; rank], vec![2; rank]]);
    let reversed: Vec<usize> = (0..rank).rev().collect();
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0_f64, 2.0, 3.0, 4.0])
                .with_source_axes(reversed),
        ],
    )
    .unwrap();
    let plan = compile_device_plan(compiled.task_view().unwrap(), DIRECT).unwrap();
    assert_eq!((plan.direct.len(), plan.recouplings.len()), (0, 1));
}

#[test]
fn the_route_decision_sees_which_blocks_the_kernel_cannot_recouple() {
    // What: a block whose trees share no radix the kernel can walk is
    // buffered whatever the price, and the decision is told so (its stage
    // term is then paid), while a block the kernel can recouple is not
    // marked; a block decided buffered is buffered and the forced one is
    // buffered even when the decision says direct.
    let rank = RECOUPLE_MAX_RANK + 1;
    // One rank for every block: the small one pads with extent-1 axes.
    let small: Vec<usize> = [2, 3]
        .into_iter()
        .chain([1; RECOUPLE_MAX_RANK - 1])
        .collect();
    let space = structure(vec![vec![2; rank], vec![2; rank], small.clone(), small]);
    let reversed: Vec<usize> = (0..rank).rev().collect();
    let compiled = TreeTransformStructure::compile_structures(
        &space,
        &space,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0_f64, 2.0, 3.0, 4.0])
                .with_source_axes(reversed),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], vec![5.0_f64, 6.0, 7.0, 8.0]),
        ],
    )
    .unwrap();
    let mut seen = Vec::new();
    let plan = compile_device_plan(compiled.task_view().unwrap(), |blocks, forced, _| {
        seen = blocks.iter().copied().zip(forced.iter().copied()).collect();
        vec![false; blocks.len()]
    })
    .unwrap();
    seen.sort_unstable();
    assert_eq!(seen, [([2, 2, 6], false), ([2, 2, 1 << rank], true)]);
    assert_eq!((plan.direct.len(), plan.recouplings.len()), (1, 1));
    assert_eq!(plan.recouplings[0].job.rows, 1 << rank);
}

#[test]
fn the_route_decision_sees_which_sources_a_warp_reads_strided() {
    // What: a block whose transform keeps the fastest axis reads every
    // source tree contiguously along the axis a warp walks; one whose
    // transform swaps the two axes reads its sources strided there.
    let space = structure(vec![vec![4, 3], vec![4, 3], vec![4, 3], vec![4, 3]]);
    let dst = structure(vec![vec![4, 3], vec![4, 3], vec![3, 4], vec![3, 4]]);
    let compiled = TreeTransformStructure::compile_structures(
        &dst,
        &space,
        &[
            TreeTransformBlockSpec::multi(vec![0, 1], vec![0, 1], vec![1.0_f64, 2.0, 3.0, 4.0]),
            TreeTransformBlockSpec::multi(vec![2, 3], vec![2, 3], vec![5.0_f64, 6.0, 7.0, 8.0])
                .with_source_axes([1, 0]),
        ],
    )
    .unwrap();
    let mut seen = Vec::new();
    compile_device_plan(compiled.task_view().unwrap(), |blocks, _, contiguous| {
        seen = contiguous.to_vec();
        vec![false; blocks.len()]
    })
    .unwrap();
    seen.sort_unstable();
    assert_eq!(seen, [false, true]);
}
