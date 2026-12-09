use std::sync::Arc;

use symtn_core::{BlockKey, BlockSpec, BlockStructure};

use super::*;
use crate::{TreeTransformBlockSpec, TreeTransformStructure};

impl SharedPayload for usize {}
impl SharedPayload for &str {}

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
    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();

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
    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();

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
    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();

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

    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();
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
    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();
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
    let plan = compile_device_plan(compiled.task_view().unwrap()).unwrap();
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
/// the fixture's own literal), wave 1. The Host's `TransformScale` supplies
/// the per-element arithmetic, as the kernel mirrors it.
#[allow(clippy::too_many_arguments)]
fn replay_items<D>(
    waves: &[Vec<CudaMoveItem>; 2],
    plan: &DeviceTransformPlan,
    singles: &[f64],
    matrix: &[f64],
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
        let coefficient = item.coefficient.map_or(1.0, |index| singles[index]);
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
        }
    }
    for recoupling in &plan.recouplings {
        let job = recoupling.job;
        for d in 0..job.cols {
            for e in 0..job.rows {
                let mut sum = D::zero();
                for s in 0..job.contracted {
                    let u = D::coefficient_as_data(matrix[d * job.contracted + s]);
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

fn items_match_the_host_replay<D>(conjugate: bool, make: fn(f64, f64) -> D)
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
    let plan = compile_device_plan(task).unwrap();
    let singles = task.single_coefficients().to_vec();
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
            &waves, &plan, &singles, &matrix, &source, &mut items, one, accumulate,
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
    // inactive, pack and scatter, θ, conjugation) are the Host replay of the
    // same structure, overwriting and accumulating. The item walk never
    // reads the encoded table; `symtn-dense` pins the encoding against the
    // same walk.
    items_match_the_host_replay::<f64>(false, |re, _| re);
    for conjugate in [false, true] {
        items_match_the_host_replay::<num_complex::Complex64>(
            conjugate,
            num_complex::Complex64::new,
        );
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
