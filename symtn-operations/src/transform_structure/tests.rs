use super::*;
use strided_kernel::execution::KernelClass;
use symtn_core::{BlockKey, BlockSpec};

/// Independent hand normalization of a two-sided role: drop extent-1
/// axes, order by destination stride, fuse runs contiguous on both sides.
/// Written here, not shared with the production normalizer.
fn expected_role(
    shape: &[usize],
    dst: &[isize],
    src: &[isize],
) -> (Vec<usize>, Vec<isize>, Vec<isize>) {
    if shape.contains(&0) {
        return (vec![0], vec![0], vec![0]);
    }
    let mut axes = (0..shape.len())
        .filter(|&axis| shape[axis] != 1)
        .map(|axis| (dst[axis], src[axis], shape[axis]))
        .collect::<Vec<_>>();
    axes.sort_by_key(|&(dst, _, _)| dst);
    let mut fused: Vec<(isize, isize, usize)> = Vec::new();
    for (dst, src, extent) in axes {
        match fused.last_mut() {
            Some(last) if last.0 * last.2 as isize == dst && last.1 * last.2 as isize == src => {
                last.2 *= extent
            }
            _ => fused.push((dst, src, extent)),
        }
    }
    if fused.is_empty() {
        return (vec![1], vec![0], vec![0]);
    }
    (
        fused.iter().map(|axis| axis.2).collect(),
        fused.iter().map(|axis| axis.0).collect(),
        fused.iter().map(|axis| axis.1).collect(),
    )
}

#[test]
fn compiled_single_role_is_the_normalized_permuted_pair() {
    // What: a runtime-rank Single block retains one normalized pair — the
    // destination block's strides against the source block's strides
    // after `source_axes` — and its source entry retains no geometry.
    let shape = vec![2; 9];
    let strides = (0..9).map(|axis| 1usize << axis).collect::<Vec<_>>();
    let block = BlockSpec::with_key(BlockKey::ordinal(0), shape, strides, 0).unwrap();
    let structure = BlockStructure::from_blocks_with_rank(9, vec![block]).unwrap();
    let specs = vec![TreeTransformBlockSpec::single(0, 0, 1.0_f64).with_source_axes((0..9).rev())];
    let compiled =
        TreeTransformStructure::compile_structures(&structure, &structure, &specs).unwrap();
    assert!(!compiled.has_pack_gemm_scatter_blocks());
    assert_eq!(compiled.layouts().max_fused_rank(), 9);

    let dst = (0..9).map(|axis| 1isize << axis).collect::<Vec<_>>();
    let src = (0..9).rev().map(|axis| 1isize << axis).collect::<Vec<_>>();
    let (dims, dst, src) = expected_role(&[2; 9], &dst, &src);
    let role = compiled.layouts().role(0).unwrap();
    assert_eq!(
        (role.dims(), role.dst_strides(), role.src_strides()),
        (&dims[..], &dst[..], &src[..])
    );
    assert_eq!(
        compiled.layouts().role(1).unwrap_err(),
        missing_role_error()
    );

    let diagnostics = compiled.layout_diagnostics();
    assert_eq!(diagnostics.len(), 2);
    let destination = diagnostics.entry(0).unwrap();
    assert_eq!(
        destination.role,
        TreeTransformLayoutRole::Single { source_entry: 1 }
    );
    assert_eq!(
        (
            destination.dims,
            destination.block_strides,
            destination.partner_strides
        ),
        (&dims[..], &dst[..], Some(&src[..]))
    );
    let source = diagnostics.entry(1).unwrap();
    assert_eq!(
        source.role,
        TreeTransformLayoutRole::SingleSource {
            destination_entry: 0
        }
    );
    assert_eq!(
        (source.dims, source.block_strides, source.partner_strides),
        (&dims[..], &src[..], Some(&dst[..]))
    );
    assert_eq!((source.offset, source.element_count), (0, 512));
}

fn missing_role_error() -> OperationError {
    OperationError::InvalidArgument {
        message: "tree transform layout entry has no compiled role of this kind",
    }
}

#[test]
fn retained_layout_arena_is_exact_and_charged_by_capacity() {
    // What: every retained layout vector is sized exactly — the arena to
    // the normalized ranks, not `rank` per role, the Single schedule to
    // its entries and the compiled plans to the planned roles — and the
    // admission charge follows capacity.
    let blocks = vec![
        BlockSpec::with_key(BlockKey::ordinal(0), vec![2, 2], vec![1, 2], 0).unwrap(),
        BlockSpec::with_key(BlockKey::ordinal(1), vec![2, 2], vec![1, 2], 4).unwrap(),
        BlockSpec::with_key(BlockKey::ordinal(2), vec![1, 4], vec![1, 1], 8).unwrap(),
    ];
    let structure = BlockStructure::from_blocks_with_rank(2, blocks).unwrap();
    let mut compiled = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[
            // Contiguous on both sides: one fused axis of 4.
            TreeTransformBlockSpec::single(0, 1, 1.0_f64),
            // Transposed: two axes.
            TreeTransformBlockSpec::single(1, 0, 1.0_f64).with_source_axes([1, 0]),
        ],
    )
    .unwrap();
    let layouts = compiled.layouts();
    // Two-sided roles: 1 + 2 axes. Inactive block 2 (`[1, 4]`): 1 axis.
    assert_eq!(layouts.fused_src_strides.capacity(), 3);
    assert_eq!(layouts.fused_dims.capacity(), 4);
    assert_eq!(layouts.fused_dst_strides.capacity(), 4);
    assert_eq!(layouts.entries.capacity(), 5);
    assert_eq!(layouts.zero_src_strides.capacity(), 1);
    // Both four-element Single roles are planned unless Strided estimates
    // their copy at zero time; the inactive role never is.
    let planned = if KernelClass::Copy.estimate(4).is_zero() {
        0
    } else {
        2
    };
    assert_eq!(layouts.plans.capacity(), planned);
    assert_eq!(
        compiled.layouts().inactive_role(4).unwrap(),
        (&[4usize][..], &[1isize][..])
    );
    assert!(compiled.layouts().role(4).is_err());
    assert!(compiled.layouts().inactive_role(0).is_err());

    let charged = compiled.charged_payload_bytes();
    Arc::get_mut(&mut compiled.core)
        .unwrap()
        .layouts
        .fused_dims
        .reserve_exact(128);
    assert!(compiled.charged_payload_bytes() > charged);
    let charged = compiled.charged_payload_bytes();
    Arc::get_mut(&mut compiled.core)
        .unwrap()
        .layouts
        .plans
        .reserve_exact(1);
    assert!(compiled.charged_payload_bytes() > charged);

    // Tiny interleaved roles, whose copy Strided estimates at zero time,
    // retain no plan: `B` two-element blocks at stride `B` and offset `b`.
    const B: usize = 128;
    assert!(KernelClass::Copy.estimate(2).is_zero());
    let interleaved = BlockStructure::from_blocks_with_rank(
        1,
        (0..B)
            .map(|b| BlockSpec::with_key(BlockKey::ordinal(b), vec![2], vec![B], b).unwrap())
            .collect(),
    )
    .unwrap();
    let packed = BlockStructure::packed_column_major(1, vec![vec![2]; B]).unwrap();
    let specs = (0..B)
        .map(|b| TreeTransformBlockSpec::single(b, b, 1.0_f64))
        .collect::<Vec<_>>();
    let tiny = TreeTransformStructure::compile_structures(&interleaved, &packed, &specs).unwrap();
    assert_eq!(tiny.layouts().plans.capacity(), 0);
}

#[test]
fn layout_normalization_overflow_returns_a_typed_compile_error() {
    // What: legal layout metadata whose signed span cannot be represented
    // is rejected as an overflow instead of panicking during normalization.
    let max = isize::MAX as usize;
    let block =
        BlockSpec::with_key(BlockKey::ordinal(0), vec![2, 2], vec![max - 1, max], 0).unwrap();
    let structure = BlockStructure::from_blocks_with_rank(2, vec![block]).unwrap();
    let error = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[TreeTransformBlockSpec::single(0, 0, 1.0_f64)],
    )
    .unwrap_err();

    assert!(matches!(error, OperationError::ElementCountOverflow));
}

#[test]
fn layout_range_covers_negative_stride_rank_zero_and_zero_extent() {
    let entry = |offset, element_count| TreeTransformLayout {
        role: RoleSlot::default(),
        offset,
        element_count,
    };
    let mut layouts = RawLayoutTable::new(1);
    layouts.table.entries = vec![entry(5, 3), entry(0, 0)];
    layouts.shapes = vec![3, 0];
    layouts.strides = vec![-2, 1];
    let mut scalar = RawLayoutTable::new(0);
    scalar.table.entries = vec![entry(7, 1)];

    let (layouts, scalar) = (raw_layout_extents(&layouts), raw_layout_extents(&scalar));
    assert_eq!(layout_index_range(layouts[0]).unwrap(), Some((1, 5)));
    assert_eq!(layout_index_range(scalar[0]).unwrap(), Some((7, 7)));
    assert_eq!(layout_index_range(layouts[1]).unwrap(), None);
}

#[test]
fn single_only_schedule_allocates_no_scatter_group_metadata() {
    let structure = BlockStructure::packed_column_major(1, [vec![2]]).unwrap();
    let transform = TreeTransformStructure::compile_structures(
        &structure,
        &structure,
        &[TreeTransformBlockSpec::single(0, 0, 1.0)],
    )
    .unwrap();
    let schedule = transform.parallel_schedule();

    // What: an empty recoupling plan owns no Multi replay metadata.
    assert!(schedule.pack_columns.is_empty());
    assert!(schedule.scatter_columns.is_empty());
    assert!(schedule.scatter_groups.is_empty());
    assert_eq!(schedule.scatter_groups.capacity(), 0);
}

#[test]
fn compiled_parallel_schedule_is_stable_for_equivalent_structures() {
    let block = |sector, offset| {
        BlockSpec::with_key(BlockKey::ordinal(sector), vec![2], vec![1], offset).unwrap()
    };
    let dst = BlockStructure::from_blocks_with_rank(1, vec![block(0, 0), block(1, 2)]).unwrap();
    let src = BlockStructure::packed_column_major(1, [vec![2], vec![2]]).unwrap();
    let specs = [TreeTransformBlockSpec::multi(
        vec![0, 1],
        vec![0, 1],
        vec![1.0, 0.0, 0.0, 1.0],
    )];

    let first = TreeTransformStructure::compile_structures(&dst, &src, &specs).unwrap();
    let second = TreeTransformStructure::compile_structures(&dst, &src, &specs).unwrap();

    assert_eq!(first.parallel_schedule(), second.parallel_schedule());
    assert_eq!(first.parallel_schedule().pack_columns.len(), 2);
    assert_eq!(first.parallel_schedule().scatter_columns.len(), 2);
    assert_eq!(first.blocks(), second.blocks());
    assert_eq!(first.layouts(), second.layouts());
    assert_eq!(
        first.gathered_coefficients(),
        second.gathered_coefficients()
    );
}

#[test]
fn mapped_layout_append_preserves_axis_order_and_bakes_column_major_pack() {
    let mut layouts = RawLayoutTable::new(3);
    layouts.push_block(&[4, 2, 3], &[1, 4, 8], 0).unwrap();
    let count = layouts
        .push_block_with_axes(&[2, 3, 4], &[1, 2, 6], 7, Some(&[2, 0, 1]))
        .unwrap();

    // What: source-axis permutation changes the raw shape and source
    // strides in the requested order.
    assert_eq!(count, 24);
    assert_eq!(layouts.shape(1), &[4, 2, 3]);
    assert_eq!(layouts.strides(1), &[6, 1, 2]);
    assert_eq!(layouts.entry(1).offset, 7);

    // What: the pack role pairs those strides with the column-major
    // strides `[1, 4, 8]` of the same permuted shape. By hand: ordered by
    // packed stride, axes 1 and 2 are contiguous on both sides
    // (4·2 = 8, 1·2 = 2), axes 0 and 1 are not (6·4 ≠ 1).
    let table = layouts
        .finish(
            &[TreeTransformBlock::Multi {
                dst_layout_start: 0,
                dst_count: 1,
                src_layout_start: 1,
                src_count: 1,
                coefficient_start: 0,
                element_count: 24,
                matrix: 0,
            }],
            &[],
        )
        .unwrap();
    let pack = table.role(1).unwrap();
    assert_eq!(pack.dims(), &[4, 6]);
    assert_eq!(pack.dst_strides(), &[1, 4]);
    assert_eq!(pack.src_strides(), &[6, 1]);
    // The scatter of the unpermuted destination fuses completely.
    let scatter = table.role(0).unwrap();
    assert_eq!(
        (scatter.dims(), scatter.dst_strides(), scatter.src_strides()),
        (&[24usize][..], &[1isize][..], &[1isize][..])
    );
}

#[test]
fn mapped_layout_validation_is_atomic_and_keeps_permuted_zero_extent_order() {
    let mut layouts = RawLayoutTable::new(3);

    let error = layouts
        .push_block_with_axes(&[2, 3, 4], &[1, 2, 6], 0, Some(&[0, 0, 2]))
        .unwrap_err();
    assert_eq!(
        error,
        OperationError::InvalidPermutation {
            axes: vec![0, 0, 2],
            rank: 3,
        }
    );
    assert_eq!(layouts.entry_count(), 0);
    assert!(layouts.shapes.is_empty() && layouts.strides.is_empty());

    let count = layouts
        .push_block_with_axes(&[usize::MAX, 2, 0], &[1, 1, 1], 0, Some(&[2, 0, 1]))
        .unwrap();
    // What: validation follows the materialized permutation's order, so a
    // leading zero extent keeps the same non-overflowing element count.
    assert_eq!(count, 0);
    assert_eq!(layouts.shape(0), &[0, usize::MAX, 2]);
}

#[test]
fn high_rank_axis_validation_accepts_reverse_and_rejects_late_duplicate() {
    let rank = 257;
    let reverse = (0..rank).rev().collect::<Vec<_>>();
    let mut duplicate = reverse.clone();
    duplicate[rank - 1] = duplicate[rank - 2];

    // What: validation remains correct when rank exceeds inline metadata
    // capacity, including a duplicate discovered only at the final axis.
    assert_eq!(crate::axis::validate_permutation(&reverse, rank), Ok(()));
    assert_eq!(
        crate::axis::validate_permutation(&duplicate, rank),
        Err(OperationError::InvalidPermutation {
            axes: duplicate,
            rank,
        })
    );
}

#[test]
fn physical_overwrite_coverage_includes_active_and_inactive_layouts() {
    // What: the compiled overwrite proof covers each destination byte once,
    // including blocks with no numerical source contribution.
    let dst = BlockStructure::packed_column_major(1, [vec![2], vec![2]]).unwrap();
    let src = BlockStructure::packed_column_major(1, [vec![2]]).unwrap();
    let transform = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[TreeTransformBlockSpec::single(0, 0, 1.0)],
    )
    .unwrap();

    assert_eq!(transform.physical_overwrite_len(), Some(4));
}

#[test]
fn physical_overwrite_coverage_rejects_holes() {
    // What: storage padding that belongs to no destination block cannot be
    // exposed as initialized owned tensor data.
    let block = |sector, offset| {
        BlockSpec::with_key(BlockKey::ordinal(sector), vec![2], vec![1], offset).unwrap()
    };
    let dst = BlockStructure::from_blocks_with_rank(1, vec![block(0, 0), block(1, 3)]).unwrap();
    let src = BlockStructure::packed_column_major(1, [vec![2], vec![2]]).unwrap();
    let transform = TreeTransformStructure::compile_structures(
        &dst,
        &src,
        &[
            TreeTransformBlockSpec::single(0, 0, 1.0),
            TreeTransformBlockSpec::single(1, 1, 1.0),
        ],
    )
    .unwrap();

    assert_eq!(transform.physical_overwrite_len(), None);
}

#[test]
fn physical_overwrite_coverage_handles_rank_zero_and_zero_extent() {
    // What: scalar blocks each own one physical slot, while an empty
    // destination proves the empty range without manufacturing a write.
    let scalar =
        BlockStructure::packed_column_major(0, [Vec::<usize>::new(), Vec::<usize>::new()]).unwrap();
    let scalar_transform = TreeTransformStructure::compile_structures(
        &scalar,
        &scalar,
        &[
            TreeTransformBlockSpec::single(0, 0, 1.0),
            TreeTransformBlockSpec::single(1, 1, 1.0),
        ],
    )
    .unwrap();
    assert_eq!(scalar_transform.physical_overwrite_len(), Some(2));

    let empty = BlockStructure::packed_column_major(1, [vec![0]]).unwrap();
    let empty_transform = TreeTransformStructure::compile_structures(
        &empty,
        &empty,
        &[TreeTransformBlockSpec::single(0, 0, 1.0)],
    )
    .unwrap();
    assert_eq!(empty_transform.physical_overwrite_len(), Some(0));
}
