use super::*;
use crate::DynamicFusionMapSpace;
use num_complex::Complex64;
use symtn_core::{
    BlockStructure, FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg, ZNFusionRule,
};

/// A rectangular Z2 parent, its logical adjoint space and a direct
/// payload on that logical space; the parent payload is the canonical
/// `[2, 3]` column-major block.
fn adjoint_fixture() -> (
    DynamicFusionMapSpace,
    DynamicFusionMapSpace,
    Vec<Complex64>,
    Vec<Complex64>,
) {
    let rule = ZNFusionRule::new(2).unwrap();
    let vacuum = SectorId::new(0);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new([(vacuum, 2)], false)]),
        FusionProductSpace::new([SectorLeg::new([(vacuum, 3)], false)]),
    );
    let canonical = DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap();
    let (logical, _) =
        crate::adjoint::adjoint_dyn(&rule, &canonical, &[Complex64::zero(); 6]).unwrap();
    let direct = (0..6)
        .map(|index| Complex64::new(index as f64 + 1.0, 0.5 - index as f64))
        .collect();
    let mut parent = vec![Complex64::zero(); 6];
    for column in 0..3 {
        for row in 0..2 {
            parent[row + 2 * column] =
                Complex64::new((row + 2 * column) as f64, row as f64 - column as f64);
        }
    }
    (logical, canonical, direct, parent)
}

/// Both Z2 sectors sliced to the same destination range, sorted by id, as
/// every scatter caller passes it.
fn runs(runs: &[Range<usize>]) -> SelectedRuns {
    runs.iter().cloned().collect()
}

fn sliced_both_sectors() -> [(SectorId, SelectedRuns); 2] {
    [
        (SectorId::new(0), SelectedRuns::from_elem(1..2, 1)),
        (SectorId::new(1), SelectedRuns::from_elem(1..2, 1)),
    ]
}

fn two_key_destination() -> BlockStructure {
    let rule = ZNFusionRule::new(2).unwrap();
    let even = SectorId::new(0);
    let odd = SectorId::new(1);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new([(even, 3), (odd, 3)], false)]),
        FusionProductSpace::new([SectorLeg::new([(even, 2), (odd, 2)], false)]),
    );
    DynamicFusionMapSpace::from_final_homspace(&rule, homspace)
        .unwrap()
        .structure()
        .as_ref()
        .clone()
}

/// The canonical single-leg Z2 space whose even and odd blocks have
/// `shapes`.
fn source_with_shapes(shapes: &[Vec<usize>]) -> crate::DynamicFusionMapSpace {
    let rule = ZNFusionRule::new(2).unwrap();
    let even = SectorId::new(0);
    let odd = SectorId::new(1);
    let homspace = FusionTreeHomSpace::new(
        FusionProductSpace::new([SectorLeg::new(
            [(even, shapes[0][0]), (odd, shapes[1][0])],
            false,
        )]),
        FusionProductSpace::new([SectorLeg::new(
            [(even, shapes[0][1]), (odd, shapes[1][1])],
            false,
        )]),
    );
    DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap()
}

#[test]
fn fusion_scatter_adds_nonprefix_rectangles_for_exact_tree_keys() {
    let destination = two_key_destination();
    let source = source_with_shapes(&[vec![1, 2], vec![1, 2]]);
    let mut output = vec![0.0; destination.required_len()];
    fusion_scatter_into(
        strided_kernel::Exec::serial(),
        &destination,
        &mut output,
        source.structure(),
        FusionOperand::direct(&source),
        &[1.0, 2.0, 3.0, 4.0],
        &[Some(&sliced_both_sectors()[..]), None],
        true,
    )
    .unwrap();
    assert_eq!(
        output,
        vec![0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0]
    );
}

#[test]
fn fusion_scatter_preflights_all_shapes_before_mutation() {
    let destination = two_key_destination();
    let source = source_with_shapes(&[vec![1, 2], vec![2, 2]]);
    let mut output = vec![7.0; destination.required_len()];
    let before = output.clone();
    assert!(matches!(
        fusion_scatter_into(
            strided_kernel::Exec::serial(),
            &destination,
            &mut output,
            source.structure(),
            FusionOperand::direct(&source),
            &[1.0; 6],
            &[Some(&sliced_both_sectors()[..]), None],
            true
        ),
        Err(OperationError::StructureMismatch { .. })
    ));
    assert_eq!(output, before);
}

#[test]
fn per_sector_tables_reject_a_missing_sector_instead_of_starting_at_zero() {
    // A table that names only one of the two Z2 sectors must not let the
    // other block through with an implicit start of 0.
    let destination = two_key_destination();
    let source = source_with_shapes(&[vec![1, 2], vec![1, 2]]);
    let mut output = vec![7.0; destination.required_len()];
    let before = output.clone();
    assert!(matches!(
        fusion_scatter_into(
            strided_kernel::Exec::serial(),
            &destination,
            &mut output,
            source.structure(),
            FusionOperand::direct(&source),
            &[1.0, 2.0, 3.0, 4.0],
            &[
                Some(&[(SectorId::new(0), SelectedRuns::from_elem(1..2, 1))][..]),
                None
            ],
            true
        ),
        Err(OperationError::StructureMismatch { .. })
    ));
    assert_eq!(output, before);

    assert!(matches!(
        oriented_fusion_restrict_owned(
            source.structure(),
            FusionOperand::direct(&destination_operand()),
            &[0.0; 12],
            &[
                Some(&[(SectorId::new(0), SelectedRuns::from_elem(1..2, 1))][..]),
                None
            ],
        ),
        Err(OperationError::StructureMismatch { .. })
    ));
}

/// What: a two-run selection gathers rows `{0, 2}` of every sector in
/// order, and the scatter puts them back there (zeros elsewhere): the
/// dense row gather and its adjoint, by hand.
#[test]
fn two_run_selection_gathers_and_scatters_rows_in_order() {
    let full = destination_operand();
    let kept = [
        (SectorId::new(0), runs(&[0..1, 2..3])),
        (SectorId::new(1), runs(&[0..1, 2..3])),
    ];
    let restricted = source_with_shapes(&[vec![2, 2], vec![2, 2]]);
    // Column-major 3x2 per sector: block 0 holds 0..6, block 1 6..12.
    let data: Vec<f64> = (0..12).map(f64::from).collect();
    let gathered = oriented_fusion_restrict_owned(
        restricted.structure(),
        FusionOperand::direct(&full),
        &data,
        &[Some(&kept[..]), None],
    )
    .unwrap();
    assert_eq!(gathered, vec![0.0, 2.0, 3.0, 5.0, 6.0, 8.0, 9.0, 11.0]);
    let mut scattered = vec![0.0; 12];
    fusion_scatter_into(
        strided_kernel::Exec::serial(),
        full.structure(),
        &mut scattered,
        restricted.structure(),
        FusionOperand::direct(&restricted),
        &gathered,
        &[Some(&kept[..]), None],
        true,
    )
    .unwrap();
    assert_eq!(
        scattered,
        vec![0.0, 0.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 8.0, 9.0, 0.0, 11.0]
    );
}

/// Applies `fusion_restrict_moves` of `(destination, source, runs)` on the
/// Host, reading `from` and writing `into`; `swap` exchanges the read and
/// write sides of every move.
fn apply_moves(
    destination: &BlockStructure,
    source: &DynamicFusionMapSpace,
    runs: &[SectorRunTable<'_>],
    from: &[f64],
    into: &mut [f64],
    swap: bool,
) {
    fusion_restrict_moves(
        destination,
        FusionOperand::direct(source),
        runs,
        |dims, dst_strides, dst_offset, src_strides, src_offset| {
            let (write, read) = if swap {
                ((src_strides, src_offset), (dst_strides, dst_offset))
            } else {
                ((dst_strides, dst_offset), (src_strides, src_offset))
            };
            let count: usize = dims.iter().product();
            for linear in 0..count {
                let (mut rest, mut w, mut r) = (linear, write.1, read.1);
                for (axis, &extent) in dims.iter().enumerate() {
                    w += (rest % extent) * write.0[axis];
                    r += (rest % extent) * read.0[axis];
                    rest /= extent;
                }
                into[w] = from[r];
            }
            Ok(())
        },
    )
    .unwrap();
}

/// What: the emitted moves are the Host restriction's element map, on two
/// blocks with a two-run selection of rows and a one-run selection of
/// columns.
#[test]
fn restrict_moves_match_kernel() {
    let full = destination_operand();
    let rows = [
        (SectorId::new(0), runs(&[0..1, 2..3])),
        (SectorId::new(1), runs(&[0..1, 2..3])),
    ];
    let columns = [
        (SectorId::new(0), SelectedRuns::from_elem(1..2, 1)),
        (SectorId::new(1), SelectedRuns::from_elem(0..2, 1)),
    ];
    let restricted = source_with_shapes(&[vec![2, 1], vec![2, 2]]);
    let table = [Some(&rows[..]), Some(&columns[..])];
    let data: Vec<f64> = (0..12).map(f64::from).collect();
    let expected = oriented_fusion_restrict_owned(
        restricted.structure(),
        FusionOperand::direct(&full),
        &data,
        &table,
    )
    .unwrap();
    let mut moved = vec![f64::NAN; restricted.required_len()];
    apply_moves(
        restricted.structure(),
        &full,
        &table,
        &data,
        &mut moved,
        false,
    );
    assert_eq!(moved, expected);
}

/// What: the same moves with read and write sides exchanged, into zeros,
/// are the embedding (the scatter into a zero destination).
#[test]
fn swapped_restrict_moves_embed() {
    let full = destination_operand();
    let rows = [
        (SectorId::new(0), runs(&[0..1, 2..3])),
        (SectorId::new(1), SelectedRuns::from_elem(1..3, 1)),
    ];
    let restricted = source_with_shapes(&[vec![2, 2], vec![2, 2]]);
    let table = [Some(&rows[..]), None];
    let data: Vec<f64> = (1..=8).map(f64::from).collect();
    let mut expected = vec![0.0; full.required_len()];
    fusion_scatter_into(
        strided_kernel::Exec::serial(),
        full.structure(),
        &mut expected,
        restricted.structure(),
        FusionOperand::direct(&restricted),
        &data,
        &table,
        true,
    )
    .unwrap();
    let mut moved = vec![0.0; full.required_len()];
    apply_moves(
        restricted.structure(),
        &full,
        &table,
        &data,
        &mut moved,
        true,
    );
    assert_eq!(moved, expected);
}

/// The full two-sector space, read as a restriction source.
fn destination_operand() -> crate::DynamicFusionMapSpace {
    source_with_shapes(&[vec![3, 2], vec![3, 2]])
}

/// Per block, lazy `add` normalizes one joint layout and walks it
/// once (it made two adapter calls, each converting and then normalizing
/// its own layout), and restriction and adjoint materialization normalize
/// once per block.
#[test]
fn checked_block_paths_make_one_layout_pass_and_one_walk_per_block() {
    use symtn_operations::{
        take_checked_block_passes, take_owned_block_prefills, CheckedBlockPasses,
    };
    let passes = |count| CheckedBlockPasses {
        layout_passes: count,
        span_walks: count,
    };
    let destination = two_key_destination();
    let operand = destination_operand();
    let data: Vec<f64> = (0..12).map(f64::from).collect();
    take_checked_block_passes();
    take_owned_block_prefills();
    let output = oriented_fusion_add_owned(
        &destination,
        symtn_core::AllRegions,
        FusionOperand::direct(&operand),
        &[(&data[..], symtn_core::AllRegions)],
        FusionOperand::direct(&operand),
        &[(&data[..], symtn_core::AllRegions)],
        2.0,
        0.5,
    )
    .unwrap();
    assert_eq!(take_checked_block_passes(), passes(2));
    assert_eq!(
        output,
        data.iter().map(|x| 2.0 * x + 0.5 * x).collect::<Vec<_>>()
    );

    let output = oriented_fusion_restrict_owned(
        &destination,
        FusionOperand::direct(&operand),
        &data,
        &[None, None],
    )
    .unwrap();
    assert_eq!(take_checked_block_passes(), passes(2));
    assert_eq!(output, data);

    let (logical, parent_space, _, parent) = adjoint_fixture();
    take_checked_block_passes();
    let materialized = crate::adjoint::materialize_adjoint_data_dyn(
        &parent_space,
        &logical,
        &parent,
        symtn_core::AllRegions,
        symtn_core::AllRegions,
    )
    .unwrap();
    assert_eq!(take_checked_block_passes(), passes(1));
    assert_eq!(materialized.len(), 6);
    // Each owned output tiles its storage, so none is zero-filled
    // before the blocks overwrite it.
    assert_eq!(take_owned_block_prefills(), 0);
}

#[test]
fn oriented_add_and_inner_read_the_adjoint_parent_in_both_orders() {
    let (logical, parent_space, direct, parent) = adjoint_fixture();
    let direct_operand = FusionOperand::direct(&logical);
    let adjoint_operand = FusionOperand::adjoint(&parent_space);
    let alpha = Complex64::new(0.5, -0.25);
    let beta = Complex64::new(-1.0, 0.75);
    let mut expected = vec![Complex64::zero(); 6];
    for column in 0..2 {
        for row in 0..3 {
            let logical_index = row + 3 * column;
            let parent_index = column + 2 * row;
            expected[logical_index] =
                alpha * direct[logical_index] + beta * parent[parent_index].conj();
        }
    }
    for (lhs, lhs_data, rhs, rhs_data, lhs_factor, rhs_factor) in [
        (
            direct_operand,
            direct.as_slice(),
            adjoint_operand,
            parent.as_slice(),
            alpha,
            beta,
        ),
        (
            adjoint_operand,
            parent.as_slice(),
            direct_operand,
            direct.as_slice(),
            beta,
            alpha,
        ),
    ] {
        let output = oriented_fusion_add_owned(
            logical.structure(),
            symtn_core::AllRegions,
            lhs,
            &[(lhs_data, symtn_core::AllRegions)],
            rhs,
            &[(rhs_data, symtn_core::AllRegions)],
            lhs_factor,
            rhs_factor,
        )
        .unwrap();
        assert_eq!(output, expected);
    }

    let expected_inner = (0..6).fold(Complex64::zero(), |sum, logical_index| {
        let row = logical_index % 3;
        let column = logical_index / 3;
        let parent_index = column + 2 * row;
        sum + direct[logical_index].conj() * parent[parent_index].conj()
    });
    assert_eq!(
        oriented_fusion_inner(
            logical.structure(),
            direct_operand,
            &direct,
            adjoint_operand,
            &parent,
            |_| 1.0,
        )
        .unwrap(),
        expected_inner
    );
    assert_eq!(
        oriented_fusion_inner_with(
            logical.structure(),
            direct_operand,
            &direct,
            adjoint_operand,
            &parent,
            |_| Ok::<_, OperationError>(1.0),
        )
        .unwrap(),
        expected_inner
    );
    assert_eq!(
        oriented_fusion_inner(
            logical.structure(),
            adjoint_operand,
            &parent,
            direct_operand,
            &direct,
            |_| 1.0,
        )
        .unwrap(),
        expected_inner.conj()
    );

    let inactive = vec![Complex64::new(f64::NAN, f64::NAN); parent.len()];
    let output = oriented_fusion_add_owned(
        logical.structure(),
        symtn_core::AllRegions,
        direct_operand,
        &[(&direct[..], symtn_core::AllRegions)],
        adjoint_operand,
        &[(&inactive[..], symtn_core::AllRegions)],
        Complex64::one(),
        Complex64::zero(),
    )
    .unwrap();
    assert_eq!(output, direct);

    let output = oriented_fusion_add_owned(
        logical.structure(),
        symtn_core::AllRegions,
        direct_operand,
        &[(
            &vec![Complex64::new(f64::NAN, f64::NAN); direct.len()][..],
            symtn_core::AllRegions,
        )],
        adjoint_operand,
        &[(&parent[..], symtn_core::AllRegions)],
        Complex64::zero(),
        Complex64::one(),
    )
    .unwrap();
    let expected = (0..6)
        .map(|logical_index| {
            let row = logical_index % 3;
            let column = logical_index / 3;
            parent[column + 2 * row].conj()
        })
        .collect::<Vec<_>>();
    assert_eq!(output, expected);

    let output = oriented_fusion_add_owned(
        logical.structure(),
        symtn_core::AllRegions,
        direct_operand,
        &[(
            &vec![Complex64::new(f64::NAN, f64::NAN); direct.len()][..],
            symtn_core::AllRegions,
        )],
        adjoint_operand,
        &[(&inactive[..], symtn_core::AllRegions)],
        Complex64::zero(),
        Complex64::zero(),
    )
    .unwrap();
    assert_eq!(output, vec![Complex64::zero(); direct.len()]);
}
