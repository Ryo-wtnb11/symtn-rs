use super::*;
use crate::probe::take_owned_block_prefills;
use crate::test_numerics::numerics::nan_folded_bits;
use num_complex::Complex64;
use symtn_core::{BlockKey, BlockSpec};

fn structure(blocks: &[(&[usize], &[usize], usize)]) -> BlockStructure {
    BlockStructure::from_blocks_with_rank(
        3,
        blocks
            .iter()
            .enumerate()
            .map(|(index, &(shape, strides, offset))| {
                BlockSpec::with_key(
                    BlockKey::opaque([index as u64]),
                    shape.to_vec(),
                    strides.to_vec(),
                    offset,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}

/// Column-major, an empty block, an axis-permuted compact block, and
/// extent-one axes with arbitrary strides: 23 elements, tiled in order.
fn tiled() -> BlockStructure {
    structure(&[
        (&[2, 3, 1], &[1, 2, 6], 0),
        (&[0, 4, 2], &[1, 1, 4], 6),
        (&[3, 2, 2], &[4, 1, 2], 6),
        (&[1, 5, 1], &[7, 1, 9], 18),
    ])
}

fn values() -> Vec<Complex64> {
    let special = [
        Complex64::new(-0.0, 0.0),
        Complex64::new(f64::NAN, 1.0),
        Complex64::new(f64::INFINITY, -0.0),
        Complex64::new(f64::MIN_POSITIVE / 4.0, -2.5),
    ];
    (0..96)
        .map(|i| {
            special
                .get(i % 11)
                .copied()
                .unwrap_or(Complex64::new(i as f64 * 0.75 - 9.0, 1.0 - i as f64 * 0.5))
        })
        .collect()
}

fn bits(values: &[Complex64]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|value| (nan_folded_bits(value.re), nan_folded_bits(value.im)))
        .collect()
}

/// Padded, transposed source strides (and a reversed axis order) per
/// block, all in bounds of `values()`.
fn source_stride(block: usize, axis: usize) -> usize {
    [[1, 5, 30], [2, 1, 9], [15, 1, 3], [40, 13, 1]][block][axis]
}

type Writer<'a> = BlockOverwrite<'a, Complex64>;

fn write_copy(
    allow_uninit: bool,
    conjugate: bool,
    alpha: Complex64,
) -> Result<Vec<Complex64>, OperationError> {
    let source = values();
    let mut index = 0;
    overwrite_owned_blocks_in(
        &tiled(),
        symtn_core::AllRegions,
        allow_uninit,
        None,
        |_, writer: &mut Writer<'_>| {
            let block = index;
            index += 1;
            writer.copy(
                |axis| Ok(source_stride(block, axis)),
                &source,
                2 + block,
                conjugate,
                alpha,
            )
        },
    )
}

fn write_add(allow_uninit: bool, alpha: Complex64, beta: Complex64) -> Vec<Complex64> {
    let lhs = values();
    let rhs: Vec<Complex64> = values().into_iter().rev().collect();
    let mut index = 0;
    overwrite_owned_blocks_in(
        &tiled(),
        symtn_core::AllRegions,
        allow_uninit,
        None,
        |_, writer: &mut Writer<'_>| {
            let block = index;
            index += 1;
            writer.add(
                |axis| Ok((source_stride(block, axis), source_stride(3 - block, axis))),
                (&lhs, block, block % 2 == 0),
                (&rhs, 1, block % 2 == 1),
                alpha,
                beta,
            )
        },
    )
    .unwrap()
}

/// What: a stacked output equals the per-member outputs laid end to end,
/// bit for bit, with and without the tiling proof; the member axis never
/// triggers a fill of its own, and a two-source add is refused.
#[test]
fn stacked_copies_equal_the_per_member_outputs_bitwise() {
    const MEMBERS: usize = 3;
    let member_source = |member: usize| -> Vec<Complex64> {
        values()
            .into_iter()
            .map(|value| value * Complex64::new(1.0 + member as f64, -(member as f64)))
            .collect()
    };
    let stacked: Vec<Complex64> = (0..MEMBERS).flat_map(member_source).collect();
    let one = Complex64::new(1.0, 0.0);
    let run = |allow_uninit: bool| {
        let mut index = 0;
        let member_axis = MemberAxis {
            members: MEMBERS,
            destination_stride: 23,
            source_stride: 96,
        };
        overwrite_owned_blocks_in(
            &tiled(),
            symtn_core::AllRegions,
            allow_uninit,
            Some(member_axis),
            |_, writer: &mut Writer<'_>| {
                let block = index;
                index += 1;
                writer.copy(
                    |axis| Ok(source_stride(block, axis)),
                    &stacked,
                    2 + block,
                    block % 2 == 1,
                    one,
                )
            },
        )
        .unwrap()
    };
    let expected: Vec<Complex64> = (0..MEMBERS)
        .flat_map(|member| {
            let source = member_source(member);
            let mut index = 0;
            overwrite_owned_blocks_in(
                &tiled(),
                symtn_core::AllRegions,
                true,
                None,
                |_, writer: &mut Writer<'_>| {
                    let block = index;
                    index += 1;
                    writer.copy(
                        |axis| Ok(source_stride(block, axis)),
                        &source,
                        2 + block,
                        block % 2 == 1,
                        one,
                    )
                },
            )
            .unwrap()
        })
        .collect();
    take_owned_block_prefills();
    let uninit = run(true);
    assert_eq!(take_owned_block_prefills(), 0);
    assert_eq!(bits(&uninit), bits(&expected));
    let zeroed = run(false);
    assert_eq!(take_owned_block_prefills(), 23 * MEMBERS);
    assert_eq!(bits(&zeroed), bits(&expected));

    let refused = overwrite_owned_member_blocks(&tiled(), MEMBERS, 96, |_, writer| {
        writer.add(
            |_| Ok((1, 1)),
            (&stacked, 0, false),
            (&stacked, 0, false),
            one,
            one,
        )
    });
    assert!(matches!(
        refused,
        Err(OperationError::InvalidArgument { message }) if message.contains("block copies only")
    ));
}

/// What: a tiled layout skips the fill and stores the same bits as the
/// base sequence (zero fill, then the initialized kernels), for copies,
/// scaled and conjugated copies, and every coefficient case of an add.
#[test]
fn tiled_blocks_skip_the_fill_and_match_the_zero_fill_sequence_bitwise() {
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    let scaled = Complex64::new(0.5, -0.25);
    for conjugate in [false, true] {
        for alpha in [one, scaled, zero] {
            take_owned_block_prefills();
            let uninit = write_copy(true, conjugate, alpha).unwrap();
            assert_eq!(take_owned_block_prefills(), 0);
            let base = write_copy(false, conjugate, alpha).unwrap();
            assert_eq!(take_owned_block_prefills(), 23);
            assert_eq!(bits(&uninit), bits(&base));
        }
    }
    for (alpha, beta) in [
        (one, scaled),
        (scaled, -one),
        (zero, scaled),
        (scaled, zero),
        (zero, zero),
    ] {
        take_owned_block_prefills();
        let uninit = write_add(true, alpha, beta);
        assert_eq!(take_owned_block_prefills(), 0);
        assert_eq!(bits(&uninit), bits(&write_add(false, alpha, beta)));
    }
}

/// A U(1) `V ⊗ V <- V ⊗ V` coupled-sector layout: several trees per
/// coupled sector, so blocks are strided sub-matrices that tile only
/// jointly (the case the compact proof rejects).
fn coupled() -> std::sync::Arc<BlockStructure> {
    coupled_with(3)
}

/// [`coupled`] with degeneracy `top` for the charge-1 sector.
fn coupled_with(top: usize) -> std::sync::Arc<BlockStructure> {
    use symtn_core::{
        FusionProductSpace, FusionTreeHomSpace, SectorId, SectorLeg, U1FusionRule, U1Irrep,
    };
    let leg = || {
        SectorLeg::new(
            [
                (SectorId::from(U1Irrep::new(-1).unwrap()), 2),
                (SectorId::from(U1Irrep::new(0).unwrap()), 1),
                (SectorId::from(U1Irrep::new(1).unwrap()), top),
            ],
            false,
        )
    };
    let product = || FusionProductSpace::new([leg(), leg()]);
    FusionTreeHomSpace::new(product(), product())
        .coupled_subblock_structure_from_leg_degeneracies(&U1FusionRule)
        .unwrap()
}

/// What: on a coupled-sector layout whose blocks are not contiguous
/// ranges, the unfilled output stores the base sequence's bits for a
/// transposing conjugated copy, every add coefficient case (both zero
/// included), and an explicit zero block.
#[test]
fn coupled_sector_blocks_skip_the_fill_and_match_the_zero_fill_sequence_bitwise() {
    let structure = coupled();
    let len = structure.required_len().unwrap();
    assert!((0..structure.block_count()).any(|index| {
        let block = structure.block(index).unwrap();
        block.element_count().unwrap() > 0 && !is_compact(block.shape(), block.strides())
    }));
    assert!(!compact_blocks_tile_storage(&structure, len).unwrap());
    assert!(structure.storage_tiling_proven());
    let lhs = values().into_iter().cycle().take(len).collect::<Vec<_>>();
    let rhs = lhs.iter().rev().copied().collect::<Vec<_>>();
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    let scaled = Complex64::new(0.5, -0.25);
    let run = |allow_uninit: bool, alpha: Complex64, beta: Complex64, mode: u8| {
        overwrite_owned_blocks_in(
            &structure,
            symtn_core::AllRegions,
            allow_uninit,
            None,
            |block, writer: &mut Writer<'_>| {
                let strides = block.strides();
                // Reversed axis order reads a transposed, still in-bounds view.
                let rank = strides.len();
                match mode {
                    0 => writer.copy(
                        |axis| Ok(strides[rank - 1 - axis]),
                        &lhs,
                        block.offset(),
                        true,
                        alpha,
                    ),
                    1 => writer.add(
                        |axis| Ok((strides[axis], strides[axis])),
                        (&lhs, block.offset(), false),
                        (&rhs, block.offset(), true),
                        alpha,
                        beta,
                    ),
                    _ => writer.zero(),
                }
            },
        )
        .unwrap()
    };
    for (alpha, beta, mode) in [
        (one, zero, 0),
        (scaled, zero, 0),
        (one, scaled, 1),
        (scaled, -one, 1),
        (zero, scaled, 1),
        (scaled, zero, 1),
        (zero, zero, 1),
        (zero, zero, 2),
    ] {
        take_owned_block_prefills();
        let uninit = run(true, alpha, beta, mode);
        assert_eq!(take_owned_block_prefills(), 0);
        assert_eq!(
            bits(&uninit),
            bits(&run(false, alpha, beta, mode)),
            "mode {mode}"
        );
    }
}

/// What: layouts without the tiling proof keep the zero fill and the
/// unwritten storage reads as zero.
#[test]
fn untiled_layouts_keep_the_zero_fill() {
    let source = [2.0f64; 16];
    for (layout, len) in [
        // A hole between the blocks.
        (
            structure(&[(&[2, 1, 1], &[1, 1, 1], 0), (&[2, 1, 1], &[1, 1, 1], 3)]),
            5,
        ),
        // Contiguous, but not in block order.
        (
            structure(&[(&[2, 1, 1], &[1, 1, 1], 2), (&[2, 1, 1], &[1, 1, 1], 0)]),
            4,
        ),
        // A padded block.
        (structure(&[(&[2, 2, 1], &[1, 3, 1], 0)]), 5),
    ] {
        take_owned_block_prefills();
        let data = overwrite_owned_blocks(&layout, symtn_core::AllRegions, |_, writer| {
            writer.copy(|_| Ok(1), &source, 0, false, 1.0)
        })
        .unwrap();
        assert_eq!(take_owned_block_prefills(), len);
        assert_eq!(data.len(), len);
        assert_eq!(data.iter().filter(|&&value| value == 0.0).count(), len - 4);
    }
}

/// What: a writer that leaves a block unwritten, or writes one twice,
/// is an error, and nothing is returned.
#[test]
fn every_block_is_written_exactly_once() {
    let source = values();
    let unwritten = overwrite_owned_blocks(
        &tiled(),
        symtn_core::AllRegions,
        |block, writer: &mut Writer<'_>| {
            if block.shape() == [3, 2, 2] {
                return Ok(());
            }
            writer.zero()
        },
    );
    assert!(matches!(
        unwritten,
        Err(OperationError::InvalidArgument { message }) if message.contains("left unwritten")
    ));
    let twice = overwrite_owned_blocks(
        &tiled(),
        symtn_core::AllRegions,
        |_, writer: &mut Writer<'_>| {
            writer.zero()?;
            writer.copy(|_| Ok(1), &source, 0, false, Complex64::new(1.0, 0.0))
        },
    );
    assert!(
        matches!(twice, Err(OperationError::InvalidArgument { message }) if message.contains("written twice"))
    );
    // A failed write leaves the block claimable, but an error returned
    // by the writer still aborts the output.
    let failed = overwrite_owned_blocks(
        &tiled(),
        symtn_core::AllRegions,
        |_, writer: &mut Writer<'_>| {
            writer.copy(|_| Ok(1), &source[..1], 0, false, Complex64::new(1.0, 0.0))
        },
    );
    assert!(failed.is_err());
    let zeros = overwrite_owned_blocks(
        &tiled(),
        symtn_core::AllRegions,
        |_, writer: &mut Writer<'_>| writer.zero(),
    )
    .unwrap();
    assert_eq!(bits(&zeros), bits(&[Complex64::new(0.0, 0.0); 23]));
}

/// One column-major `2 x 3 x 1` block, tiled `0..6`, gathered from a
/// column-major `4 x 5 x 1` source (strides `1, 4, 20`) at rows `{0, 3}`
/// and columns `{0, 2, 3}`: two runs on each of the first two axes.
fn gather_block() -> BlockStructure {
    structure(&[(&[2, 3, 1], &[1, 2, 6], 0)])
}

fn gather_runs() -> [Range<usize>; 4] {
    [0..1, 3..4, 0..1, 2..4]
}

fn write_gather(
    allow_uninit: bool,
    member_axis: Option<MemberAxis>,
    source: &[Complex64],
    runs: &[AxisRuns<'_>],
) -> Result<Vec<Complex64>, OperationError> {
    overwrite_owned_blocks_in(
        &gather_block(),
        symtn_core::AllRegions,
        allow_uninit,
        member_axis,
        |_, writer: &mut Writer<'_>| {
            writer.copy_runs(
                |axis| Ok([1, 4, 20][axis]),
                source,
                1,
                true,
                Complex64::new(1.0, 0.0),
                runs,
            )
        },
    )
}

/// What: a multi-run gather stores, bit for bit, the conjugated source
/// elements at the selected positions in order (an index-by-index
/// oracle), into uninitialized and zeroed storage and for every member of
/// a stacked output; one run per axis is exactly `copy`.
#[test]
fn copy_runs_gathers_the_selected_positions_in_order_bitwise() {
    let source = values();
    let all = gather_runs();
    let runs = [Some(&all[..2]), Some(&all[2..]), None];
    let rows = [0, 3];
    let columns = [0, 2, 3];
    let oracle = |member: usize| -> Vec<Complex64> {
        let mut expected = Vec::new();
        for &column in &columns {
            for &row in &rows {
                expected.push(source[member * 40 + 1 + row + 4 * column].conj());
            }
        }
        expected
    };
    for allow_uninit in [true, false] {
        let gathered = write_gather(allow_uninit, None, &source, &runs).unwrap();
        assert_eq!(bits(&gathered), bits(&oracle(0)));
        let member_axis = MemberAxis {
            members: 2,
            destination_stride: 6,
            source_stride: 40,
        };
        let stacked = write_gather(allow_uninit, Some(member_axis), &source, &runs).unwrap();
        let expected: Vec<Complex64> = (0..2).flat_map(oracle).collect();
        assert_eq!(bits(&stacked), bits(&expected));
    }
    let contiguous = 1..3;
    let single = [Some(core::slice::from_ref(&contiguous)), None, None];
    let block = structure(&[(&[2, 3, 1], &[1, 2, 6], 0)]);
    let with_copy = overwrite_owned_blocks(
        &block,
        symtn_core::AllRegions,
        |_, writer: &mut Writer<'_>| {
            writer.copy(
                |axis| Ok([1, 4, 20][axis]),
                &source,
                2,
                true,
                Complex64::new(1.0, 0.0),
            )
        },
    )
    .unwrap();
    assert_eq!(
        bits(&write_gather(true, None, &source, &single).unwrap()),
        bits(&with_copy)
    );
}

/// What: runs that do not cover the block exactly, or are
/// empty, unsorted, overlapping or one short of the rank, and a source
/// envelope past the end, are typed errors raised before the first
/// write: nothing is published and no span walk ran.
#[test]
fn copy_runs_rejects_an_uncovered_block_before_any_write() {
    let source = values();
    let short = 0..1;
    let unsorted = [3..4, 0..1];
    let overlapping = [0..2, 1..2];
    let empty = [0..0, 0..2];
    let far = [0..1, 95..96];
    let invalid: [&[AxisRuns<'_>]; 5] = [
        // Covers one row of two: the extent - 1 under-coverage.
        &[Some(core::slice::from_ref(&short)), None, None],
        &[Some(&unsorted[..]), None, None],
        &[Some(&overlapping[..]), None, None],
        &[Some(&empty[..]), None, None],
        &[None, None],
    ];
    for runs in invalid {
        crate::take_checked_block_passes();
        for allow_uninit in [true, false] {
            assert!(matches!(
                write_gather(allow_uninit, None, &source, runs),
                Err(OperationError::InvalidArgument { .. })
            ));
        }
        assert_eq!(crate::take_checked_block_passes(), Default::default());
    }
    crate::take_checked_block_passes();
    assert!(matches!(
        write_gather(true, None, &source, &[Some(&far[..]), None, None]),
        Err(OperationError::OffsetOverflow { .. })
    ));
    assert_eq!(crate::take_checked_block_passes(), Default::default());
}

/// What: the piece walk visits the cartesian product of the runs in
/// column-major order with packed and sparse starts, and nothing for an
/// axis with no runs.
#[test]
fn run_pieces_walk_the_product_of_the_runs() {
    let axis0 = [0..1, 3..5];
    let axis2 = [1..2, 4..6];
    let mut pieces = Vec::new();
    for_each_run_piece::<()>(
        &[3, 2, 3],
        &[Some(&axis0), None, Some(&axis2)],
        |s, p, q| {
            pieces.push((s.to_vec(), p.to_vec(), q.to_vec()));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(
        pieces,
        vec![
            (vec![1, 2, 1], vec![0, 0, 0], vec![0, 0, 1]),
            (vec![2, 2, 1], vec![1, 0, 0], vec![3, 0, 1]),
            (vec![1, 2, 2], vec![0, 0, 1], vec![0, 0, 4]),
            (vec![2, 2, 2], vec![1, 0, 1], vec![3, 0, 4]),
        ]
    );
    let none: [Range<usize>; 0] = [];
    let mut count = 0;
    for_each_run_piece::<()>(&[0, 2], &[Some(&none), None], |_, _, _| {
        count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(count, 0);
}

/// What: unwinding from a block writer after earlier blocks were
/// written drops the storage without exposing it (Miri checks the
/// partially initialized buffer is never read or published).
#[test]
fn panicking_block_writer_publishes_nothing() {
    let source = values();
    let result = std::panic::catch_unwind(|| {
        let mut index = 0;
        let _ = overwrite_owned_blocks(
            &tiled(),
            symtn_core::AllRegions,
            |_, writer: &mut Writer<'_>| {
                index += 1;
                if index == 3 {
                    panic!("injected block writer panic");
                }
                writer.copy(|_| Ok(1), &source, 0, false, Complex64::new(1.0, 0.0))
            },
        );
    });
    assert!(result.is_err());
}

/// What: the no-prefill publish of a part relies only on the tiling proof
/// over its subset. A part whose held blocks fill its buffer skips the fill
/// and holds exactly its regions' values; a buffer longer than its held
/// blocks, or a region table under which a held block leaves its region,
/// falls back to the zero prefill.
#[test]
fn a_part_skips_the_fill_only_when_its_held_blocks_tile_it() {
    let structure = coupled();
    let regions = structure.coupled_sector_regions(2).unwrap().unwrap();
    assert!(regions.len() >= 3);
    let source = values()
        .into_iter()
        .cycle()
        .take(structure.required_len().unwrap())
        .collect::<Vec<_>>();
    let mut starts = vec![None; regions.len()];
    let mut expected = Vec::new();
    for (index, region) in regions.iter().enumerate().step_by(2) {
        starts[index] = Some(expected.len());
        expected.extend_from_slice(&source[region.range()]);
    }
    let write = |subset: symtn_core::PartRegions<'_>| {
        take_owned_block_prefills();
        let data = overwrite_owned_blocks(&structure, subset, |block, writer: &mut Writer<'_>| {
            let strides = block.strides();
            writer.copy(
                |axis| Ok(strides[axis]),
                &source,
                block.offset(),
                false,
                Complex64::new(1.0, 0.0),
            )
        });
        (data, take_owned_block_prefills())
    };

    let held = expected.len();
    let part = symtn_core::PartRegions::new(&regions, &starts, held).unwrap();
    let (data, prefills) = write(part);
    assert_eq!(prefills, 0);
    assert_eq!(bits(&data.unwrap()), bits(&expected));

    let gap = symtn_core::PartRegions::new(&regions, &starts, held + 1).unwrap();
    let (data, prefills) = write(gap);
    assert_eq!(prefills, held + 1);
    let mut padded = expected.clone();
    padded.push(Complex64::new(0.0, 0.0));
    assert_eq!(bits(&data.unwrap()), bits(&padded));

    // The region table of a structure with a smaller charge-1 degeneracy:
    // it passes `PartRegions::new`, but its regions do not contain this
    // structure's held blocks.
    let foreign = coupled_with(2);
    let foreign = foreign.coupled_sector_regions(2).unwrap().unwrap();
    assert_eq!(foreign.len(), regions.len());
    let mut foreign_starts = vec![None; foreign.len()];
    let mut foreign_len = 0;
    for (index, region) in foreign.iter().enumerate().step_by(2) {
        foreign_starts[index] = Some(foreign_len);
        foreign_len += region.range().len();
    }
    let outside = symtn_core::PartRegions::new(&foreign, &foreign_starts, foreign_len).unwrap();
    assert!(
        !subset_blocks_tile_storage(&structure, outside, structure.required_len().unwrap())
            .unwrap()
    );
    let (_, prefills) = write(outside);
    assert_eq!(prefills, foreign_len);
}
