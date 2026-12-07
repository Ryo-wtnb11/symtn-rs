use super::*;
use std::cell::Cell;

std::thread_local! {
    /// The pieces [`contiguous_pieces`] walked on this thread, and the
    /// longest of them.
    static PIECES: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

pub(super) fn observe_piece(len: usize) {
    PIECES.with(|pieces| {
        let (count, longest) = pieces.get();
        pieces.set((count + 1, longest.max(len)));
    });
}

fn take_pieces() -> (usize, usize) {
    PIECES.with(|pieces| pieces.replace((0, 0)))
}

/// What: a contiguous run of at most one piece is walked as one loop and
/// a longer one in pieces of at most [`CONTIGUOUS_PIECE_BYTES`], and on
/// both stores every element lands where a plain copy puts it, for short
/// lengths, lengths around the piece size and unaligned starts.
#[test]
fn contiguous_runs_copy_whole_or_in_bounded_pieces() {
    let piece = contiguous_piece::<f64>();
    assert_eq!(piece * size_of::<f64>(), CONTIGUOUS_PIECE_BYTES);
    let block = 8;
    let src: Vec<f64> = (0..3 * piece + 8).map(|i| i as f64 + 0.5).collect();
    let lengths = [
        0,
        1,
        block - 1,
        block,
        block + 1,
        2 * block + 1,
        piece - 1,
        piece,
        piece + 1,
        2 * piece + 1,
    ];
    for len in lengths {
        for (dst_offset, src_offset) in [(0, 0), (1, 3), (5, 2)] {
            let layout = [len];
            let baked =
                BakedFusedLayout::from_compiled_normalized_slices(&layout, &[1], &[1], None);
            let expected = &src[src_offset..src_offset + len];
            let pieces = if len > piece { len.div_ceil(piece) } else { 0 };
            let mut dst = vec![-1.0; len + dst_offset + 1];
            take_pieces();
            span::<Init, _, f64>(
                &mut dst,
                &src,
                baked,
                dst_offset as isize,
                src_offset as isize,
                &mut [0],
                &Write(|value: f64| value),
            );
            let (count, longest) = take_pieces();
            assert_eq!(count, pieces);
            assert!(longest <= piece);
            assert_eq!(&dst[dst_offset..dst_offset + len], expected);
            assert!(dst[..dst_offset].iter().all(|&value| value == -1.0));
            assert_eq!(dst[dst_offset + len], -1.0);

            // The owned-output path: the margins and `span` together
            // write every slot, and `initialize_owned` returns them.
            let written = crate::owned_overwrite_buffer::initialize_owned::<f64, ()>(
                len + dst_offset + 1,
                |uninit| {
                    for slot in &mut uninit[..dst_offset] {
                        slot.write(-1.0);
                    }
                    uninit[dst_offset + len].write(-1.0);
                    span::<Uninit, _, f64>(
                        uninit,
                        &src,
                        baked,
                        dst_offset as isize,
                        src_offset as isize,
                        &mut [0],
                        &Write(|value: f64| value),
                    );
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(take_pieces().0, pieces);
            assert_eq!(written, dst);
        }
    }
}

/// What: an outer axis of long contiguous runs pieces every run at
/// the same bound and keeps each run at its own offsets.
#[test]
fn every_long_run_of_a_layout_is_pieced() {
    let piece = contiguous_piece::<f64>();
    let len = piece + 3;
    let src: Vec<f64> = (0..3 * len + 7).map(|i| i as f64).collect();
    let mut dst = vec![0.0; 2 * (len + 2)];
    take_pieces();
    span::<Init, _, f64>(
        &mut dst,
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(
            &[len, 2],
            &[1, (len + 2) as isize],
            &[1, (len + 7) as isize],
            None,
        ),
        0,
        0,
        &mut [0; 2],
        &Write(|value: f64| value),
    );
    assert_eq!(take_pieces(), (4, piece));
    assert_eq!(dst[..len], src[..len]);
    assert_eq!(dst[len + 2..2 * len + 2], src[len + 7..2 * len + 7]);
}

/// Walks `dims` through [`set_conflict_pieces`] in pieces of `PIECE`
/// positions from a source whose axis 1 is unit-strided and whose inner
/// stride is `way` elements, in both signs, into the dense column-major
/// destination; each slot must hold `map` of the source element its
/// multi-index addresses.
fn assert_pieces_match_formula<T: Copy + PartialEq + core::fmt::Debug>(
    dims: &[usize],
    fill: impl Fn(usize) -> T,
    map: impl Fn(T) -> T + Copy,
) {
    const PIECE: usize = 8;
    let way = (16 << 10) / size_of::<T>();
    let len = dims[0];
    assert!(len > PIECE && !len.is_multiple_of(PIECE));
    let outer: Vec<isize> = (1..dims.len())
        .map(|axis| 1 + 2 * (axis as isize - 1))
        .collect();
    let src_len = (len - 1) * way
        + dims[1..]
            .iter()
            .zip(&outer)
            .map(|(&d, &s)| (d - 1) * s as usize)
            .sum::<usize>()
        + 1;
    let src: Vec<T> = (0..src_len).map(&fill).collect();
    let count: usize = dims.iter().product();
    let mut dst_strides = vec![1isize; dims.len()];
    for axis in 1..dims.len() {
        dst_strides[axis] = dst_strides[axis - 1] * dims[axis - 1] as isize;
    }
    for sign in [1isize, -1] {
        let mut src_strides = vec![sign * way as isize];
        src_strides.extend(&outer);
        let src_offset = if sign < 0 {
            ((len - 1) * way) as isize
        } else {
            0
        };
        let mut dst = vec![fill(usize::MAX); count];
        let mut index = vec![0; dims.len()];
        set_conflict_pieces::<Init, _, T>(
            &mut dst,
            &src,
            dims,
            &dst_strides,
            &src_strides,
            0,
            src_offset,
            &mut index,
            &Write(map),
            PIECE,
        );
        for (slot, &value) in dst.iter().enumerate() {
            let (mut rest, mut position) = (slot, src_offset);
            for (&extent, &stride) in dims.iter().zip(&src_strides) {
                position += (rest % extent) as isize * stride;
                rest /= extent;
            }
            assert_eq!(
                value,
                map(src[position as usize]),
                "slot {slot}, sign {sign}"
            );
        }
    }
}

/// What: the piecewise walk writes every slot of an injective
/// destination exactly the value its multi-index addresses, for rank 2
/// and 3, both source stride signs, a run that is not a whole number of
/// pieces, and real and conjugated complex scalars.
#[test]
fn set_conflict_pieces_write_every_slot_from_its_source() {
    use num_complex::Complex64;
    let real = |i: usize| (i % 1009) as f64 + 0.25;
    let complex = |i: usize| Complex64::new((i % 1009) as f64, -((i % 31) as f64) - 0.5);
    for dims in [&[21, 3][..], &[21, 3, 2]] {
        assert_pieces_match_formula(dims, real, |v| v);
        assert_pieces_match_formula(dims, complex, |v: Complex64| v.conj());
    }
}

/// What: the per-set line count of a sweep, against hand counts over 256
/// sets of lines `i * stride + j` (`i < len`, `j < groups`).
#[test]
fn max_lines_per_set_counts_the_whole_sweep() {
    // Stride 32 lines: starts at sets 32 * (i mod 8), 16 groups stay
    // inside one start's 32 sets, so each set gets len / 8 lines.
    assert_eq!(max_lines_per_set(32, 64, 16, 256), 8);
    assert_eq!(max_lines_per_set(32, 72, 16, 256), 9);
    // Stride 48 lines (3 * 16): starts at sets 16 * (3i mod 16), and 32
    // groups span two starts, so each set gets 2 * len / 16 lines.
    assert_eq!(max_lines_per_set(48, 64, 32, 256), 8);
    assert_eq!(max_lines_per_set(48, 80, 32, 256), 10);
    // With 4 groups the same stride keeps one start per set: len / 16.
    assert_eq!(max_lines_per_set(48, 80, 4, 256), 5);
    // len 72: 4 whole turns (8 lines) plus starts 3i mod 16 for i < 8,
    // {0, 3, 6, 9, 12, 15, 2, 5}, of which 2 and 3 share a window.
    assert_eq!(max_lines_per_set(48, 72, 32, 256), 10);
    // Groups as wide as the stride: one range of 128 * 16 lines.
    assert_eq!(max_lines_per_set(16, 128, 16, 256), 8);
    assert_eq!(max_lines_per_set(16, 129, 16, 256), 9);
}

/// What: a run is cut only when its sweep overfills a set and it is
/// longer than one piece, the piece holds the measured lines per set of
/// one pass, and a stride that is not a whole number of lines is never
/// cut (Apple's geometry, any target).
#[test]
fn set_conflict_cuts_only_overfilled_line_multiple_strides() {
    use num_complex::Complex64;
    let rule = SetConflictRule {
        line_bytes: 64,
        way_bytes: 16 << 10,
        ways: 8,
        piece_lines_per_set: 2,
        min_piece: 8,
    };
    // 2048 B stride (power of two, 8 sets reached), 128 f64 columns.
    assert_eq!(set_conflict::<f64>(&rule, &[64, 128], &[256, 1]), None);
    assert_eq!(set_conflict::<f64>(&rule, &[72, 128], &[256, 1]), Some(16));
    // 3072 B stride (16 sets reached): 128 c64 columns overfill at 80,
    // 16 columns do not.
    assert_eq!(
        set_conflict::<Complex64>(&rule, &[64, 128], &[192, 1]),
        None
    );
    assert_eq!(
        set_conflict::<Complex64>(&rule, &[80, 128], &[192, 1]),
        Some(32)
    );
    assert_eq!(set_conflict::<Complex64>(&rule, &[80, 16], &[192, 1]), None);
    // 192 B stride (3 lines, all 256 sets reached, so a piece is 512
    // positions): a run of 9 is never cut, also when 16384 columns
    // (2048 line groups, (8 * 3 + 2048) / 256 > 8 lines per set)
    // overfill the sets.
    assert_eq!(set_conflict::<f64>(&rule, &[9, 16], &[24, 1]), None);
    assert_eq!(set_conflict::<f64>(&rule, &[9, 16384], &[24, 1]), None);
    // 1568 B stride: not a multiple of the line.
    assert_eq!(
        set_conflict::<Complex64>(&rule, &[512, 128], &[98, 1]),
        None
    );
}

/// What: [`span`] keeps source order on a repeated destination whose
/// run conflicts in L1: slot `s` is reached from `(s, 0)` and then
/// `(s - 1, 1)`, and keeps the later; a walk cut into pieces would leave
/// slot 8 (a piece start) with `(8, 0)`.
#[test]
fn span_updates_a_repeated_conflicting_destination_in_source_order() {
    let way = (16 << 10) / size_of::<f64>();
    let len = 21;
    let src: Vec<f64> = (0..(len - 1) * way + 2).map(|i| i as f64).collect();
    let mut dst = vec![-1.0; len + 1];
    span::<Init, _, f64>(
        &mut dst,
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(
            &[len, 2],
            &[1, 1],
            &[way as isize, 1],
            None,
        ),
        0,
        0,
        &mut [0; 2],
        &Write(|value: f64| value),
    );
    let expected: Vec<f64> = (0..=len)
        .map(|slot| match slot {
            0 => 0.0,
            slot => ((slot - 1) * way + 1) as f64,
        })
        .collect();
    assert_eq!(dst, expected);
}

/// Stops the traversal at its first element.
struct StopAtFirst;

impl Action<Init, f64> for StopAtFirst {
    fn element(&self, slot: &mut f64, value: f64) {
        assert_eq!((*slot, value), (7.0, 42.0));
        panic!("first element visited");
    }
}

/// What: a zero-stride extent above `isize::MAX` still visits its first
/// element rather than walking an empty range.
#[test]
#[should_panic(expected = "first element visited")]
fn span_visits_a_zero_stride_extent_above_isize_max() {
    let dims = [isize::MAX as usize + 1];
    let mut index = [0];
    span::<Init, _, f64>(
        &mut [7.0],
        &[42.0],
        BakedFusedLayout::from_compiled_normalized_slices(&dims, &[0], &[0], None),
        0,
        0,
        &mut index,
        &StopAtFirst,
    );
}

/// Counts the visits of a zero-sized run.
struct Count<'a>(&'a core::cell::Cell<usize>);

impl Action<Init, ()> for Count<'_> {
    fn element(&self, _: &mut (), _: ()) {
        self.0.set(self.0.get() + 1);
    }
}

/// What: a zero-sized source longer than `isize::MAX` with a stride of a
/// quarter of the address space is walked as exactly its `len`
/// positions, where a wrapped position would cycle inside its window.
#[test]
fn span_walks_exactly_len_positions_of_a_long_zero_sized_run() {
    let quarter = 1usize << (usize::BITS - 2);
    let src = vec![(); 3 * quarter + 1];
    let visits = core::cell::Cell::new(0);
    let mut index = [0];
    span::<Init, _, ()>(
        &mut [()],
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(&[4], &[0], &[quarter as isize], None),
        0,
        0,
        &mut index,
        &Count(&visits),
    );
    assert_eq!(visits.get(), 4);
}

/// Records each visited `(dst, src)` offset pair.
struct Record<'a>(&'a core::cell::RefCell<Vec<(usize, usize)>>);

impl Action<Init, usize> for Record<'_> {
    fn element(&self, slot: &mut usize, value: usize) {
        self.0.borrow_mut().push((*slot, value));
    }
}

/// What: the odometer keeps axis 0 innermost with exact signed offset
/// arithmetic on negative strides; slot and source values are their
/// own offsets, so each visit records the pair it addressed.
#[test]
fn span_order_keeps_axis_zero_fastest_with_negative_strides() {
    let mut dst: Vec<usize> = (0..400).collect();
    let src: Vec<usize> = (0..400).collect();
    let visits = core::cell::RefCell::new(Vec::new());
    let mut index = [0; 3];
    span::<Init, _, usize>(
        &mut dst,
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(
            &[3, 2, 2],
            &[1, 10, -100],
            &[2, -20, 200],
            None,
        ),
        300,
        60,
        &mut index,
        &Record(&visits),
    );
    let starts = visits
        .borrow()
        .chunks(3)
        .map(|run| run[0])
        .collect::<Vec<_>>();
    assert_eq!(starts, [(300, 60), (310, 40), (200, 260), (210, 240)]);
    assert_eq!(visits.borrow()[..3], [(300, 60), (301, 62), (302, 64)]);

    visits.borrow_mut().clear();
    span::<Init, _, usize>(
        &mut dst,
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(&[3], &[1], &[-2], None),
        0,
        4,
        &mut index[..1],
        &Record(&visits),
    );
    assert_eq!(*visits.borrow(), [(0, 4), (1, 2), (2, 0)]);
}

/// What: a unit-stride destination run of every length around the
/// four-position source groups reads each position `p` of every run
/// from `src_base + p * stride`, for both stride signs, through `span`,
/// through `span_injective_dst` and through every [`UnitDstWalk`] on
/// any target.
#[test]
fn unit_destination_runs_read_every_strided_position() {
    let src: Vec<f64> = (0..200).map(|i| i as f64).collect();
    for len in 1..=9 {
        for stride in [3isize, -3, -1] {
            let dst_stride = len as isize + 2;
            let src_offset: isize = if stride < 0 { 120 } else { 5 };
            let (dims, dst_strides, src_strides) = ([len, 2], [1, dst_stride], [stride, 40]);
            let layout = BakedFusedLayout::from_compiled_normalized_slices(
                &dims,
                &dst_strides,
                &src_strides,
                None,
            );
            for walk in 0..4 {
                let mut dst = vec![-1.0; 2 * dst_stride as usize];
                let copy = Write(|value: f64| value);
                let mut index = [0; 2];
                match walk {
                    0 => span::<Init, _, f64>(
                        &mut dst, &src, layout, 1, src_offset, &mut index, &copy,
                    ),
                    1 => span_injective_dst::<Init, _, f64>(
                        &mut dst, &src, layout, 1, src_offset, &mut index, &copy,
                    ),
                    _ => unit_dst_runs::<Init, _, f64>(
                        [UnitDstWalk::Plain, UnitDstWalk::FourWide(None)][walk - 2],
                        &mut dst,
                        &src,
                        &dims,
                        &dst_strides,
                        &src_strides,
                        1,
                        src_offset,
                        &mut index,
                        &copy,
                    ),
                }
                for column in 0..2 {
                    let run = 1 + column * dst_stride as usize;
                    for p in 0..len {
                        let want = (src_offset + 40 * column as isize + p as isize * stride) as f64;
                        assert_eq!(dst[run + p], want, "len {len} stride {stride} walk {walk}");
                    }
                    assert_eq!(dst[run - 1], -1.0);
                    assert_eq!(dst[run + len], -1.0);
                }
            }
        }
    }
}

/// What: a repeated destination with a negative source stride is
/// updated in source position order.
#[test]
fn span_updates_a_repeated_destination_in_source_order() {
    let src: Vec<usize> = (0..5).collect();
    let visits = core::cell::RefCell::new(Vec::new());
    let mut index = [0];
    span::<Init, _, usize>(
        &mut [7],
        &src,
        BakedFusedLayout::from_compiled_normalized_slices(&[3], &[0], &[-2], None),
        0,
        4,
        &mut index,
        &Record(&visits),
    );
    assert_eq!(*visits.borrow(), [(7, 4), (7, 2), (7, 0)]);
}
