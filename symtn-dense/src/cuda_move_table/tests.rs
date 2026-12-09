use super::*;

/// One element access an item performs: (kind, write operand position, read
/// operand position, coefficient word, θ word, flags without the transpose
/// bit). The read position is `None` for a zero fill.
type Access = (i64, usize, Option<usize>, i64, i64, i64);

/// The accesses of `items` walked directly with an odometer, without the
/// encoding.
fn walk(items: &[CudaMoveItem]) -> Vec<Access> {
    let mut out = Vec::new();
    for item in items {
        let rank = item.dims.len();
        let n: usize = item.dims.iter().product();
        let mut index = vec![0usize; rank];
        for _ in 0..n {
            let at = |offset: usize, strides: &[usize]| {
                offset + (0..rank).map(|r| index[r] * strides[r]).sum::<usize>()
            };
            let flags = if item.coefficient.is_none() {
                FLAG_COEF_UNIT
            } else {
                0
            } | if item.theta_bits.is_some() {
                FLAG_HAS_THETA
            } else {
                0
            } | if item.conjugate { FLAG_CONJ } else { 0 };
            out.push((
                item.kind as i64,
                at(item.dst_offset, &item.dst_strides),
                (item.kind != CudaMoveKind::Zero).then(|| at(item.src_offset, &item.src_strides)),
                item.coefficient.map_or(-1, |c| c as i64),
                item.theta_bits.map_or(0, |b| b as i64),
                flags,
            ));
            for r in 0..rank {
                index[r] += 1;
                if index[r] < item.dims[r] {
                    break;
                }
                index[r] = 0;
            }
        }
    }
    out.sort_unstable();
    out
}

/// The accesses the kernel performs for every block of `wave`'s launch,
/// decoded the way `move_kernel.cu` decodes them: the segment by a search of
/// the tile prefix, then a transposed or a linear tile.
fn interpret(words: &[i64], wave: CudaMoveWave) -> Vec<Access> {
    let w = |i: usize| words[i];
    let (items, prefix, geom, segs, tprefix) = (
        w(2) as usize,
        w(3) as usize,
        w(4) as usize,
        w(5) as usize,
        w(6) as usize,
    );
    let mut out = Vec::new();
    let mut emit = |it: usize, dp: i64, sp: i64| {
        let w0 = w(it);
        let kind = w0 & 0xff;
        let flags = ((w0 >> 24) & 0xff) & !FLAG_TRANSPOSE;
        out.push((
            kind,
            dp as usize,
            (kind != CudaMoveKind::Zero as i64).then_some(sp as usize),
            w(it + 5),
            w(it + 6),
            flags,
        ));
    };
    let (first, count) = (wave.first as usize, wave.segments as usize);
    for block in 0..i64::from(wave.tiles) {
        let t = w(tprefix + first) + block;
        let segment = (first..first + count)
            .rev()
            .find(|&s| w(tprefix + s) <= t)
            .unwrap();
        let local = t - w(tprefix + segment);
        let pair = w(segs + segment);
        let (ib, ie) = ((pair & 0xffff_ffff) as usize, (pair >> 32) as usize);
        let it0 = items + ITEM_WORDS * ib;
        if ie - ib == 1 && (w(it0) >> 24) & FLAG_TRANSPOSE != 0 {
            let rank = ((w(it0) >> 8) & 0xff) as usize;
            let gm = geom + w(it0 + 4) as usize;
            let (d0, d1) = (w(gm), w(gm + 1));
            let (nt0, nt1) = ((d0 + 31) / 32, (d1 + 31) / 32);
            let mut t = local;
            let t0 = t % nt0;
            t /= nt0;
            let t1 = t % nt1;
            t /= nt1;
            let (mut dp, mut sp) = (w(it0 + 2), w(it0 + 3));
            for r in 2..rank {
                let i = t % w(gm + r);
                t /= w(gm + r);
                dp += i * w(gm + rank + r);
                sp += i * w(gm + 2 * rank + r);
            }
            for l0 in 0..32 {
                for l1 in 0..32 {
                    let (i0, i1) = (t0 * 32 + l0, t1 * 32 + l1);
                    if i0 < d0 && i1 < d1 {
                        emit(
                            it0,
                            dp + i0 * w(gm + rank) + i1 * w(gm + rank + 1),
                            sp + i0 * w(gm + 2 * rank) + i1 * w(gm + 2 * rank + 1),
                        );
                    }
                }
            }
            continue;
        }
        let (gbase, gend) = (w(prefix + ib) + TILE as i64 * local, w(prefix + ie));
        for slot in 0..TILE as i64 {
            let g = gbase + slot;
            if g >= gend {
                break;
            }
            let item = (ib..ie).rev().find(|&i| w(prefix + i) <= g).unwrap();
            let it = items + ITEM_WORDS * item;
            let rank = ((w(it) >> 8) & 0xff) as usize;
            let gm = geom + w(it + 4) as usize;
            let (mut k, mut dp, mut sp) = (g - w(prefix + item), w(it + 2), w(it + 3));
            for r in 0..rank {
                let i = k % w(gm + r);
                k /= w(gm + r);
                dp += i * w(gm + rank + r);
                sp += i * w(gm + 2 * rank + r);
            }
            emit(it, dp, sp);
        }
    }
    out.sort_unstable();
    out
}

fn item(
    kind: CudaMoveKind,
    dims: &[usize],
    dst: (&[usize], usize),
    src: (&[usize], usize),
) -> CudaMoveItem {
    CudaMoveItem {
        kind,
        dims: dims.to_vec(),
        dst_strides: dst.0.to_vec(),
        src_strides: src.0.to_vec(),
        dst_offset: dst.1,
        src_offset: src.1,
        coefficient: None,
        theta_bits: None,
        conjugate: false,
    }
}

/// Every kind, a tile-split item, packed small items, a rank-0 item, two
/// transposed items (one needing its axes reordered), a rank-10 item and an
/// empty item, over two waves.
fn fixture() -> [Vec<CudaMoveItem>; 2] {
    use CudaMoveKind::*;
    let mut scaled = item(Move, &[3, 4, 5], (&[1, 3, 12], 0), (&[20, 1, 4], 100));
    scaled.coefficient = Some(2);
    scaled.theta_bits = Some((-1.0f64).to_bits());
    let mut conj = item(Pack, &[50, 50], (&[1, 50], 0), (&[1, 60], 300));
    conj.conjugate = true;
    let rank10 = item(
        Move,
        &[2; 10],
        (&[1, 2, 4, 8, 16, 32, 64, 128, 256, 512], 2000),
        (&[512, 256, 128, 64, 32, 16, 8, 4, 2, 1], 5000),
    );
    let wave0 = vec![
        item(Move, &[37], (&[1], 60), (&[1], 0)),
        scaled,
        item(Zero, &[50], (&[1], 97), (&[0], 0)),
        item(Move, &[], (&[], 147), (&[], 7)),
        conj,
        // transposed as given
        item(Move, &[70, 45], (&[1, 70], 3100), (&[45, 1], 3300)),
        // transposed after moving axis 2 to position 1
        item(
            Move,
            &[33, 2, 40],
            (&[1, 1320, 33], 6400),
            (&[40, 1320, 1], 4000),
        ),
        item(Move, &[4, 0], (&[1, 4], 9000), (&[1, 4], 0)),
        rank10,
    ];
    let wave1 = vec![
        item(Scatter, &[5, 7], (&[7, 1], 9100), (&[1, 5], 2600)),
        item(Scatter, &[1], (&[1], 9200), (&[1], 2700)),
    ];
    [wave0, wave1]
}

#[test]
fn every_wave_decodes_to_exactly_the_accesses_of_its_items() {
    // What: the encoding (items, prefix, geometry, segments and the tile
    // prefix, linear and transposed tiles) reproduces the item walk element
    // for element, with no access repeated or dropped, for both waves.
    let [wave0, wave1] = fixture();
    let table = CudaMoveTableHost::build([&wave0, &wave1]).unwrap();
    for (wave, items) in [&wave0, &wave1].into_iter().enumerate() {
        assert_eq!(
            interpret(table.words(), table.wave(wave)),
            walk(items),
            "wave {wave}"
        );
    }
}

fn flagged(entry: &CudaMoveItem) -> bool {
    let table = CudaMoveTableHost::build([std::slice::from_ref(entry), &[]]).unwrap();
    (table.words()[HEADER_WORDS] >> 24) & FLAG_TRANSPOSE != 0
}

#[test]
fn transposed_tiles_appear_exactly_when_both_fast_axes_span_a_tile_side() {
    // What: the transpose flag is a structural condition on strides and the
    // 32-element tile side, independent of the payload width.
    let swap = |d0, d1| item(CudaMoveKind::Move, &[d0, d1], (&[1, d0], 0), (&[d1, 1], 0));
    assert!(flagged(&swap(70, 45)));
    assert!(flagged(&swap(32, 32)));
    assert!(!flagged(&swap(31, 45)));
    assert!(!flagged(&swap(45, 31)));
}

/// Tile count and table words of one `[a, a, m]` item whose two fast axes
/// are swapped.
fn swapped_slabs(a: usize, m: usize) -> (u32, usize) {
    let entry = item(
        CudaMoveKind::Move,
        &[a, a, m],
        (&[1, a, a * a], 0),
        (&[a, 1, a * a], 0),
    );
    let table = CudaMoveTableHost::build([&[entry], &[]]).unwrap();
    (table.wave(0).tiles, table.words().len())
}

#[test]
fn tiles_follow_the_payload_and_the_table_does_not() {
    // What: an item below the transpose side runs linear, so it takes
    // ⌈n/1024⌉ tiles however its slabs are shaped (a c64 `[2, 2, m]` and an
    // f64 `[4, 4, m]` alike), and the table holds O(items) words whatever
    // `m` is. A transposed item takes at most 4·⌈n/1024⌉ tiles, also in a
    // table independent of its size.
    for (a, m) in [(2usize, 10usize), (2, 100_000), (4, 10), (4, 100_000)] {
        let n = a * a * m;
        let (tiles, _) = swapped_slabs(a, m);
        assert_eq!(tiles as usize, n.div_ceil(TILE), "[{a}, {a}, {m}]");
    }
    assert_eq!(swapped_slabs(2, 10).1, swapped_slabs(2, 100_000).1);
    assert_eq!(swapped_slabs(4, 10).1, swapped_slabs(4, 100_000).1);
    for (a, m) in [(32usize, 3usize), (33, 3), (70, 5)] {
        let (tiles, words) = swapped_slabs(a, m);
        assert!(
            tiles as usize <= 4 * (a * a * m).div_ceil(TILE),
            "[{a}, {a}, {m}]"
        );
        assert_eq!(words, swapped_slabs(a, 1).1);
    }
}

#[test]
fn interleaved_tree_blocks_cost_no_per_element_work() {
    // What: two destination blocks of one coupled sector interleave by column
    // (block 0 owns the even columns of a `d × 4` parent, block 1 the odd
    // ones), as canonical layouts with two codomain trees do. Their disjoint
    // write sets are the structure's proof, not this table's: building it
    // succeeds and its words do not grow with `d`, so no per-element pass
    // ran.
    let words = |d: usize| {
        let block = |offset| {
            item(
                CudaMoveKind::Move,
                &[d, 2],
                (&[1, 2 * d], offset),
                (&[1, d], 0),
            )
        };
        let table = CudaMoveTableHost::build([&[block(0), block(d)], &[]]).unwrap();
        assert_eq!(table.bounds().destination, 4 * d);
        table.words().len()
    };
    assert_eq!(words(4), words(1 << 24));
}

#[test]
fn the_bounds_are_one_past_the_largest_position_per_operand() {
    // What: the launch's O(1) length checks rely on these maxima.
    let [wave0, wave1] = fixture();
    let bounds = CudaMoveTableHost::build([&wave0, &wave1]).unwrap().bounds();
    let end = |items: &[&CudaMoveItem], read: bool| {
        let walked = walk(&items.iter().map(|i| (*i).clone()).collect::<Vec<_>>());
        walked
            .iter()
            .map(|a| if read { a.2.unwrap_or(0) } else { a.1 } + 1)
            .max()
            .unwrap_or(0)
    };
    let of = |kinds: &[CudaMoveKind]| {
        wave0
            .iter()
            .chain(&wave1)
            .filter(|i| kinds.contains(&i.kind) && !i.dims.contains(&0))
            .collect::<Vec<_>>()
    };
    use CudaMoveKind::*;
    assert_eq!(bounds.destination, end(&of(&[Move, Zero, Scatter]), false));
    assert_eq!(bounds.workspace_source, end(&of(&[Pack]), false));
    assert_eq!(bounds.source, end(&of(&[Move, Pack]), true));
    assert_eq!(bounds.workspace_destination, end(&of(&[Scatter]), true));
    assert_eq!(bounds.coefficients, 3);
}

#[test]
fn overlapping_pack_columns_are_rejected() {
    // What: pack columns are contiguous workspace runs, proven disjoint by
    // one sort; the same ranges in the destination are the caller's proof.
    let pack = |offset| item(CudaMoveKind::Pack, &[4], (&[1], offset), (&[1], 0));
    assert_eq!(
        CudaMoveTableHost::build([&[pack(0), pack(3)], &[]]).unwrap_err(),
        CudaMoveTableError::OverlappingDestinations
    );
    assert!(CudaMoveTableHost::build([&[pack(0), pack(4)], &[]]).is_ok());
}

#[test]
fn a_destination_that_is_not_proven_injective_is_rejected() {
    // What: every item writes each of its destination elements once, so the
    // kernel's threads of one item never race: a zero stride or an axis
    // folding onto a faster one is refused.
    let write = |dims: &[usize], strides: &[usize]| {
        CudaMoveTableHost::build([
            &[item(CudaMoveKind::Zero, dims, (strides, 0), (strides, 0))],
            &[],
        ])
    };
    assert_eq!(
        write(&[3, 2], &[1, 0]).unwrap_err(),
        CudaMoveTableError::NotInjective
    );
    assert_eq!(
        write(&[3, 2], &[1, 2]).unwrap_err(),
        CudaMoveTableError::NotInjective
    );
    assert!(write(&[3, 2], &[1, 3]).is_ok());
    assert!(write(&[1, 2], &[5, 0]).is_err());
    assert!(write(&[1, 2], &[0, 1]).is_ok());
}

#[test]
fn an_empty_list_launches_nothing() {
    let table = CudaMoveTableHost::build([
        &[item(
            CudaMoveKind::Move,
            &[0, 3],
            (&[1, 1], 0),
            (&[1, 1], 0),
        )],
        &[],
    ])
    .unwrap();
    assert!(table.is_empty());
    assert_eq!(table.bounds(), CudaMoveBounds::default());
}
