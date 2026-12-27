use super::*;
use crate::tests::cuda_move_item as item;

/// One element access an item performs: (kind, write operand position, read
/// operand positions, coefficient word, θ word, flags without the transpose
/// bit). A zero fill reads nothing; a Recouple element reads one position
/// per source tree, in source-list order.
type Access = (i64, usize, Vec<usize>, i64, i64, i64);

/// The accesses of `items` walked directly with an odometer, without the
/// encoding; Recouple items read the trees of `sources`.
fn walk(items: &[CudaMoveItem], sources: &[CudaRecoupleSources]) -> Vec<Access> {
    let mut out = Vec::new();
    for item in items {
        let rank = item.dims.len();
        let n: usize = item.dims.iter().product();
        let mut index = vec![0usize; rank];
        for _ in 0..n {
            let at = |offset: usize, strides: &[usize]| {
                offset + (0..rank).map(|r| index[r] * strides[r]).sum::<usize>()
            };
            let flags = if item.coefficient.is_none() || item.kind == CudaMoveKind::Recouple {
                FLAG_COEF_UNIT
            } else {
                0
            } | if item.theta_bits.is_some() {
                FLAG_HAS_THETA
            } else {
                0
            } | if item.conjugate { FLAG_CONJ } else { 0 };
            let reads = match (item.kind, item.sources) {
                (CudaMoveKind::Zero, _) => Vec::new(),
                (CudaMoveKind::Recouple, Some(list)) => {
                    let list = &sources[list];
                    (0..list.offsets.len())
                        .map(|j| at(list.offsets[j], &list.strides[j * rank..(j + 1) * rank]))
                        .collect()
                }
                _ => vec![at(item.src_offset, &item.src_strides)],
            };
            out.push((
                item.kind as i64,
                at(item.dst_offset, &item.dst_strides),
                reads,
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

/// The accesses of both entries' launches of wave `wave`.
fn interpret_wave(table: &CudaMoveTableHost, wave: usize) -> Vec<Access> {
    let launches = table.launches(wave);
    let mut out = interpret(table.words(), launches[RECOUPLE_ENTRY], RECOUPLE_ENTRY);
    out.extend(interpret(table.words(), launches[MOVE_ENTRY], MOVE_ENTRY));
    out.sort_unstable();
    out
}

/// The accesses the kernel performs for every block of one launch of
/// `entry`, decoded the way `move_kernel.cu` decodes them: the segment by a
/// search of the tile prefix, then a transposed or a linear tile (the move
/// entry, 1024 elements, or the recouple entry, 256), checking that each
/// item reaches the entry that runs its kind.
fn interpret(words: &[i64], wave: CudaMoveWave, entry: usize) -> Vec<Access> {
    let w = |i: usize| words[i];
    let (items, prefix, geom, segs, tprefix) = (
        w(2) as usize,
        w(3) as usize,
        w(4) as usize,
        w(5) as usize,
        w(6) as usize,
    );
    let mut out = Vec::new();
    let mut emit = |it: usize, dp: i64, reads: Vec<usize>| {
        let w0 = w(it);
        let kind = w0 & 0xff;
        let flags = ((w0 >> 24) & 0xff) & !FLAG_TRANSPOSE;
        out.push((
            kind,
            dp as usize,
            if kind == CudaMoveKind::Zero as i64 {
                Vec::new()
            } else {
                reads
            },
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
                            vec![(sp + i0 * w(gm + 2 * rank) + i1 * w(gm + 2 * rank + 1)) as usize],
                        );
                    }
                }
            }
            continue;
        }
        let span = if entry == RECOUPLE_ENTRY {
            RECOUPLE_TILE
        } else {
            TILE
        } as i64;
        let (gbase, gend) = (w(prefix + ib) + span * local, w(prefix + ie));
        for slot in 0..span {
            let g = gbase + slot;
            if g >= gend {
                break;
            }
            let item = (ib..ie).rev().find(|&i| w(prefix + i) <= g).unwrap();
            let it = items + ITEM_WORDS * item;
            let rank = ((w(it) >> 8) & 0xff) as usize;
            let gm = geom + w(it + 4) as usize;
            let (mut k, mut dp, mut sp) = (g - w(prefix + item), w(it + 2), w(it + 3));
            assert_eq!(
                w(it) & 0xff == CudaMoveKind::Recouple as i64,
                entry == RECOUPLE_ENTRY,
                "an item reached the other entry"
            );
            if entry == RECOUPLE_ENTRY {
                // The kernel's `recouple`: one index per axis, then every
                // source tree's own offset and strides.
                let mut index = Vec::with_capacity(rank);
                for r in 0..rank {
                    index.push(k % w(gm + r));
                    k /= w(gm + r);
                    dp += index[r] * w(gm + rank + r);
                }
                let count = (w(it) as u64 >> 32) as usize;
                let list = geom + w(it + 7) as usize;
                let reads = (0..count)
                    .map(|j| {
                        let tree = list + j * (rank + 1);
                        (w(tree) + (0..rank).map(|r| index[r] * w(tree + 1 + r)).sum::<i64>())
                            as usize
                    })
                    .collect();
                emit(it, dp, reads);
                continue;
            }
            for r in 0..rank {
                let i = k % w(gm + r);
                k /= w(gm + r);
                dp += i * w(gm + rank + r);
                sp += i * w(gm + 2 * rank + r);
            }
            emit(it, dp, vec![sp as usize]);
        }
    }
    out.sort_unstable();
    out
}

/// A Recouple item of row `row` over `list`, writing `dims` at `dst`.
fn recouple(dims: &[usize], dst: (&[usize], usize), list: usize, row: usize) -> CudaMoveItem {
    let mut entry = item(CudaMoveKind::Recouple, dims, dst, (&[], 0));
    entry.src_strides = Vec::new();
    entry.sources = Some(list);
    entry.coefficient = Some(row);
    entry
}

/// Two source lists: three `[3, 4]` trees with their own offsets and
/// strides (one transposed), two `[40, 40]` trees, whose items span several
/// tiles, and two rank-0 trees.
fn sources() -> Vec<CudaRecoupleSources> {
    vec![
        CudaRecoupleSources {
            offsets: vec![10_000, 10_100, 10_200],
            strides: vec![1, 3, 4, 1, 1, 5],
        },
        CudaRecoupleSources {
            offsets: vec![12_000, 14_000],
            strides: vec![1, 40, 40, 1],
        },
        CudaRecoupleSources {
            offsets: vec![7, 8],
            strides: Vec::new(),
        },
    ]
}

/// Every kind, a tile-split item, packed small items, a rank-0 item, two
/// transposed items (one needing its axes reordered), a rank-10 item and an
/// empty item, over two waves; Recouple items read the lists of [`sources`]
/// (two destination trees of different strides sharing one list, a tile-split
/// pair, a conjugated one with θ, and a rank-0 one).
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
    let mut twisted = recouple(&[3, 4], (&[4, 1], 9400), 0, 13);
    twisted.conjugate = true;
    twisted.theta_bits = Some((-1.0f64).to_bits());
    let scalar = recouple(&[], (&[], 9500), 2, 20);
    let wave0 = vec![
        recouple(&[3, 4], (&[1, 3], 9300), 0, 10),
        twisted,
        recouple(&[40, 40], (&[1, 40], 20_000), 1, 0),
        recouple(&[40, 40], (&[40, 1], 21_600), 1, 2),
        scalar,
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
    let sources = sources();
    let table = CudaMoveTableHost::build([&wave0, &wave1], &sources).unwrap();
    for (wave, items) in [&wave0, &wave1].into_iter().enumerate() {
        assert_eq!(
            interpret_wave(&table, wave),
            walk(items, &sources),
            "wave {wave}"
        );
    }
}

fn flagged(entry: &CudaMoveItem) -> bool {
    let table = CudaMoveTableHost::build([std::slice::from_ref(entry), &[]], &[]).unwrap();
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
    let table = CudaMoveTableHost::build([&[entry], &[]], &[]).unwrap();
    (table.launches(0)[MOVE_ENTRY].tiles, table.words().len())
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
fn the_bounds_are_one_past_the_largest_position_per_operand() {
    // What: the launch's O(1) length checks rely on these maxima.
    let [wave0, wave1] = fixture();
    let sources = sources();
    let bounds = CudaMoveTableHost::build([&wave0, &wave1], &sources)
        .unwrap()
        .bounds();
    let end = |items: &[&CudaMoveItem], read: bool| {
        let walked = walk(
            &items.iter().map(|i| (*i).clone()).collect::<Vec<_>>(),
            &sources,
        );
        walked
            .iter()
            .flat_map(|a| if read { a.2.clone() } else { vec![a.1] })
            .map(|position| position + 1)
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
    assert_eq!(
        bounds.destination,
        end(&of(&[Move, Zero, Scatter, Recouple]), false)
    );
    assert_eq!(bounds.workspace_source, end(&of(&[Pack]), false));
    assert_eq!(bounds.source, end(&of(&[Move, Pack, Recouple]), true));
    assert_eq!(bounds.workspace_destination, end(&of(&[Scatter]), true));
    // The scaled Move reads coefficient 2; the rank-0 Recouple item reads
    // its row 20..22 of a two-tree list, the last coefficient any item reads.
    assert_eq!(bounds.coefficients, 22);
}

#[test]
fn overlapping_pack_columns_are_rejected() {
    // What: pack columns are contiguous workspace runs, proven disjoint by
    // one sort; the same ranges in the destination are the caller's proof.
    let pack = |offset| item(CudaMoveKind::Pack, &[4], (&[1], offset), (&[1], 0));
    assert_eq!(
        CudaMoveTableHost::build([&[pack(0), pack(3)], &[]], &[]).unwrap_err(),
        CudaMoveTableError::OverlappingDestinations
    );
    assert!(CudaMoveTableHost::build([&[pack(0), pack(4)], &[]], &[]).is_ok());
}

#[test]
fn a_workspace_column_with_gaps_is_refused() {
    // What: a launch places each member's part of a column by the column's
    // length, so the workspace side of a pack or scatter must have no gaps.
    for (kind, dst, src) in [(CudaMoveKind::Pack, 2, 1), (CudaMoveKind::Scatter, 1, 2)] {
        let build = |dst: usize, src: usize| {
            let entry = item(kind, &[4], (&[dst], 8), (&[src], 8));
            CudaMoveTableHost::build([&[entry], &[]], &[])
        };
        assert_eq!(build(dst, src), Err(CudaMoveTableError::Malformed));
        assert!(build(src, dst).is_ok(), "gaps on the block side");
    }
}

#[test]
fn a_destination_that_is_not_proven_injective_is_rejected() {
    // What: every item writes each of its destination elements once, so the
    // kernel's threads of one item never race: a zero stride or an axis
    // folding onto a faster one is refused.
    let write = |dims: &[usize], strides: &[usize]| {
        CudaMoveTableHost::build(
            [
                &[item(CudaMoveKind::Zero, dims, (strides, 0), (strides, 0))],
                &[],
            ],
            &[],
        )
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
    let table = CudaMoveTableHost::build(
        [
            &[item(
                CudaMoveKind::Move,
                &[0, 3],
                (&[1, 1], 0),
                (&[1, 1], 0),
            )],
            &[],
        ],
        &[],
    )
    .unwrap();
    assert!(table.is_empty());
    assert_eq!(table.bounds(), CudaMoveBounds::default());
}

#[test]
fn a_source_list_is_stored_once_whatever_its_trees_size() {
    // What: the destination trees of one recoupling block share their
    // source list, so the table grows by one item per destination tree and
    // one list per block, never by the trees' element count or by
    // destination × source pairs.
    let words = |side: usize, rows: usize| {
        let list = CudaRecoupleSources {
            offsets: vec![0, side * side, 2 * side * side],
            strides: vec![1, side, side, 1, 1, side],
        };
        let items: Vec<CudaMoveItem> = (0..rows)
            .map(|i| recouple(&[side, side], (&[1, side], i * side * side), 0, 3 * i))
            .collect();
        CudaMoveTableHost::build([&items, &[]], &[list])
            .unwrap()
            .words()
            .len()
    };
    assert_eq!(words(4, 3), words(400, 3));
    // Each further destination tree adds its item (8 words), its prefix
    // entry and its geometry (dims and strides, 2·2), nothing else.
    assert_eq!(words(4, 4) - words(4, 3), ITEM_WORDS + 1 + 4);
}

#[test]
fn a_recouple_item_without_a_matching_source_list_is_refused() {
    // What: the kernel indexes a source tree's strides by the item's rank and
    // a per-thread index array by its axes, so a list of another rank, a
    // missing or empty list, and a rank beyond the array are refused.
    let list = |rank: usize| CudaRecoupleSources {
        offsets: vec![0, 100],
        strides: vec![1; 2 * rank],
    };
    let build = |entry: CudaMoveItem, lists: &[CudaRecoupleSources]| {
        CudaMoveTableHost::build([&[entry], &[]], lists).map(drop)
    };
    let pair = recouple(&[2, 2], (&[1, 2], 0), 0, 0);
    assert_eq!(build(pair.clone(), &[list(2)]), Ok(()));
    assert_eq!(
        build(pair.clone(), &[list(3)]),
        Err(CudaMoveTableError::Malformed)
    );
    assert_eq!(build(pair.clone(), &[]), Err(CudaMoveTableError::Malformed));
    assert_eq!(
        build(
            pair,
            &[CudaRecoupleSources {
                offsets: Vec::new(),
                strides: Vec::new(),
            }]
        ),
        Err(CudaMoveTableError::Malformed)
    );
    let rank = RECOUPLE_MAX_RANK + 1;
    let wide = recouple(&vec![1; rank], (&vec![1; rank], 0), 0, 0);
    assert_eq!(
        build(wide, &[list(rank)]),
        Err(CudaMoveTableError::TooLarge)
    );
}

#[test]
fn recouple_items_launch_on_their_own_entry_one_element_per_thread() {
    // What: a wave's Recouple items form the recouple entry's launch, tiled
    // at one element per thread (256 per tile) so no thread walks a second
    // element's source loop, and the move entry's launch keeps every other
    // item in 1024-element tiles, whatever order the wave lists them in.
    // Both launches together decode to exactly the items' accesses.
    let list = CudaRecoupleSources {
        offsets: vec![0, 10_000],
        strides: vec![1, 1],
    };
    let wave0 = vec![
        recouple(&[600], (&[1], 20_000), 0, 0),
        item(CudaMoveKind::Move, &[3000], (&[1], 30_000), (&[1], 0)),
        recouple(&[600], (&[1], 20_600), 0, 2),
    ];
    let sources = [list];
    let table = CudaMoveTableHost::build([&wave0, &[]], &sources).unwrap();
    let [recoupled, moved] = [
        table.launches(0)[RECOUPLE_ENTRY],
        table.launches(0)[MOVE_ENTRY],
    ];
    assert_eq!(
        (recoupled.segments, recoupled.tiles as usize),
        (1, 1200usize.div_ceil(RECOUPLE_TILE))
    );
    assert_eq!(
        (moved.segments, moved.tiles as usize),
        (1, 3000usize.div_ceil(TILE))
    );
    assert_eq!(interpret_wave(&table, 0), walk(&wave0, &sources));
}

/// Two independent wave-0 transforms: the fixture's wave 0 without its pack,
/// over [`sources`], and a second one over a source list of its own whose
/// destinations and sources overlap the first's positions (they address
/// other buffers).
fn pair() -> (
    Vec<CudaMoveItem>,
    Vec<CudaMoveItem>,
    Vec<CudaRecoupleSources>,
) {
    use CudaMoveKind::*;
    let first: Vec<_> = fixture()[0]
        .iter()
        .filter(|item| item.kind != Pack)
        .cloned()
        .collect();
    let mut scaled = item(Move, &[40, 40], (&[40, 1], 0), (&[1, 40], 50));
    scaled.coefficient = Some(1);
    let second = vec![
        recouple(&[3, 4], (&[1, 3], 9300), 0, 3),
        scaled,
        item(Zero, &[30], (&[1], 1700), (&[0], 0)),
    ];
    let second_sources = vec![CudaRecoupleSources {
        offsets: vec![0, 12],
        strides: vec![1, 3, 4, 1],
    }];
    (first, second, second_sources)
}

#[test]
fn a_paired_table_decodes_to_both_transforms_with_the_second_flagged() {
    // What: one wave-0 table runs both transforms, each item reading its own
    // source list and tagged with the operand set it reads and writes, and
    // the bounds are recorded per set.
    let (first, second, second_sources) = pair();
    let sources = sources();
    let table =
        CudaMoveTableHost::build_pair((&first, &sources), (&second, &second_sources)).unwrap();
    let mut expected = walk(&first, &sources);
    expected.extend(walk(&second, &second_sources).into_iter().map(
        |(kind, dst, reads, coef, theta, flags)| {
            (kind, dst, reads, coef, theta, flags | FLAG_SECOND)
        },
    ));
    expected.sort_unstable();
    assert_eq!(interpret_wave(&table, 0), expected);
    assert!(interpret_wave(&table, 1).is_empty());
    let single = |items: &[CudaMoveItem], sources: &[CudaRecoupleSources]| {
        CudaMoveTableHost::build([items, &[]], sources)
            .unwrap()
            .bounds()
    };
    assert_eq!(table.bounds(), single(&first, &sources));
    assert_eq!(table.second_bounds(), single(&second, &second_sources));
}

#[test]
fn a_paired_table_refuses_workspace_traffic() {
    // What: packs and scatters address the one recoupling workspace, which
    // two transforms in one launch would share.
    let (first, second, second_sources) = pair();
    let sources = sources();
    let pack = item(CudaMoveKind::Pack, &[4], (&[1], 0), (&[1], 0));
    let scatter = item(CudaMoveKind::Scatter, &[4], (&[1], 0), (&[1], 0));
    for extra in [pack, scatter] {
        let mut with = second.clone();
        with.push(extra.clone());
        assert_eq!(
            CudaMoveTableHost::build_pair((&first, &sources), (&with, &second_sources)).err(),
            Some(CudaMoveTableError::Malformed)
        );
        let mut with = first.clone();
        with.push(extra);
        assert_eq!(
            CudaMoveTableHost::build_pair((&with, &sources), (&second, &second_sources)).err(),
            Some(CudaMoveTableError::Malformed)
        );
    }
}
