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

/// The accesses the kernel performs for `tiles` of `words`, decoded the way
/// `move_kernel.cu` decodes them (linear and transposed tiles).
fn interpret(words: &[i64], tiles: std::ops::Range<usize>) -> Vec<Access> {
    let w = |i: usize| words[i];
    let (items, prefix, geom, tiles_off) =
        (w(2) as usize, w(3) as usize, w(4) as usize, w(5) as usize);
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
    for tile in tiles {
        let pair = w(tiles_off + 2 * tile);
        let (ib, ie) = ((pair & 0xffff_ffff) as usize, (pair >> 32) as usize);
        let eb = w(tiles_off + 2 * tile + 1);
        let it0 = items + ITEM_WORDS * ib;
        if ie - ib == 1 && (w(it0) >> 24) & FLAG_TRANSPOSE != 0 {
            let rank = ((w(it0) >> 8) & 0xff) as usize;
            let gm = geom + w(it0 + 4) as usize;
            let (d0, d1) = (w(gm), w(gm + 1));
            let (nt0, nt1) = ((d0 + 31) / 32, (d1 + 31) / 32);
            let mut t = eb;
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
        let (gbase, gend) = (w(prefix + ib) + eb, w(prefix + ie));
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
    // What: the encoding (items, prefix, geometry, linear and transposed
    // tiles) reproduces the item walk element for element, with no access
    // repeated or dropped, for both waves and every payload width.
    let [wave0, wave1] = fixture();
    for element_bytes in [4, 8, 16] {
        let table = CudaMoveTableHost::build([&wave0, &wave1], element_bytes).unwrap();
        for (wave, items) in [&wave0, &wave1].into_iter().enumerate() {
            let (first, count) = table.wave(wave);
            let tiles = first as usize..(first + count) as usize;
            assert_eq!(interpret(table.words(), tiles), walk(items), "wave {wave}");
        }
    }
}

#[test]
fn transposed_tiles_appear_exactly_when_both_fast_axes_span_a_sector() {
    // What: the transpose flag is a structural condition on strides and the
    // sector width: a 70×45 swap is transposed at every width; a 3-wide
    // destination-fast axis only once 3 elements span a 32-byte sector.
    let swap = item(CudaMoveKind::Move, &[70, 45], (&[1, 70], 0), (&[45, 1], 0));
    let narrow = item(CudaMoveKind::Move, &[3, 45], (&[1, 3], 0), (&[45, 1], 0));
    let flagged = |items: &[CudaMoveItem], bytes| {
        let table = CudaMoveTableHost::build([items, &[]], bytes).unwrap();
        (table.words()[HEADER_WORDS] >> 24) & FLAG_TRANSPOSE != 0
    };
    for bytes in [4, 8, 16] {
        assert!(flagged(std::slice::from_ref(&swap), bytes));
        assert_eq!(
            flagged(std::slice::from_ref(&narrow), bytes),
            3 * bytes >= 32
        );
    }
}

#[test]
fn the_bounds_are_one_past_the_largest_position_per_operand() {
    // What: the launch's O(1) length checks rely on these maxima.
    let [wave0, wave1] = fixture();
    let bounds = CudaMoveTableHost::build([&wave0, &wave1], 8)
        .unwrap()
        .bounds();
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
fn overlapping_writes_to_one_operand_are_rejected() {
    // What: the one-writer-per-element proof. Two items writing [0, 4) and
    // [3, 7) of the destination overlap; the same ranges split between the
    // destination and the workspace source do not; two interleaved items
    // (even and odd positions of [0, 8)) share a range but no element.
    let a = item(CudaMoveKind::Move, &[4], (&[1], 0), (&[1], 0));
    let b = item(CudaMoveKind::Zero, &[4], (&[1], 3), (&[0], 0));
    assert_eq!(
        CudaMoveTableHost::build([&[a.clone(), b], &[]], 8).unwrap_err(),
        CudaMoveTableError::OverlappingDestinations
    );
    let packed = item(CudaMoveKind::Pack, &[4], (&[1], 3), (&[1], 0));
    assert!(CudaMoveTableHost::build([&[a], &[packed]], 8).is_ok());
    let even = item(CudaMoveKind::Move, &[4], (&[2], 0), (&[1], 0));
    let odd = item(CudaMoveKind::Zero, &[4], (&[2], 1), (&[0], 0));
    let clash = item(CudaMoveKind::Zero, &[2], (&[3], 0), (&[0], 0));
    assert!(CudaMoveTableHost::build([&[even.clone(), odd.clone()], &[]], 8).is_ok());
    assert_eq!(
        CudaMoveTableHost::build([&[even, odd], &[clash]], 8).unwrap_err(),
        CudaMoveTableError::OverlappingDestinations
    );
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
        8,
    )
    .unwrap();
    assert!(table.is_empty());
    assert_eq!(table.bounds(), CudaMoveBounds::default());
}
