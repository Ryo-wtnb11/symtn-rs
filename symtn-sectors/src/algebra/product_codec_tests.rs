use super::*;

/// The components of `id` by bisection for `left + right`.
fn decode_by_bisection(id: usize) -> (usize, usize) {
    let id = id as u128;
    let triangular = |sum: u128| sum * (sum + 1) / 2;
    let (mut low, mut high) = (0, 1 << 64);
    while low + 1 < high {
        let mid = (low + high) / 2;
        if triangular(mid) <= id {
            low = mid;
        } else {
            high = mid;
        }
    }
    let left = id - triangular(low);
    let components = [left, low - left].map(|part| usize::try_from(part).unwrap());
    (components[0], components[1])
}

fn assert_inverse(id: usize) {
    let (left, right) = TensorKitProductCodec::decode(SectorId::new(id)).unwrap();
    assert_eq!(
        (left.id(), right.id()),
        decode_by_bisection(id),
        "decode {id}"
    );
    assert_eq!(
        TensorKitProductCodec::try_encode(left, right),
        Some(SectorId::new(id)),
        "encode {left:?} {right:?}"
    );
}

/// Purpose: decoding inverts the pairing on every id, `usize::MAX` included:
/// zero, a full range of small ids, the first and last id of a diagonal
/// `left + right = sum` (where `8 id + 1` is an odd square, or just below the
/// next one) for `sum` up to the largest diagonal, and ids spread over the
/// whole range.
#[test]
fn product_decode_inverts_the_pairing() {
    (0..10_000).for_each(assert_inverse);
    let decoded = |id| TensorKitProductCodec::decode(SectorId::new(id)).unwrap();
    assert_eq!(decoded(0), (SectorId::new(0), SectorId::new(0)));

    let (left, right) = decode_by_bisection(usize::MAX);
    let largest = left + right;
    let small = (0..usize::BITS / 2).flat_map(|bit| [(1 << bit) - 1, 1 << bit]);
    for sum in small.chain(largest - 1000..=largest) {
        let first = usize::try_from(sum as u128 * (sum as u128 + 1) / 2).unwrap();
        assert_eq!(decoded(first), (SectorId::new(0), SectorId::new(sum)));
        assert_inverse(first);
        assert_inverse(first.saturating_add(1));
        assert_inverse(first.saturating_sub(1));
        if let Some(last) = first.checked_add(sum) {
            assert_eq!(decoded(last), (SectorId::new(sum), SectorId::new(0)));
        }
    }
    (0..=1000).for_each(|below| assert_inverse(usize::MAX - below));

    let mut id = 1_usize;
    for shift in (0..usize::BITS).cycle().take(100_000) {
        id = id.wrapping_mul(0x5851_f42d).wrapping_add(0x1405_7b7f);
        assert_inverse(id.rotate_left(17) >> shift);
    }
}
