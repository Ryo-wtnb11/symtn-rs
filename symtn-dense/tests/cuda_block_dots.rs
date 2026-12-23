//! Device block dot products (`cuda_block_dots`): one value
//! `Σ_i conj(lhs[lo + i]) · rhs[p][ro + i]` per block, accumulated in the
//! payload's real lane, conjugating the left operand, in the documented
//! order bit for bit, and refusing a block past an operand. Device block
//! norm sums (`cuda_block_norms`): `(Σ_i |x_i / scale|², max_i max(|re|,
//! |im|))` per block in the same lane.
//!
//! Exact-sum fixtures hold small integers, so every partial sum is exact
//! in `f32` and any grouping gives the same bits; the oracle is the same sum in
//! host `i64` arithmetic.
//!
//! Run with `cargo test -p symtn-dense --no-default-features --features \
//! cuda,cpu-faer --test integration cuda_block_dots:: -- --ignored` on a CUDA host.

#![cfg(feature = "cuda")]

use num_complex::{Complex32, Complex64};
use symtn_dense::{
    cuda_block_dots, cuda_block_norms, cuda_transfer_stats, CudaBlockDotTables, CudaDenseContext,
    CudaDenseStorage, CudaScalar, DenseError,
};

/// One cold call: an engine cache of its own, so every call builds and
/// uploads its table.
fn dots<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    lhs: &CudaDenseStorage,
    rhs: &[&CudaDenseStorage],
    blocks: &[(usize, usize, usize, usize)],
) -> Result<Vec<Complex64>, DenseError> {
    cuda_block_dots::<D>(ctx, &mut CudaBlockDotTables::default(), lhs, rhs, blocks)
}

fn context(engine: &mut symtn_dense::CudaEngine) -> CudaDenseContext<'_> {
    CudaDenseContext::new(engine).expect("CUDA device 0")
}

fn engine() -> symtn_dense::CudaEngine {
    symtn_dense::CudaEngine::open(symtn_dense::CudaDeviceId::from_ordinal(0)).unwrap()
}

/// A payload built from integer parts; a real one drops the imaginary part.
trait Payload: CudaScalar {
    const COMPLEX: bool;
    fn of(re: i64, im: i64) -> Self;
}
impl Payload for f32 {
    const COMPLEX: bool = false;
    fn of(re: i64, _: i64) -> Self {
        re as f32
    }
}
impl Payload for f64 {
    const COMPLEX: bool = false;
    fn of(re: i64, _: i64) -> Self {
        re as f64
    }
}
impl Payload for Complex32 {
    const COMPLEX: bool = true;
    fn of(re: i64, im: i64) -> Self {
        Complex32::new(re as f32, im as f32)
    }
}
impl Payload for Complex64 {
    const COMPLEX: bool = true;
    fn of(re: i64, im: i64) -> Self {
        Complex64::new(re as f64, im as f64)
    }
}

/// Element `i` of the left and right fixtures, as integer `(re, im)`.
fn left(i: usize) -> (i64, i64) {
    ((i % 7) as i64 - 3, (i % 3) as i64 - 1)
}
fn right(i: usize) -> (i64, i64) {
    ((i % 5) as i64 - 2, (i % 11) as i64 - 5)
}

/// Block lengths around the 4096-element tile: empty, one element, part of
/// a tile, exactly one, one past, and three tiles and a remainder.
const LENGTHS: [usize; 6] = [0, 1, 255, 4096, 4097, 3 * 4096 + 5];

fn exact_case<D: Payload>(ctx: &mut CudaDenseContext, name: &str) {
    let total: usize = LENGTHS.iter().map(|len| len + 3).sum();
    let parts = |value: fn(usize) -> (i64, i64)| -> Vec<(i64, i64)> {
        let (re, im) = (0..total).map(value).unzip::<_, _, Vec<_>, Vec<_>>();
        let im = if D::COMPLEX { im } else { vec![0; total] };
        re.into_iter().zip(im).collect()
    };
    let (l, r) = (parts(left), parts(right));
    let upload = |ctx: &CudaDenseContext, values: &[(i64, i64)]| {
        let data: Vec<D> = values.iter().map(|&(re, im)| D::of(re, im)).collect();
        CudaDenseStorage::upload::<D>(ctx, &data).unwrap()
    };
    let (lhs, rhs) = (upload(ctx, &l), upload(ctx, &r));
    // Blocks laid out in order in `lhs`, in reverse order in `rhs`, three
    // elements apart, so their offsets interleave.
    let mut blocks = Vec::new();
    let (mut lo, mut ro) = (0, total);
    for (index, &len) in LENGTHS.iter().enumerate() {
        ro -= len + 3;
        // Even blocks read `rhs` (piece 0); odd ones read `lhs` itself
        // (piece 1), an aliased operand.
        blocks.push(if index % 2 == 0 {
            (lo, 0, ro, len)
        } else {
            (lo, 1, lo, len)
        });
        lo += len + 3;
    }
    let dot = |a: &[(i64, i64)], b: &[(i64, i64)], lo: usize, ro: usize, len: usize| {
        let (mut re, mut im) = (0i64, 0i64);
        for i in 0..len {
            let ((ar, ai), (br, bi)) = (a[lo + i], b[ro + i]);
            re += ar * br + ai * bi;
            im += ar * bi - ai * br;
        }
        Complex64::new(re as f64, im as f64)
    };
    let got = dots::<D>(ctx, &lhs, &[&rhs, &lhs], &blocks).unwrap();
    let want: Vec<_> = blocks
        .iter()
        .map(|&(lo, piece, ro, len)| dot(&l, if piece == 0 { &r } else { &l }, lo, ro, len))
        .collect();
    assert_eq!(got, want, "{name}");
}

/// Integer-valued blocks of every length class give the exact sums, for
/// every payload dtype, over two rhs buffers, one of them the lhs itself.
#[test]
#[ignore = "requires a real CUDA device"]
fn exact_sums() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    exact_case::<f32>(&mut ctx, "f32");
    exact_case::<f64>(&mut ctx, "f64");
    exact_case::<Complex32>(&mut ctx, "Complex32");
    exact_case::<Complex64>(&mut ctx, "Complex64");
}

/// `<a, b> = conj(a) b`: for `a = 1 + 2i`, `b = 3 + 4i` it is `11 - 2i`, and
/// `<b, a> = 11 + 2i`.
#[test]
#[ignore = "requires a real CUDA device"]
fn conjugates_left() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let data = [Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)];
    let src = CudaDenseStorage::upload::<Complex64>(&ctx, &data).unwrap();
    let got = dots::<Complex64>(&mut ctx, &src, &[&src], &[(0, 0, 1, 1), (1, 0, 0, 1)]).unwrap();
    assert_eq!(
        got,
        vec![Complex64::new(11.0, -2.0), Complex64::new(11.0, 2.0)]
    );
}

/// An `f32` block sums in `f32`: `2^24 + 1 - 2^24` is exactly `0` there in
/// the documented order (`f64` gives `1`, the second row), and four products
/// `2^64 · 2^64` are infinite.
#[test]
#[ignore = "requires a real CUDA device"]
fn single_precision_lane() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let big = 2f32.powi(64);
    let data = [
        16_777_216.0,
        1.0,
        -16_777_216.0,
        1.0,
        1.0,
        1.0,
        big,
        big,
        big,
        big,
    ];
    let single = CudaDenseStorage::upload::<f32>(&ctx, &data).unwrap();
    let got = dots::<f32>(&mut ctx, &single, &[&single], &[(3, 0, 0, 3), (6, 0, 6, 4)]).unwrap();
    assert_eq!(
        got,
        vec![Complex64::new(0.0, 0.0), Complex64::new(f64::INFINITY, 0.0)]
    );
    let double = CudaDenseStorage::upload::<f64>(&ctx, &data.map(f64::from)).unwrap();
    let got = dots::<f64>(&mut ctx, &double, &[&double], &[(3, 0, 0, 3)]).unwrap();
    assert_eq!(got, vec![Complex64::new(1.0, 0.0)]);
}

/// The documented accumulation order, replayed on the host: per tile of
/// 4096, thread `t` of 256 adds the terms `t, t + 256, …` from zero, the
/// thread sums meet in the adjacent-pair tree, and a block adds its tile
/// sums in tile order from zero. `round` rounds each `f64` operation on lane
/// values to the lane, which is that operation in the lane.
fn replay(l: &[Complex64], r: &[Complex64], complex: bool, round: fn(f64) -> f64) -> Complex64 {
    let dot2 = |a: f64, b: f64, c: f64, d: f64| round(round(a * b) + round(c * d));
    let mut total = Complex64::new(0.0, 0.0);
    for (lt, rt) in l.chunks(4096).zip(r.chunks(4096)) {
        let mut threads = [(0.0_f64, 0.0_f64); 256];
        for (k, (a, b)) in lt.iter().zip(rt).enumerate() {
            let thread = &mut threads[k % 256];
            if complex {
                thread.0 = round(thread.0 + dot2(a.re, b.re, a.im, b.im));
                thread.1 = round(thread.1 + dot2(a.re, b.im, -a.im, b.re));
            } else {
                thread.0 = round(thread.0 + round(a.re * b.re));
            }
        }
        let mut width = 1;
        while width < 256 {
            for t in (0..256).step_by(2 * width) {
                threads[t].0 = round(threads[t].0 + threads[t + width].0);
                threads[t].1 = round(threads[t].1 + threads[t + width].1);
            }
            width *= 2;
        }
        total = Complex64::new(
            round(total.re + threads[0].0),
            round(total.im + threads[0].1),
        );
    }
    total
}

/// One dtype of [`documented_order`], over two rhs buffers.
fn order_case<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    of: fn(f64, f64) -> D,
    widen: fn(D) -> Complex64,
    round: fn(f64) -> f64,
) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut values = |n: usize| -> Vec<D> { (0..n).map(|_| of(next(), next())).collect() };
    let (l, r) = (values(40_000), values(20_000));
    let lhs = CudaDenseStorage::upload::<D>(ctx, &l).unwrap();
    let rhs = CudaDenseStorage::upload::<D>(ctx, &r).unwrap();
    let blocks = [
        (0, 0, 0, 20_000),
        (21_000, 1, 7, 9_000),
        (29_999, 0, 9_999, 10_001),
    ];
    let got = dots::<D>(ctx, &lhs, &[&rhs, &lhs], &blocks).unwrap();
    let (l, r): (Vec<_>, Vec<_>) = (
        l.into_iter().map(widen).collect(),
        r.into_iter().map(widen).collect(),
    );
    for (&(lo, piece, ro, len), got) in blocks.iter().zip(got) {
        let source = if piece == 0 { &r } else { &l };
        let want = replay(
            &l[lo..lo + len],
            &source[ro..ro + len],
            D::IS_COMPLEX,
            round,
        );
        assert_eq!(
            (got.re.to_bits(), got.im.to_bits()),
            (want.re.to_bits(), want.im.to_bits()),
            "block at {lo}: device {got}, replay {want}"
        );
    }
}

/// Non-integer blocks, where a regrouped sum would change the bits, equal
/// the host replay of the documented order bit for bit, in the `f32`
/// and the `f64` lane.
#[test]
#[ignore = "requires a real CUDA device"]
fn documented_order() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    order_case::<f32>(
        &mut ctx,
        |re, _| re as f32,
        |x| Complex64::new(f64::from(x), 0.0),
        |value| f64::from(value as f32),
    );
    order_case::<Complex32>(
        &mut ctx,
        |re, im| Complex32::new(re as f32, im as f32),
        |x| Complex64::new(f64::from(x.re), f64::from(x.im)),
        |value| f64::from(value as f32),
    );
    order_case::<Complex64>(&mut ctx, Complex64::new, |x| x, |value| value);
}

/// A block that ends past its operand, or names a missing rhs buffer, is
/// refused.
#[test]
#[ignore = "requires a real CUDA device"]
fn block_past_operand_rejected() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let src = CudaDenseStorage::upload::<f64>(&ctx, &[1.0; 10]).unwrap();
    for block in [(5, 0, 0, 6), (0, 0, 5, 6), (0, 1, 0, 1)] {
        assert!(matches!(
            dots::<f64>(&mut ctx, &src, &[&src], &[block]),
            Err(DenseError::OutOfBounds)
        ));
    }
}

/// A second call with the same block list, on other buffers and another
/// dtype, reuses the kept table and tile-sum buffer: it uploads and
/// allocates nothing, and its values are those of the other buffers.
#[test]
#[ignore = "requires a real CUDA device"]
fn warm_call_uploads_nothing() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let mut tables = CudaBlockDotTables::default();
    let blocks = [(0, 0, 0, 3), (3, 1, 1, 5000)];
    let ones = CudaDenseStorage::upload::<f64>(&ctx, &[1.0; 5003]).unwrap();
    cuda_block_dots::<f64>(&mut ctx, &mut tables, &ones, &[&ones, &ones], &blocks).unwrap();
    let twos = CudaDenseStorage::upload::<f32>(&ctx, &[2.0; 5003]).unwrap();
    let before = cuda_transfer_stats();
    let got =
        cuda_block_dots::<f32>(&mut ctx, &mut tables, &twos, &[&twos, &twos], &blocks).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(
        (
            after.h2d_calls - before.h2d_calls,
            after.device_allocs - before.device_allocs
        ),
        (0, 0)
    );
    assert_eq!(
        got,
        vec![Complex64::new(12.0, 0.0), Complex64::new(20000.0, 0.0)]
    );
}

/// Integer-valued blocks of every length class give the exact per-block sum
/// of squares and the largest component magnitude, for every payload dtype;
/// an empty block is `(0, 0)`. Every partial sum is below `2^24`, so exact in
/// `f32` too.
#[test]
#[ignore = "requires a real CUDA device"]
fn norm_exact_sums() {
    fn case<D: Payload>(ctx: &mut CudaDenseContext, name: &str) {
        let total: usize = LENGTHS.iter().map(|len| len + 3).sum();
        let values: Vec<(i64, i64)> = (0..total)
            .map(left)
            .map(|(re, im)| (re, if D::COMPLEX { im } else { 0 }))
            .collect();
        let data: Vec<D> = values.iter().map(|&(re, im)| D::of(re, im)).collect();
        let x = CudaDenseStorage::upload::<D>(ctx, &data).unwrap();
        let mut blocks = Vec::new();
        let mut offset = 0;
        for &len in &LENGTHS {
            blocks.push((offset, len));
            offset += len + 3;
        }
        let got = cuda_block_norms::<D>(ctx, &mut CudaBlockDotTables::default(), &x, &blocks, 1.0)
            .unwrap();
        let want: Vec<(f64, f64)> = blocks
            .iter()
            .map(|&(offset, len)| {
                values[offset..offset + len].iter().fold(
                    (0.0, 0.0),
                    |(sum, max): (f64, f64), &(re, im)| {
                        (
                            sum + (re * re + im * im) as f64,
                            max.max(re.abs().max(im.abs()) as f64),
                        )
                    },
                )
            })
            .collect();
        assert_eq!(got, want, "{name}");
    }
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    case::<f32>(&mut ctx, "f32");
    case::<f64>(&mut ctx, "f64");
    case::<Complex32>(&mut ctx, "Complex32");
    case::<Complex64>(&mut ctx, "Complex64");
}

/// An `f32` block sums in `f32`: four entries `2^64` square past `f32::MAX`,
/// so the unscaled sum is `inf`, and divided by `2^64` it is exactly `4`.
#[test]
#[ignore = "requires a real CUDA device"]
fn norm_single_precision_lane() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let big = 2f32.powi(64);
    let src = CudaDenseStorage::upload::<f32>(&ctx, &[big; 4]).unwrap();
    let mut tables = CudaBlockDotTables::default();
    let unscaled = cuda_block_norms::<f32>(&mut ctx, &mut tables, &src, &[(0, 4)], 1.0).unwrap();
    assert_eq!(unscaled, vec![(f64::INFINITY, f64::from(big))]);
    let scaled =
        cuda_block_norms::<f32>(&mut ctx, &mut tables, &src, &[(0, 4)], f64::from(big)).unwrap();
    assert_eq!(scaled, vec![(4.0, f64::from(big))]);
}
