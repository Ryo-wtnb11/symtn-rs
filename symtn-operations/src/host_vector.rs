//! Flat data-parallel kernels of the Host vector operations (`axpby_into`,
//! `scale`, `inner`, `norm`, …) over one contiguous payload.
//!
//! Every kernel splits `0..n` into the contiguous chunks
//! `[k·c, min((k+1)·c, n))`, `c = ⌈n / w⌉`, on the width `w` that strided's
//! flat `Copy` rule gives the token. Element maps go through
//! strided's fused raw replay, which hands its workers exactly those ranges
//! (`Exec::for_ranges(n, 1)`); the kernels symtn writes itself
//! (`initialize_chunks`, [`reduce_chunks`]) fork the same chunks with
//! `fork_sized_slots`, whose child `k` runs on the member `for_ranges` gives
//! task `k`. So on one engine at one width every vector operation touches a
//! payload with the same thread per chunk, and the pages its workers wrote
//! first stay on their nodes.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use std::ops::Range;

use strided_kernel::{
    replay_map_raw_fused, replay_map_raw_uninit_fused, RawStridedMut, RawStridedRef,
};

use crate::host_pool::Exec;
use crate::owned_overwrite_buffer::initialize_owned;
use crate::strided::error as strided_error;
use crate::OperationError;

/// Width a flat vector section over `n` elements takes on `exec`: strided's
/// one-section `Copy` rule (the rule its replay applies), capped at `n` so
/// every chunk is nonempty.
fn width(exec: &Exec<'_>, n: usize) -> NonZeroUsize {
    let width = crate::kernel_adapter::StridedCopy::new(n).width(exec);
    NonZeroUsize::new(width.get().min(n)).unwrap_or(NonZeroUsize::MIN)
}

/// Chunk length of `n` elements at width `w`: `⌈n / w⌉`.
///
/// Why this formula: it is the chunk `Exec::for_ranges(n, 1)` hands strided's
/// replay at width `w ≤ n` (threadteam's `range_plan` with grain one), so the
/// kernels below split a payload exactly as the element maps do.
fn chunk_len(n: usize, w: NonZeroUsize) -> usize {
    n.div_ceil(w.get()).max(1)
}

/// Unit and zero strides of the rank-1 views below.
const UNIT: [isize; 1] = [1];
const BROADCAST: [isize; 1] = [0];

fn contiguous_mut<'a, D>(
    data: &'a mut [D],
    dims: &'a [usize; 1],
) -> Result<RawStridedMut<'a, D>, OperationError> {
    RawStridedMut::new(data, dims, &UNIT, 0).map_err(strided_error)
}

fn contiguous<'a, D>(
    data: &'a [D],
    dims: &'a [usize; 1],
) -> Result<RawStridedRef<'a, D>, OperationError> {
    RawStridedRef::new(data, dims, &UNIT, 0).map_err(strided_error)
}

/// `dims[0]` reads of one value: the source of a map that reads no input.
///
/// Why a stride-0 view rather than a second operand: the destination-only
/// maps (`dst = β·dst`, a fill) must not read another payload.
fn broadcast<'a, D>(
    value: &'a [D; 1],
    dims: &'a [usize; 1],
) -> Result<RawStridedRef<'a, D>, OperationError> {
    RawStridedRef::new(value, dims, &BROADCAST, 0).map_err(strided_error)
}

fn check_len(dst: usize, src: usize) -> Result<(), OperationError> {
    if dst == src {
        Ok(())
    } else {
        Err(OperationError::ElementCountMismatch {
            expected: dst,
            actual: src,
        })
    }
}

/// `f(&mut dst[i], src[i])` for every `i`, split across `exec`.
pub fn map_into<D>(
    dst: &mut [D],
    src: &[D],
    f: impl Fn(&mut D, D) + Send + Sync,
    exec: Exec<'_>,
) -> Result<(), OperationError>
where
    D: Copy + Send + Sync,
{
    check_len(dst.len(), src.len())?;
    if dst.is_empty() {
        return Ok(());
    }
    let dims = [dst.len()];
    let src = contiguous(src, &dims)?;
    replay_map_raw_fused(&mut contiguous_mut(dst, &dims)?, &src, f, exec).map_err(strided_error)
}

/// `f(&mut dst[i])` for every `i`, split across `exec`; no other payload is
/// read.
pub fn map_in_place<D>(
    dst: &mut [D],
    f: impl Fn(&mut D) + Send + Sync,
    exec: Exec<'_>,
) -> Result<(), OperationError>
where
    D: Copy + Send + Sync,
{
    let Some(&first) = dst.first() else {
        return Ok(());
    };
    let probe = [first];
    let dims = [dst.len()];
    let src = broadcast(&probe, &dims)?;
    replay_map_raw_fused(&mut contiguous_mut(dst, &dims)?, &src, |d, _| f(d), exec)
        .map_err(strided_error)
}

/// A fresh payload of `n` copies of `value`, written by the workers of
/// `exec`.
pub fn fill_owned<D>(n: usize, value: D, exec: Exec<'_>) -> Result<Vec<D>, OperationError>
where
    D: Copy + Send + Sync,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    let probe = [value];
    let dims = [n];
    let src = broadcast(&probe, &dims)?;
    initialize_owned(n, |spare| {
        replay_map_raw_uninit_fused(&mut contiguous_mut(spare, &dims)?, &src, |s| s, exec)
            .map_err(strided_error)
    })
}

/// A fresh payload `[f(src[i])]`, written by the workers of `exec`.
pub fn map_owned<D>(
    src: &[D],
    f: impl Fn(D) -> D + Send + Sync,
    exec: Exec<'_>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Send + Sync,
{
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let dims = [src.len()];
    let source = contiguous(src, &dims)?;
    initialize_owned(src.len(), |spare| {
        replay_map_raw_uninit_fused(&mut contiguous_mut(spare, &dims)?, &source, f, exec)
            .map_err(strided_error)
    })
}

/// A fresh payload of `n` elements, chunk `r` of `0..n` initialized by
/// `write(r, out)` on the worker that runs the same chunk of every
/// other vector kernel. One chunk runs on the caller, without a fork.
///
/// `write` must initialize every element of `out`, which is as long as `r`.
pub(crate) fn initialize_chunks<D>(
    n: usize,
    exec: Exec<'_>,
    write: impl Fn(Range<usize>, &mut [MaybeUninit<D>]) + Sync,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Send,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    let w = width(&exec, n);
    initialize_owned(n, |spare| {
        if w.get() == 1 {
            write(0..n, spare);
            return Ok(());
        }
        let chunk = chunk_len(n, w);
        let mut slots: Vec<&mut [MaybeUninit<D>]> = spare.chunks_mut(chunk).collect();
        let shares = vec![1; slots.len()];
        exec.limit(w)
            .fork_sized_slots(&shares, &mut slots, |k, out, _| {
                let start = k * chunk;
                write(start..start + out.len(), out);
            })
            .map_err(|_| OperationError::Internal {
                message: "one unit share per chunk fits the limited token",
            })
    })
}

/// A fresh payload `[f(a[i], b[i])]` in one pass.
///
/// Why not strided: its fused raw replay takes one source, and two replays
/// (`d = g(a)`, then `d = h(d, b)`) would move 5n instead of 3n elements.
pub fn zip_owned<D>(
    a: &[D],
    b: &[D],
    f: impl Fn(D, D) -> D + Sync,
    exec: Exec<'_>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Send + Sync,
{
    check_len(a.len(), b.len())?;
    initialize_chunks(a.len(), exec, |r, out| {
        for ((slot, &x), &y) in out.iter_mut().zip(&a[r.start..]).zip(&b[r.start..]) {
            slot.write(f(x, y));
        }
    })
}

/// [`zip_owned`] with `b` held in consecutive pieces that tile `0..a.len()`
/// in order: `[f(a[i], b_i)]`, `b_i` element `i` of the pieces' concatenation,
/// in one pass on the same chunks, without concatenating them.
pub fn zip_pieces_owned<D>(
    a: &[D],
    b: &[&[D]],
    f: impl Fn(D, D) -> D + Sync,
    exec: Exec<'_>,
) -> Result<Vec<D>, OperationError>
where
    D: Copy + Send + Sync,
{
    let mut starts = Vec::with_capacity(b.len());
    let mut total = 0usize;
    for piece in b {
        starts.push(total);
        total += piece.len();
    }
    check_len(a.len(), total)?;
    initialize_chunks(a.len(), exec, |r, out| {
        let mut piece = starts.partition_point(|&s| s <= r.start) - 1;
        for (i, slot) in r.zip(out.iter_mut()) {
            while i >= starts[piece] + b[piece].len() {
                piece += 1;
            }
            slot.write(f(a[i], b[piece][i - starts[piece]]));
        }
    })
}

/// `chunk(r)` for every chunk `r` of `0..n` on `exec`, in chunk order.
pub fn reduce_chunks<W>(
    n: usize,
    exec: Exec<'_>,
    chunk: impl Fn(Range<usize>) -> W + Sync,
) -> Result<Vec<W>, OperationError>
where
    W: Send,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    let w = width(&exec, n);
    let len = chunk_len(n, w);
    let count = n.div_ceil(len);
    let mut slots: Vec<Option<W>> = (0..count).map(|_| None).collect();
    let shares = vec![1; count];
    exec.limit(w)
        .fork_sized_slots(&shares, &mut slots, |k, slot, _| {
            let start = k * len;
            *slot = Some(chunk(start..(start + len).min(n)));
        })
        .map_err(|_| OperationError::Internal {
            message: "one unit share per chunk fits the limited token",
        })?;
    slots
        .into_iter()
        .map(|slot| {
            slot.ok_or(OperationError::Internal {
                message: "every forked chunk stores its partial",
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_pool::test_pool;

    #[test]
    fn chunks_are_the_ranges_for_ranges_hands_the_replay() {
        // Purpose: the stable chunk map — symtn's own chunked kernels split a
        // payload exactly as strided's replay workers receive it.
        let mut pool = test_pool(4);
        for n in [2usize, 3, 7, 8, 9, 10, 1000, 1001] {
            for w in 1..=4usize.min(n) {
                let w = NonZeroUsize::new(w).unwrap();
                let handed = std::sync::Mutex::new(Vec::new());
                pool.with_exec(|exec| {
                    exec.limit(w)
                        .for_ranges(n, NonZeroUsize::MIN, |r| handed.lock().unwrap().push(r))
                });
                let mut handed = handed.into_inner().unwrap();
                handed.sort_by_key(|r| r.start);
                let len = chunk_len(n, w);
                let ours: Vec<_> = (0..n.div_ceil(len))
                    .map(|k| k * len..((k + 1) * len).min(n))
                    .collect();
                assert_eq!(handed, ours, "n = {n}, w = {w}");
            }
        }
    }

    #[test]
    fn a_payload_below_the_copy_rule_is_initialized_on_the_caller() {
        // Purpose: a payload too small for a second thread is one chunk on
        // the calling thread, whatever the engine's width.
        let calls = std::sync::Mutex::new(Vec::new());
        let data = test_pool(4)
            .with_exec(|exec| {
                initialize_chunks(16, exec, |r, out| {
                    calls.lock().unwrap().push((r, std::thread::current().id()));
                    out.fill(MaybeUninit::new(1u8));
                })
            })
            .unwrap();
        assert_eq!(data, [1; 16]);
        assert_eq!(
            calls.into_inner().unwrap(),
            [(0..16, std::thread::current().id())]
        );
    }

    #[test]
    fn zip_pieces_owned_equals_zip_owned_over_the_concatenation() {
        // Purpose: a second operand held in pieces (cut inside and across
        // the chunks, one piece empty) gives the elements of the operand
        // held whole, on a forking team as on one thread.
        let mut pool = test_pool(4);
        let n = 1usize << 18;
        let a: Vec<f64> = (0..n).map(|i| i as f64 * 0.5).collect();
        let b: Vec<f64> = (0..n).map(|i| (i % 97) as f64 - 3.0).collect();
        let cuts = [0, 3, 3, n / 4 + 1, n / 2, n - 1, n];
        let pieces: Vec<&[f64]> = cuts.windows(2).map(|w| &b[w[0]..w[1]]).collect();
        let f = |x: f64, y: f64| 2.0 * x - y;
        let whole = zip_owned(&a, &b, f, Exec::serial()).unwrap();
        assert_eq!(
            zip_pieces_owned(&a, &pieces, f, Exec::serial()).unwrap(),
            whole
        );
        let forked = pool
            .with_exec(|exec| zip_pieces_owned(&a, &pieces, f, exec))
            .unwrap();
        assert_eq!(forked, whole);
    }
}
