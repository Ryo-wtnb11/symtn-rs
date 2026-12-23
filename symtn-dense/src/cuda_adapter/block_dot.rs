//! Per-block conjugate dot products of two CUDA buffers and per-block norm
//! sums of one buffer, accumulated in the payload's real lane, each in one
//! launch of symtn's own kernel (`block_dot.cu`). Its only `unsafe` is the
//! launch call, shared by both and documented with the invariant that makes
//! it sound.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;
use crate::cuda_dot_table::{dot_step, norm_step, DotTable, RHS_PIECES, TILE_WORDS};

/// The block-dot kernel's source; its dot entries are indexed by
/// [`CudaScalar::OPERAND_SLOT`], its norm entries by [`NORM_ENTRIES`] plus
/// that slot.
pub(super) struct BlockDotKernel;

impl KernelSource for BlockDotKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_block_dot.cu";
    const SOURCE: &'static str = concat!(
        include_str!("reduce_common.cuh"),
        include_str!("block_dot.cu")
    );
    const ENTRIES: &'static [&'static str] = &[
        "symtn_block_dot_f32",
        "symtn_block_dot_f64",
        "symtn_block_dot_c32",
        "symtn_block_dot_c64",
        "symtn_block_norm_f32",
        "symtn_block_norm_f64",
        "symtn_block_norm_c32",
        "symtn_block_norm_c64",
    ];
}

/// The index of the first norm entry in [`BlockDotKernel::ENTRIES`].
const NORM_ENTRIES: usize = 4;

const OP: &str = "cuda_block_dots";

/// The kernel parameter block of every entry; field order and layout match
/// `Args<T>` in `block_dot.cu` (addresses as `u64`).
#[repr(C)]
#[derive(Clone, Copy)]
struct BlockDotArgs {
    lhs: u64,
    rhs: [u64; RHS_PIECES],
    table: u64,
    results: u64,
    /// The norm entries' divisor; the dot entries do not read it.
    scale: f64,
}

/// `Σ_i conj(lhs[lo + i]) · rhs[p][ro + i]` per block `(lo, p, ro, len)`,
/// in block order, over at most two rhs buffers (a device part's
/// own blocks and the blocks staged to it). One launch and one download,
/// whatever the block or buffer count; no transfer when every block is
/// empty. `lhs` and any rhs buffer may be the same buffer.
///
/// Every value is computed in the payload's own dtype and is exactly a value
/// of it, carried in a `Complex64` (a real payload has a `+0` imaginary part),
/// so an `f32` sum past `f32::MAX` is infinite.
///
/// The job table depends only on the block list, never on the buffers or
/// the dtype, so `tables` (the engine's [`CudaBlockDotTables`]) keeps it on
/// the device with its tile-sum buffer: the first call with a block list
/// uploads the table and allocates both (one upload, two allocations), and
/// a later call with the same list uploads and allocates nothing.
///
/// # Accumulation order
///
/// 1. Each term is the Host's `adjoint(l) * r` in the payload dtype, separate
///    multiply and add (no FMA).
/// 2. A block is cut into tiles of 4096 consecutive elements; in a tile,
///    thread `t` of 256 adds its terms `t, t + 256, …` in ascending order
///    from zero, and the 256 thread sums are combined by a fixed pairwise
///    tree.
/// 3. A block's tile sums are added on the host in ascending tile order
///    from zero, each partial sum rounded to the lane; an empty block is
///    zero.
///
/// The result therefore depends only on the operand values, the block list
/// and the tile size: a replay is bitwise reproducible on any device. It is
/// not bitwise the Host's sum (eight lanes, another grouping): both sum the
/// same terms, here with at most `16 + 8 + tiles` additions on any term's path.
///
/// Errors, all before any device work: more than two rhs buffers
/// ([`DenseError::Unsupported`]), another device's buffer
/// ([`DenseError::Backend`]), a buffer of another dtype
/// ([`DenseError::DTypeMismatch`]), and a block past its operand or naming a
/// missing rhs buffer, an `offset + len` that overflows or more than
/// `2³¹ − 1` tiles ([`DenseError::OutOfBounds`]).
///
/// Device working set: the table (`8·(5 + 5J)` bytes for `J` non-empty
/// blocks) and two `f64` per tile of results, both held by `tables`; no
/// copy of either operand.
///
/// Why one launch rather than one GEMM per block: the reduction is a few
/// scalars per block, and each cuBLAS call costs its own host submission.
/// The grouped GEMM gives a `1 × len · len × 1` job one thread for its one
/// output (a serial sum over the block, whose `f32` error grows with its
/// length).
///
/// Reference: TensorKit 0.17.1 `src/tensors/vectorinterface.jl`
/// `VectorInterface.inner` (one call on the whole data vector for
/// `UniqueFusion`, else one per block sector) and QSpace `d2d3d7d`
/// `Source/QSpace.hh:QSpace::scalarProd` (one CPU call per matched block)
/// compute the same per-block products; neither has a cross-block device
/// reduction.
#[doc(hidden)]
pub fn cuda_block_dots<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    tables: &mut CudaBlockDotTables,
    lhs: &CudaDenseStorage,
    rhs: &[&CudaDenseStorage],
    blocks: &[(usize, usize, usize, usize)],
) -> Result<Vec<Complex64>, DenseError> {
    let values = launch_tiles::<D, _>(
        ctx,
        tables,
        lhs,
        rhs,
        blocks,
        D::OPERAND_SLOT,
        1.0,
        |table, words| table.combine(words, blocks.len(), dot_step(round_to_lane::<D>)),
    )?;
    Ok(values.map_or_else(
        || vec![Complex64::new(0.0, 0.0); blocks.len()],
        |values| {
            values
                .into_iter()
                .map(|[re, im]| Complex64::new(re, im))
                .collect()
        },
    ))
}

/// `(Σ_i |x_i / scale|², max_i max(|re x_i|, |im x_i|))` per block
/// `(offset, len)` of `x`, in block order, `|x_i|²` for `scale = 1`: one
/// launch and one download, whatever the block count, and no transfer when
/// every block is empty (each block is then `(0, 0)`).
///
/// Every value is computed in the payload's real lane `D::Real` (`f32` for
/// `f32`/`Complex32`) and is exactly a value of that lane, carried in an
/// `f64`; `scale` must be one too. Components are divided by `scale` before
/// they are squared, as BLAS `nrm2` scales, so a caller that saw the
/// unscaled sum leave the lane's range can rescale by the maximum.
///
/// # Accumulation order
///
/// That of [`cuda_block_dots`], for the sums and the maxima. A replay is
/// bitwise reproducible on any device.
///
/// The block table is the one [`cuda_block_dots`] keeps for the blocks
/// `(offset, 0, offset, len)`, so the two share cache entries; the errors
/// are its errors for `lhs = rhs = x`.
#[doc(hidden)]
pub fn cuda_block_norms<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    tables: &mut CudaBlockDotTables,
    x: &CudaDenseStorage,
    blocks: &[(usize, usize)],
    scale: f64,
) -> Result<Vec<(f64, f64)>, DenseError> {
    let dots: Vec<_> = blocks
        .iter()
        .map(|&(offset, len)| (offset, 0, offset, len))
        .collect();
    let values = launch_tiles::<D, _>(
        ctx,
        tables,
        x,
        &[x],
        &dots,
        NORM_ENTRIES + D::OPERAND_SLOT,
        scale,
        |table, words| table.combine(words, blocks.len(), norm_step(round_to_lane::<D>)),
    )?;
    Ok(values.map_or_else(
        || vec![(0.0, 0.0); blocks.len()],
        |values| values.into_iter().map(|[sum, max]| (sum, max)).collect(),
    ))
}

/// `value` rounded to the real lane of `D`.
fn round_to_lane<D: CudaScalar>(value: f64) -> f64 {
    <D as TenferroScalar>::Real::narrow(value).widen()
}

/// One launch of kernel entry `entry` over the tiles of `blocks` and the
/// download of its tile words, combined by `combine`; `None` when no block
/// is non-empty. See [`cuda_block_dots`] for the checks, the table cache
/// and the errors.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn launch_tiles<D: CudaScalar, T>(
    ctx: &mut CudaDenseContext,
    tables: &mut CudaBlockDotTables,
    lhs: &CudaDenseStorage,
    rhs: &[&CudaDenseStorage],
    blocks: &[(usize, usize, usize, usize)],
    entry: usize,
    scale: f64,
    combine: impl FnOnce(&DotTable, &[f64]) -> T,
) -> Result<Option<T>, DenseError> {
    if rhs.len() > RHS_PIECES {
        return Err(DenseError::Unsupported {
            op: OP,
            message: format!(
                "{} rhs buffers; one launch reads at most {RHS_PIECES}",
                rhs.len()
            ),
        });
    }
    ensure_cuda_device(ctx.device, OP, &[("lhs", lhs.device)])?;
    for piece in rhs {
        ensure_cuda_device(ctx.device, OP, &[("rhs", piece.device)])?;
    }
    ensure_payload_dtype::<D>(OP, lhs)?;
    for piece in rhs {
        ensure_payload_dtype::<D>(OP, piece)?;
    }
    let Some(cached) = tables.prepare(ctx, blocks, |table| covers(table, lhs, rhs))? else {
        return Ok(None);
    };
    let tiles = cached.table.tiles;
    let result_words = tiles as usize * TILE_WORDS;
    let capability = capability(ctx);
    let error = |message: String| raw_session::runtime_error(OP, message);
    in_session(ctx, OP, |session| {
        let module = session.resource(|| KernelModule::<BlockDotKernel>::load(capability))?;
        let address = |storage: &CudaDenseStorage| -> TfResult<u64> {
            let typed = D::typed(&storage.tensor).ok_or_else(|| error("payload dtype".into()))?;
            Ok(session.tensor(typed)?.raw_ptr() as u64)
        };
        // An unused slot repeats piece 0; no job names it.
        let mut rhs_addresses = [address(rhs[0])?; RHS_PIECES];
        for (slot, piece) in rhs_addresses.iter_mut().zip(rhs).skip(1) {
            *slot = address(piece)?;
        }
        let table_typed = cached
            .device
            .as_typed::<i64>()
            .ok_or_else(|| error("the block-dot table is not i64".into()))?;
        let results_typed = f64::typed(&cached.results.tensor)
            .ok_or_else(|| error("the results are not f64".into()))?;
        let mut args = BlockDotArgs {
            lhs: address(lhs)?,
            rhs: rhs_addresses,
            table: session.tensor(table_typed)?.raw_ptr() as u64,
            results: session.tensor_mut(results_typed)?.raw_ptr() as u64,
            scale,
        };
        let mut params = [(&mut args as *mut BlockDotArgs).cast::<c_void>()];
        // SAFETY: the function is entry `entry` of this engine's block-dot
        // module (the resource store is per engine, and the raw scope makes
        // its context current), and both callers pass the entry of dtype
        // `D`, whose `Args<T>` is `T = D`; `params` holds one pointer to a
        // `BlockDotArgs`, the layout of every entry's `Args<T>`, alive for
        // this call. Every address is a registered allocation of this
        // runtime (`Session::tensor`/`tensor_mut`); the table and the
        // results belong to this engine's cache entry, whose key includes
        // the context, and nothing else reads or writes them during the
        // call. The operands are only read, so they may alias. CTA `t`
        // reads the table's header, job and prefix words (the table was
        // built with `tiles` CTAs' worth of prefix), then only elements
        // `[offset, offset + len)` of its job in `lhs` and in the rhs piece
        // its job names; `covers` checked every such extent, and that every
        // named piece is below `rhs.len()`, against these buffers above. It
        // writes only its own `TILE_WORDS` words of the results, `tiles ·
        // TILE_WORDS` long, so every word is written before the download
        // and none twice. Every barrier is reached by all threads of the
        // CTA (no branch around a barrier). The stream is the session's
        // own, so every operand outlives the work (tenferro frees in stream
        // order).
        unsafe {
            nvrtc_module::launch(
                OP,
                module.function(entry),
                (tiles, 1, 1),
                0,
                session.stream().raw_handle(),
                &mut params,
            )
        }
    })?;
    let words = download_scalars::<f64>(ctx, &cached.results.tensor)?;
    if words.len() < result_words {
        return Err(cuda_error(
            OP,
            format!(
                "the block dots returned {} words; expected {result_words}",
                words.len()
            ),
        ));
    }
    Ok(Some(combine(&cached.table, &words)))
}

/// Every job of `table` lies inside `lhs` and inside the rhs buffer it
/// names (which exists).
fn covers(table: &DotTable, lhs: &CudaDenseStorage, rhs: &[&CudaDenseStorage]) -> bool {
    table.lhs_end <= lhs.len
        && table
            .rhs_end
            .iter()
            .enumerate()
            .all(|(piece, &end)| end == 0 || rhs.get(piece).is_some_and(|rhs| end <= rhs.len))
}

/// Default budget of what an engine's block-dot cache retains: device tables
/// and tile-sum buffers and host keys together. An entry larger than the
/// budget is still prepared; the budget bounds what is retained for other
/// block lists.
const BLOCK_DOT_BUDGET_BYTES: usize = 4 * 1024 * 1024;

/// Entries a [`CudaBlockDotTables`] keeps, whatever the byte budget allows.
const BLOCK_DOT_ENTRIES: usize = 256;

/// One block list's device state on one engine: its uploaded table, the
/// tile-sum buffer the kernel overwrites on every call, and the host table
/// (its jobs and extents; the words live on the device only).
struct BlockDotEntry {
    hash: u64,
    context: u64,
    blocks: Vec<(usize, usize, usize, usize)>,
    table: DotTable,
    device: Tensor,
    results: CudaDenseStorage,
}

impl BlockDotEntry {
    fn device_bytes(&self) -> usize {
        (self.table.words_len + self.table.tiles as usize * TILE_WORDS)
            .saturating_mul(std::mem::size_of::<i64>())
    }

    fn host_bytes(&self) -> usize {
        self.blocks
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, usize, usize, usize)>())
            .saturating_add(
                self.table
                    .jobs
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, usize)>()),
            )
    }
}

/// The block-dot tables an engine keeps between calls, keyed by **content**:
/// the engine context and the whole block list `(lhs offset, rhs piece, rhs
/// offset, len)`, empty blocks included (they place the values), which is
/// everything a table is computed from. The table holds no address and no
/// dtype, so one entry serves every payload dtype and every buffer the
/// blocks are read from; the operands are checked against it on every call.
/// Each entry also keeps its tile-sum buffer, which the kernel fully
/// overwrites, so a warm call uploads and allocates nothing.
///
/// Why content and not structure identity: `inner` derives its block list
/// from the tensor's structure on every call, as the core GEMM plans are,
/// and the key costs the same `O(blocks)` per call, hashed without
/// allocating; only a miss copies it. Bounded by 4 MiB of device and host
/// bytes together and 256 entries, least recently used first out; the
/// engine's `trim` drops it.
#[doc(hidden)]
#[derive(Default)]
pub struct CudaBlockDotTables {
    entries: Vec<BlockDotEntry>,
    device_bytes: usize,
    entry_host_bytes: usize,
}

impl CudaBlockDotTables {
    /// Device bytes the held tables and tile-sum buffers occupy.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// Host bytes the held entries keep: their keys and jobs, and the entry
    /// list itself.
    pub fn host_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_mul(std::mem::size_of::<BlockDotEntry>())
            .saturating_add(self.entry_host_bytes)
    }

    /// The entry for `blocks` on the context's engine, built, checked with
    /// `admit` and uploaded on a miss (one upload and two allocations), and
    /// checked with `admit` on a hit; `None` when no block is non-empty.
    /// A refused table is neither uploaded nor kept.
    fn prepare(
        &mut self,
        ctx: &mut CudaDenseContext,
        blocks: &[(usize, usize, usize, usize)],
        admit: impl Fn(&DotTable) -> bool,
    ) -> Result<Option<&BlockDotEntry>, DenseError> {
        use std::hash::{Hash, Hasher};
        let context = ctx.identity();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (context, blocks).hash(&mut hasher);
        let hash = hasher.finish();
        let found = self.entries.iter().position(|entry| {
            entry.hash == hash && entry.context == context && entry.blocks == blocks
        });
        if let Some(index) = found {
            if !admit(&self.entries[index].table) {
                return Err(DenseError::OutOfBounds);
            }
            let entry = self.entries.remove(index);
            self.entries.push(entry);
            return Ok(self.entries.last());
        }
        let mut table = DotTable::build(blocks)?;
        if !admit(&table) {
            return Err(DenseError::OutOfBounds);
        }
        if table.jobs.is_empty() {
            return Ok(None);
        }
        let words = std::mem::take(&mut table.words);
        let len = words.len();
        let host =
            Tensor::from_vec_col_major(vec![len], words).map_err(|err| cuda_error(OP, err))?;
        let device = upload_tensor(&ctx.runtime, &host).map_err(|err| cuda_error(OP, err))?;
        record_h2d(len * std::mem::size_of::<i64>());
        let results = CudaDenseStorage::zeros::<f64>(ctx, table.tiles as usize * TILE_WORDS)?;
        let entry = BlockDotEntry {
            hash,
            context,
            blocks: blocks.to_vec(),
            table,
            device,
            results,
        };
        self.device_bytes = self.device_bytes.saturating_add(entry.device_bytes());
        self.entry_host_bytes = self.entry_host_bytes.saturating_add(entry.host_bytes());
        self.entries.push(entry);
        // The new entry is never evicted: the budget bounds reuse.
        while self.entries.len() > 1
            && (self.entries.len() > BLOCK_DOT_ENTRIES
                || self.device_bytes.saturating_add(self.host_bytes()) > BLOCK_DOT_BUDGET_BYTES)
        {
            let evicted = self.entries.remove(0);
            self.device_bytes = self.device_bytes.saturating_sub(evicted.device_bytes());
            self.entry_host_bytes = self.entry_host_bytes.saturating_sub(evicted.host_bytes());
        }
        Ok(self.entries.last())
    }
}
