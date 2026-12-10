//! The descriptor-table move kernel on the caller's CUDA engine: per wave one
//! launch of each entry with work (in-place recouplings, everything else) on
//! tenferro's own stream through the public raw session. The compile, module
//! load and launch are `nvrtc_module`'s; this file's only `unsafe` is the
//! launch call, documented with the invariant that makes it sound.

use std::ffi::c_void;

use super::nvrtc_module::{self, capability, KernelModule, KernelSource};
use super::raw_session::{self, in_session, TfResult};
use super::*;
use crate::cuda_move_table::{
    CudaMoveBounds, CudaMoveTableHost, CudaMoveWave, MOVE_ENTRY, RECOUPLE_ENTRY,
};

const OP: &str = "symtn_move";

/// The move kernel's source. Its entries are indexed by
/// `entry · 4 + CudaScalar::OPERAND_SLOT`, `entry` being [`RECOUPLE_ENTRY`]
/// or [`MOVE_ENTRY`].
pub(super) struct MoveKernel;

impl KernelSource for MoveKernel {
    const OP: &'static str = OP;
    const FILE: &'static str = "symtn_move.cu";
    const SOURCE: &'static str = include_str!("move_kernel.cu");
    const ENTRIES: &'static [&'static str] = &[
        "symtn_recouple_f32",
        "symtn_recouple_f64",
        "symtn_recouple_c32",
        "symtn_recouple_c64",
        "symtn_move_f32",
        "symtn_move_f64",
        "symtn_move_c32",
        "symtn_move_c64",
    ];
}

fn runtime_error(message: String) -> tenferro_tensor::Error {
    raw_session::runtime_error(OP, message)
}

/// A [`CudaMoveTableHost`] uploaded to one engine: an `I64` device tensor and
/// the host summary its launches check operands against.
pub struct CudaMoveTable {
    tensor: Tensor,
    words: usize,
    launches: [[CudaMoveWave; 2]; 2],
    bounds: CudaMoveBounds,
}

impl CudaMoveTable {
    /// Uploads `host` (one transfer and one device allocation, counted in
    /// [`cuda_transfer_stats`]); `None` for a table that launches nothing.
    pub fn upload(
        ctx: &CudaDenseContext,
        host: &CudaMoveTableHost,
    ) -> Result<Option<Self>, DenseError> {
        if host.is_empty() {
            return Ok(None);
        }
        let words = host.words().to_vec();
        let len = words.len();
        let bytes = std::mem::size_of_val(words.as_slice());
        let tensor = Tensor::from_vec_col_major(vec![len], words)
            .map_err(|error| cuda_error("cuda_upload", error))?;
        let tensor = upload_tensor(&ctx.runtime, &tensor)
            .map_err(|error| cuda_error("cuda_upload", error))?;
        record_h2d(bytes);
        Ok(Some(Self {
            tensor,
            words: len,
            launches: [host.launches(0), host.launches(1)],
            bounds: host.bounds(),
        }))
    }

    /// Device bytes the table holds.
    pub fn device_bytes(&self) -> usize {
        self.words.saturating_mul(std::mem::size_of::<i64>())
    }
}

/// The buffers one launch reads and writes. `workspace` is the recoupling
/// scratch `(source, destination)`: packs write its source, scatters read its
/// destination.
pub struct CudaMoveOperands<'a> {
    pub source: &'a CudaDenseStorage,
    pub destination: &'a mut CudaDenseStorage,
    pub workspace: Option<(&'a mut CudaDenseStorage, &'a CudaDenseStorage)>,
    pub coefficients: Option<&'a CudaDenseStorage>,
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `move_kernel.cu` (pointers as `u64`, then two `i64`, two payload scalars and
/// two `int`s, with C alignment on both sides).
#[repr(C)]
#[derive(Clone, Copy)]
struct MoveArgs<D> {
    src: u64,
    dst: u64,
    ws_src: u64,
    ws_dst: u64,
    coef: u64,
    table: u64,
    seg_base: i64,
    seg_count: i64,
    alpha: D,
    beta: D,
    beta_mode: i32,
    alpha_zero: i32,
}

/// Replays wave `wave` (0 or 1) of `table` on the context's stream:
/// `dst = α′·c·[conj] src + β·dst` per Move item (Scatter items read the
/// workspace destination), `dst = α′·Σ_j U[i, j]·[conj] src_j + β·dst` per
/// Recouple item (row `i` of `U` read from `coefficients`), `β·dst` per Zero
/// item, and an unscaled `[conj] src` per Pack item into the workspace
/// source. A zero `alpha` (IEEE comparison) reads no source and writes
/// `β·dst` over every Move, Recouple, Scatter and Zero item, packing nothing.
///
/// Every check runs before the launch, so a rejected call leaves every
/// operand untouched: the operands' dtype, their engine, and their lengths
/// against the table's bounds. Distinct items must write disjoint
/// destination elements, the caller's obligation stated on
/// [`CudaMoveTableHost::build`]: overlapping items would be a data race. A
/// wave is up to two launches on the context's stream: the recouple entry
/// over its Recouple items and the move entry over the rest, each skipped
/// when it has no tiles (their writes are disjoint, so their order is free).
/// Each launch counts one `move_launches` in [`cuda_transfer_stats`].
///
/// # Errors
///
/// [`DenseError::DTypeMismatch`], [`DenseError::OutOfBounds`] (an operand
/// shorter than the table's bounds, or one the table needs that is absent),
/// and [`DenseError::Backend`] for a foreign buffer, a failed compile, load or
/// launch.
pub fn cuda_move_launch<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    table: &CudaMoveTable,
    wave: usize,
    operands: CudaMoveOperands<'_>,
    alpha: D,
    beta: CudaRegionBeta<D>,
) -> Result<(), DenseError> {
    let CudaMoveOperands {
        source,
        destination,
        workspace,
        coefficients,
    } = operands;
    let (workspace_source, workspace_destination) = match workspace {
        Some((source, destination)) => (Some(source), Some(destination)),
        None => (None, None),
    };
    let present = [
        Some(source),
        Some(&*destination),
        workspace_source.as_deref(),
        workspace_destination,
        coefficients,
    ];
    for operand in present.into_iter().flatten() {
        ensure_payload_dtype::<D>(OP, operand)?;
        ctx.ensure_owns(OP, std::slice::from_ref(&operand))?;
    }
    let covers = |operand: Option<&CudaDenseStorage>, bound: usize| {
        bound == 0 || operand.is_some_and(|operand| operand.len() >= bound)
    };
    let bounds = table.bounds;
    if !(covers(Some(source), bounds.source)
        && covers(Some(&*destination), bounds.destination)
        && covers(workspace_source.as_deref(), bounds.workspace_source)
        && covers(workspace_destination, bounds.workspace_destination)
        && covers(coefficients, bounds.coefficients))
    {
        return Err(DenseError::OutOfBounds);
    }
    let launches = table.launches.get(wave).copied().unwrap_or_default();
    if launches.iter().all(|launch| launch.tiles == 0) {
        return Ok(());
    }
    let (beta_mode, beta) = match beta {
        CudaRegionBeta::Overwrite => (0, D::ZERO),
        CudaRegionBeta::Accumulate => (1, D::ONE),
        CudaRegionBeta::Scale(beta) => (2, beta),
    };
    let capability = capability(ctx);
    let table_tensor = &table.tensor;
    let destination = &*destination;
    let workspace_source = workspace_source.as_deref();
    fn typed<D: CudaScalar>(storage: &CudaDenseStorage) -> TfResult<&TypedTensor<D>> {
        D::typed(&storage.tensor).ok_or_else(|| runtime_error("payload dtype".into()))
    }
    in_session(ctx, OP, |session| {
        let module = session.resource(|| KernelModule::<MoveKernel>::load(capability))?;
        let address = |storage: Option<&CudaDenseStorage>| -> TfResult<u64> {
            Ok(match storage {
                Some(storage) => session.tensor(typed::<D>(storage)?)?.raw_ptr() as u64,
                None => 0,
            })
        };
        let table_typed = table_tensor
            .as_typed::<i64>()
            .ok_or_else(|| runtime_error("the move table is not i64".into()))?;
        let args = MoveArgs {
            src: address(Some(source))?,
            dst: session.tensor_mut(typed::<D>(destination)?)?.raw_ptr() as u64,
            ws_src: match workspace_source {
                Some(storage) => session.tensor_mut(typed::<D>(storage)?)?.raw_ptr() as u64,
                None => 0,
            },
            ws_dst: address(workspace_destination)?,
            coef: address(coefficients)?,
            table: session.tensor(table_typed)?.raw_ptr() as u64,
            seg_base: 0,
            seg_count: 0,
            alpha,
            beta,
            beta_mode,
            alpha_zero: i32::from(alpha == D::ZERO),
        };
        let mut launched = 0u64;
        for entry in [RECOUPLE_ENTRY, MOVE_ENTRY] {
            let part = launches[entry];
            if part.tiles == 0 {
                continue;
            }
            let mut args = MoveArgs {
                seg_base: i64::from(part.first),
                seg_count: i64::from(part.segments),
                ..args
            };
            let mut params = [(&mut args as *mut MoveArgs<D>).cast::<c_void>()];
            launch(
                module.function(entry * 4 + D::OPERAND_SLOT),
                part.tiles,
                session.stream().raw_handle(),
                &mut params,
            )?;
            launched += 1;
        }
        Ok(launched)
    })
    .map(|launched| record(|stats| stats.move_launches += launched))
}

#[allow(unsafe_code)]
fn launch(
    function: tenferro_gpu::cuda::cudarc::driver::sys::CUfunction,
    tiles: u32,
    stream: u64,
    params: &mut [*mut c_void],
) -> TfResult<()> {
    // SAFETY: `function` was loaded into this session's context (the engine's
    // resource store is per engine, and the raw scope makes its context
    // current); `params` holds one pointer to a `MoveArgs<D>` whose layout is
    // the kernel's `Args<T>` for the entry `D::OPERAND_SLOT` selects, alive
    // for this call. Every address in it is a registered allocation of this
    // runtime (`Session::tensor`/`tensor_mut`) or null for an operand the
    // table never touches (its bound is 0). The kernel reads the table within
    // its words and each operand within the bounds the table builder proved
    // per item, which `cuda_move_launch` checked against the operand lengths
    // (for a Recouple item: every source tree it reads and its whole row of
    // the coefficients; its rank is at most `RECOUPLE_MAX_RANK`, the length of
    // the kernel's per-thread index array, also proven by the builder);
    // it writes only the destination and workspace source. No element is
    // written by two threads: within one item by the injectivity the
    // builder proves, across items by the caller's obligation on
    // `CudaMoveTableHost::build` (a list violating it would be a data race,
    // undefined behaviour under the CUDA memory model; the executor passes
    // only structures whose compile proved their destinations disjoint, and
    // pack columns are proven disjoint by the builder). The stream is the
    // session's own, so every operand outlives the work (tenferro frees in
    // stream order).
    unsafe { nvrtc_module::launch(OP, function, (tiles, 1, 1), stream, params) }
}

#[cfg(test)]
mod tests;
