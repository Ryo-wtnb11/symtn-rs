//! The descriptor-table move kernel on the caller's CUDA engine: per wave one
//! launch of each entry with work (in-place recouplings, everything else) on
//! tenferro's own stream through the public raw session. The compile, module
//! load and launch are `nvrtc_module`'s; this file's only `unsafe` is the
//! launch call, documented with the invariant that makes it sound.

use std::ffi::c_void;

use super::grouped_gemm::member_extent;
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
    second_bounds: CudaMoveBounds,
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
            second_bounds: host.second_bounds(),
        }))
    }

    /// Device bytes the table holds.
    pub fn device_bytes(&self) -> usize {
        self.words.saturating_mul(std::mem::size_of::<i64>())
    }
}

/// How a launch addresses `count` members: member `i` of each operand starts
/// `i · stride` elements after the first, strides `[source, destination]` per
/// transform of the table. The workspace has no stride: a column of `n`
/// elements at `base` for one member is `count · n` elements at
/// `count · base`, member `i` at `i · n` within it, so one GEMM of `count · n`
/// rows takes the columns of every member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaMoveMembers {
    pub count: usize,
    pub strides: [[usize; 2]; 2],
}

/// The buffers one launch reads and writes. `workspace` is the recoupling
/// scratch `(source, destination)`: packs write its source, scatters read its
/// destination. `members` is `None` for one member.
pub struct CudaMoveOperands<'a> {
    pub source: &'a CudaDenseStorage,
    pub destination: &'a mut CudaDenseStorage,
    pub workspace: Option<(&'a mut CudaDenseStorage, &'a CudaDenseStorage)>,
    pub coefficients: Option<&'a CudaDenseStorage>,
    /// The second transform's operands of a paired table
    /// ([`CudaMoveTableHost::build_pair`]); `None` for a single table.
    pub second: Option<CudaMoveSecond<'a>>,
    pub members: Option<CudaMoveMembers>,
}

/// The source, destination and coefficient payload a paired table's second
/// transform reads and writes. Neither destination may be a buffer the other
/// transform reads or writes.
pub struct CudaMoveSecond<'a> {
    pub source: &'a CudaDenseStorage,
    pub destination: &'a mut CudaDenseStorage,
    pub coefficients: Option<&'a CudaDenseStorage>,
}

/// The kernel parameter block; field order and layout match `Args<T>` in
/// `move_kernel.cu` (nine pointers as `u64`, then eight `i64`, two payload
/// scalars and two `int`s, with C alignment on both sides).
#[repr(C)]
#[derive(Clone, Copy)]
struct MoveArgs<D> {
    src: u64,
    dst: u64,
    ws_src: u64,
    ws_dst: u64,
    coef: u64,
    table: u64,
    src2: u64,
    dst2: u64,
    coef2: u64,
    seg_base: i64,
    seg_count: i64,
    members: i64,
    /// Set by the kernel to the member each block replays.
    member: i64,
    /// Source and destination of the first transform, then of the second.
    strides: [i64; 4],
    alpha: D,
    beta: D,
    beta_mode: i32,
    alpha_zero: i32,
}

/// Whether operands of `lengths` hold every member the launch addresses, and
/// the members write disjoint elements. Both arrays are per transform of the
/// table; an absent operand has length 0. The launch's soundness rests on
/// this, so it is a function of plain numbers a test reaches without a device.
fn admit_members(
    bounds: [CudaMoveBounds; 2],
    lengths: [CudaMoveBounds; 2],
    members: CudaMoveMembers,
) -> Result<(), DenseError> {
    let CudaMoveMembers { count, strides } = members;
    // Each compact column of the table widens in place by the member count.
    let columns = |bound: usize| bound.checked_mul(count).ok_or(DenseError::OutOfBounds);
    for ((bounds, lengths), [source, destination]) in bounds.into_iter().zip(lengths).zip(strides) {
        if count > 1 && destination < bounds.destination
            || lengths.source < member_extent(bounds.source, source, count)?
            || lengths.destination < member_extent(bounds.destination, destination, count)?
            || lengths.workspace_source < columns(bounds.workspace_source)?
            || lengths.workspace_destination < columns(bounds.workspace_destination)?
            || lengths.coefficients < bounds.coefficients
        {
            return Err(DenseError::OutOfBounds);
        }
    }
    Ok(())
}

/// Replays wave `wave` (0 or 1) of `table` on the context's stream:
/// `dst = α′·c·[conj] src + β·dst` per Move item (Scatter items read the
/// workspace destination), `dst = α′·Σ_j U[i, j]·[conj] src_j + β·dst` per
/// Recouple item (row `i` of `U` read from `coefficients`), `β·dst` per Zero
/// item, and an unscaled `[conj] src` per Pack item into the workspace
/// source. A zero `alpha` (IEEE comparison) reads no source and writes
/// `β·dst` over every Move, Recouple, Scatter and Zero item, packing nothing.
/// The items of a paired table's second transform read `second.source` and
/// `second.coefficients` and write `second.destination`, under the same
/// `alpha` and `beta`.
///
/// Every member of `operands.members` replays the whole table, whose items
/// describe one member, with shared coefficients; no member launches nothing.
/// Pack items write, and Scatter items read, the workspace columns
/// [`CudaMoveMembers`] places.
///
/// Every check runs before the launch, so a rejected call leaves every
/// operand untouched: the operands' dtype, their engine, and their lengths
/// against the table's bounds at every member. Distinct members are disjoint
/// because a destination stride is checked to be at least one member's bound
/// and every workspace column is as long as its item (checked by the table).
/// Distinct items must write disjoint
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
/// shorter than its members' bounds, one the table needs that is absent, or
/// overlapping destination members), and [`DenseError::Backend`] for a
/// foreign buffer, a failed compile, load or launch.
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
        second,
        members,
    } = operands;
    let members = members.unwrap_or(CudaMoveMembers {
        count: 1,
        strides: [[0; 2]; 2],
    });
    let (second_source, second_destination, second_coefficients) = match second {
        Some(second) => (
            Some(second.source),
            Some(second.destination),
            second.coefficients,
        ),
        None => (None, None, None),
    };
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
        second_source,
        second_destination.as_deref(),
        second_coefficients,
    ];
    for operand in present.into_iter().flatten() {
        ensure_payload_dtype::<D>(OP, operand)?;
        ctx.ensure_owns(OP, std::slice::from_ref(&operand))?;
    }
    if members.count == 0 {
        return Ok(());
    }
    let len = |operand: Option<&CudaDenseStorage>| operand.map_or(0, CudaDenseStorage::len);
    admit_members(
        [table.bounds, table.second_bounds],
        [
            CudaMoveBounds {
                source: source.len(),
                destination: destination.len(),
                workspace_source: len(workspace_source.as_deref()),
                workspace_destination: len(workspace_destination),
                coefficients: len(coefficients),
            },
            CudaMoveBounds {
                source: len(second_source),
                destination: len(second_destination.as_deref()),
                coefficients: len(second_coefficients),
                ..CudaMoveBounds::default()
            },
        ],
        members,
    )?;
    let launches = table.launches.get(wave).copied().unwrap_or_default();
    if launches.iter().all(|launch| launch.tiles == 0) {
        return Ok(());
    }
    let word = |value: usize| i64::try_from(value).map_err(|_| DenseError::OutOfBounds);
    let [[source_stride, destination_stride], [second_source_stride, second_stride]] =
        members.strides;
    let strides = [
        word(source_stride)?,
        word(destination_stride)?,
        word(second_source_stride)?,
        word(second_stride)?,
    ];
    let count = word(members.count)?;
    // The grid's y-dimension is at most 65535; the kernel strides over the
    // rest of the members.
    let grid_y = u32::try_from(members.count.min(65_535)).unwrap_or(65_535);
    let (beta_mode, beta) = match beta {
        CudaRegionBeta::Overwrite => (0, D::ZERO),
        CudaRegionBeta::Accumulate => (1, D::ONE),
        CudaRegionBeta::Scale(beta) => (2, beta),
    };
    let capability = capability(ctx);
    let table_tensor = &table.tensor;
    let destination = &*destination;
    let workspace_source = workspace_source.as_deref();
    let second_destination = second_destination.as_deref();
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
            src2: address(second_source)?,
            dst2: match second_destination {
                Some(storage) => session.tensor_mut(typed::<D>(storage)?)?.raw_ptr() as u64,
                None => 0,
            },
            coef2: address(second_coefficients)?,
            seg_base: 0,
            seg_count: 0,
            members: count,
            member: 0,
            strides,
            alpha,
            beta,
            beta_mode,
            alpha_zero: i32::from(alpha == D::ZERO),
        };
        // The two transforms of a paired table run in one launch, so neither
        // may write what the other reads or writes: that would be a race.
        if args.dst2 != 0
            && (args.dst2 == args.dst || args.dst2 == args.src || args.dst == args.src2)
        {
            return Err(runtime_error(
                "a paired move table's transforms share a written buffer".into(),
            ));
        }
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
                (part.tiles, grid_y, 1),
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
    grid: (u32, u32, u32),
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
    // per item, which `admit_members` checked against the operand lengths
    // at every member
    // (for a Recouple item: every source tree it reads and its whole row of
    // the coefficients; its rank is at most `RECOUPLE_MAX_RANK`, the length of
    // the kernel's per-thread index array, also proven by the builder);
    // it writes only the destination, the second destination (a paired
    // table's second-transform items, checked against their own bounds) and
    // the workspace source. No element is written by two threads: within one
    // item by the injectivity the builder proves, across the two transforms
    // of a paired table because neither writes a buffer the other touches (checked
    // in `cuda_move_launch`), across members because a destination stride is
    // at least one member's bound (checked by `admit_members` too) and
    // a pack column `[base, base + n)`, compact and disjoint from the others
    // by the builder's proof, becomes `[count · base, count · (base + n))` with
    // one run of `n` per member, inside `count` times the workspace bound that
    // `admit_members` checked; and across the items of one transform by the
    // caller's obligation on `CudaMoveTableHost::build` (a list violating it
    // would be a data race,
    // undefined behaviour under the CUDA memory model; the executor passes
    // only structures whose compile proved their destinations disjoint, and
    // pack columns are proven disjoint by the builder). The stream is the
    // session's own, so every operand outlives the work (tenferro frees in
    // stream order).
    unsafe { nvrtc_module::launch(OP, function, grid, 0, stream, params) }
}

#[cfg(test)]
mod tests;
